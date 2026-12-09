import hashlib
import json
import math
import platform
import subprocess
import sys
import random
from time import perf_counter
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import ROOT, cli, paths, semantic_dir, write_json
from .data import Windows
from .ddpg import (DDPG, build_state, checkpoint_schema, motion_enabled, motion_reward,
                   require_checkpoint_schema, reward)
from .feedback import aggregate, feedback_log, recording_totals, window_metrics
from .kinematics import Biomechanics
from .labels import EVENT_TOKEN_IDS, KINEMATIC_TOKENS, PHASE_TOKEN_COLUMN, WINDOW_TOKENS
from .losses import missing_only, reconstruction
from .motion_state import FAILURES, STATES, assignments, calibrate, sequence_energies
from .pose import TransPoseAdapter, frame_pose_errors
from .predict import Experiment, device_for, load_weights
from .rotation import axis_to_matrix, geodesic
from .semantic import SignalEncoder, TextEncoder, contrastive, distillation
from .temporal import pool_windows

FILES = {"semantic": "teacher_text_encoder.pt", "distillation": "student_semantic_encoder.pt",
         "baseline": "generator_baseline.pt", "generator": "generator_pretrained.pt", "ddpg": "generator_final.pt"}


def save(path, state):
    tmp = path.with_suffix(".tmp")
    torch.save(state,tmp)
    tmp.replace(path)


def file_digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            sha.update(chunk)
    return sha.hexdigest()


def experiment_inputs(config, name, ex):
    loc = paths(config)
    split = {"train", "val", "feedback"} if name == "ddpg" else {"train", "val"}
    files = [loc["processed"]/"manifest.json", loc["sensors"]]
    use_labels = name in ("semantic", "distillation")
    for row in ex.manifest["sequences"]:
        if row["split"] not in split:
            continue
        item = loc["processed"]/row["file"]
        files.append(item)
        if use_labels:
            label = semantic_dir(config)/item.name
            files.extend((label, label.with_suffix(".jsonl")))
    if use_labels:
        files.append(semantic_dir(config)/"vocabulary.json")
    if name == "distillation":
        files.append(ex.run/FILES["semantic"])
    if name in ("generator", "ddpg"):
        files.append(ex.pretrained_run/FILES["baseline" if name == "generator" else "generator"])
        if config["model"]["use_semantic"]:
            files.append(ex.pretrained_run/FILES["distillation"])
        if config["model"]["use_biomechanical_constraint"] and any(
                config["model"][key] for key in ("use_joint_constraint", "use_kinematic_constraint")):
            files.append(loc["calibration"])
    if name == "ddpg":
        files.extend((loc["smpl"], ROOT/config["pose"]["transpose"]["weights"]))
    return {str(path): file_digest(path) for path in files}


def runtime_record(device):
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                                  capture_output=True, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        revision = None
    dependencies = {}
    for package in ("mamba-ssm", "triton", "tilelang", "numpy", "scipy", "chumpy", "PyYAML"):
        try:
            dependencies[package] = version(package)
        except PackageNotFoundError:
            dependencies[package] = None
    return {"revision":revision, "platform":platform.platform(), "python":sys.version,
            "dependencies":dependencies,
            "torch":str(torch.__version__), "torch_cuda":torch.version.cuda,
            "gpu":torch.cuda.get_device_name(device) if device.type == "cuda" else None,
            "gpu_bytes":torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else None}


class Stage:
    def __init__(self, config, name, ex):
        self.cfg,self.name,self.ex = config,name,ex
        m = config["model"]
        self.model = nn.ModuleDict().to(ex.device)
        self.biomech = self.teacher = self.rl = self.pose = None
        if name=="semantic":
            self.model["text"] = TextEncoder(m)
            self.model["imu"] = SignalEncoder(17,m,ex.step)
        elif name=="distillation":
            self.model["student"] = SignalEncoder(6,m,ex.step)
            self.teacher = TextEncoder(m).to(ex.device).eval().requires_grad_(False)
            load_weights(self.teacher,ex.run/FILES["semantic"],ex.device,"text")
        else:
            full = name!="baseline"
            self.model["generator"] = ex.build_generator(full)
            if full:
                if (m["use_joint_constraint"] or m["use_kinematic_constraint"]) and not m["use_auxiliary_smpl"]:
                    raise ValueError("Kinematic constraints require auxiliary pose")
                constraint_cfg = config
                if not m['use_biomechanical_constraint']:
                    switches = dict(m, use_joint_constraint=False, use_kinematic_constraint=False)
                    constraint_cfg = dict(config, model=switches)
                gradient_sources = {r["sha256"] for r in ex.manifest["sequences"] if r["split"] == "train"}
                self.biomech = Biomechanics(constraint_cfg, ex.joints, gradient_sources, ex.indices).to(ex.device)
                ex.load_semantics()
                source = ex.pretrained_run/FILES["baseline" if name=="generator" else "generator"]
                state = torch.load(source,map_location=ex.device,weights_only=True)
                self.model["generator"].load_state_dict(state["generator"],strict=name=="ddpg")
            if name=="ddpg":
                if not m['use_ddpg']:
                    raise ValueError('DDPG is disabled in this configuration')
                if not m['use_biomechanical_constraint'] or not all(m[key] for key in ('use_joint_constraint','use_kinematic_constraint','use_coordination_constraint')):
                    raise ValueError('Six-weight DDPG requires all six active losses')
                self.rl = DDPG(config["rl"], ex.device)
                self.motion_calibration = None
                self.pose = TransPoseAdapter(config,ex.device)
                self.feedback_rows = [r for r in ex.manifest["sequences"] if r["split"]=="feedback"]
        self.model.to(ex.device)
        self.weights = torch.tensor(config["loss"]["weights"],device=ex.device)
        self.feedback_reference = self.current = self.previous = self.val_reference = None
        self.control_weights = self.weights

    def mask(self, n, offset):
        failed = (torch.arange(n,device=self.ex.device) + offset) % 6
        return torch.arange(6,device=self.ex.device)[None] != failed[:,None]

    def step(self, batch, observed, weights):
        ex,name = self.ex,self.name
        valid = batch["valid"]
        amp = ex.device.type=="cuda" and self.cfg["train"]["bf16"]
        with torch.autocast(ex.device.type,dtype=torch.bfloat16,enabled=amp):
            if name=="semantic":
                visible = torch.ones(len(valid),17,device=ex.device,dtype=torch.bool)
                signal = self.model["imu"](ex.inputs(batch,visible,True),visible,valid)
                text = self.model["text"].levels(batch)
            elif name=="distillation":
                signal = self.model["student"](ex.inputs(batch,observed),observed,valid)
                with torch.no_grad():
                    text = self.teacher.levels(batch)
            else:
                pred, semantic = ex.forward(self.model["generator"],batch,observed)
        if name=="semantic":
            mask = batch["label_mask"] & valid[...,None]
            window = pool_windows(mask[...,None].float(),valid,ex.step)[0].squeeze(-1)>0
            masks = {"global":valid.any(1),"static":mask.any(1),"window":window,"frame":mask}
            metrics = {}
            for key, valid_mask in masks.items():
                tokens = batch[f"{key}_token"]
                priority = None
                if tokens.shape[-1] == KINEMATIC_TOKENS:
                    phase = tokens[..., PHASE_TOKEN_COLUMN]
                    event = (phase == EVENT_TOKEN_IDS[0]) | (phase == EVENT_TOKEN_IDS[1])
                    priority = tokens[..., WINDOW_TOKENS:-1].ne(0).any(-1).long() + event.long()
                metrics[key] = contrastive(signal[key], text[key], tokens, valid_mask, priority=priority)
            return torch.stack([v[0] for v in metrics.values()]).mean(), {f"retrieval_{k}":float(v[1]) for k,v in metrics.items()}
        if name=="distillation":
            return distillation(signal,text,ex.indices,observed,valid,ex.step,batch["label_mask"]), {}
        target = {**batch, **{k: batch[k][:,:,ex.indices] for k in ("acc","ori","measured")}}
        physical = {}
        coord = (name != "baseline" and self.cfg["model"]["use_biomechanical_constraint"]
                 and self.cfg["model"]["use_coordination_constraint"])
        terms, aux = reconstruction(pred, target, observed, ex.mean[ex.indices], ex.std[ex.indices],
                                    self.biomech, semantic, coord, diagnostics=physical)
        measured = missing_only(target["measured"],observed) & valid
        da = missing_only(pred[0]*ex.std[ex.indices]+ex.mean[ex.indices]-target["acc"],observed)
        dr = geodesic(missing_only(pred[1],observed),missing_only(target["ori"],observed))
        stats = {name:float(value.detach()) for name,value in zip(("acc","ori","pcc","joint","kin","coord"),terms)}
        stats.update(physical)
        stats.update({"physical_mae":float(da[measured].detach().abs().mean()) if measured.any() else 0.,
                      "orientation_rad":float(dr[measured].detach().mean()) if measured.any() else 0.,
                      "aux":float(aux.detach())})
        return (weights*terms).sum()+self.cfg["loss"]["auxiliary"]*aux,stats

    @torch.inference_mode()
    def feedback(self):
        model, ex = self.model["generator"], self.ex
        was_training = model.training
        model.eval()
        records, record_losses = {}, {}
        data = self.cfg["data"]
        aware = motion_enabled(self.cfg["rl"])
        options = self.cfg["rl"]["motion_aware"]
        size = data["semantic_window"]
        try:
            for row in self.feedback_rows:
                if row["split"] != "feedback":
                    raise RuntimeError("Reward split isolation violated")
                with np.load(paths(self.cfg)["processed"]/row["file"]) as item:
                    features = {k: torch.as_tensor(item[k][:, ex.indices], device=ex.device)
                                for k in ("acc", "ori", "measured")}
                    features["pose"] = torch.as_tensor(item["pose"], device=ex.device)
                a, r, measured = (features[k] for k in ("acc", "ori", "measured"))
                target_pose = axis_to_matrix(features["pose"])
                for failed in range(FAILURES):
                    visible = [i for i in range(FAILURES) if i != failed]
                    if aware:
                        energy, valid = sequence_energies(a, r, measured, failed, self.motion_calibration)
                        membership = assignments(energy, valid, self.motion_calibration)
                    else:
                        membership = a.new_zeros((math.ceil(len(a)/size), len(STATES)))
                    collected = []

                    def collect_terms(spans, pred, semantic, observed, valid):
                        target = {key: torch.stack([value[lo:hi] for lo, hi in spans])
                                  for key, value in features.items()}
                        target["valid"] = valid
                        terms, _ = reconstruction(pred, target, observed, ex.mean[ex.indices],
                                                  ex.std[ex.indices], self.biomech, semantic, coord=True)
                        count = int((target["measured"][..., failed] & valid).sum())
                        if count:
                            collected.append((terms * count, count))

                    pa, pr = ex.reconstruct(model, a, r, failed, on_windows=collect_terms)
                    pose = self.pose.predict(pa, pr)
                    pose_errors = frame_pose_errors(pose, target_pose, self.pose.rest)
                    pose_errors = pose_errors.masked_fill(~measured[:, visible].all(1)[:, None], torch.nan)
                    values, counts = window_metrics(pa[:, failed], a[:, failed], pr[:, failed], r[:, failed],
                                                   measured[:, failed], pose_errors, size, data["fps"], options)
                    key = (row["sha256"], failed)
                    totals = recording_totals(values, counts, membership)
                    if key in records:
                        totals = {k: records[key][k] + v for k, v in totals.items()}
                    records[key] = totals
                    record_losses.setdefault(key, []).extend(collected)
        finally:
            model.train(was_training)
        loss_by_position = [[] for _ in range(FAILURES)]
        for (_, failed), items in record_losses.items():
            if items:
                loss_by_position[failed].append(sum(loss for loss, _ in items)/sum(n for _, n in items))
        if not all(loss_by_position):
            raise ValueError("DDPG feedback requires measured targets for each of the six failure positions")
        losses = torch.stack([torch.stack(rows).mean(0) for rows in loss_by_position]).mean(0)
        result = aggregate(records, losses, options)
        if not all(values.isfinite().all() for values in result.values()):
            raise FloatingPointError("Nonfinite DDPG feedback")
        if not result["metrics_valid"].all() or not result["positions_valid"].all():
            raise ValueError("DDPG feedback lacks valid overall signal or pose measurements")
        return {k: result[k] for k in ("metrics", "positions", "losses")} if not aware else result

    def state(self, feedback, previous, weights, progress):
        return build_state(feedback, previous, self.feedback_reference, weights,
                           self.weights, progress, self.cfg["rl"])

    def epoch(self, loader, epoch, optimizer=None, stop_after=None):
        training = optimizer is not None
        self.model.train(training)
        total,count,updates = {},0,0
        offset = epoch % 6
        cfg = self.cfg["train"]
        accumulation = cfg["accumulation"]
        interval = self.cfg["rl"]["steps"]
        do_rl = self.rl is not None and training
        weights = self.control_weights if do_rl else self.weights
        if self.name=="generator" and training:
            weights = weights.clone()
            weights[3:] *= min(1.,(epoch+1)/max(1,cfg["warmup"]))
        state = None
        total_epochs = cfg["epochs"][self.name]
        epoch_updates = math.ceil(len(loader)/accumulation)
        if training and hasattr(loader, "dataset"):
            rng = torch.Generator().manual_seed(cfg["seed"] + epoch)
            blocks = math.ceil(len(loader.dataset)/6)
            failures = torch.rand(blocks, 6, generator=rng).argsort(1).flatten().to(self.ex.device)
            offset = 0
        else:
            failures = None
        if training:
            optimizer.zero_grad(set_to_none=True)
        for i,raw in enumerate(loader):
            if do_rl and state is None:
                if self.feedback_reference is None:
                    # Clone outside inference mode before using the state in differentiable policy updates.
                    first = {k: v.clone() for k, v in self.feedback().items()}
                    self.current = self.previous = self.feedback_reference = first
                    if motion_enabled(self.cfg["rl"]):
                        if getattr(self, "record_transitions", True):
                            write_json(self.ex.run/"ddpg_feedback_reference.json", feedback_log(first))
                        motion_reward(first, first, first, weights, weights, self.cfg["rl"])
                progress = (epoch + updates/epoch_updates)/total_epochs
                state = self.state(self.current, self.previous, weights, progress)
                action = self.rl.act(state)
                weights = self.rl.weights(action,self.weights)
            batch = self.ex.batch(raw)
            n = len(batch["valid"])
            if training and failures is not None:
                choices = [torch.arange(6, device=self.ex.device)[None] != failures[offset:offset+n, None]]
            elif training or self.name == "semantic":
                choices = [self.mask(n, offset)]
            else:
                choices = [self.mask(n,k) for k in range(6)]
            offset += n
            for observed in choices:
                with torch.set_grad_enabled(training):
                    loss, stats = self.step(batch,observed,weights)
                    if not loss.isfinite():
                        raise FloatingPointError(f"Nonfinite {self.name} loss at batch {i}")
                    if training:
                        group = min(accumulation,len(loader)-(i//accumulation)*accumulation)
                        (loss/group).backward()
                stats["objective"] = float(loss.detach())
                raw_metrics = {"kin_orientation_deg", "kin_acc_rmse_mps2",
                               "kin_orientation_frames", "kin_acc_pairs"}
                for key,value in stats.items():
                    if key not in raw_metrics:
                        total[key] = total.get(key,0)+value*n
                if "kin_orientation_frames" in stats:
                    angles, pairs = stats["kin_orientation_frames"], stats["kin_acc_pairs"]
                    total["kin_orientation_frames"] = total.get("kin_orientation_frames", 0) + angles
                    total["kin_acc_pairs"] = total.get("kin_acc_pairs", 0) + pairs
                    total["kin_orientation_deg"] = total.get("kin_orientation_deg", 0) + stats["kin_orientation_deg"]*angles
                    total["kin_acc_rmse_mps2"] = total.get("kin_acc_rmse_mps2", 0) + stats["kin_acc_rmse_mps2"]**2*pairs
                count += n
            if training and ((i+1)%accumulation==0 or i+1==len(loader)):
                nn.utils.clip_grad_norm_(self.model.parameters(),cfg["clip"],error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
                end = i+1==len(loader) or updates==stop_after
                if do_rl and (updates % interval==0 or end):
                    after = {k: v.clone() for k, v in self.feedback().items()}
                    rl_config = self.cfg["rl"]
                    if motion_enabled(rl_config):
                        value, breakdown = motion_reward(self.current, after, self.feedback_reference,
                                                        self.control_weights, weights, rl_config)
                    else:
                        value = reward(self.current["metrics"], after["metrics"], self.feedback_reference["metrics"],
                                       rl_config, after["positions"], self.feedback_reference["positions"])
                        breakdown = {}
                    progress = (epoch + updates/epoch_updates)/total_epochs
                    terminal = epoch+1 == total_epochs and i+1 == len(loader)
                    next_state = self.state(after, self.current, weights, progress)
                    rl_stats = self.rl.observe(state, action, value, next_state, terminal) if value is not None else {}
                    transition = {
                        "schema": self.rl.checkpoint_schema()["schema"], "epoch": epoch, "step": updates,
                        "reward": float(value) if value is not None else None,
                        "weights": weights.tolist(), "actor_loss": None, "critic_loss": None,
                        "feedback": feedback_log(after), **breakdown, **rl_stats,
                    }
                    self.last_transition = transition
                    if getattr(self, "record_transitions", True):
                        with (self.ex.run/"ddpg_transitions.jsonl").open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(transition, allow_nan=False)+"\n")
                    self.previous, self.current, self.control_weights, state = self.current, after, weights, None
                if updates==stop_after:
                    break
        stats = {key:value/count for key,value in total.items()}
        for metric, support in (("kin_orientation_deg", "kin_orientation_frames"),
                                ("kin_acc_rmse_mps2", "kin_acc_pairs")):
            if support in total:
                stats[support] = int(total[support])
                if total[support]:
                    raw = total[metric]/total[support]
                    stats[metric] = math.sqrt(raw) if metric == "kin_acc_rmse_mps2" else raw
                else:
                    stats[metric] = None
        return stats, updates


def execute(config,name,resume=False,profile=False):
    start = perf_counter()
    t = config["train"]
    random.seed(t["seed"])
    torch.manual_seed(t["seed"])
    device = device_for(config)
    if device.type=="cuda" and t["bf16"] and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 requested but unsupported")
    ex = Experiment(config,device)
    run = ex.run
    latest,best_path = run/f"{name}_latest.pt",run/FILES[name]
    if not profile:
        run.mkdir(parents=True,exist_ok=True)
        if latest.exists()!=resume or (best_path.exists() and not resume):
            raise ValueError(f"{name}: use --resume with an existing latest checkpoint or choose a new run directory")
    saved = torch.load(latest, map_location="cpu", weights_only=True) if resume else None
    if name == "ddpg" and saved is not None:
        # Validate before loading any actor, critic, replay, or stage weights.
        require_checkpoint_schema(saved.get("rl", {}), checkpoint_schema(config["rl"]))
        if saved["config"] != config:
            raise ValueError("Resume configuration changed")
    stage = Stage(config,name,ex)
    stage.record_transitions = not profile
    if name == "ddpg" and motion_enabled(config["rl"]):
        stage.motion_calibration = (saved["motion_calibration"] if resume else calibrate(config, ex.manifest))
    labels = name in ("semantic","distillation")
    train = DataLoader(Windows(config,"train",labels),batch_size=t["batch"],shuffle=True)
    val = DataLoader(Windows(config,"val",labels),batch_size=t["batch"],shuffle=False)
    opt = torch.optim.AdamW(stage.model.parameters(),lr=t["lr"][name],weight_decay=t["weight_decay"])
    epochs = t["epochs"][name]

    def multiplier(epoch):
        if epoch < t["warmup"]:
            return (epoch+1)/max(1,t["warmup"])
        progress = (epoch-t["warmup"])/max(1,epochs-t["warmup"])
        return (1+math.cos(math.pi*progress))/2

    schedule = torch.optim.lr_scheduler.LambdaLR(opt,multiplier)
    begin,best,stale = 0,float("inf"),0
    inputs = experiment_inputs(config, name, ex) if not profile else {}
    provenance = hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    if not profile:
        metadata = {"inputs":inputs, "sha256":provenance, "runtime":runtime_record(device)}
    if resume:
        state = saved
        if state["config"]!=config or state["manifest"]!=provenance:
            raise ValueError("Resume configuration or an input artifact changed")
        stage.model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        begin,best,stale = state["epoch"]+1,state["best"],state["stale"]
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device.type=="cuda":
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        if stage.rl is not None:
            stage.rl.load_state_dict(state["rl"])
            for key in ("feedback_reference", "current", "previous"):
                setattr(stage, key, {k: v.to(device) for k, v in state[key].items()})
            stage.control_weights = state["control_weights"].to(device)
            stage.val_reference = state["val_reference"]
    if stage.rl is not None and stage.val_reference is None and not profile:
        reference,_ = stage.epoch(val,0)
        stage.val_reference = [reference["physical_mae"],reference["orientation_rad"]]
    if not profile:
        if stage.rl is not None and stage.motion_calibration is not None:
            write_json(run/"motion_state_calibration.json", stage.motion_calibration)
        write_json(run/f"{name}_config.json",config)
        write_json(run/f"{name}_provenance.json",metadata)
    for epoch in range(begin,epochs):
        if device.type=="cuda":
            torch.cuda.reset_peak_memory_stats()
        training,updates = stage.epoch(train,epoch,opt,stop_after=1 if profile else None)
        memory = int(torch.cuda.max_memory_allocated()) if device.type=="cuda" else 0
        if profile:
            print(json.dumps({"device":str(device),"total_bytes":torch.cuda.get_device_properties(device).total_memory
                              if device.type=="cuda" else None,"peak_bytes":memory,"train":training,
                              "transition": getattr(stage, "last_transition", None)}, allow_nan=False))
            return
        validation,_ = stage.epoch(val,epoch)
        candidate,allowed = validation["objective"],True
        if not labels:
            errors = [validation["physical_mae"],validation["orientation_rad"]]
            candidate = errors[0]/9.81 + errors[1]
            if stage.val_reference:
                allowed = all(a <= b*(1+config["rl"]["tolerance"])+1e-6 for a,b in zip(errors,stage.val_reference))
        chosen = allowed and candidate < best
        weights = {key: module.state_dict() for key,module in stage.model.items()}
        if chosen:
            best,stale = candidate,0
            if name == "distillation":
                with torch.no_grad():
                    tokens = torch.arange(1, 5, device=device)[:, None]
                    weights["global_prototypes"] = stage.teacher(tokens).detach()
            save(best_path,weights)
            if not labels:
                save(best_path.with_suffix(".inference.pt"), ex.deployment(stage.model["generator"]))
            if name=="semantic":
                save(run/"imu_semantic_encoder.pt",{"imu":weights["imu"]})
            if name=="ddpg":
                for key in ("actor","critic"):
                    save(run/f"ddpg_{key}.pt",{**stage.rl.checkpoint_schema(), key:getattr(stage.rl,key).state_dict()})
        else:
            stale += 1
        row = {"epoch":epoch,"train":training,"val":validation,"updates":updates,"selected":chosen,
               "parameters":sum(p.numel() for p in stage.model.parameters()),"lr":opt.param_groups[0]["lr"],
               "peak_gpu_bytes":memory,"elapsed_s":perf_counter()-start}
        print(json.dumps(row))
        with (run/f"{name}_history.jsonl").open("a",encoding="utf-8") as stream:
            stream.write(json.dumps(row)+"\n")
        schedule.step()
        state = {"model":stage.model.state_dict(),"optimizer":opt.state_dict(),"schedule":schedule.state_dict(),
                 "python_rng":random.getstate(),"torch_rng":torch.get_rng_state(),
                 "cuda_rng":torch.cuda.get_rng_state_all() if device.type=="cuda" else [],
                 "config":config,"manifest":provenance,"epoch":epoch,"best":best,"stale":stale}
        if stage.rl is not None:
            state.update(rl=stage.rl.state_dict(),feedback_reference=stage.feedback_reference,
                         current=stage.current, previous=stage.previous, control_weights=stage.control_weights,
                         val_reference=stage.val_reference, motion_calibration=stage.motion_calibration)
            save(run/"ddpg_training_state.pt",state)
        save(latest,state)
        if stale>=t["patience"]:
            break
    if name != "ddpg" and not best_path.exists():
        raise RuntimeError(f"No {name} checkpoint passed validation selection")
    if name == "ddpg" and not math.isfinite(best):
        fixed = torch.load(ex.pretrained_run/FILES["generator"], map_location=device, weights_only=True)
        stage.model["generator"].load_state_dict(fixed["generator"])
        save(best_path, fixed)
        save(best_path.with_suffix(".inference.pt"), ex.deployment(stage.model["generator"]))
        write_json(run/"ddpg_selection.json", {"selected": "fixed_weight_generator",
                                                "reason": "No DDPG candidate passed validation"})
    elif name == "ddpg":
        write_json(run/"ddpg_selection.json", {"selected": "ddpg", "validation_score": best})


def command(name):
    def options(parser):
        parser.add_argument("--resume",action="store_true")
        if name=="generator":
            parser.add_argument("--baseline",action="store_true")
    args,cfg = cli(f"Train {name}",options)
    execute(cfg,"baseline" if getattr(args,"baseline",False) else name,args.resume)
