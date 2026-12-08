import hashlib
import json
import math
import random
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import cli, paths, write_json
from .data import Windows
from .ddpg import DDPG, reward
from .kinematics import Biomechanics
from .losses import missing_only, reconstruction
from .pose import TransPoseAdapter, reward_pose_metrics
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
                self.biomech = Biomechanics(constraint_cfg,ex.joints).to(ex.device)
                ex.load_semantics()
                source = ex.run/FILES["baseline" if name=="generator" else "generator"]
                state = torch.load(source,map_location=ex.device,weights_only=True)
                self.model["generator"].load_state_dict(state["generator"],strict=name=="ddpg")
            if name=="ddpg":
                if not m['use_ddpg']:
                    raise ValueError('DDPG is disabled in this configuration')
                if not m['use_biomechanical_constraint'] or not all(m[key] for key in ('use_joint_constraint','use_kinematic_constraint','use_coordination_constraint')):
                    raise ValueError('Six-weight DDPG requires all six active losses')
                self.rl = DDPG(config['rl'],ex.device)
                self.pose = TransPoseAdapter(config,ex.device)
                self.feedback_rows = [r for r in ex.manifest["sequences"] if r["split"]=="feedback"]
        self.model.to(ex.device)
        self.weights = torch.tensor(config["loss"]["weights"],device=ex.device)
        self.feedback_reference = self.current = self.val_reference = None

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
            metrics = {k: contrastive(signal[k],text[k],batch[f"{k}_token"],masks[k]) for k in masks}
            return torch.stack([v[0] for v in metrics.values()]).mean(), {f"retrieval_{k}":float(v[1]) for k,v in metrics.items()}
        if name=="distillation":
            return distillation(signal,text,ex.indices,observed,valid,ex.step,batch["label_mask"]), {}
        target = {**batch, **{k: batch[k][:,:,ex.indices] for k in ("acc","ori","measured")}}
        terms,aux = reconstruction(pred,target,observed,ex.mean[ex.indices],ex.std[ex.indices],self.biomech,semantic,
                                   name!="baseline" and self.cfg["model"]["use_biomechanical_constraint"] and self.cfg["model"]["use_coordination_constraint"])
        measured = missing_only(target["measured"],observed) & valid
        da = missing_only(pred[0]*ex.std[ex.indices]+ex.mean[ex.indices]-target["acc"],observed)
        dr = geodesic(missing_only(pred[1],observed),missing_only(target["ori"],observed))
        stats = {name:float(value.detach()) for name,value in zip(("acc","ori","pcc","joint","kin","coord"),terms)}
        stats.update({"physical_mae":float(da[measured].detach().abs().mean()) if measured.any() else 0.,
                      "orientation_rad":float(dr[measured].detach().mean()) if measured.any() else 0.,
                      "aux":float(aux.detach())})
        return (weights*terms).sum()+self.cfg["loss"]["auxiliary"]*aux,stats

    @torch.inference_mode()
    def feedback(self):
        model = self.model["generator"]
        model.eval()
        values = []
        for row in self.feedback_rows:
            if row["split"]!="feedback":
                raise RuntimeError("Reward split isolation violated")
            with np.load(paths(self.cfg)["processed"]/row["file"]) as item:
                a,r = (torch.tensor(item[k][:,self.ex.indices],device=self.ex.device) for k in ("acc","ori"))
                measured = torch.tensor(item["measured"][:,self.ex.indices],device=self.ex.device)
                target = axis_to_matrix(torch.tensor(item["pose"],device=self.ex.device))
            for failed in range(6):
                pa,pr = self.ex.reconstruct(model,a,r,failed)
                mask = measured[:,failed]
                if not mask.any():
                    continue
                error = pa[mask,failed]-a[mask,failed]
                angle = geodesic(pr[mask,failed],r[mask,failed]).mean()
                a0,a1 = pa[mask,failed],a[mask,failed]
                waveform = 1-torch.nn.functional.cosine_similarity(a0-a0.mean(0),a1-a1.mean(0),dim=0).mean()
                pose = self.pose.predict(pa,pr)
                values.append(torch.cat((torch.stack((error.abs().mean(),angle,waveform)),
                                         reward_pose_metrics(pose,target,self.pose.rest))))
        model.train()
        if not values:
            raise ValueError("Empty DDPG feedback")
        return torch.stack(values).mean(0)

    def state(self, metrics, weights):
        return torch.cat((metrics/self.feedback_reference.clamp_min(1e-6),
                          weights/self.weights.clamp_min(1e-6))).clone()

    def epoch(self, loader, epoch, optimizer=None, stop_after=None):
        training = optimizer is not None
        self.model.train(training)
        total,count,updates = {},0,0
        offset = epoch % 6
        cfg = self.cfg["train"]
        accumulation = cfg["accumulation"]
        interval = self.cfg["rl"]["steps"]
        do_rl = self.rl is not None and training
        weights = self.weights
        if self.name=="generator" and training:
            weights = weights.clone()
            weights[3:] *= min(1.,(epoch+1)/max(1,cfg["warmup"]))
        state = None
        if training:
            optimizer.zero_grad(set_to_none=True)
        for i,raw in enumerate(loader):
            if do_rl and state is None:
                if self.feedback_reference is None:
                    # Clone outside inference mode before using the state in differentiable policy updates.
                    self.current = self.feedback_reference = self.feedback().clone()
                state = self.state(self.current,weights)
                action = self.rl.act(state)
                weights = self.rl.weights(action,self.weights)
            batch = self.ex.batch(raw)
            n = len(batch["valid"])
            choices = [self.mask(n,offset)] if training or self.name=="semantic" else [self.mask(n,k) for k in range(6)]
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
                for key,value in stats.items():
                    total[key] = total.get(key,0)+value*n
                count += n
            if training and ((i+1)%accumulation==0 or i+1==len(loader)):
                nn.utils.clip_grad_norm_(self.model.parameters(),cfg["clip"],error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
                end = i+1==len(loader) or updates==stop_after
                if do_rl and (updates % interval==0 or end):
                    after = self.feedback().clone()
                    value = reward(self.current,after,self.feedback_reference,self.cfg["rl"])
                    rl_stats = self.rl.observe(state,action,value,self.state(after,weights),end)
                    with (self.ex.run/"ddpg_transitions.jsonl").open("a",encoding="utf-8") as stream:
                        stream.write(json.dumps({"epoch":epoch,"step":updates,"reward":float(value),
                                                 "weights":weights.tolist(),"errors":after.tolist(),**rl_stats})+"\n")
                    self.current,state = after,None
                if updates==stop_after:
                    break
        return {key:value/count for key,value in total.items()}, updates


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
    stage = Stage(config,name,ex)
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
    provenance = hashlib.sha256(json.dumps(ex.manifest,sort_keys=True).encode()).hexdigest()
    if resume:
        state = torch.load(latest,map_location="cpu",weights_only=True)
        if state["config"]!=config or state["manifest"]!=provenance:
            raise ValueError("Resume configuration or manifest changed")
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
            stage.feedback_reference = state["feedback_reference"].to(device)
            stage.current = state["current"].to(device)
            stage.val_reference = state["val_reference"]
    if stage.rl is not None and stage.val_reference is None:
        reference,_ = stage.epoch(val,0)
        stage.val_reference = [reference["physical_mae"],reference["orientation_rad"]]
    if not profile:
        write_json(run/f"{name}_config.json",config)
    for epoch in range(begin,epochs):
        if device.type=="cuda":
            torch.cuda.reset_peak_memory_stats()
        training,updates = stage.epoch(train,epoch,opt,stop_after=1 if profile else None)
        memory = int(torch.cuda.max_memory_allocated()) if device.type=="cuda" else 0
        if profile:
            print(json.dumps({"device":str(device),"total_bytes":torch.cuda.get_device_properties(device).total_memory
                              if device.type=="cuda" else None,"peak_bytes":memory,"train":training}))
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
            save(best_path,weights)
            if name=="semantic":
                save(run/"imu_semantic_encoder.pt",{"imu":weights["imu"]})
            if name=="ddpg":
                for key in ("actor","critic"):
                    save(run/f"ddpg_{key}.pt",{key:getattr(stage.rl,key).state_dict()})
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
                         current=stage.current,val_reference=stage.val_reference)
            save(run/"ddpg_training_state.pt",state)
        save(latest,state)
        if stale>=t["patience"]:
            break
    if not best_path.exists():
        raise RuntimeError(f"No {name} checkpoint passed validation selection")


def command(name):
    def options(parser):
        parser.add_argument("--resume",action="store_true")
        if name=="generator":
            parser.add_argument("--baseline",action="store_true")
    args,cfg = cli(f"Train {name}",options)
    execute(cfg,"baseline" if getattr(args,"baseline",False) else name,args.resume)
