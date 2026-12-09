import sys
from itertools import groupby

import torch

from .config import paths, sensor_config
from .data import load_manifest, windows
from .generator import Generator, pack, restore
from .rotation import project
from .semantic import SignalEncoder


def device_for(config):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if config["model"]["backend"] == "mamba3" and (device.type != "cuda" or sys.platform != "linux"):
        raise RuntimeError("The official Mamba-3 training configuration requires Linux CUDA; see README.")
    if config["model"]["backend"] == "debug-gru" and paths(config)["run"].name != "debug":
        raise ValueError("Debug backend is confined to a run directory named debug")
    return device


def load_weights(module, source, device, key):
    if not source.is_file():
        raise FileNotFoundError(f"Missing previous-stage checkpoint: {source}")
    state = torch.load(source,map_location=device,weights_only=True)
    module.load_state_dict(state[key])


class Experiment:
    def __init__(self, config, device, deployment=None):
        self.cfg, self.device = config, device
        loc = paths(config)
        self.run = loc["run"]
        self.pretrained_run = loc.get("pretrained_run", self.run)
        self.step = config["data"]["semantic_window"]
        self.student = self.coord_prototypes = None
        if deployment is None:
            self.manifest = load_manifest(config)
            self.sensors = sensor_config(config)
            stats = self.manifest
        else:
            self.manifest = None
            self.sensors = deployment["sensors"]
            stats = deployment
        self.indices = self.sensors["indices"]
        self.joints = self.sensors["joints"]
        self.mean = torch.as_tensor(stats["mean"], device=device, dtype=torch.float32)
        self.std = torch.as_tensor(stats["std"], device=device, dtype=torch.float32)

    def load_semantics(self, state=None):
        if not self.cfg["model"]["use_semantic"]:
            return
        if not self.cfg["model"]["use_distillation"]:
            raise ValueError("Non-distilled dynamic semantics require a dedicated experimental encoder")
        self.student = SignalEncoder(6, self.cfg["model"], self.step).to(self.device)
        if state is None:
            source = self.pretrained_run/"student_semantic_encoder.pt"
            if not source.is_file():
                raise FileNotFoundError(f"Missing previous-stage checkpoint: {source}")
            saved = torch.load(source, map_location=self.device, weights_only=True)
            state = saved["student"]
            self.coord_prototypes = saved.get("global_prototypes")
        self.student.load_state_dict(state)
        self.student.requires_grad_(False).eval()

    def deployment(self, generator):
        return {"schema": 1, "config": self.cfg, "sensors": self.sensors,
                "mean": self.mean.detach().cpu(), "std": self.std.detach().cpu(),
                "full": generator.full, "generator": generator.state_dict(),
                "student": self.student.state_dict() if generator.full and self.student is not None else None}

    def build_generator(self, full):
        return Generator(self.cfg["model"],self.joints,full).to(self.device)

    def inputs(self, batch, observed, all_sensors=False):
        indices = list(range(17)) if all_sensors else self.indices
        return pack(batch["acc"][:,:,indices], batch["ori"][:,:,indices], observed,
                    self.mean[indices],self.std[indices])

    def forward(self, generator, batch, observed, auxiliary=True, packed=None):
        x = self.inputs(batch,observed) if packed is None else packed
        semantics = None
        if self.student is not None and generator.full:
            with torch.no_grad():
                semantics = self.student(x,observed,batch["valid"])
                window = torch.arange(x.shape[1],device=x.device) // self.step
                semantics["window_aligned"] = semantics["window"][:,window]
                if auxiliary and self.coord_prototypes is not None:
                    aligned = torch.nn.functional.normalize(semantics["global"].float(), dim=-1)
                    prototypes = torch.nn.functional.normalize(self.coord_prototypes.float(), dim=-1)
                    semantics["coord_probabilities"] = (aligned @ prototypes.T * 4).softmax(-1)
        return generator(x,observed,batch["valid"],semantics,auxiliary), semantics

    def batch(self, raw):
        return {k: torch.as_tensor(v,device=self.device) for k,v in raw.items()}

    @torch.inference_mode()
    def reconstruct(self, generator, acc, ori, failed, on_windows=None):
        if not 0 <= failed < 6:
            raise ValueError("Missing sensor index must be in [0,6)")
        if acc.ndim != 3 or acc.shape[1:] != (6,3) or ori.shape != (*acc.shape[:2],3,3):
            raise ValueError("Expected acc[T,6,3] and ori[T,6,3,3]")
        observed = torch.arange(6,device=self.device)[None] != failed
        if not torch.isfinite(acc[:,observed[0]]).all() or not torch.isfinite(ori[:,observed[0]]).all():
            raise ValueError("Nonfinite measurements in observed streams")
        size,stride = (self.cfg["data"][k] for k in ("window","stride"))
        weight = torch.zeros(len(acc),device=self.device)
        sum_acc = torch.zeros_like(acc[:,failed])
        sum_ori = torch.zeros_like(ori[:,failed])
        microbatch = self.cfg.get("runtime", {}).get("inference_windows", 8)
        if microbatch < 1:
            raise ValueError("inference_windows must be positive")
        groups = groupby(windows(len(acc), size, stride), key=lambda span: span[1]-span[0])
        for length, group in groups:
            spans = list(group)
            w = torch.hann_window(length+2, periodic=False, device=self.device)[1:-1].clamp_min(1e-3)
            for offset in range(0, len(spans), microbatch):
                chunk = spans[offset:offset+microbatch]
                a = torch.stack([acc[start:stop] for start, stop in chunk])
                r = torch.stack([ori[start:stop] for start, stop in chunk])
                mask = observed.expand(len(chunk), -1)
                x = pack(a, r, mask, self.mean[self.indices], self.std[self.indices])
                valid = torch.ones(len(chunk), length, device=self.device, dtype=torch.bool)
                pred, sem = self.forward(generator, {"valid": valid}, mask, auxiliary=on_windows is not None, packed=x)
                if on_windows is not None:
                    on_windows(chunk, pred, sem, mask, valid)
                a, r = restore(pred, a, r, mask, self.mean[self.indices], self.std[self.indices])
                for i, (start, stop) in enumerate(chunk):
                    weight[start:stop] += w
                    sum_acc[start:stop] += a[i, :, failed]*w[:, None]
                    sum_ori[start:stop] += r[i, :, failed]*w[:, None, None]
        result_a,result_r = acc.clone(),ori.clone()
        result_a[:,failed] = (sum_acc/weight[:,None]).to(result_a.dtype)
        result_r[:,failed] = project(sum_ori/weight[:,None,None]).to(result_r.dtype)
        return result_a,result_r


def from_bundle(path):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if bundle.get("schema") != 1:
        raise ValueError("Unsupported SemBio-Mamba deployment bundle")
    config = bundle["config"]
    ex = Experiment(config, device_for(config), deployment=bundle)
    model = ex.build_generator(bundle["full"]).eval()
    model.load_state_dict(bundle["generator"])
    if model.full and config["model"]["use_semantic"]:
        if bundle["student"] is None:
            raise ValueError("Deployment bundle is missing the semantic student")
        ex.load_semantics(bundle["student"])
    return ex, model


def models(experiment, names):
    files = {"baseline": "generator_baseline.pt", "generator": "generator_pretrained.pt",
             "ddpg": "generator_final.pt"}
    if any(name in ("generator","ddpg") for name in names):
        experiment.load_semantics()
    result = {}
    for name in names:
        if name in files:
            model = experiment.build_generator(name != "baseline").eval()
            directory = experiment.run if name == "ddpg" else experiment.pretrained_run
            load_weights(model, directory/files[name], experiment.device, "generator")
            result[name] = model
        elif name in ("complete","placeholder"):
            result[name] = None
        else:
            raise ValueError(f"Unknown model option: {name}")
    return result
