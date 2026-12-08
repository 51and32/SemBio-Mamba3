import sys

import numpy as np
import torch

from .config import paths, sensor_config
from .data import load_manifest, windows
from .generator import Generator, pack, restore
from .labels import WORDS
from .rotation import project
from .semantic import SignalEncoder, TextEncoder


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
    def __init__(self, config, device):
        self.cfg, self.device = config, device
        self.run = paths(config)["run"]
        self.manifest = load_manifest(config)
        self.indices = sensor_config(config)["indices"]
        self.joints = sensor_config(config)["joints"]
        self.step = config["data"]["semantic_window"]
        self.mean = torch.tensor(self.manifest["mean"],device=device,dtype=torch.float32)
        self.std = torch.tensor(self.manifest["std"],device=device,dtype=torch.float32)
        self.student = self.static = None

    def load_semantics(self):
        if not self.cfg['model']['use_semantic']:
            return
        if not self.cfg['model']['use_distillation']:
            raise ValueError('Non-distilled dynamic semantics require a dedicated experimental encoder')
        self.student = SignalEncoder(6,self.cfg["model"],self.step).to(self.device)
        load_weights(self.student,self.run/"student_semantic_encoder.pt",self.device,"student")
        self.student.requires_grad_(False).eval()
        if self.cfg["model"]["use_static_semantic"]:
            teacher = TextEncoder(self.cfg["model"]).to(self.device).eval()
            load_weights(teacher,self.run/"teacher_text_encoder.pt",self.device,"text")
            tokens = torch.tensor([i+1+len(WORDS) for i in self.indices],device=self.device)[:,None]
            with torch.no_grad():
                self.static = teacher(tokens)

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
                semantics["static"] = self.static
                window = torch.arange(x.shape[1],device=x.device) // self.step
                semantics["window_aligned"] = semantics["window"][:,window]
        return generator(x,observed,batch["valid"],semantics,auxiliary), semantics

    def batch(self, raw):
        return {k: torch.as_tensor(v,device=self.device) for k,v in raw.items()}

    @torch.inference_mode()
    def reconstruct(self, generator, acc, ori, failed):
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
        for start,stop in windows(len(acc),size,stride):
            length = stop-start
            a = acc[start:stop][None]
            r = ori[start:stop][None]
            x = pack(a,r,observed,self.mean[self.indices],self.std[self.indices])
            valid = torch.ones(1,length,device=self.device,dtype=torch.bool)
            pred, _ = self.forward(generator,{"valid": valid},observed,auxiliary=False,packed=x)
            a,r = restore(pred,a,r,observed,self.mean[self.indices],self.std[self.indices])
            w = torch.hann_window(length+2,periodic=False,device=self.device)[1:-1].clamp_min(1e-3)
            weight[start:stop] += w
            sum_acc[start:stop] += a[0,:,failed]*w[:,None]
            sum_ori[start:stop] += r[0,:,failed]*w[:,None,None]
        result_a,result_r = acc.clone(),ori.clone()
        result_a[:,failed] = (sum_acc/weight[:,None]).to(result_a.dtype)
        result_r[:,failed] = project(sum_ori/weight[:,None,None]).to(result_r.dtype)
        return result_a,result_r


def models(experiment, names):
    files = {"baseline": "generator_baseline.pt", "generator": "generator_pretrained.pt",
             "ddpg": "generator_final.pt"}
    if any(name in ("generator","ddpg") for name in names):
        experiment.load_semantics()
    result = {}
    for name in names:
        if name in files:
            model = experiment.build_generator(name != "baseline").eval()
            load_weights(model,experiment.run/files[name],experiment.device,"generator")
            result[name] = model
        elif name in ("complete","placeholder"):
            result[name] = None
        else:
            raise ValueError(f"Unknown model option: {name}")
    return result
