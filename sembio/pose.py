"""Frozen downstream estimators receive complete, physical-unit IMU sequences."""
from abc import ABC, abstractmethod
import importlib
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch

from .config import ROOT, paths
from .kinematics import fk, load_smpl_rest
from .rotation import geodesic
from .smpl import legacy_smpl_numpy


class PoseAdapter(ABC):
    @abstractmethod
    def predict(self, acceleration, orientation):
        """Return [T,24,3,3] local SMPL rotations from [T,6,3]/[T,6,3,3]."""


class TransPoseAdapter(PoseAdapter):
    def __init__(self, config, device):
        spec = config["pose"]["transpose"]
        root, smpl, weights = ROOT/spec["root"], paths(config)["smpl"], ROOT/spec["weights"]
        for path in (root/"net.py", smpl, weights):
            if not path.is_file():
                raise FileNotFoundError(f"TransPose dependency missing: {path}")
        sys.path.insert(0, str(root))
        try:
            net = importlib.import_module("net")
            if Path(net.__file__).resolve() != (root/"net.py").resolve():
                raise RuntimeError("TransPose import resolved to a different project")
            net.paths.smpl_file = str(smpl)
            net.paths.weights_file = str(weights)
            with legacy_smpl_numpy():
                self.model = net.TransPoseNet().to(device).eval().requires_grad_(False)
            self.normalize = importlib.import_module("utils").normalize_and_concat
        finally:
            sys.path.remove(str(root))
        self.device = device
        self.rest = load_smpl_rest(smpl).to(device)

    @torch.inference_mode()
    def predict(self, acceleration, orientation):
        features = self.normalize(acceleration.float().contiguous(), orientation.float().contiguous()).to(self.device)
        self.model.reset()
        pose, _ = self.model.forward_offline(features)
        if pose.shape != (len(acceleration), 24, 3, 3) or not pose.isfinite().all():
            raise ValueError("TransPose returned invalid pose shape or nonfinite values")
        return pose.to(acceleration.device)


class ExternalPoseAdapter(PoseAdapter):
    def __init__(self, config, name):
        self.spec = config["pose"][name]
        self.root = ROOT/self.spec["root"]
        if not self.spec["command"] or not self.root.is_dir():
            raise ValueError(f"Configure the {name} isolated runner in configs/main.yaml. See docs/DATA_PROTOCOL.md")

    @torch.inference_mode()
    def predict(self, acceleration, orientation):
        with tempfile.TemporaryDirectory() as workspace:
            source, target = Path(workspace)/"input.npz", Path(workspace)/"output.npz"
            np.savez(source, acc=acceleration.cpu().numpy(), ori=orientation.cpu().numpy())
            cmd = [v.replace("{input}",str(source)).replace("{output}",str(target))
                   .replace("{project}",str(ROOT)) for v in self.spec["command"]]
            subprocess.run(cmd, cwd=self.root, check=True)
            with np.load(target) as result:
                pose = torch.as_tensor(result["pose"],device=acceleration.device,dtype=torch.float32)
        if pose.shape != (len(acceleration),24,3,3) or not pose.isfinite().all():
            raise ValueError("External pose runner returned invalid pose shape or nonfinite values")
        return pose


def frame_pose_errors(pred, target, rest):
    _, p = fk(pred, rest)
    _, t = fk(target, rest)
    return torch.stack((geodesic(pred[:, 1:], target[:, 1:]).mean(1), (p-t).norm(dim=-1).mean(1)), -1)


class PoseEvaluation:
    def __init__(self, config, device):
        root=ROOT/config["pose"]["transpose"]["root"]
        sys.path.insert(0,str(root))
        try:
            art=importlib.import_module("articulate")
            if not Path(art.__file__).resolve().is_relative_to(root.resolve()):
                raise RuntimeError("Unexpected articulate module; launch evaluation in a clean process")
        finally:
            sys.path.remove(str(root))
        self.ignored=[0,7,8,10,11,20,21,22,23]
        with legacy_smpl_numpy():
            self.eval=art.FullMotionEvaluator(str(paths(config)["smpl"]),joint_mask=torch.tensor([1,2,16,17]),
                                              fps=config["data"]["fps"],device=device)

    def __call__(self,pred,target):
        pred,target=pred.clone(),target.clone()
        ident=torch.eye(3,device=pred.device)
        pred[:,self.ignored]=ident
        target[:,self.ignored]=ident
        scores=self.eval(pred,target)[:,0]
        return {"sip_deg":float(scores[9]),"angular_deg":float(scores[3]),
                "mpjpe_cm":float(scores[0]*100),"mesh_error_cm":float(scores[1]*100),
                "jitter_100m_s3":float(scores[4]/100) if len(pred)>=4 else None}
