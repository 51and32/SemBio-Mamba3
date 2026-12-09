"""SMPL rigid kinematics and calibrated virtual sensors in the inertial frame."""
import json
import math

import numpy as np
import torch
from torch import nn

from .config import paths
from .generator import PARENTS
from .rotation import axis_to_matrix, geodesic, matrix_to_axis
from .smpl import legacy_smpl_numpy


def fk(local, rest):
    rotations, positions = [], []
    for j, parent in enumerate(PARENTS):
        if parent < 0:
            rotations.append(local[...,j,:,:])
            positions.append(torch.zeros_like(local[...,j,:,0]))
        else:
            rotation = rotations[parent]
            rotations.append(rotation @ local[...,j,:,:])
            positions.append(positions[parent] + (rotation @ (rest[j]-rest[parent])[...,None]).squeeze(-1))
    return torch.stack(rotations,-3), torch.stack(positions,-2)


def acceleration(position, fps):
    # Central difference with a two-frame step to reduce sensitivity to frame-to-frame jitter.
    return (position[:,4:] - 2*position[:,2:-2] + position[:,:-4]) * (fps/2)**2


def supported_acceleration(measured):
    return measured[:, :-4] & measured[:, 2:-2] & measured[:, 4:]


def linear_residual(position, measured_acceleration, fps):
    return acceleration(position, fps) - measured_acceleration[:, 2:-2]


def intrinsic_xyz_penalty(rotation, lower, upper):
    """Use the least violation across the two equivalent XYZ angle sets."""
    cosine = rotation[..., 0, :2].norm(dim=-1)
    pitch = torch.atan2(rotation[..., 0, 2], cosine)
    regular = cosine > 1e-6
    roll = torch.atan2(torch.where(regular, -rotation[..., 1, 2], 0.),
                       torch.where(regular, rotation[..., 2, 2], 1.))
    yaw = torch.atan2(torch.where(regular, -rotation[..., 0, 1], 0.),
                      torch.where(regular, rotation[..., 0, 0], 1.))
    # At the singularity the outer angles share one observable rotation.
    shared = 0.5 * torch.atan2(torch.where(regular, 0., rotation[..., 2, 1]),
                               torch.where(regular, 1., rotation[..., 1, 1]))
    roll = torch.where(regular, roll, shared)
    yaw = torch.where(regular, yaw, pitch.sign() * shared)
    direct = torch.stack((roll, pitch, yaw), -1)
    alternative = torch.stack((roll + torch.pi, torch.pi - pitch, yaw + torch.pi), -1)
    alternative = (alternative + torch.pi).remainder(2 * torch.pi) - torch.pi

    def violation(value):
        return ((value-upper).relu().square() + (lower-value).relu().square()).mean(-1)

    return torch.minimum(violation(direct), violation(alternative))


class Biomechanics(nn.Module):
    def __init__(self, config, joints, training_sources=None, indices=None):
        super().__init__()
        self.joints = joints
        self.fps = config["data"]["fps"]
        self.cfg = config["model"]
        if self.cfg["use_joint_constraint"] or self.cfg["use_kinematic_constraint"]:
            path = paths(config)["calibration"]
            if not path.is_file():
                raise FileNotFoundError(f"Provide sourced sensor/ROM calibration at {path}. See docs/DATA_PROTOCOL.md")
            d = json.loads(path.read_text(encoding="utf-8"))
        if self.cfg["use_kinematic_constraint"]:
            if d.get("frame") != "DIP-IMU SMPL inertial" or not d.get("source"):
                raise ValueError("Provide inertial-frame calibration provenance")
            for key, shape in (("rest_joints_m",(24,3)), ("offset_m",(6,3)), ("mount_R",(6,3,3))):
                tensor = torch.tensor(d[key], dtype=torch.float32)
                if tensor.shape != shape or not tensor.isfinite().all():
                    raise ValueError(f"Invalid calibration field {key}")
                self.register_buffer(key, tensor)
            validate_rotations(self.mount_R)
            self.acceleration_scale = float(d.get("acceleration_scale_to_mps2", 1.0))
            if not np.isfinite(self.acceleration_scale) or self.acceleration_scale <= 0:
                raise ValueError("Expected a positive calibration acceleration scale")
            require_fit = config["loss"].get("require_gradient_calibration") and training_sources is not None
            reference = d.get("kinematic_reference")
            if require_fit:
                meta = ("acceleration_unit", "acceleration_gravity", "acceleration_frame")
                documented = all(d.get(key) == config["data"].get(key) for key in meta if key in config["data"])
                if (set(d.get("train_sequence_hashes", ())) != set(training_sources)
                        or d.get("sensor_indices") != indices
                        or self.acceleration_scale != config["data"].get("acceleration_scale_to_mps2", 1.0)
                        or reference is None or not documented):
                    raise ValueError("Refit calibration against the current training split and physical scale")
            if reference is None:
                reference = {"orientation_rad": 1.0, "acceleration_mps2": 9.81}
            self.angle_scale = float(reference["orientation_rad"])
            self.linear_scale = float(reference["acceleration_mps2"])
            if not all(math.isfinite(x) and x > 0 for x in (self.angle_scale, self.linear_scale)):
                raise ValueError("Angle and acceleration scales must be separately positive and finite")
            weights = config["loss"].get("kinematic_mix", {"orientation": 0.5, "acceleration": 0.5})
            mix = (float(weights["orientation"]), float(weights["acceleration"]))
            if any(not math.isfinite(x) or x < 0 for x in mix) or sum(mix) <= 0:
                raise ValueError("Kinematic loss weights must be finite, nonnegative and not all zero")
            self.kinematic_mix = tuple(x/sum(mix) for x in mix)
            if "coordination" in d:
                prior = d["coordination"]
                for name in ("coord_mean", "coord_spread", "coord_available"):
                    tensor = torch.as_tensor(prior[name], dtype=torch.float32)
                    if tensor.shape != (4, len(prior["lags"]), 6, 6) or not tensor.isfinite().all():
                        raise ValueError(f"Invalid calibration field {name}")
                    self.register_buffer(name, tensor)
                self.coord_lags = tuple(prior["lags"])
        self.limits = []
        self.euler_limits = set()
        if self.cfg["use_joint_constraint"]:
            for entry in d["joint_limits"]:
                lo, hi = torch.deg2rad(torch.tensor([entry["min_deg"],entry["max_deg"]],dtype=torch.float32))
                if lo.shape != (3,) or not torch.isfinite(torch.stack((lo,hi))).all() or (hi < lo).any() or not entry["source"]:
                    raise ValueError("Joint ROM needs three sourced component intervals in a documented local basis")
                basis = torch.tensor(entry["basis"], dtype=torch.float32)
                validate_rotations(basis)
                index = len(self.limits)
                self.register_buffer(f"basis_{index}", basis)
                self.register_buffer(f"lo_{index}", lo)
                self.register_buffer(f"hi_{index}", hi)
                representation = entry.get("representation", "rotation_vector")
                if representation == "intrinsic_xyz":
                    reference = torch.tensor(entry["reference_rotation"], dtype=torch.float32)
                    if reference.shape != (3, 3):
                        raise ValueError("Joint reference rotation must be 3 x 3")
                    validate_rotations(reference)
                    self.register_buffer(f"reference_{index}", reference)
                    self.euler_limits.add(index)
                elif representation != "rotation_vector":
                    raise ValueError(f"Unknown joint limit representation: {representation}")
                self.limits.append(entry["joint"])
            if not self.limits or not all(0 < j < 24 for j in self.limits):
                raise ValueError("Provide explicit sourced non-root joint limits")

    def virtual_signals(self, local):
        rot, pos = fk(local, self.rest_joints_m)
        rot, pos = rot[..., self.joints, :, :], pos[..., self.joints, :]
        return rot @ self.mount_R, pos + (rot @ self.offset_m[..., None]).squeeze(-1)

    def residual(self, local, acc, ori, observed, measured):
        virtual_ori, virtual_pos = self.virtual_signals(local)
        missing = ~observed
        target = measured & missing[:, None]
        angular = geodesic(virtual_ori, ori)[target]
        per_sensor = linear_residual(virtual_pos, acc*self.acceleration_scale, self.fps)
        diff = (per_sensor * missing[:, None, :, None]).sum(2, keepdim=True) - per_sensor
        supported = supported_acceleration(measured)
        pair = supported & (supported & missing[:, None]).any(-1, keepdim=True) & observed[:, None]
        return angular, diff[pair]

    def losses(self, local, true_pose, acc, ori, observed, valid, measured=None, diagnostics=None):
        aux = geodesic(local,axis_to_matrix(true_pose))[valid].mean()
        joint, kin = aux*0, aux*0
        if self.limits:
            penalties = []
            for i,j in enumerate(self.limits):
                basis = getattr(self,f"basis_{i}")
                rotation = local[...,j,:,:][valid]
                hi, lo = getattr(self,f"hi_{i}"), getattr(self,f"lo_{i}")
                if i in self.euler_limits:
                    reference = getattr(self, f"reference_{i}")
                    rotation = basis.T @ rotation @ reference.T @ basis
                    penalties.append(intrinsic_xyz_penalty(rotation, lo, hi).mean())
                else:
                    rotation_vector = matrix_to_axis(basis.T @ rotation @ basis)
                    penalties.append(((rotation_vector-hi).relu().square() + (lo-rotation_vector).relu().square()).mean())
            joint = torch.stack(penalties).mean()
        if self.cfg["use_kinematic_constraint"]:
            available = valid[..., None] if measured is None else valid[..., None] & measured
            available = available.expand(acc.shape[:-1])
            angular, offsets = self.residual(local, acc, ori, observed, available)
            angle = angular.mean() if angular.numel() else aux*0
            standardized = offsets/self.linear_scale
            relative = torch.nn.functional.smooth_l1_loss(
                standardized, torch.zeros_like(standardized)) if offsets.numel() else aux*0
            # Log compression keeps early pose-branch errors from dominating either component.
            angle_loss = torch.log1p(angle/self.angle_scale)
            linear_loss = torch.log1p(relative)
            kin = self.kinematic_mix[0]*angle_loss + self.kinematic_mix[1]*linear_loss
            if diagnostics is not None:
                diagnostics.update(kin_orientation_deg=float(angle.detach().rad2deg()) if angular.numel() else 0.0,
                                   kin_acc_rmse_mps2=float(offsets.detach().square().mean().sqrt()) if offsets.numel() else 0.0,
                                   kin_orientation_normalized=float(angle_loss.detach()),
                                   kin_acc_normalized=float(linear_loss.detach()),
                                   kin_orientation_frames=angular.numel(), kin_acc_pairs=len(offsets))
        return joint, kin, aux


def validate_rotations(matrix):
    if (matrix.shape[-2:] != (3,3) or not torch.isfinite(matrix).all()
            or not torch.allclose(matrix.transpose(-1,-2) @ matrix,
                                  torch.eye(3, dtype=matrix.dtype, device=matrix.device), atol=1e-4)
            or not torch.allclose(torch.linalg.det(matrix), torch.ones_like(torch.linalg.det(matrix)), atol=1e-4)):
        raise ValueError("Calibration rotation must be in SO(3)")


def load_smpl_rest(path):
    import pickle
    with legacy_smpl_numpy(), path.open("rb") as stream:
        record = pickle.load(stream, encoding="latin1")
        rest = record.get("J")
        if rest is None:
            rest = record["J_regressor"] @ np.asarray(record["v_template"])
        rest = torch.as_tensor(np.asarray(rest).copy(), dtype=torch.float32)
    if rest.shape != (24,3):
        raise ValueError("Expected neutral-rest SMPL joint positions [24,3]")
    return rest
