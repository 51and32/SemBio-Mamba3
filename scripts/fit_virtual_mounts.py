"""Fit candidate constant mounting transforms and lever arms on the gradient split."""
import _bootstrap
from pathlib import Path
from hashlib import sha256
import json
import math

import numpy as np
import torch

from build_joint_calibration import add_joint_limits

from sembio.calibration import check_mounts
from sembio.config import cli, paths, semantic_dir, sensor_config, write_json
from sembio.data import load_manifest
from sembio.kinematics import acceleration, fk, load_smpl_rest, supported_acceleration
from sembio.losses import correlations
from sembio.rotation import axis_to_matrix, project


def fit_coordination(root, labels_dir, rows, indices, frame_rate):
    lags = (0, round(frame_rate/10), round(frame_rate/5))
    shape = (4, len(lags), 6, 6)
    sums, squares, counts = (torch.zeros(shape) for _ in range(3))
    for row in rows:
        labels = labels_dir/Path(row["file"]).with_suffix(".jsonl")
        with labels.open(encoding="utf-8") as stream:
            mode = json.loads(next(stream))["global"][0]-1
        with np.load(root/row["file"]) as item:
            a = torch.from_numpy(item["acc"][:, indices]).norm(dim=-1)
            mask = torch.from_numpy(item["measured"][:, indices])
        for i, lag in enumerate(lags):
            if len(a) <= lag + 2:
                continue
            end = len(a)-lag
            valid = mask[None, :end, :, None] & mask[None, lag:, None, :]
            value, ok = correlations(a[None, :end, :, None], a[None, lag:, None, :], valid)
            good = ok[0] & (valid[0].sum(0) >= 3)
            sums[mode, i] += value[0]*good
            squares[mode, i] += value[0].square()*good
            counts[mode, i] += good
    mean = sums/counts.clamp_min(1)
    spread = (squares/counts.clamp_min(1)-mean.square()).clamp_min(0).sqrt()
    return {"lags":list(lags), "coord_mean":mean.tolist(), "coord_spread":spread.tolist(),
            "coord_available":(counts >= 2).tolist()}


def fit(cfg, output, source, joint_limits=False, validation_output=None):
    loc=paths(cfg)
    if output.exists():
        raise FileExistsError(output)
    if validation_output is not None and (validation_output.resolve() == output.resolve() or validation_output.exists()):
        raise FileExistsError(validation_output)
    rest=load_smpl_rest(loc["smpl"])
    sensor=sensor_config(cfg)
    indices=sensor["indices"]
    joints=sensor["joints"]
    fps=cfg["data"]["fps"]
    scale=float(cfg["data"].get("acceleration_scale_to_mps2", 1.0))
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Calibration acceleration scale must be positive and finite")
    manifest = load_manifest(cfg)
    rows = [r for r in manifest["sequences"] if r["split"] == "train"]
    validation = [r for r in manifest["sequences"] if r["split"] == "val"]
    sources = {r["sha256"] for r in rows}
    if sources & {r["sha256"] for r in validation}:
        raise ValueError("Gradient training and calibration validation contain the same recording")
    rotations=[]
    matrices=[]
    targets=[]
    counts=[]
    for row in rows:
        with np.load(loc["processed"]/row["file"]) as item:
            acc,ori,pose=(torch.from_numpy(item[k]) for k in ("acc","ori","pose"))
            keep=torch.from_numpy(item["measured"][:,indices])
        acc,ori=acc[:,indices]*scale,ori[:,indices]
        r,p=fk(axis_to_matrix(pose),rest)
        r,p=r[:,joints],p[:,joints]
        local=r.transpose(-1,-2) @ ori
        rotations.append((local*keep[...,None,None]).sum(0))
        counts.append(keep.sum(0))
        ddr=acceleration(r[None],fps)[0]
        ddp=acceleration(p[None],fps)[0]
        valid = supported_acceleration(keep[None])[0]
        for j in range(5):
            good=valid[:,j] & valid[:,5]
            design=torch.zeros(int(good.sum()),3,18)
            design[:,:,3*j:3*j+3]=ddr[good,j]
            design[:,:,15:]= -ddr[good,5]
            target=(acc[2:-2,j]-acc[2:-2,5])-(ddp[:,j]-ddp[:,5])
            matrices.append(design.flatten(0,1).double())
            targets.append(target[good].flatten().double())
    count=torch.stack(counts).sum(0)
    if (count==0).any():
        raise ValueError("Missing measured train frames for at least one node")
    mount=project(torch.stack(rotations).sum(0)/count[:,None,None])
    x,y=torch.cat(matrices),torch.cat(targets)
    # IRLS with a fixed Huber threshold in m/s² and a small ridge for numerical stability.
    gram=(x.T @ x)/len(x)
    cond=float(torch.linalg.cond(gram))
    if not np.isfinite(cond) or cond>1e8:
        raise ValueError(f"Virtual offset system ill-conditioned: {cond}")
    offset=torch.zeros(18,dtype=x.dtype)
    for _ in range(8):
        residual=x@offset-y
        w=(3/residual.abs().clamp_min(3)).unsqueeze(-1)
        lhs=x.T@(x*w)/len(x) + torch.eye(18,dtype=x.dtype)*1e-4
        offset=torch.linalg.solve(lhs,(x.T@(w[:,0]*y))/len(x))
    before = float(y.square().mean().sqrt())
    after = float((x@offset-y).square().mean().sqrt())
    del matrices, targets, x, y, residual, w
    record={"frame":"DIP-IMU SMPL inertial","source":source,
                       "method":"Candidate mount averaging in SO(3); gradient-split Huber fit of common-translation-free lever arms",
                       "rest_joints_m":rest.tolist(),"mount_R":mount.tolist(),
                       "offset_m":offset.reshape(6,3).tolist(),"joint_limits":[],
                       "train_residual_rmse_before":float(before),"train_residual_rmse_after":float(after),
                       "condition_number":cond, "sensor_indices": indices,
                       "acceleration_scale_to_mps2":scale,
                       "acceleration_unit":cfg["data"].get("acceleration_unit", "archive_units"),
                       "acceleration_gravity":cfg["data"].get("acceleration_gravity", "unspecified"),
                       "acceleration_frame":cfg["data"].get("acceleration_frame", "unspecified"),
                       "train_sequence_hashes":sorted(sources)}
    if joint_limits:
        add_joint_limits(record)
        if cfg["model"]["use_semantic"] and cfg["model"]["use_coordination_constraint"]:
            record["coordination"] = fit_coordination(loc["processed"], semantic_dir(cfg), rows, indices, fps)
    training = check_mounts(loc["processed"], rows, sensor, fps, record, scale_check=True)
    angle = math.radians(training["orientation"]["rmse_deg"])
    linear = training["relative_acceleration_all_pairs"]["fitted_offset"]["component_rmse_mps2"]
    record["kinematic_reference"] = {"orientation_rad": max(angle, math.radians(0.5)),
                                     "acceleration_mps2": max(linear, 0.1),
                                     "source": "gradient training, pooled measured frames and all unordered IMU pairs",
                                     "raw_orientation_rmse_rad": angle, "raw_acceleration_rmse_mps2": linear}
    report = None
    if validation_output is not None:
        held_out = check_mounts(loc["processed"], validation, sensor, fps, record)
        report = {"schema": 1, "acceleration_unit": record["acceleration_unit"],
                  "acceleration_scale_to_mps2": scale, "acceleration_gravity": record["acceleration_gravity"],
                  "acceleration_frame": record["acceleration_frame"], "source": source,
                  "normalization": record["kinematic_reference"], "training": training, "validation": held_out}
    write_json(output, record)
    print(output)
    if report is not None:
        report["calibration_sha256"] = sha256(output.read_bytes()).hexdigest()
        write_json(validation_output, report)
        print(validation_output)


if __name__=="__main__":
    def options(p):
        p.add_argument("--output", type=Path)
        p.add_argument("--validation-output", type=Path, help="Separate physics report on the validation split")
        p.add_argument("--confirmed-source",
                       help="Override the documented common-frame, scale and gravity assumptions")
        p.add_argument("--for-experiment", action="store_true",
                       help="Generate the configured calibration, including sourced joint limits")
    args,cfg=cli("Fit provisional virtual IMU parameters from training sequences",options)
    if args.for_experiment and not (cfg["model"]["use_joint_constraint"] or cfg["model"]["use_kinematic_constraint"]):
        print("No virtual-sensor calibration is needed for this configuration.")
        raise SystemExit(0)
    output = args.output or (paths(cfg)["calibration"] if args.for_experiment
                             else Path("assets/calibration/dipimu.candidate.json"))
    source = args.confirmed_source or cfg["data"].get("calibration_source")
    if not source:
        raise ValueError("Document the dataset and unit assumptions in calibration_source")
    report = args.validation_output
    if args.for_experiment and report is None:
        report = output.with_suffix(".validation.json")
    fit(cfg, output, source, joint_limits=args.for_experiment, validation_output=report)
