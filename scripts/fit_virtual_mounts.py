"""Fit candidate constant mounting transforms and lever arms on the gradient split."""
import _bootstrap
from pathlib import Path

import numpy as np
import torch

from sembio.config import cli, paths, sensor_config, write_json
from sembio.data import load_manifest
from sembio.kinematics import acceleration, fk, load_smpl_rest
from sembio.rotation import axis_to_matrix, geodesic, project


def fit(cfg, output, source):
    loc=paths(cfg)
    if output.exists():
        raise FileExistsError(output)
    rest=load_smpl_rest(loc["smpl"])
    sensor=sensor_config(cfg)
    indices=sensor["indices"]
    joints=sensor["joints"]
    fps=cfg["data"]["fps"]
    rows=[r for r in load_manifest(cfg)["sequences"] if r["split"]=="train"]
    rotations=[]
    matrices=[]
    targets=[]
    counts=[]
    for row in rows:
        with np.load(loc["processed"]/row["file"]) as item:
            acc,ori,pose=(torch.from_numpy(item[k]) for k in ("acc","ori","pose"))
            keep=torch.from_numpy(item["measured"][:,indices])
        acc,ori=acc[:,indices],ori[:,indices]
        r,p=fk(axis_to_matrix(pose),rest)
        r,p=r[:,joints],p[:,joints]
        local=r.transpose(-1,-2) @ ori
        rotations.append((local*keep[...,None,None]).sum(0))
        counts.append(keep.sum(0))
        ddr=acceleration(r[None],fps)[0]
        ddp=acceleration(p[None],fps)[0]
        valid=keep[4:] & keep[2:-2] & keep[:-4]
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
    before=y.square().mean().sqrt()
    after=(x@offset-y).square().mean().sqrt()
    write_json(output,{"frame":"DIP-IMU SMPL inertial","source":source,
                       "method":"Candidate mount averaging in SO(3); gradient-split Huber fit of common-translation-free lever arms",
                       "rest_joints_m":rest.tolist(),"mount_R":mount.tolist(),
                       "offset_m":offset.reshape(6,3).tolist(),"joint_limits":[],
                       "train_residual_rmse_before":float(before),"train_residual_rmse_after":float(after),
                       "condition_number":cond,"train_sequence_hashes":[r["sha256"] for r in rows]})
    print(output)


if __name__=="__main__":
    def options(p):
        p.add_argument("--output",type=Path,default=Path("assets/calibration/dipimu.candidate.json"))
        p.add_argument("--confirmed-source",required=True,
                       help="Provenance confirming common inertial frame, m/s² and common gravity treatment")
    args,cfg=cli("Fit provisional virtual IMU parameters from training sequences",options)
    fit(cfg,args.output,args.confirmed_source)
