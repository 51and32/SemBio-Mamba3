import csv
from collections import defaultdict
from time import perf_counter

import numpy as np
import torch

from .config import paths, sensor_config
from .kinematics import load_smpl_rest
from .pose import ExternalPoseAdapter, TransPoseAdapter, PoseEvaluation
from .predict import Experiment, device_for, models
from .rotation import axis_to_matrix, geodesic, matrix_to_axis


def signal_metrics(a,r,b,s,fps,measured):
    delta = (a-b)[measured]
    if not len(delta):
        raise ValueError("No measured frames for failed sensor")
    ac,bc = a[measured],b[measured]
    x,y = ac-ac.mean(0),bc-bc.mean(0)
    denominator = (x.square().sum(0)*y.square().sum(0)).sqrt()
    ok = denominator > 1e-8
    pcc = ((x*y).sum(0)[ok]/denominator[ok]).mean() if ok.any() else None
    span = measured[1:] & measured[:-1]
    if span.any():
        ra = matrix_to_axis(r[1:] @ r[:-1].transpose(-1,-2))
        rb = matrix_to_axis(s[1:] @ s[:-1].transpose(-1,-2))
        angular = ((ra-rb)[span].norm(dim=-1).mean()*fps).rad2deg()
    else:
        angular = None
    # Relative spectral-magnitude RMSE over contiguous observed runs.
    mask = measured.cpu().numpy()
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False])).reshape(-1,2)
    power, err = 0.,0.
    for lo,hi in edges:
        if hi-lo >= 4:
            pa,pb = torch.fft.rfft(a[lo:hi],dim=0).abs(),torch.fft.rfft(b[lo:hi],dim=0).abs()
            power += float(pb.square().sum())
            err += float((pa-pb).square().sum())
    return {"acc_mae":float(delta.abs().mean()),"acc_rmse":float(delta.square().mean().sqrt()),
            "pcc":float(pcc) if pcc is not None else None,
            "snr_db":float(10*torch.log10(bc.square().sum().clamp_min(1e-10)/delta.square().sum().clamp_min(1e-10))),
            "relative_spectral_rmse": (err/power)**0.5 if power>0 else None,
            "orientation_deg":float(geodesic(r[measured],s[measured]).mean().rad2deg()),
            "angular_velocity_deg_s":float(angular) if angular is not None else None}


def csv_rows(path, rows):
    if rows:
        with path.open("w",newline="",encoding="utf-8") as stream:
            csv_writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
            csv_writer.writeheader()
            csv_writer.writerows(rows)


def aggregate(rows):
    by_group = defaultdict(list)
    for row in rows:
        for subject,sensor in ((row["subject"],"all"),("all",row["sensor"]),("all","all")):
            by_group[row["model"],subject,sensor].append(row)
    result = []
    for (name,subject,sensor), group in by_group.items():
        metrics = {}
        for key in group[0]:
            if key not in ("model","subject","sensor","sequence","frames"):
                vals = [r[key] for r in group if r[key] is not None]
                metrics[key] = float(np.mean(vals)) if vals else None
        result.append({"model":name,"subject":subject,"sensor":sensor,"sequences":len(group),**metrics})
    return result


@torch.inference_mode()
def evaluate(cfg, names, pose_names, split, output, plots=False):
    ex = Experiment(cfg,device_for(cfg))
    available = models(ex,names)
    out = ex.run / output
    out.mkdir(parents=True,exist_ok=False)
    fps = cfg["data"]["fps"]
    labels = sensor_config(cfg)["labels"]
    adapters = {name: TransPoseAdapter(cfg,ex.device) if name=="transpose" else ExternalPoseAdapter(cfg,name)
                for name in pose_names}
    rest = load_smpl_rest(paths(cfg)["smpl"]).to(ex.device) if adapters else None
    pose_metrics=PoseEvaluation(cfg,ex.device) if adapters else None
    entries = [row for row in ex.manifest["sequences"] if row["split"]==split]
    signal, pose = [],[]
    for row_index,row in enumerate(entries):
        with np.load(paths(cfg)["processed"]/row["file"]) as seq:
            acc,ori = (torch.tensor(seq[key][:,ex.indices],device=ex.device) for key in ("acc","ori"))
            measured = torch.tensor(seq["measured"][:,ex.indices],device=ex.device)
            target = axis_to_matrix(torch.tensor(seq["pose"],device=ex.device))
        for name, model in available.items():
            for failed,label in enumerate(labels):
                start = perf_counter()
                if name == "complete":
                    a,r = acc,ori
                elif name == "placeholder":
                    a,r = acc.clone(),ori.clone()
                    a[:,failed] = 0
                    r[:,failed] = torch.eye(3,device=ex.device)
                else:
                    a,r = ex.reconstruct(model,acc,ori,failed)
                if ex.device.type == "cuda":
                    torch.cuda.synchronize()
                meta = {"model":name,"subject":row["subject"],"sensor":label,"sequence":row["source"],"frames":len(acc)}
                signal.append({**meta, **signal_metrics(a[:,failed],r[:,failed],acc[:,failed],ori[:,failed],fps,
                                                       measured[:,failed]), "inference_s":perf_counter()-start})
                if plots and row_index==0 and failed==5 and model is not None:
                    from .plots import plot_graph, plot_sample
                    from .generator import pack
                    plot_sample(out,name,a[:,failed],r[:,failed],acc[:,failed],ori[:,failed],fps)
                    n=min(len(acc),cfg["data"]["window"])
                    visible=torch.arange(6,device=ex.device)[None]!=failed
                    x=pack(acc[None,:n],ori[None,:n],visible,ex.mean[ex.indices],ex.std[ex.indices])
                    val=torch.ones(1,n,device=ex.device,dtype=torch.bool)
                    prediction,_=ex.forward(model,{"valid":val},visible,auxiliary=False,packed=x)
                    if prediction[-1] is not None:
                        plot_graph(out,name,prediction[-1],labels)
                for adapter_name,adapter in adapters.items():
                    p = adapter.predict(a,r)
                    if plots and row_index==0 and failed==5:
                        from .plots import plot_pose
                        plot_pose(out,f"{name}_{adapter_name}",target,p,rest,fps)
                    pose.append({**meta,"estimator":adapter_name,**pose_metrics(p,target)})
    csv_rows(out/"signal_sequences.csv",signal)
    summary = aggregate(signal)
    csv_rows(out/"signal_summary.csv",summary)
    worst = []
    for name in names:
        cases = [r for r in summary if r["model"]==name and r["subject"]=="all" and r["sensor"]!="all"]
        for metric in ("acc_mae","orientation_deg"):
            row = max(cases,key=lambda row: row[metric])
            worst.append({"model":name,"metric":metric,"sensor":row["sensor"],"value":row[metric]})
    csv_rows(out/"worst_sensor.csv",worst)
    csv_rows(out/"pose_sequences.csv",pose)
    for name in pose_names:
        subset = [{k:v for k,v in row.items() if k!="estimator"} for row in pose if row["estimator"]==name]
        csv_rows(out/f"pose_{name}_summary.csv",aggregate(subset))
    print(out)
