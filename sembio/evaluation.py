import csv
import json
from collections import defaultdict
from time import perf_counter

import numpy as np
import torch

from .config import paths, sensor_config, write_json
from .kinematics import Biomechanics, load_smpl_rest
from .pose import ExternalPoseAdapter, TransPoseAdapter, PoseEvaluation
from .predict import Experiment, device_for, models
from .rotation import axis_to_matrix, geodesic, matrix_to_axis

PROTOCOLS = {"01":"upper_body", "02":"lower_body", "03":"locomotion",
             "04":"freestyle", "05":"interaction"}
METADATA = {"model", "subject", "sensor", "sequence", "frames", "start_frame",
            "motion_protocol", "measured_frames", "estimator"}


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
            csv_writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            csv_writer.writeheader()
            csv_writer.writerows(rows)


def aggregate(rows, by_motion=False):
    by_group = defaultdict(list)
    for row in rows:
        if by_motion:
            for sensor in (row["sensor"], "all"):
                by_group[row["model"], row["motion_protocol"], sensor].append(row)
        else:
            for subject, sensor in ((row["subject"], "all"), ("all", row["sensor"]), ("all", "all")):
                by_group[row["model"], subject, sensor].append(row)
    result = []
    axis = "motion_protocol" if by_motion else "subject"
    for (name, label, sensor), group in by_group.items():
        records = defaultdict(list)
        for row in group:
            records[row["sequence"], row["sensor"]].append(row)
        metrics = {}
        keys = set().union(*(record.keys() for record in group)) - METADATA
        for key in sorted(keys):
            per_record = []
            for intervals in records.values():
                pairs = [(r[key], r.get("measured_frames", r["frames"]))
                         for r in intervals if r.get(key) is not None]
                if pairs:
                    values, weights = zip(*pairs)
                    per_record.append(np.average(values, weights=weights))
            metrics[key] = float(np.mean(per_record)) if per_record else None
        result.append({"model":name, axis:label, "sensor":sensor,
                       "sequences":len({row["sequence"] for row in group}), **metrics})
    return result


def worst_positions(summary, name, metrics, estimator=None):
    results = []
    cases = [r for r in summary if r["model"] == name and r["subject"] == "all" and r["sensor"] != "all"]
    for metric in metrics:
        finite = [r for r in cases if r.get(metric) is not None]
        if finite:
            choose = min if metric in ("pcc", "snr_db") else max
            row = choose(finite, key=lambda r: r[metric])
            results.append({"model":name, "estimator":estimator, "metric":metric,
                            "sensor":row["sensor"], "value":row[metric]})
    return results


@torch.inference_mode()
def evaluate(cfg, names, pose_names, split, output, plots=False):
    ex = Experiment(cfg,device_for(cfg))
    available = models(ex,names)
    out = ex.run / output
    fps = cfg["data"]["fps"]
    labels = sensor_config(cfg)["labels"]
    adapters = {name: TransPoseAdapter(cfg,ex.device) if name=="transpose" else ExternalPoseAdapter(cfg,name)
                for name in pose_names}
    rest = load_smpl_rest(paths(cfg)["smpl"]).to(ex.device) if adapters else None
    pose_metrics=PoseEvaluation(cfg,ex.device) if adapters else None
    entries = [row for row in ex.manifest["sequences"] if row["split"] == split]
    if not entries:
        raise ValueError(f"No evaluation intervals in {split}")
    kin = None
    if cfg["model"]["use_kinematic_constraint"]:
        sources = {r["sha256"] for r in ex.manifest["sequences"] if r["split"] == "train"}
        kin = Biomechanics(cfg, ex.joints, sources, ex.indices).to(ex.device)
    out.mkdir(parents=True, exist_ok=False)
    representative = max(entries, key=lambda r: (r["frames"] == r.get("cropped_frames", r["frames"]), r["frames"]))
    signal, pose = [], []
    for row in entries:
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
                elapsed = perf_counter() - start
                protocol = row.get("protocol") or row["source"].split("/")[-1].split("_")[0].split(".")[0]
                meta = {"model":name, "subject":row["subject"], "sensor":label, "sequence":row["source"],
                        "start_frame":row["start_frame"], "frames":len(acc),
                        "motion_protocol":PROTOCOLS.get(protocol, "unknown")}
                mask = measured[:, failed]
                visible = torch.arange(6,device=ex.device)[None] != failed
                if mask.any():
                    scores = signal_metrics(a[:, failed], r[:, failed], acc[:, failed], ori[:, failed], fps, mask)
                    if kin is not None:
                        angular, residual = kin.residual(target[None], a[None], r[None], visible, measured[None])
                        scores["kinematic_orientation_deg"] = float(angular.mean().rad2deg()) if angular.numel() else None
                        scores["kinematic_acc_residual"] = float(residual.square().mean().sqrt()) if residual.numel() else None
                    signal.append({**meta, "measured_frames":int(mask.sum()), **scores, "inference_s":elapsed})
                if plots and row is representative and model is not None:
                    from .plots import plot_graph, plot_sample
                    from .generator import pack
                    plot_name = f"{name}_{label}"
                    plot_sample(out, plot_name, a[:,failed], r[:,failed], acc[:,failed], ori[:,failed],
                                fps, cfg["data"].get("acceleration_unit", "archive units"))
                    n=min(len(acc),cfg["data"]["window"])
                    x=pack(acc[None,:n],ori[None,:n],visible,ex.mean[ex.indices],ex.std[ex.indices])
                    val=torch.ones(1,n,device=ex.device,dtype=torch.bool)
                    prediction,_=ex.forward(model,{"valid":val},visible,auxiliary=False,packed=x)
                    if prediction[-1] is not None:
                        plot_graph(out,plot_name,prediction[-1],labels)
                for adapter_name,adapter in adapters.items():
                    p = adapter.predict(a,r)
                    if plots and row is representative:
                        from .plots import plot_pose
                        plot_pose(out,f"{name}_{label}_{adapter_name}",target,p,rest,fps)
                    scores = pose_metrics(p, target)
                    if adapter_name == "pip":
                        jitter = scores.pop("jitter_100m_s3")
                        scores["jitter_km_s3"] = jitter / 10 if jitter is not None else None
                    pose.append({**meta,"estimator":adapter_name,**scores})
    csv_rows(out/"signal_sequences.csv",signal)
    summary = aggregate(signal)
    csv_rows(out/"signal_summary.csv",summary)
    csv_rows(out/"signal_motion_summary.csv", aggregate(signal, by_motion=True))
    worst = []
    csv_rows(out/"pose_sequences.csv",pose)
    for model_name in names:
        worst.extend(worst_positions(summary, model_name, ("acc_mae","acc_rmse","pcc","snr_db",
            "relative_spectral_rmse","orientation_deg","angular_velocity_deg_s",
            "kinematic_orientation_deg","kinematic_acc_residual")))
    for name in pose_names:
        subset = [row for row in pose if row["estimator"] == name]
        pose_summary = aggregate(subset)
        csv_rows(out/f"pose_{name}_summary.csv", pose_summary)
        csv_rows(out/f"pose_{name}_motion_summary.csv", aggregate(subset, by_motion=True))
        for model_name in names:
            worst.extend(worst_positions(pose_summary, model_name,
                ("sip_deg","angular_deg","mpjpe_cm","mesh_error_cm","jitter_100m_s3","jitter_km_s3"), name))
    csv_rows(out/"worst_sensor.csv", worst)
    selection_path = ex.run/"ddpg_selection.json"
    write_json(out/"evaluation_metadata.json", {
        "split":split, "recordings":len({row["source"] for row in entries}),
        "intervals":len(entries), "plot_reference":representative["source"] if plots else None,
        "acceleration_unit":cfg["data"].get("acceleration_unit","archive_units"),
        "kinematic_reference":"SIP SMPL with training-only virtual sensor calibration" if kin is not None else None,
        "kinematic_scale_to_mps2":kin.acceleration_scale if kin is not None else None,
        "kinematic_metrics_units": {"kinematic_orientation_deg": "degree",
                                    "kinematic_acc_residual": "m/s^2 (component RMSE)"} if kin is not None else None,
        "kinematic_calibration_source":cfg["data"].get("calibration_source") if kin is not None else None,
        "aggregation":"Frame-count weighted interval scores within each recording and failure, then macro mean.",
        "ddpg_selection":json.loads(selection_path.read_text(encoding="utf-8")) if selection_path.is_file() else None
    })
    print(out)
