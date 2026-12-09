"""Separate held-out physical checks for a frozen virtual IMU calibration."""
from collections import defaultdict
from itertools import combinations

import numpy as np
import torch

from .kinematics import acceleration, fk, supported_acceleration, validate_rotations
from .rotation import axis_to_matrix, geodesic


def summarize_angles(errors):
    if not len(errors):
        return {"frames": 0}
    return {"frames": int(errors.numel()), "mean_deg": float(errors.mean()),
            "rmse_deg": float(errors.square().mean().sqrt()),
            "median_deg": float(errors.quantile(0.5)), "p95_deg": float(errors.quantile(0.95))}


def summarize_acceleration(vectors):
    if not len(vectors):
        return {"pairs": 0}
    norm = vectors.norm(dim=-1)
    return {"pairs": len(vectors), "component_rmse_mps2": float(vectors.square().mean().sqrt()),
            "axis_rmse_mps2": vectors.square().mean(0).sqrt().tolist(),
            "median_vector_norm_mps2": float(norm.quantile(0.5)),
            "p95_vector_norm_mps2": float(norm.quantile(0.95))}


def concatenate(items, vector=False):
    return torch.cat(items) if items else torch.empty((0, 3) if vector else (0,))


@torch.inference_mode()
def check_mounts(root, rows, sensors, fps, calibration, *, scale_check=False):
    """Score measured intervals without estimating any parameters from them."""
    if not rows:
        raise ValueError("Calibration check requires at least one recording")
    if len({row["split"] for row in rows}) != 1:
        raise ValueError("Calibration checks must use one split at a time")
    rest = torch.tensor(calibration["rest_joints_m"], dtype=torch.float32)
    mount = torch.tensor(calibration["mount_R"], dtype=torch.float32)
    offset = torch.tensor(calibration["offset_m"], dtype=torch.float32)
    validate_rotations(mount)
    if offset.shape != (6, 3) or not offset.isfinite().all():
        raise ValueError("Invalid virtual sensor offsets")
    scale = calibration["acceleration_scale_to_mps2"]
    indices, joints, labels = (sensors[k] for k in ("indices", "joints", "labels"))
    pairs = list(combinations(range(len(indices)), 2))
    pair_index = torch.as_tensor(pairs)
    angle_chunks = [[] for _ in labels]
    zero_chunks = [[] for _ in pairs]
    fit_chunks = [[] for _ in pairs]
    recordings = defaultdict(lambda: {"angles": [], "zero": [], "fit": [], "intervals": 0})
    fit_pairs = [i for i, pair in enumerate(pairs) if pair[1] == 5]
    checks = {factor: [0., 0] for factor in (1/9.80665, 1., 9.80665)} if scale_check else {}
    left, right = pair_index.T
    for row in rows:
        with np.load(root/row["file"]) as seq:
            acc = torch.from_numpy(seq["acc"][:, indices])
            ori = torch.from_numpy(seq["ori"][:, indices])
            measured = torch.from_numpy(seq["measured"][:, indices])
            pose = axis_to_matrix(torch.from_numpy(seq["pose"]))
        rotations, positions = fk(pose, rest)
        rotations, positions = rotations[:, joints], positions[:, joints]
        angles = geodesic(rotations @ mount, ori).rad2deg()
        virtual = positions + (rotations @ offset[..., None]).squeeze(-1)
        zero = acceleration(positions[None], fps)[0]
        fit = acceleration(virtual[None], fps)[0]
        raw = acc[2:-2]
        stencil = supported_acceleration(measured[None])[0]
        valid_pairs = stencil[:, left] & stencil[:, right]
        raw_delta = raw[:, left] - raw[:, right]
        fit_delta = fit[:, left] - fit[:, right]
        zero_delta = zero[:, left] - zero[:, right]
        before = zero_delta - scale*raw_delta
        after = fit_delta - scale*raw_delta
        for factor, aggregate in checks.items():
            candidate = (fit_delta - factor*raw_delta)[valid_pairs]
            aggregate[0] += float(candidate.double().square().sum())
            aggregate[1] += candidate.numel()
        rec = recordings[row["source"]]
        rec["intervals"] += 1
        rec["angles"].append(angles[measured])
        rec["zero"].append(before[valid_pairs])
        rec["fit"].append(after[valid_pairs])
        for index in range(len(labels)):
            angle_chunks[index].append(angles[:, index][measured[:, index]])
        for index in range(len(pairs)):
            zero_chunks[index].append(before[:, index][valid_pairs[:, index]])
            fit_chunks[index].append(after[:, index][valid_pairs[:, index]])
    angles = [concatenate(values) for values in angle_chunks]
    zeros = [concatenate(values, vector=True) for values in zero_chunks]
    fits = [concatenate(values, vector=True) for values in fit_chunks]
    orientation = summarize_angles(concatenate(angles))
    before = summarize_acceleration(concatenate(zeros, vector=True))
    after = summarize_acceleration(concatenate(fits, vector=True))
    if not orientation["frames"] or not after["pairs"]:
        raise ValueError("No measured angles or finite-difference pairs for calibration validation")
    result = {
        "split": rows[0]["split"], "recordings": len(recordings), "intervals": len(rows),
        "subjects": sorted({row["subject"] for row in rows}),
        "orientation": orientation,
        "relative_acceleration_all_pairs": {"zero_offset": before, "fitted_offset": after},
        "relative_acceleration_to_pelvis": {
            "zero_offset": summarize_acceleration(concatenate([zeros[i] for i in fit_pairs], vector=True)),
            "fitted_offset": summarize_acceleration(concatenate([fits[i] for i in fit_pairs], vector=True)),
        },
        "per_sensor": [{"sensor": name, "archive_index": indices[i],
                        "mount_determinant": float(torch.linalg.det(mount[i])),
                        "mount_orthogonality_max_error": float((mount[i].T @ mount[i]-torch.eye(3)).abs().max()),
                        "offset_m": offset[i].tolist(), "offset_norm_m": float(offset[i].norm()),
                        "orientation": summarize_angles(angles[i])}
                       for i, name in enumerate(labels)],
        "per_pair": [{"sensors": [labels[i], labels[j]],
                      "zero_offset": summarize_acceleration(zeros[k]),
                      "fitted_offset": summarize_acceleration(fits[k])}
                     for k, (i, j) in enumerate(pairs)],
        "per_recording": [{"source": source, "intervals": rec["intervals"],
                           "orientation": summarize_angles(concatenate(rec["angles"])),
                           "zero_offset": summarize_acceleration(concatenate(rec["zero"], vector=True)),
                           "fitted_offset": summarize_acceleration(concatenate(rec["fit"], vector=True))}
                          for source, rec in sorted(recordings.items())],
    }
    if checks:
        result["scale_sensitivity_fixed_geometry"] = [
            {"archive_factor": factor, "relative_component_rmse_mps2": (squares/count)**0.5}
            for factor, (squares, count) in checks.items()
        ]
    return result
