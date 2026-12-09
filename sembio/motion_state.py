"""Train-only motion intensity calibration from the five observed IMUs."""
import numpy as np
import torch

from .config import cli, paths, write_json
from .data import load_manifest
from .rotation import axis_to_matrix, geodesic

STATES = ("static", "low_motion", "dynamic")
FAILURES = 6


def blocks(value, size):
    """Nonoverlapping windows with zero padding on the time axis only."""
    tail = (-len(value)) % size
    if tail:
        value = torch.cat((value, value.new_zeros((tail, *value.shape[1:]))))
    return value.reshape(len(value)//size, size, *value.shape[1:])


def energies(acc, ori, measured, failed, size, fps, min_fraction):
    if not 0 <= failed < FAILURES or acc.shape[1] != FAILURES:
        raise ValueError("Expected one failed position among six IMUs")
    visible = [i for i in range(FAILURES) if i != failed]
    acc, ori, measured = acc[:, visible], ori[:, visible], measured[:, visible]
    valid = measured.bool() & acc.isfinite().all(-1) & ori.isfinite().all((-1, -2))
    a = blocks(acc.double(), size)
    r = blocks(ori.float(), size)
    mask = blocks(valid, size)
    count = mask.sum(1)
    a = torch.where(mask[..., None], a, 0.)
    center = a.sum(1) / count.clamp_min(1)[..., None]
    centered = torch.where(mask[..., None], a - center[:, None], 0.)
    acc_rms = (centered.square().sum((1, 3)) / count.clamp_min(1)).sqrt()
    pair = mask[:, 1:] & mask[:, :-1]
    rotation_step = geodesic(r[:, :-1], r[:, 1:])
    omega = torch.where(pair, rotation_step, 0.).sum(1) * fps / pair.sum(1).clamp_min(1)
    lengths = blocks(torch.ones(len(acc), dtype=torch.bool, device=acc.device), size).sum(1)
    usable = (count >= lengths[:, None]*min_fraction) & pair.any(1)
    features = torch.stack((acc_rms, omega), -1).masked_fill(~usable[..., None], torch.nan)
    # Require a majority of the five sensors to be measured. A missing sensor cannot vote.
    pooled = features.nanmedian(dim=1).values
    supported = (usable.sum(1) >= 3) & pooled.isfinite().all(-1)
    return torch.where(supported[:, None], pooled, 0.), supported


def intensity(features, calibration):
    scales = features.new_tensor(calibration["scales"])
    return (features / scales).log1p().mean(-1)


def assignments(features, valid, calibration):
    score = intensity(features, calibration)
    radius = calibration["median_radius"]
    if radius and len(score) >= 2*radius+1:
        width = 2*radius+1
        neighbors = score.unfold(0, width, 1)
        complete = valid.unfold(0, width, 1).all(1)
        smooth = torch.where(complete, neighbors.median(1).values, score[radius:-radius])
        score = torch.cat((score[:radius], smooth, score[-radius:]))
    lo, hi = calibration["thresholds"]
    band = (hi - lo) * calibration["transition_fraction"]
    above_lo = ((score - lo) / (2*band) + 0.5).clamp(0., 1.)
    above_hi = ((score - hi) / (2*band) + 0.5).clamp(0., 1.)
    return torch.stack((1. - above_lo, above_lo - above_hi, above_hi), -1) * valid[:, None]


def sequence_energies(acc, ori, measured, failed, calibration):
    return energies(acc, ori, measured, failed, calibration["window"], calibration["fps"],
                    calibration["min_measured_fraction"])


def fit(samples, config):
    """Samples are six lists of (features, validity) pairs, one pair per interval."""
    qlo, qhi = config["threshold_quantiles"]
    if not 0 < qlo < qhi < 1 or not 0 < config["transition_fraction"] < 0.5:
        raise ValueError("Specify ordered interior quantiles and transition_fraction between 0 and 0.5")
    if (not 0 < config["scale_quantile"] < 1 or not 0 < config["min_measured_fraction"] <= 1
            or config["median_radius"] < 0 or config["window"] < 2 or config["fps"] <= 0):
        raise ValueError("Invalid motion window, smoothing, or normalization settings")
    if len(samples) != FAILURES or not all(any(v.any() for _, v in rows) for rows in samples):
        raise ValueError("Motion calibration needs valid training windows for all six positions")
    features = torch.cat([f[v] for rows in samples for f, v in rows])
    scales = features.quantile(config["scale_quantile"], dim=0)
    floors = features.new_tensor(config["scale_floors"])
    if floors.shape != (2,) or not floors.isfinite().all() or (floors <= 0).any():
        raise ValueError("Motion energy requires two positive physical scale floors")
    calibration = {**config, "schema": 1, "scales": scales.maximum(floors).tolist()}
    thresholds = intensity(features, calibration).quantile(features.new_tensor([qlo, qhi]))
    if thresholds[0] >= thresholds[1]:
        raise ValueError("Training motion intensities cannot resolve three states")
    calibration["thresholds"] = thresholds.tolist()
    calibration["train_coverage"] = coverage(samples, calibration)
    counts = torch.tensor(calibration["train_coverage"]["hard_windows"])
    if (counts < config["min_fit_windows_per_cell"]).any():
        raise ValueError(f"Motion calibration has insufficient training coverage: {counts.tolist()}")
    return calibration


def coverage(samples, calibration):
    hard = torch.zeros(FAILURES, len(STATES), dtype=torch.long)
    mass = torch.zeros_like(hard, dtype=torch.float64)
    unsupported = [0] * FAILURES
    for position, rows in enumerate(samples):
        for features, valid in rows:
            probability = assignments(features, valid, calibration)[valid]
            hard[position] += probability.argmax(-1).bincount(minlength=len(STATES)).cpu()
            mass[position] += probability.sum(0).cpu()
            unsupported[position] += int((~valid).sum())
    return {"hard_windows": hard.tolist(), "soft_windows": mass.tolist(),
            "shares": (mass / mass.sum(1, keepdim=True).clamp_min(1)).tolist(),
            "unclassified_windows": unsupported}


def pose_speed_proxy(pose, settings):
    # Offline only. Label assignment and threshold fitting never receive this proxy.
    size = settings["window"]
    valid = blocks(torch.ones(len(pose), dtype=torch.bool), size)
    rotations = blocks(axis_to_matrix(pose), size)
    pair = valid[:, 1:] & valid[:, :-1]
    speed = geodesic(rotations[:, :-1], rotations[:, 1:]).mean(-1) * settings["fps"]
    return (speed * pair).sum(1).div(pair.sum(1).clamp_min(1)).masked_fill(~pair.any(1), torch.nan)


def pose_audit(samples, pose_speeds, calibration):
    proxy = torch.cat(pose_speeds) if pose_speeds else torch.empty(0)
    positions = []
    for rows in samples:
        memberships = [assignments(f, v, calibration) for f, v in rows]
        membership = torch.cat(memberships) if memberships else torch.empty(0, len(STATES))
        hard = membership.argmax(-1)
        valid = proxy.isfinite() & (membership.sum(-1) > 0)
        row = {}
        for state, name in enumerate(STATES):
            values = proxy[valid & (hard == state)]
            quartiles = values.quantile(values.new_tensor([.25, .5, .75])).tolist() if len(values) else None
            row[name] = {"windows": len(values), "quartiles": quartiles}
        positions.append(row)
    return positions


def calibrate(config, manifest):
    """Fit on train, then report coverage on val and feedback separately."""
    settings = {**config["rl"]["motion_aware"]["classification"],
                "window": config["data"]["semantic_window"], "fps": config["data"]["fps"]}
    processed = paths(config)["processed"]
    indices = manifest["sensor_indices"]

    def collect(split):
        samples = [[] for _ in range(FAILURES)]
        sources, pose_speeds = [], []
        for row in manifest["sequences"]:
            if row["split"] != split:
                continue
            sources.append({key: row[key] for key in ("file", "subject", "sha256")})
            with np.load(processed/row["file"]) as item:
                sensors = [torch.from_numpy(item[key][:, indices]) for key in ("acc", "ori", "measured")]
                if split == "val":
                    pose_speeds.append(pose_speed_proxy(torch.from_numpy(item["pose"]), settings))
            for failed in range(FAILURES):
                samples[failed].append(sequence_energies(*sensors, failed, settings))
        return samples, sources, pose_speeds

    train, sources, _ = collect("train")
    result = fit(train, settings)
    result["training_sources"] = sources
    result["states"] = list(STATES)
    result["sensor_indices"] = indices
    for split in ("val", "feedback"):
        samples, _, pose_speeds = collect(split)
        result[f"{split}_coverage"] = coverage(samples, result)
        if split == "val":
            result["val_smpl_proxy_rad_s"] = pose_audit(samples, pose_speeds, result)
    return result


if __name__ == "__main__":
    from pathlib import Path

    args, cfg = cli("Fit motion state thresholds and inspect coverage",
                    lambda parser: parser.add_argument("--output", type=Path, required=True))
    write_json(args.output, calibrate(cfg, load_manifest(cfg)))
