"""Window metrics with explicit support, and recording/position macro averages."""
import torch

from .motion_state import FAILURES, STATES, blocks
from .rotation import geodesic

METRICS = (
    "acc_mae", "acc_rmse", "mean_bias", "rms_amplitude_error", "trend_error",
    "first_difference_error", "orientation_error", "angular_velocity_error",
    "pcc", "spectrum_error", "pose_rotation_error", "pose_position_error",
)
OVERALL = ("acc_mae", "orientation_error", "trend_error", "pose_rotation_error", "pose_position_error")
POSITION = OVERALL[:2]
LOSSES = ("acc", "ori", "pcc", "joint", "kin", "coord")
ACTION_DIM = len(LOSSES)

# The variance-dependent PCC is a diagnostic. Keeping it out of the fixed objective
# prevents a model from improving its reward by making a correlation undefined.
SIGNAL_OBJECTIVE = (
    ("acc_mae", "mean_bias", "rms_amplitude_error", "first_difference_error",
     "orientation_error", "angular_velocity_error"),
    ("acc_mae", "trend_error", "first_difference_error", "orientation_error", "angular_velocity_error"),
    ("acc_mae", "acc_rmse", "trend_error", "first_difference_error", "orientation_error", "spectrum_error"),
)
POSE_OBJECTIVE = OVERALL[-2:]


def window_metrics(pred_acc, target_acc, pred_ori, target_ori, measured, pose_errors, size, fps, config):
    """Return [windows, metrics] values and observation counts. Zero counts mark invalid values."""
    a = blocks(pred_acc.double(), size)
    b = blocks(target_acc.double(), size)
    r = blocks(pred_ori, size)
    s = blocks(target_ori, size)
    measured = blocks(measured.bool(), size)
    ma = measured & a.isfinite().all(-1) & b.isfinite().all(-1)
    mr = measured & r.isfinite().all((-1, -2)) & s.isfinite().all((-1, -2))
    na, nr = ma.sum(1), mr.sum(1)
    a, b = torch.where(ma[..., None], a, 0.), torch.where(ma[..., None], b, 0.)
    xa = a.sum(1) / na.clamp_min(1)[:, None]
    xb = b.sum(1) / na.clamp_min(1)[:, None]
    ac = torch.where(ma[..., None], a-xa[:, None], 0.)
    bc = torch.where(ma[..., None], b-xb[:, None], 0.)
    error = a-b

    def mean_masked(value, mask):
        return torch.where(mask, value, 0.).sum(1) / mask.sum(1).clamp_min(1)

    pair_a = ma[:, 1:] & ma[:, :-1]
    pair_r = mr[:, 1:] & mr[:, :-1]
    delta_r = r[:, :-1].transpose(-1, -2) @ r[:, 1:]
    delta_s = s[:, :-1].transpose(-1, -2) @ s[:, 1:]
    rms_a = mean_masked(a.square().mean(-1), ma).sqrt()
    rms_b = mean_masked(b.square().mean(-1), ma).sqrt()

    # PCC is per axis, over paired physical measurements. Only non-degenerate axes vote.
    va, vb = ac.square().sum(1), bc.square().sum(1)
    threshold = config["pcc_min_std"]**2 * na[:, None]
    pcc_axes = (va > threshold) & (vb > threshold) & (na[:, None] >= config["pcc_min_frames"])
    denominator = torch.where(pcc_axes, (va*vb).sqrt(), 1.)
    corr = ((ac*bc).sum(1)/denominator).clamp(-1., 1.)
    pcc = torch.where(pcc_axes, corr, 0.).sum(1) / pcc_axes.sum(1).clamp_min(1)
    pcc_frames = torch.where(pcc_axes.any(1), na, 0)

    # The FFT requires contiguous, measured frames. Use the actual length of the tail window.
    spectrum = torch.zeros_like(pcc)
    spectrum_frames = torch.zeros_like(na)
    tail = len(pred_acc) % size
    for rows, length in ((slice(None, -1 if tail else None), size), (slice(-1, None), tail)):
        if length < config["spectrum_min_frames"] or not ac[rows].numel():
            continue
        complete = na[rows] == length
        fa = torch.fft.rfft(ac[rows, :length], dim=1, norm="forward").abs()
        fb = torch.fft.rfft(bc[rows, :length], dim=1, norm="forward").abs()
        spectrum[rows] = (fa[:, 1:] - fb[:, 1:]).abs().mean((1, 2))
        spectrum_frames[rows] = complete * length

    pose = blocks(pose_errors, size)
    pose_mask = blocks(torch.ones(len(pose_errors), device=a.device, dtype=torch.bool), size)
    pose_valid = pose.isfinite() & pose_mask[..., None]
    values = torch.stack((
        mean_masked(error.abs().mean(-1), ma), mean_masked(error.square().mean(-1), ma).sqrt(),
        (xa-xb).abs().mean(-1), (rms_a-rms_b).abs(),
        mean_masked((ac-bc).abs().mean(-1), ma),
        mean_masked((error[:, 1:]-error[:, :-1]).abs().mean(-1), pair_a),
        mean_masked(geodesic(r, s), mr),
        mean_masked(geodesic(delta_r, delta_s)*fps, pair_r),
        pcc, spectrum,
        mean_masked(pose[..., 0], pose_valid[..., 0]), mean_masked(pose[..., 1], pose_valid[..., 1]),
    ), -1)
    counts = torch.stack((na, na, na, na, na*(na >= 2), pair_a.sum(1), nr, pair_r.sum(1), pcc_frames,
                          spectrum_frames, *pose_valid.sum(1).unbind(-1)), -1)
    values = values.float()
    counts = torch.where(values.isfinite(), counts, 0)
    return torch.where(counts > 0, values, 0.), counts


def recording_totals(values, counts, membership):
    """Add sufficient statistics for an interval to others from the same recording."""
    eligible = membership.sum(1) > 0
    hard = torch.nn.functional.one_hot(membership.argmax(1), len(STATES)) * eligible[:, None]
    # Row zero combines all windows and supplies the original global DDPG observations.
    weights = torch.cat((torch.ones_like(membership[:, :1]), membership), 1).to(values)
    valid = (counts > 0).to(values)
    return {
        "sum": weights.T @ values,
        "windows": weights.T @ valid,
        "frames": weights.T @ counts.to(values),
        "classified": membership.sum(0).to(values),
        "hard": hard.sum(0),
        "metric_hard": hard.T.to(values) @ valid,
    }


def aggregate(records, losses, config):
    """Average windows per recording, recordings per failure, then failures equally."""
    per_position = []
    for position in range(FAILURES):
        rows = [item for (source, failed), item in records.items() if failed == position]
        if not rows:
            raise ValueError(f"No feedback recordings for failure position {position}")
        sums, windows, frames, classified, hard, metric_hard = (
            torch.stack([row[key] for row in rows])
            for key in ("sum", "windows", "frames", "classified", "hard", "metric_hard"))
        voted = windows > 0
        errors = (sums / torch.where(voted, windows, 1.)).sum(0) / voted.sum(0).clamp_min(1)
        per_position.append((errors, windows.sum(0), frames.sum(0), voted.sum(0),
                             classified.sum(0), hard.sum(0), metric_hard.sum(0),
                             (classified / classified.sum(1, keepdim=True).clamp_min(1)).sum(0)
                             / classified.sum(1).gt(0).sum().clamp_min(1)))
    errors, windows, frames, recordings, classified, hard, metric_hard, shares = map(torch.stack, zip(*per_position))
    overall = [METRICS.index(key) for key in OVERALL]
    global_valid = recordings[:, 0, overall] > 0
    state_valid = ((windows[:, 1:] >= config["min_windows"])
                   & (frames[:, 1:] >= config["min_frames"])
                   & (recordings[:, 1:] >= config["min_recordings"])
                   & (metric_hard >= config["min_windows"]))
    global_errors = errors[:, 0, overall]
    return {
        "metrics": (global_errors * global_valid).sum(0) / global_valid.sum(0).clamp_min(1),
        "metrics_valid": global_valid.any(0),
        "positions": global_errors[:, :len(POSITION)],
        "positions_valid": global_valid[:, :len(POSITION)],
        "losses": losses,
        "state_metrics": errors[:, 1:],
        "state_valid": state_valid,
        "state_frames": frames[:, 1:],
        "state_windows": windows[:, 1:],
        "state_recordings": recordings[:, 1:],
        "state_hard_windows": hard,
        "state_metric_hard_windows": metric_hard.long(),
        "state_soft_windows": classified,
        "state_shares": shares,
    }


def feedback_log(values):
    logged = {key: value.tolist() for key, value in values.items() if key != "state_metrics"}
    if "state_metrics" not in values:
        return logged
    for key in ("metrics", "positions"):
        data, mask = values[key], values[f"{key}_valid"]
        if data.ndim == 1:
            logged[key] = [float(x) if valid else None for x, valid in zip(data, mask)]
        else:
            logged[key] = [[float(x) if valid else None for x, valid in zip(row, supported)]
                           for row, supported in zip(data, mask)]
    logged["by_state"] = {}
    for state, name in enumerate(STATES):
        supported = values["state_valid"][:, state]
        scores = values["state_metrics"][:, state]
        logged["by_state"][name] = {
            "share": float(values["state_shares"][:, state].mean()),
            "hard_windows": int(values["state_hard_windows"][:, state].sum()),
            "soft_windows": float(values["state_soft_windows"][:, state].sum()),
            "metrics": {
                metric: {"value": float(scores[supported[:, i], i].mean()) if supported[:, i].any() else None,
                         "valid_positions": int(supported[:, i].sum()),
                         "valid_frame_count": float(values["state_frames"][:, state, i].sum()),
                         "valid_window_count": float(values["state_windows"][:, state, i].sum())}
                for i, metric in enumerate(METRICS)
            },
        }
    logged["by_failure"] = []
    for position in range(FAILURES):
        row = {}
        for state, name in enumerate(STATES):
            index = (position, state)
            row[name] = {
                "share": float(values["state_shares"][index]),
                "hard_windows": int(values["state_hard_windows"][index]),
                "metrics": {
                    metric: {
                        "value": float(values["state_metrics"][index][i]) if values["state_valid"][index][i] else None,
                        "valid": bool(values["state_valid"][index][i]),
                        "valid_frame_count": float(values["state_frames"][index][i]),
                        "valid_window_count": float(values["state_windows"][index][i]),
                        "hard_valid_windows": int(values["state_metric_hard_windows"][index][i]),
                        "recordings": int(values["state_recordings"][index][i]),
                    }
                    for i, metric in enumerate(METRICS)
                },
            }
        logged["by_failure"].append(row)
    return logged
