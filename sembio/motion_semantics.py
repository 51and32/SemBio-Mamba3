"""Conservative kinematic pseudo-labels for DIP-IMU hinges."""
from collections import defaultdict
from dataclasses import dataclass
from math import ceil

import numpy as np
from scipy.spatial.transform import Rotation


MOTION_WORDS = ("joint_flexing", "joint_extending", "joint_motion_onset", "joint_motion_in_progress",
                "joint_motion_settling", "joint_post_motion_hold",
                "bilateral_same_direction", "bilateral_opposite_directions")
FLEXING, EXTENDING, ONSET, PROGRESS, SETTLING, HOLD, SAME, OPPOSITE = range(1, 9)
FIELDS = ("direction", "phase", "bilateral_relation")


@dataclass(frozen=True)
class Hinge:
    joint: int
    proximal: int
    distal: int
    flexion_axis: tuple[int, int, int]
    limits_deg: tuple[int, int]


# SMPLify-X flexion axes. DIP indices are proximal/distal segment proxies.
HINGES = (Hinge(18, 5, 7, (0, -1, 0), (-10, 150)),
          Hinge(19, 6, 8, (0, 1, 0), (-10, 150)),
          Hinge(4, 9, 11, (1, 0, 0), (-15, 135)),
          Hinge(5, 10, 12, (1, 0, 0), (-15, 135)))
PAIRS = ((7, 8), (11, 12))
SUPPORT_SECONDS = 0.5
EVENT_TOKENS = (ONSET, SETTLING)


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)


def rotation_rate(rotations, radius, fps):
    delta = rotations[2*radius:] @ rotations[:-2*radius].swapaxes(-1, -2)
    return np.rad2deg(Rotation.from_matrix(delta).as_rotvec()) * (fps/(2*radius))


def hinge_evidence(pose_rotation, imu_rotation, measured, hinge, fps):
    size = len(measured)
    radius = max(1, round(0.05*fps))
    speed, relative_speed = np.zeros(size), np.zeros(size)
    angle, reliable, directional = np.zeros(size), np.zeros(size, bool), np.zeros(size, bool)
    if size < 2*radius+1:
        return speed, angle, reliable, directional, reliable.copy()

    joint = pose_rotation[:, hinge.joint]
    pair = imu_rotation[:, hinge.proximal].swapaxes(-1, -2) @ imu_rotation[:, hinge.distal]
    axis = np.array(hinge.flexion_axis)
    q = Rotation.from_matrix(joint).as_quat()
    angle = (np.rad2deg(2*np.arctan2(q[:, :3] @ axis, q[:, 3])) + 180) % 360 - 180
    plausible = (angle >= hinge.limits_deg[0]) & (angle <= hinge.limits_deg[1])
    # Repaired endpoints, or a repaired frame inside the derivative stencil, invalidate evidence.
    support = measured[:, hinge.proximal] & measured[:, hinge.distal] & plausible
    center = slice(radius, -radius)
    reliable[center] = np.lib.stride_tricks.sliding_window_view(support, 2*radius+1).all(-1)
    step = rotation_rate(joint, radius, fps)
    total = np.linalg.norm(step, axis=-1)
    speed[center] = step @ axis
    relative_speed[center] = np.linalg.norm(rotation_rate(pair, radius, fps), axis=-1)
    direction = speed[center]
    angle_change = angle[2*radius:] - angle[:-2*radius]
    directional[center] = (
        (np.abs(direction) >= 20) & (total <= 500)
        & (np.abs(direction) >= 0.9*total) & (direction*angle_change > 0)
        & (relative_speed[center] >= 0.55*total)
        & (relative_speed[center] <= 1.65*total)
    )
    directional &= reliable
    quiet = np.zeros(size, bool)
    quiet[center] = (total <= 8) & (relative_speed[center] <= 10)
    quiet &= reliable
    return speed, angle, reliable, directional, quiet


def label_hinge(pose_rotation, imu_rotation, measured, hinge, fps):
    speed, angle, reliable, directional, quiet = hinge_evidence(
        pose_rotation, imu_rotation, measured, hinge, fps)
    direction = np.zeros(len(measured), dtype=np.uint8)
    phase = np.zeros_like(direction)
    duration = max(3, ceil(0.12*fps))
    pause = max(2, ceil(0.10*fps))
    slack = max(1, round(0.08*fps))

    def nearby_quiet(edge, sign, before):
        for gap in range(slack+1):
            if before:
                lo, hi = edge-gap-pause, edge-gap
                approach = slice(hi, edge)
            else:
                lo, hi = edge+gap, edge+gap+pause
                approach = slice(edge, lo)
            if (lo >= 0 and hi <= len(speed) and quiet[lo:hi].all()
                    and reliable[approach].all() and (sign*speed[approach] >= -8).all()):
                return lo, hi
        return None

    for sign, token in ((1, FLEXING), (-1, EXTENDING)):
        for lo, hi in runs(directional & (sign*speed > 0)):
            if hi-lo < duration or sign*(angle[hi-1]-angle[lo]) < 5:
                continue
            direction[lo:hi] = token
            phase[lo:hi] = PROGRESS
            edge = min(max(1, round(0.10*fps)), (hi-lo)//3)
            strength = np.abs(speed[lo:hi])
            middle = np.median(strength[edge:-edge])
            if np.median(strength[:edge]) <= 0.85*middle and nearby_quiet(lo, sign, True):
                phase[lo:lo+edge] = ONSET
            pause_after = nearby_quiet(hi, sign, False)
            if pause_after and np.median(strength[-edge:]) <= 0.85*middle:
                phase[hi-edge:hi] = SETTLING
                start, end = pause_after
                while end < min(len(speed), start+ceil(0.4*fps)) and quiet[end]:
                    end += 1
                phase[start:end] = HOLD
    return direction, phase


def frame_labels(pose_rotation, imu_rotation, measured, fps):
    result = np.zeros((*measured.shape, len(FIELDS)), dtype=np.uint8)
    for hinge in HINGES:
        result[:, hinge.distal, 0], result[:, hinge.distal, 1] = label_hinge(
            pose_rotation, imu_rotation, measured, hinge, fps)
    duration = max(3, ceil(0.15*fps))
    for left, right in PAIRS:
        a, b = result[:, left, 0], result[:, right, 0]
        active = (a != 0) & (b != 0)
        for match, token in ((a == b, SAME), (a != b, OPPOSITE)):
            for lo, hi in runs(active & match):
                if hi-lo >= duration:
                    result[lo:hi, (left, right), 2] = token
    return result


def covered_labels(values):
    for sensor in (hinge.distal for hinge in HINGES):
        for field in range(len(FIELDS)):
            tokens, counts = np.unique(values[:, sensor, field], return_counts=True)
            for token, count in zip(tokens, counts):
                if token:
                    yield (sensor, field, int(token)), int(count)


def corpus_support(rows, cache):
    support = defaultdict(lambda: {"frames": 0, "events": 0, "recordings": set(), "subjects": set()})
    for row in rows:
        for key, count in covered_labels(cache[row["file"]]):
            stat = support[key]
            stat["frames"] += count
            sensor, field, token = key
            if token in EVENT_TOKENS:
                stat["events"] += len(runs(cache[row["file"]][:, sensor, field] == token))
            stat["recordings"].add(row["sha256"])
            stat["subjects"].add(row["subject"])
    return support


def supported_tokens(support, fps):
    allow = np.zeros((17, len(FIELDS), len(MOTION_WORDS)+1), dtype=bool)
    for key, stat in support.items():
        if key[-1] in EVENT_TOKENS:
            repeated = stat["events"] >= 3 and len(stat["recordings"]) >= 3
        else:
            repeated = stat["frames"] >= ceil(SUPPORT_SECONDS*fps) and len(stat["recordings"]) >= 2
        allow[key] = repeated and len(stat["subjects"]) >= 2
    return allow


def filter_tokens(values, allow):
    accepts = np.take_along_axis(allow, values.transpose(1, 2, 0), axis=-1).transpose(2, 0, 1)
    result = np.where(accepts, values, 0)
    result[..., 1] = np.where((result[..., 0] != 0) | (result[..., 1] == HOLD), result[..., 1], 0)
    for left, right in PAIRS:
        both = ((result[:, left, 0] != 0) & (result[:, right, 0] != 0)
                & (result[:, left, 2] != 0) & (result[:, right, 2] != 0))
        result[~both, left, 2] = result[~both, right, 2] = 0
    return result


def window_labels(values, nominal_size):
    labels = np.zeros(values.shape[1:], dtype=np.uint8)
    # Short tails and mixed action windows yield no optional token.
    if len(values) < ceil(0.8*nominal_size):
        return labels
    for (sensor, field, token), count in covered_labels(values):
        observed = np.count_nonzero(values[:, sensor, field])
        if token not in EVENT_TOKENS and count >= ceil(0.60*nominal_size) and count >= ceil(0.85*observed):
            labels[sensor, field] = token
    for hinge in HINGES:
        sensor = hinge.distal
        phase = values[:, sensor, 1]
        events = [(int(lo), int(hi)) for lo, hi in runs(np.isin(phase, EVENT_TOKENS))]
        if len(events) == 1:
            lo, hi = events[0]
            if lo > 0 and hi < len(values) and hi-lo >= 3 and np.all(phase[lo:hi] == phase[lo]):
                labels[sensor, 1] = phase[lo]
    return labels
