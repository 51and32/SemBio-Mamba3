"""Generate aligned pseudo-labels from 17 IMUs and SIP-derived SMPL pose."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from .config import paths, semantic_dir, write_json
from .data import load_manifest, windows
from . import motion_semantics as motion

# Categories are local to this fixed vocabulary. Zero is padding.
WORDS = ("unknown_action", "still_like", "periodic_like", "variable_motion",
         "low_acc_magnitude", "high_acc_magnitude", "low_rotation_rate", "high_rotation_rate",
         "low_pose_change", "high_pose_change", "acc_magnitude_falling", "acc_magnitude_rising",
         "low_acc_variation", "high_acc_variation", "acc_magnitude_steady",
         "low_joint_angle", "high_joint_angle", "low_joint_acceleration", "high_joint_acceleration",
         "low_frequency_motion", "high_frequency_motion")
SENSORS = ("head", "spine2", "belly", "left_chest", "right_chest",
           "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
           "left_hip", "right_hip", "left_knee", "right_knee", "wrist_13",
           "wrist_14", "left_ankle", "right_ankle")
# Proxy associations for semantic pose-change descriptors. Wrist sides are ambiguous in archive text.
JOINTS = (15, 6, 0, 9, 9, 13, 14, 18, 19, 1, 2, 4, 5, -1, -1, 7, 8)
VOCAB = ("<pad>",) + WORDS + SENSORS
FRAME_TOKENS = 7
WINDOW_TOKENS = 8
KINEMATIC_VOCAB = VOCAB + motion.MOTION_WORDS
KINEMATIC_TOKENS = WINDOW_TOKENS + len(motion.FIELDS) + 1
PHASE_TOKEN_COLUMN = WINDOW_TOKENS + motion.FIELDS.index("phase")
EVENT_TOKEN_IDS = tuple(len(VOCAB) + event - 1 for event in motion.EVENT_TOKENS)
STATIC_TOKEN_IDS = np.arange(1+len(WORDS), len(VOCAB), dtype=np.int64)


def semantic_schema(model):
    if model.get("use_directional_semantics", False):
        return 3, KINEMATIC_VOCAB, KINEMATIC_TOKENS
    return 2, VOCAB, WINDOW_TOKENS


def encode_kinematics(values):
    tokens = np.where(values != 0, values + len(VOCAB) - 1, 0)
    sensor = np.where((values != 0).any(-1), STATIC_TOKEN_IDS, 0)
    return np.concatenate((tokens, sensor[..., None]), axis=-1).astype(np.uint8)


def angle(a, b):
    r = a.swapaxes(-1, -2) @ b
    trace = np.trace(r, axis1=-2, axis2=-1)
    return np.arccos(np.clip((trace-1)/2, -1, 1))


def pose_matrices(axis):
    theta = np.linalg.norm(axis, axis=-1, keepdims=True)
    q = np.concatenate((np.cos(theta/2), axis*np.sinc(theta/(2*np.pi))/2), axis=-1)
    w,x,y,z = np.moveaxis(q, -1, 0)
    return np.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                     2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                     2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), -1).reshape(*axis.shape[:-1],3,3)


def describe(acc, ori, pose, fps, *, rotations=None):
    magnitude = np.linalg.norm(acc, axis=-1)
    r = pose_matrices(pose) if rotations is None else rotations
    rates = np.pad(angle(ori[:-1], ori[1:])*fps, ((1,0),(0,0)))
    change = np.pad(angle(r[:-1], r[1:])*fps, ((1,0),(0,0)))[:, JOINTS]
    change[:, np.array(JOINTS) < 0] = 0
    delta = np.diff(magnitude, axis=0, prepend=magnitude[:1])
    smooth = np.pad(magnitude, ((2,2),(0,0)), mode="edge")
    variation = np.lib.stride_tricks.sliding_window_view(smooth, 5, axis=0).std(-1)
    joint_angle = angle(np.eye(3), r)[:, JOINTS]
    joint_accel = np.abs(np.diff(change, axis=0, prepend=change[:1])) * fps
    return np.stack((magnitude, rates, change, delta, variation, joint_angle, joint_accel), -1)


def periodic(x, fps):
    x = x - x.mean()
    energy = np.dot(x, x)
    if energy < 1e-6 or len(x) < fps:
        return False
    lags = range(max(1, fps//4), min(2*fps, len(x)//2)+1)
    return any(np.dot(x[lag:], x[:-lag])/energy > 0.55 for lag in lags)


def tokens(value, threshold):
    mag, rate, change, delta, spread, joint_angle, joint_accel = np.moveaxis(value, -1, 0)
    result = np.stack((5+(mag > threshold[0]), 7+(rate > threshold[1]),
                       9+(change > threshold[2]),
                       np.where(np.abs(delta) <= threshold[3], 15, np.where(delta < 0, 11, 12)),
                       13+(spread > threshold[4]), 16+(joint_angle > threshold[5]),
                       18+(joint_accel > threshold[6])), -1).astype(np.uint8)
    for field in (2, 5, 6):
        result[..., np.array(JOINTS) < 0, field] = 1
    return result


def reliable(measured):
    valid = measured.copy()
    valid[:2] = False
    valid[2:] &= measured[1:-1] & measured[:-2]
    return valid


def spectrum(values, mask, fps):
    # Power in frequencies above a fixed 3 Hz threshold on the original time grid.
    center = (values * mask).sum(0) / mask.sum(0).clip(min=1)
    power = np.abs(np.fft.rfft((values - center) * mask, axis=0)) ** 2
    frequencies = np.fft.rfftfreq(len(values), 1 / fps)
    return power[frequencies >= 3].sum(0) / power[1:].sum(0).clip(min=1e-8)


def build(config):
    root = paths(config)["processed"]
    manifest = load_manifest(config)
    data = config["data"]
    rows = [r for r in manifest["sequences"] if r["split"] in ("train", "val")]
    schema, vocabulary, _ = semantic_schema(config["model"])
    enriched = schema == 3
    dest = semantic_dir(config)
    prior = dest/"vocabulary.json"
    if prior.is_file() and json.loads(prior.read_text(encoding="utf-8")).get("schema") != schema:
        raise ValueError("Choose a separate paths.semantics directory for the new semantic schema")
    dest.mkdir(parents=True, exist_ok=True)
    training, history = [], {}
    cache, kinematic = {}, {}
    gradient_rows = [row for row in rows if row["split"] == "train"]
    for row in rows:
        with np.load(root / row["file"]) as seq:
            rotations = pose_matrices(seq["pose"])
            feature = describe(seq["acc"], seq["ori"], seq["pose"], data["fps"], rotations=rotations)
            measured = reliable(seq["measured"])
            if enriched:
                kinematic[row["file"]] = motion.frame_labels(rotations, seq["ori"], seq["measured"], data["fps"])
        cache[row["file"]] = (feature, measured)
        if row["split"] == "train":
            training.append(feature[measured])
    stats = np.concatenate(training)
    stats[:, 3] = np.abs(stats[:, 3])
    thresh = np.quantile(stats, 0.65, axis=0)
    sources = sorted({r["sha256"] for r in gradient_rows})
    if enriched:
        support = motion.corpus_support(gradient_rows, kinematic)
        accepted = motion.supported_tokens(support, data["fps"])
        kinematic = {name: motion.filter_tokens(values, accepted) for name, values in kinematic.items()}
        window_counts = {"train": Counter(), "val": Counter()}
    for row in rows:
        feature, measured = cache[row["file"]]
        count, still, cycles = history.get(row["sha256"], (0, 0, False))
        segment = periodic(feature[..., 0].mean(1), data["fps"]) if measured.mean() >= 0.8 else False
        history[row["sha256"]] = (count + int(measured.sum()),
                                  still + int(((feature[..., 1] <= thresh[1]) & measured).sum()),
                                  cycles or segment)
    total = 0
    for row in rows:
        feature, measured = cache.pop(row["file"])
        filename = Path(row["file"]).stem
        frame = tokens(feature, thresh)
        frame[~measured] = 1
        extra = kinematic.get(row["file"])
        if enriched:
            empty_spectrum = np.zeros((*frame.shape[:2], 1), dtype=frame.dtype)
            frame = np.concatenate((frame, empty_spectrum, encode_kinematics(extra)), axis=-1)
        count, still, cycles = history[row["sha256"]]
        mode = 1 if count < data["fps"] * 17 // 2 else 2 if still/count > 0.9 else 3 if cycles else 4
        np.savez_compressed(dest / f"{filename}.npz", frame=frame, measured=measured)
        with (dest / f"{filename}.jsonl").open("w", encoding="utf-8") as stream:
            for start, stop in windows(len(feature), data["window"], data["stride"]):
                local = []
                size = data["semantic_window"]
                for lo in range(start, stop, size):
                    values = feature[lo:min(lo+size, stop)]
                    valid = measured[lo:min(lo+size, stop)]
                    n = valid.sum(0)
                    avg = (values * valid[..., None]).sum(0) / n[:, None].clip(min=1)
                    base_tokens = tokens(avg, thresh)
                    freq = np.where(n >= max(3, len(values)//2),
                                    20 + (spectrum(values[..., 0], valid, data["fps"]) > 0.5), 1)
                    base_tokens[n < max(1, len(values)//2)] = 1
                    phrases = np.concatenate((base_tokens, freq[:, None]), axis=-1)
                    if enriched:
                        extra_tokens = motion.window_labels(extra[lo:min(lo+size, stop)], size)
                        window_counts[row["split"]].update(dict(motion.covered_labels(extra_tokens[None])))
                        phrases = np.concatenate((phrases, encode_kinematics(extra_tokens)), axis=-1)
                    local.append(phrases.tolist())
                record = {"subject_id": row["subject"], "sequence_id": row["source"],
                          "protocol_id": row.get("protocol"), "sensor_id": list(range(17)),
                          "start": start, "start_frame": row["start_frame"]+start,
                          "end_frame": row["start_frame"]+stop,
                          "static_text": SENSORS, "global_text": VOCAB[mode], "global": [mode],
                          "window": local, "window_text": [[" ".join(vocabulary[i] for i in sensor if i)
                                                            for sensor in block] for block in local],
                          "frame_tokens": f"{filename}.npz", "frame_slice": [start, stop],
                          "semantic_valid_mask": "measured",
                          "semantic_confidence": float(measured[start:stop].mean()), "pseudo_label": True}
                stream.write(json.dumps(record) + "\n")
                total += 1
    if enriched:
        coverage = {}
        for split in ("train", "val"):
            subset = [r for r in rows if r["split"] == split]
            records = motion.corpus_support(subset, kinematic)
            coverage[split] = {
                "interval_frames": sum(r["frames"] for r in subset),
                "frame_labels": [{"sensor": SENSORS[sensor], "field": motion.FIELDS[field],
                                  "token": motion.MOTION_WORDS[token-1], "frames": stat["frames"],
                                  "events": stat["events"], "recordings": len(stat["recordings"]), "subjects": len(stat["subjects"]),
                                  "window_slots": window_counts[split][sensor, field, token]}
                                 for (sensor, field, token), stat in sorted(records.items())],
            }
        dropped = [{"sensor": SENSORS[sensor], "field": motion.FIELDS[field],
                    "token": motion.MOTION_WORDS[token-1], "frames_before_filter": stat["frames"],
                    "events": stat["events"], "recordings": len(stat["recordings"]), "subjects": len(stat["subjects"])}
                   for (sensor, field, token), stat in sorted(support.items())
                   if not accepted[sensor, field, token]]
        write_json(dest/"kinematic_coverage.json", {"gated_by": "gradient_train_only",
                   "excluded_for_low_support": dropped, "coverage": coverage})
    meta = {"tokens": vocabulary, "threshold": thresh.tolist(), "train_sources": sources, "schema": schema}
    if enriched:
        meta["optional_fields"] = [*motion.FIELDS, "sensor_role"]
        meta["first_optional_column"] = WINDOW_TOKENS
        meta["abstention_token_id"] = 0
    write_json(dest/"vocabulary.json", meta)
    read_labels.cache_clear()
    print(f"Created {total} labelled windows across train and validation.")


@lru_cache(maxsize=8)
def read_labels(path):
    with np.load(path.with_suffix(".npz")) as item:
        frame, measured = item["frame"], item["measured"]
    return {row["start"]: row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())}, frame, measured


def sample_labels(path, start, size, step):
    rows, frame, measured = read_labels(path)
    row = rows[start]
    lo, hi = row["frame_slice"]
    local = np.asarray(row["window"], dtype=np.int64)
    return {"global_token": np.asarray(row["global"], dtype=np.int64),
            "static_token": STATIC_TOKEN_IDS[:, None],
            "window_token": np.pad(local, ((0,(size+step-1)//step-len(local)),(0,0),(0,0))),
            "frame_token": np.pad(frame[lo:hi], ((0,size-hi+lo),(0,0),(0,0))).astype(np.int64),
            "label_mask": np.pad(measured[lo:hi], ((0,size-hi+lo),(0,0)))}
