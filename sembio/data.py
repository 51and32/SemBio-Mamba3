"""DIP-IMU ingestion, split provenance and window indexing."""
import hashlib
import json
import pickle
import random
from pathlib import Path

import numpy as np

from .config import paths, semantic_dir, sensor_config, write_json


def discover(root):
    files = sorted(p for p in root.rglob("*.pkl") if p.parent.name.startswith("s_"))
    if not files:
        raise FileNotFoundError(f"No subject pickle files below {root}. See docs/DATA_PROTOCOL.md")
    keys = [(p.parent.name, p.name) for p in files]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate subject/sequence across extracted directories")
    return files


def read_raw(path):
    # Python pickle can execute code. This entry point is for the verified official archive only.
    with path.open("rb") as stream:
        row = pickle.load(stream, encoding="latin1")
    acc = np.asarray(row["imu_acc"], dtype=np.float32)
    ori = np.asarray(row["imu_ori"], dtype=np.float32)
    pose = np.asarray(row["gt"], dtype=np.float32)
    n = len(acc)
    if not n or acc.shape != (n, 17, 3) or ori.shape != (n, 17, 3, 3):
        raise ValueError(f"{path}: unexpected IMU shapes {acc.shape}, {ori.shape}")
    if pose.shape not in [(n, 72), (n, 24, 3)]:
        raise ValueError(f"{path}: unexpected or misaligned gt shape {pose.shape}")
    return row, acc, ori, pose.reshape(n, 24, 3)


def legal(r):
    with np.errstate(invalid="ignore", over="ignore"):
        return (np.isfinite(r).all(axis=(-2, -1))
                & (np.max(np.abs(r.swapaxes(-1, -2) @ r - np.eye(3)), axis=(-1, -2)) < 0.02)
                & (np.abs(np.linalg.det(r) - 1) < 0.02))


def audit(config):
    loc = paths(config)
    rows = []
    for path in discover(loc["raw"]):
        raw, acc, ori, pose = read_raw(path)
        rows.append({"file": path.relative_to(loc["raw"]).as_posix(), "subject": path.parent.name,
                     "frames": len(acc), "keys": sorted(map(str, raw)),
                     "shapes": [list(x.shape) for x in (acc, ori, pose)],
                     "nonfinite": {name: {"nan": int(np.isnan(x).sum()), "inf": int(np.isinf(x).sum())}
                                   for name, x in zip(("acc", "ori", "gt"), (acc, ori, pose))},
                     "orientation_invalid_by_sensor": (~legal(ori)).sum(axis=0).tolist(),
                     "reported_rate": {k: str(raw[k]) for k in ("fps", "sampling_rate") if k in raw}})
    report = {"subjects": sorted({r["subject"] for r in rows}), "sequences": len(rows),
              "frames": sum(r["frames"] for r in rows), "files": rows,
              "archive_text_files": [p.relative_to(loc["raw"]).as_posix() for p in loc["raw"].rglob("*.txt")],
              "configured_fps": config["data"]["fps"],
              "requires_metadata_review": ["sensor placement", "units", "gravity", "coordinates", "clock alignment"]}
    write_json(loc["run"] / "dataset_audit.json", report)
    summary = "\n".join(f"{r['file']}  {r['frames']} frames  {r['nonfinite']}" for r in rows)
    (loc["run"] / "dataset_audit.txt").write_text(summary + "\n", encoding="utf-8")
    print(f"{report['sequences']} sequences; {report['frames']} frames; {len(report['subjects'])} subjects")


def split_files(root, data):
    groups = {kind: set(data[kind]) for kind in ("train", "val", "test")}
    if sum(map(len, groups.values())) != len(set.union(*groups.values())):
        raise ValueError("Subject split overlaps")
    files = discover(root)
    actual = {p.parent.name for p in files}
    if actual != set.union(*groups.values()):
        raise ValueError(f"Configured subject set differs from archive: {sorted(actual)}")
    result = {p: kind for p in files for kind, subjects in groups.items() if p.parent.name in subjects}
    return result


def reserve_feedback(splits, retained, fraction, seed):
    if not 0 < fraction < 1:
        raise ValueError("feedback_fraction must be between zero and one")
    rng = random.Random(seed)
    for subject in sorted({p.parent.name for p in retained if splits[p] == "train"}):
        candidates = [p for p in sorted(retained) if splits[p] == "train" and p.parent.name == subject]
        rng.shuffle(candidates)
        count = min(len(candidates) - 1, max(1, round(len(candidates) * fraction)))
        splits.update(dict.fromkeys(candidates[:count], "feedback"))
    return splits


def valid_intervals(valid, min_frames):
    edges = np.flatnonzero(np.diff(np.r_[False, valid, False])).reshape(-1, 2)
    return [(int(lo), int(hi)) for lo, hi in edges if hi - lo >= min_frames]


def repair(array, valid, max_gap):
    time = np.arange(len(array))
    for node in range(valid.shape[1]):
        good = time[valid[:, node]]
        if not len(good):
            continue
        idx = np.searchsorted(good, time)
        left, right = good[(idx - 1).clip(0)], good[idx.clip(max=len(good) - 1)]
        nearest = np.where(time - left <= right - time, left, right)
        # Reject long outages even when the edge of the outage is near a valid sample.
        bad = ~valid[:, node]
        edges = np.flatnonzero(np.diff(np.r_[False, bad, False]))
        for start, stop in edges.reshape(-1, 2):
            if stop - start <= max_gap:
                array[start:stop, node] = array[nearest[start:stop], node]
    return array


def preprocess(config):
    loc, data = paths(config), config["data"]
    splits = split_files(loc["raw"], data)
    dest = loc["processed"]
    manifest = dest / "manifest.json"
    if manifest.exists():
        raise FileExistsError(f"{manifest} exists. Use a new processed path to rebuild.")
    dest.mkdir(parents=True, exist_ok=True)
    entries, rejected, seen, retained = [], [], {}, {}
    policy = data.get("long_gap_policy", "reject")
    minimum = data.get("min_segment_frames", 1)
    if policy not in {"reject", "segment"} or minimum < 1:
        raise ValueError("Expected a long-gap policy of reject or segment and a positive minimum")
    for path, split in splits.items():
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        key = path.relative_to(loc["raw"]).as_posix()
        if digest in seen:
            raise ValueError(f"Identical sequences: {key} and {seen[digest]}")
        seen[digest] = key
        raw, acc, ori, pose = read_raw(path)
        for field in ("sampling_rate", "fps"):
            if field in raw and float(raw[field]) != data["fps"]:
                raise ValueError(f"Sampling rate mismatch in {path}")
        trim = data["trim"]
        selection = slice(trim, -trim if trim else None)
        acc, ori, pose = (x[selection].copy() for x in (acc, ori, pose))
        before_acc, before_ori = np.isfinite(acc).all(-1), legal(ori)
        measured = before_acc & before_ori
        repair(acc, before_acc, data["max_gap"])
        repair(ori, before_ori, data["max_gap"])
        usable = (np.isfinite(acc).all(axis=(1, 2)) & legal(ori).all(1)
                  & np.isfinite(pose).all(axis=(1, 2)))
        spans = valid_intervals(usable, minimum) if policy == "segment" or usable.all() else []
        if not spans:
            rejected.append({"file": key, "split": split, "sha256": digest,
                             "reason": "no qualifying valid interval", "cropped_frames": len(acc)})
            continue
        rows = []
        for lo, hi in spans:
            name = f"{path.parent.name}_{path.stem}"
            if (lo, hi) != (0, len(acc)):
                name += f"_{lo + trim:06d}-{hi + trim:06d}"
            name += ".npz"
            np.savez(dest / name, acc=acc[lo:hi], ori=ori[lo:hi], pose=pose[lo:hi],
                     measured=measured[lo:hi])
            rows.append({"file": name, "source": key, "sha256": digest,
                         "subject": path.parent.name, "frames": hi - lo,
                         "start_frame": lo + trim, "stop_frame": hi + trim,
                         "cropped_frames": len(acc), "protocol": path.stem.split("_")[0]})
        retained[path] = rows

    reserve_feedback(splits, retained, data["feedback_fraction"], config["train"]["seed"])
    sums, squares, count = np.zeros((17, 3)), np.zeros((17, 3)), np.zeros((17, 1))
    for path, rows in retained.items():
        for row in rows:
            row["split"] = splits[path]
            entries.append(row)
            if row["split"] == "train":
                with np.load(dest / row["file"]) as item:
                    acc = item["acc"].astype(np.float64)
                    measured = item["measured"][..., None]
                    sums += (acc * measured).sum(0)
                    squares += (np.square(acc) * measured).sum(0)
                    count += measured.sum(0)
    for split in ("train", "feedback", "val", "test"):
        if not any(e["split"] == split for e in entries):
            raise ValueError(f"No qualifying recordings in {split}")
    if not count.all():
        raise ValueError("Every sensor needs measured training frames for normalization")
    mean = sums / count
    std = np.sqrt(np.maximum(squares / count - mean ** 2, 1e-6))
    write_json(manifest, {"schema": 2, "sequences": entries, "rejected": rejected, "data": data,
                          "sensor_indices": sensor_config(config)["indices"],
                          "normalization_counts": count[:, 0].astype(int).tolist(),
                          "mean": mean.tolist(), "std": std.tolist()})
    print(f"Prepared {len(entries)} intervals from {len(retained)} records, "
          f"rejected {len(rejected)} records. Manifest: {manifest}")


def load_manifest(config):
    path = paths(config)["processed"] / "manifest.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    # These fields document the archived values. Preprocessing copies them without conversion.
    calibration_metadata = {"acceleration_unit", "acceleration_scale_to_mps2", "calibration_source",
                            "acceleration_gravity", "acceleration_frame"}
    saved = {k: v for k, v in result["data"].items() if k not in calibration_metadata}
    configured = {k: v for k, v in config["data"].items() if k not in calibration_metadata}
    if saved != configured or result["sensor_indices"] != sensor_config(config)["indices"]:
        raise ValueError("Dataset manifest and configuration differ")
    intervals = {}
    names = set()
    for row in result["sequences"]:
        expected = "train" if row["split"] == "feedback" else row["split"]
        if expected not in ("train", "val", "test") or row["subject"] not in config["data"][expected]:
            raise ValueError("Dataset manifest contains an invalid subject split")
        if row["file"] in names or Path(row["file"]).name != row["file"] or row["frames"] < 1:
            raise ValueError("Dataset manifest contains a duplicate or invalid interval")
        names.add(row["file"])
        identity = (row["source"], row["split"])
        stored_identity, spans = intervals.setdefault(row["sha256"], (identity, []))
        if stored_identity != identity:
            raise ValueError("A recording occurs in multiple source or split groups")
        first = row["start_frame"]
        spans.append((first, first + row["frames"]))
    for _, spans in intervals.values():
        spans.sort()
        if any(left[1] > right[0] for left, right in zip(spans, spans[1:])):
            raise ValueError("Manifest intervals overlap within a recording")
    return result


def windows(n, size, stride):
    if not 0 < stride <= size or not n:
        raise ValueError("Require a nonempty sequence and 0 < stride <= window")
    for start in range(0, n, stride):
        stop = min(n, start + size)
        yield start, stop
        if stop == n:
            break


class Windows:
    def __init__(self, config, split, semantics=False):
        self.root = paths(config)["processed"]
        self.data = config["data"]
        self.manifest = load_manifest(config)
        self.samples = [(row, start, stop)
                        for row in self.manifest["sequences"] if row["split"] == split
                        for start, stop in windows(row["frames"], self.data["window"], self.data["stride"])]
        if not self.samples:
            raise ValueError(f"Empty split: {split}")
        self.labels = semantic_dir(config) if semantics else None
        if self.labels is not None:
            from .labels import semantic_schema
            meta = self.labels/"vocabulary.json"
            if not meta.is_file():
                raise FileNotFoundError(f"Run build_semantic_dataset.py first: {meta}")
            expected, vocabulary, _ = semantic_schema(config["model"])
            declared = json.loads(meta.read_text(encoding="utf-8"))
            if declared.get("schema") != expected or tuple(declared.get("tokens", ())) != vocabulary:
                raise ValueError(f"Semantic vocabulary does not match the configured encoder: {self.labels}")
            sources = sorted({r["sha256"] for r in self.manifest["sequences"] if r["split"] == "train"})
            if declared.get("train_sources") != sources:
                raise ValueError("Semantic thresholds and labels must come from the current gradient training split")
        self.cache = {}

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, item):
        row, start, stop = self.samples[item]
        name = row["file"]
        if name not in self.cache:
            with np.load(self.root / name) as raw:
                self.cache[name] = {key: raw[key] for key in raw.files}
        size = self.data["window"]
        length = stop - start
        sample = {key: np.pad(array[start:stop], [(0, size-length)] + [(0, 0)]*(array.ndim-1))
                  for key, array in self.cache[name].items()}
        sample["valid"] = np.arange(size) < length
        if self.labels is not None:
            from .labels import sample_labels
            path = self.labels / Path(name).with_suffix(".jsonl")
            if not path.exists():
                raise FileNotFoundError(f"Run build_semantic_dataset.py first: {path}")
            sample.update(sample_labels(path, start, size, self.data["semantic_window"]))
        return sample
