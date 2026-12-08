"""DIP-IMU ingestion, split provenance and window indexing."""
import hashlib
import json
import pickle
import random
from pathlib import Path

import numpy as np

from .config import paths, sensor_config, write_json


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


def split_files(root, data, seed):
    groups = {kind: set(data[kind]) for kind in ("train", "val", "test")}
    if sum(map(len, groups.values())) != len(set.union(*groups.values())):
        raise ValueError("Subject split overlaps")
    files = discover(root)
    actual = {p.parent.name for p in files}
    if actual != set.union(*groups.values()):
        raise ValueError(f"Configured subject set differs from archive: {sorted(actual)}")
    result = {p: kind for p in files for kind, subjects in groups.items() if p.parent.name in subjects}
    # Select feedback sequences within each training subject before any windows exist.
    rng = random.Random(seed)
    for subject in sorted(groups["train"]):
        candidates = [p for p, kind in result.items() if kind == "train" and p.parent.name == subject]
        rng.shuffle(candidates)
        count = min(len(candidates) - 1, max(1, round(len(candidates) * data["feedback_fraction"])))
        for p in candidates[:count]:
            result[p] = "feedback"
    if "feedback" not in result.values():
        raise ValueError("Feedback requires multiple recordings in at least one training subject")
    return result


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
    splits = split_files(loc["raw"], data, config["train"]["seed"])
    dest = loc["processed"]
    manifest = dest / "manifest.json"
    if manifest.exists():
        raise FileExistsError(f"{manifest} exists. Use a new processed path to rebuild.")
    dest.mkdir(parents=True, exist_ok=True)
    entries, rejected, seen, sums, squares, count = [], [], {}, np.zeros((17, 3)), np.zeros((17, 3)), 0
    for path, split in splits.items():
        raw, acc, ori, pose = read_raw(path)
        for field in ("sampling_rate", "fps"):
            if field in raw and float(raw[field]) != data["fps"]:
                raise ValueError(f"Sampling rate mismatch in {path}")
        key = path.relative_to(loc["raw"]).as_posix()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            raise ValueError(f"Identical sequences: {key} and {seen[digest]}")
        seen[digest] = key
        trim = data["trim"]
        selection = slice(trim, -trim if trim else None)
        acc, ori, pose = (x[selection].copy() for x in (acc, ori, pose))
        before_acc, before_ori = np.isfinite(acc).all(-1), legal(ori)
        repair(acc, before_acc, data["max_gap"])
        repair(ori, before_ori, data["max_gap"])
        if not len(acc) or not (np.isfinite(acc).all() and legal(ori).all() and np.isfinite(pose).all()):
            rejected.append({"file": key, "split": split, "reason": "unresolved invalid frames or empty crop"})
            continue
        name = f"{path.parent.name}_{path.stem}.npz"
        np.savez(dest / name, acc=acc, ori=ori, pose=pose, measured=before_acc & before_ori)
        entries.append({"file": name, "source": key, "sha256": digest, "split": split,
                        "subject": path.parent.name, "frames": len(acc), "start_frame": trim})
        if split == "train":
            sums += acc.sum(0, dtype=np.float64)
            squares += np.square(acc.astype(np.float64)).sum(0)
            count += len(acc)
    for split in splits.values():
        if not any(e["split"] == split for e in entries):
            raise ValueError(f"All sequences rejected in {split}")
    mean = sums / count
    std = np.sqrt(np.maximum(squares / count - mean ** 2, 1e-6))
    write_json(manifest, {"sequences": entries, "rejected": rejected, "data": data,
                          "sensor_indices": sensor_config(config)["indices"],
                          "mean": mean.tolist(), "std": std.tolist()})
    print(f"Prepared {len(entries)} sequences, rejected {len(rejected)}. Manifest: {manifest}")


def load_manifest(config):
    path = paths(config)["processed"] / "manifest.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    if result["data"] != config["data"] or result["sensor_indices"] != sensor_config(config)["indices"]:
        raise ValueError("Dataset manifest and configuration differ")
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
        self.semantics = semantics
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
        if self.semantics:
            from .labels import sample_labels
            path = self.root / "semantic" / Path(name).with_suffix(".jsonl")
            if not path.exists():
                raise FileNotFoundError(f"Run build_semantic_dataset.py first: {path}")
            sample.update(sample_labels(path, start, size, self.data["semantic_window"]))
        return sample
