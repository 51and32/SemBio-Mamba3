import json
import pickle
from collections import Counter, defaultdict

import numpy as np
import torch

from sembio.config import ROOT, load, sensor_config
from sembio.data import load_manifest, preprocess
from sembio.labels import build
from sembio.losses import reconstruction
from sembio.predict import Experiment, from_bundle
from sembio.semantic import SignalEncoder


def test_recording_split_gap_handling_and_measured_statistics(tmp_path):
    cfg = load(ROOT/"configs/debug.yaml")
    cfg["paths"].update(raw=str(tmp_path/"raw"), processed=str(tmp_path/"processed"))
    cfg["data"].update(train=["s_01"], val=["s_02"], test=["s_03"], max_gap=1,
                       fps=8, min_segment_frames=4, window=8, stride=4)
    for i, (subject, filename) in enumerate((
            ("s_01", "01"), ("s_01", "02"), ("s_01", "03"), ("s_02", "01"), ("s_03", "01"))):
        acc = np.full((24,17,3), i+1, dtype=np.float32)
        acc[10:14, 0] = np.nan
        acc[4, 0] = np.nan
        ori = np.broadcast_to(np.eye(3, dtype=np.float32), (24,17,3,3))
        raw = {"imu_acc":acc, "imu_ori":ori, "gt":np.zeros((24,72), dtype=np.float32)}
        path = tmp_path/"raw"/subject/f"{filename}.pkl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(raw))
    preprocess(cfg)
    manifest = load_manifest(cfg)
    splits = defaultdict(set)
    train_values = []
    for row in manifest["sequences"]:
        splits[row["source"]].add(row["split"])
        assert (row["start_frame"], row["stop_frame"]) in {(0, 10), (14, 24)}
        with np.load(tmp_path/"processed"/row["file"]) as item:
            if row["start_frame"] == 0:
                assert not item["measured"][4, 0] and np.isfinite(item["acc"]).all()
            if row["split"] == "train":
                train_values.extend(item["acc"][item["measured"][:,0],0,0])
    assert all(len(split) == 1 for split in splits.values())
    assert Counter(next(iter(group)) for group in splits.values()) == {
        "train":2, "feedback":1, "val":1, "test":1,
    }
    assert manifest["normalization_counts"][0] == len(train_values)
    assert manifest["mean"][0][0] == np.mean(train_values)
    build(cfg)
    modes = defaultdict(set)
    for file in (tmp_path/"processed/semantic").glob("*.jsonl"):
        for line in file.read_text().splitlines():
            label = json.loads(line)
            modes[label["sequence_id"]].add(tuple(label["global"]))
    assert len(modes) == 3
    assert all(len(variants) == 1 for variants in modes.values())


def test_coordination_uses_observed_streams():
    torch.manual_seed(42)
    a = torch.randn(1, 16, 6, 3)
    ori = torch.eye(3).expand(1,16,6,3,3)
    visible = torch.tensor([[True,True,True,True,True,False]])
    batch = {"acc":a, "ori":ori, "valid":torch.ones(1,16,dtype=torch.bool),
             "measured":torch.ones(1,16,6,dtype=torch.bool)}
    different = a.clone()
    different[:, :, :5] *= -1
    mean, std = torch.zeros(6,3), torch.ones(6,3)
    loss_a, _ = reconstruction((a,ori,None,None), batch, visible, mean, std, coord=True)
    loss_b, _ = reconstruction((different,ori,None,None), batch, visible, mean, std, coord=True)
    torch.testing.assert_close(loss_a, loss_b)
    torch.testing.assert_close(loss_b[5], torch.zeros(()), atol=1e-6, rtol=0)


def test_standalone_full_bundle_retains_all_observed_streams(tmp_path):
    cfg = load(ROOT/"configs/debug.yaml")
    cfg["paths"].update(run=str(tmp_path/"debug"), processed=str(tmp_path/"absent"))
    cfg["runtime"]["inference_windows"] = 2
    stats = {"sensors":sensor_config(cfg), "mean":torch.zeros(17,3), "std":torch.ones(17,3)}
    ex = Experiment(cfg, torch.device("cpu"), deployment=stats)
    ex.student = SignalEncoder(6,cfg["model"],ex.step).eval()
    bundle = tmp_path/"generator.inference.pt"
    torch.save(ex.deployment(ex.build_generator(True)), bundle)
    deployed, generator = from_bundle(bundle)
    a = torch.randn(21,6,3,device=deployed.device,dtype=torch.float64)
    r = torch.eye(3,device=deployed.device,dtype=torch.float64).repeat(21,6,1,1)
    for failed in range(6):
        masked_a, masked_r = a.clone(), r.clone()
        masked_a[:,failed], masked_r[:,failed] = torch.nan, torch.nan
        pa, pr = deployed.reconstruct(generator, masked_a, masked_r, failed)
        observed = [i for i in range(6) if i != failed]
        assert torch.equal(pa[:,observed], a[:,observed])
        assert torch.equal(pr[:,observed], r[:,observed])
        assert pa.isfinite().all() and pr.isfinite().all()
        assert pr.dtype == pa.dtype == torch.float64
