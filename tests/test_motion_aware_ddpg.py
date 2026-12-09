import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sembio.config import ROOT, load
from sembio.ddpg import DDPG, motion_reward, state_size
from sembio.feedback import METRICS, aggregate, feedback_log, recording_totals, window_metrics
from sembio.motion_state import STATES, assignments, calibrate, energies, fit
from sembio.rotation import axis_to_matrix
from sembio.training import Stage


@pytest.fixture
def config():
    config = load(ROOT/"configs/main.yaml")
    config["rl"]["motion_aware"].update(min_windows=1, min_frames=2, min_recordings=1)
    return config


def signal_metrics(a, b, config, measured=None, size=30):
    r = torch.eye(3).expand(len(a), 3, 3)
    if measured is None:
        measured = torch.ones(len(a), dtype=torch.bool)
    values, counts = window_metrics(a, b, r, r, measured, a.new_zeros((len(a), 2)),
                                    size, 60, config["rl"]["motion_aware"])
    return {m: (values[:, i], counts[:, i]) for i, m in enumerate(METRICS)}


def test_identical_constant_signal(config):
    target = torch.full((30, 3), 1.5)
    metrics = signal_metrics(target, target, config)
    for name, (error, support) in metrics.items():
        assert (error == 0).all() and error.isfinite().all()
        assert (support == 0).all() if name == "pcc" else (support > 0).all()


def test_constant_signal_with_false_oscillations(config):
    target = torch.full((30, 3), 1.5)
    wave = 0.2 * torch.cos(torch.arange(30)*torch.pi/2)
    metrics = signal_metrics(target+wave[:, None], target, config)
    assert metrics["rms_amplitude_error"][0].item() > 0
    assert metrics["first_difference_error"][0].item() > 0
    assert metrics["pcc"][1].item() == 0


def test_low_motion_erasure_is_penalized(config):
    target = 2 + 0.005*torch.sin(torch.arange(30)*torch.pi/5)[:, None].expand(-1, 3)
    restored = torch.full_like(target, 2)
    metrics = signal_metrics(restored, target, config)
    for name in ("acc_mae", "trend_error", "first_difference_error", "spectrum_error"):
        assert metrics[name][0].item() > 0 and metrics[name][1].item() > 0
    assert metrics["pcc"][1].item() == 0
    assert signal_metrics(target, target, config)["pcc"][0].item() == pytest.approx(1.)


def test_invalid_frames_near_constant_and_short_windows(config):
    target = torch.ones(35, 3)
    pred = target + 0.00001*torch.randn(35, 3)
    pred[3] = torch.nan
    target[4] = torch.inf
    mask = torch.ones(len(target), dtype=torch.bool)
    mask[7] = False
    metrics = signal_metrics(pred, target, config, mask, size=30)
    assert metrics["acc_mae"][1].tolist() == [27, 5]
    assert metrics["first_difference_error"][1].tolist() == [24, 4]
    assert metrics["pcc"][1].tolist() == [0, 0]
    assert metrics["spectrum_error"][1].tolist() == [0, 0]
    assert all(a.isfinite().all() for a, _ in metrics.values())
    single = signal_metrics(torch.ones(1, 3), torch.ones(1, 3), config)
    assert single["acc_mae"][1].item() == 1 and single["first_difference_error"][1].item() == 0


def motion_example(levels, size=30):
    a = torch.ones(len(levels)*size, 6, 3)
    rate = torch.tensor(levels).repeat_interleave(size)
    axis = torch.zeros(len(a), 6, 3)
    axis[..., 2] = (rate.cumsum(0) / 60)[:, None]
    return a, axis_to_matrix(axis), torch.ones(a.shape[:2], dtype=torch.bool)


def training_calibration(config):
    settings = dict(config["rl"]["motion_aware"]["classification"], window=30, fps=60,
                    min_fit_windows_per_cell=1)
    train = torch.tensor([[0., .005], [.003, .015], [.008, .05], [.02, .14],
                          [.04, .3], [.06, .65], [.1, 1.2], [.15, 2.0]], dtype=torch.double)
    return fit([[(train, torch.ones(len(train), dtype=torch.bool))] for _ in range(6)], settings)


def test_rotation_only_and_failure_information_isolation(config):
    calibration = training_calibration(config)
    a, r, mask = motion_example([0., .15, 3.])
    for failed in range(6):
        energy, valid = energies(a, r, mask, failed, 30, 60, 0.8)
        assert (energy[:, 0] == 0).all()
        assert energy[:, 1].tolist() == pytest.approx([0., .15, 3.], abs=1e-5)
        assert assignments(energy, valid, calibration).argmax(1).tolist() == [0, 1, 2]
        aa, rr, mm = a.clone(), r.clone(), mask.clone()
        aa[:, failed] = torch.nan
        rr[:, failed] = 10000*torch.randn_like(rr[:, failed])
        mm[:, failed] = False
        changed, supported = energies(aa, rr, mm, failed, 30, 60, 0.8)
        torch.testing.assert_close(changed, energy)
        torch.testing.assert_close(supported, valid)


def test_state_switches_with_isolated_spike(config):
    calibration = training_calibration(config)
    levels = [0., 0., .15, .15, 0., .15, 3., 3., 3., .15, .15, 0., 0.]
    features, valid = energies(*motion_example(levels), 0, 30, 60, .8)
    labels = assignments(features, valid, calibration).argmax(1).tolist()
    assert labels == [0, 0, 1, 1, 1, 1, 2, 2, 2, 1, 1, 0, 0]


def test_only_training_windows_fit_thresholds(config, tmp_path):
    config["paths"]["processed"] = str(tmp_path)
    config["rl"]["motion_aware"]["classification"]["min_fit_windows_per_cell"] = 1
    rows = [{"file": f"{split}.npz", "split": split, "sha256": split, "subject": split}
            for split in ("train", "val", "feedback", "test")]

    def store(split, levels):
        a, r, mask = motion_example(levels)
        np.savez(tmp_path/f"{split}.npz", acc=a.numpy(), ori=r.numpy(), measured=mask.numpy(),
                 pose=np.zeros((len(a), 24, 3), dtype=np.float32))

    store("train", [0., .01, .02, .1, .15, .25, .5, 1., 2., 3.])
    store("val", [.01, .2, 3.])
    store("feedback", [.01, .2, 3.])
    manifest = {"sensor_indices": list(range(6)), "sequences": rows}
    first = calibrate(config, manifest)
    store("val", [.001, .001, .001])
    store("feedback", [6., 6., 6.])
    second = calibrate(config, manifest)
    assert first["thresholds"] == second["thresholds"]
    assert first["scales"] == second["scales"]
    assert first["training_sources"] == [{"file": "train.npz", "subject": "train", "sha256": "train"}]
    assert first["val_coverage"] != second["val_coverage"]
    assert first["feedback_coverage"] != second["feedback_coverage"]


def mock_feedback():
    shape = (6, len(STATES), len(METRICS))
    return {
        "metrics": torch.ones(5), "metrics_valid": torch.ones(5, dtype=torch.bool),
        "positions": torch.ones(6, 2), "positions_valid": torch.ones(6, 2, dtype=torch.bool),
        "losses": torch.ones(6),
        "state_metrics": torch.ones(shape), "state_valid": torch.ones(shape, dtype=torch.bool),
        "state_shares": torch.full(shape[:2], 1/3),
        "state_frames": torch.full(shape, 100.), "state_windows": torch.full(shape, 10.),
    }


def test_worst_state_regression_is_penalized(config):
    reference, after = mock_feedback(), mock_feedback()
    after["state_metrics"] *= 0.5
    after["state_metrics"][:, 1] = 1.4
    weights = torch.ones(6)
    result, info = motion_reward(reference, after, reference, weights, weights, config["rl"])
    assert info["improvement"] > 0 and info["state_improvement"]["low_motion"] < 0
    assert info["worst_state_degradation"] > 0 and result < 0
    after["state_metrics"][:, 1] = 0.5
    after["state_metrics"][2] = 1.5
    result, info = motion_reward(reference, after, reference, weights, weights*1.1, config["rl"])
    assert info["worst_position_degradation"] > 0 and info["weight_smooth_penalty"] > 0 and result <= 0


def test_insufficient_state_support_is_explicit(config):
    reference, after = mock_feedback(), mock_feedback()
    after["state_metrics"] *= 0.5
    after["state_valid"][:, 1] = False
    weights = torch.ones(6)
    with pytest.raises(ValueError, match="low_motion"):
        motion_reward(reference, after, reference, weights, weights, config["rl"])
    config["rl"]["motion_aware"]["insufficient_support"] = "skip"
    result, info = motion_reward(reference, after, reference, weights, weights, config["rl"])
    assert result <= 0 and info["state_improvement"]["low_motion"] is None
    after["state_valid"][:] = False
    assert motion_reward(reference, after, reference, weights, weights, config["rl"])[0] is None


def test_state_action_dimensions_and_schema_replay(tmp_path, config):
    device = torch.device("cpu")
    stage = Stage.__new__(Stage)
    stage.cfg, stage.weights = config, torch.ones(6)
    mock = stage.feedback_reference = mock_feedback()
    state = stage.state(mock, mock, stage.weights, 0.)
    size = state_size(config["rl"])
    actor = DDPG(config["rl"], device)
    action = actor.act(state)
    assert state.shape == (size,) and size > 36
    assert action.shape == (6,)
    assert actor.actor[0].in_features == size and actor.critic[0].in_features == size+6
    assert actor.critic(torch.cat((state, action))).shape == (1,)
    actor.observe(state, action, torch.tensor(.2), state, False)
    path = tmp_path/"agent.pt"
    torch.save(actor.state_dict(), path)
    checkpoint = torch.load(path, weights_only=True)
    restored = DDPG(config["rl"], device)
    restored.load_state_dict(checkpoint)
    assert len(restored.replay) == 1
    torch.testing.assert_close(restored.replay[0][0], state)
    with pytest.raises(ValueError, match="Incompatible DDPG checkpoint"):
        restored.load_state_dict({k: v for k, v in checkpoint.items() if k != "schema"})


def test_macro_average_uses_recordings_equally(config):
    membership = torch.tensor([[1., 0., 0.]])
    a = recording_totals(torch.ones(1, len(METRICS)), torch.ones(1, len(METRICS)), membership)
    b = recording_totals(3*torch.ones(100, len(METRICS)), torch.ones(100, len(METRICS)),
                         membership.expand(100, -1))
    result = aggregate({(source, failed): row for failed in range(6) for source, row in enumerate((a, b))},
                       torch.ones(6), config["rl"]["motion_aware"])
    torch.testing.assert_close(result["state_metrics"][:, 0], torch.full((6, len(METRICS)), 2.))


def test_feedback_runs_all_six_positions_with_signal_and_pose(tmp_path, monkeypatch, config):
    a, r, mask = motion_example([0., 0., .15, .15, 3., 3.])
    np.savez(tmp_path/"sample.npz", acc=a.numpy(), ori=r.numpy(), measured=mask.numpy(),
             pose=np.zeros((len(a), 24, 3), dtype=np.float32))
    config["paths"]["processed"] = str(tmp_path)
    stage = Stage.__new__(Stage)
    stage.cfg = config
    stage.model = torch.nn.ModuleDict({"generator": torch.nn.Identity()})
    stage.motion_calibration = training_calibration(config)
    stage.feedback_rows = [{"split": "feedback", "file": "sample.npz", "sha256": "test_sample"}]
    stage.biomech = None
    called = []

    def reconstruct(model, acc, ori, failed, on_windows):
        called.append(failed)
        acc = acc.clone()
        acc[:, failed] += failed+1.
        observed = torch.arange(6)[None] != failed
        on_windows([(0, len(acc))], (), None, observed, torch.ones(1, len(acc), dtype=torch.bool))
        return acc, ori

    def pose_predict(acc, ori):
        axis = torch.zeros(len(acc), 24, 3)
        axis[:, 1, 0] = (acc[0].max() - 1.)/10.
        return axis_to_matrix(axis)

    monkeypatch.setattr("sembio.training.reconstruction", lambda *args, **kwargs: (torch.ones(6), None))
    stage.ex = SimpleNamespace(indices=list(range(6)), device=torch.device("cpu"),
                               mean=torch.zeros(6, 3), std=torch.ones(6, 3), reconstruct=reconstruct)
    stage.pose = SimpleNamespace(predict=pose_predict, rest=torch.arange(72).reshape(24, 3).float()/100)
    logged = feedback_log(stage.feedback())
    assert called == list(range(6))
    json.dumps(logged, allow_nan=False)
    for failed, position in enumerate(logged["by_failure"]):
        for state in STATES:
            metrics = position[state]["metrics"]
            assert metrics["acc_mae"]["value"] == pytest.approx(failed+1)
            assert metrics["pose_rotation_error"]["value"] == pytest.approx((failed+1)/230.)
            assert metrics["pose_position_error"]["value"] > 0
            assert metrics["pcc"]["value"] is None
