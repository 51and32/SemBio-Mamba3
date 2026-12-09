import numpy as np
from scipy.spatial.transform import Rotation

from sembio import motion_semantics as motion
from sembio.labels import KINEMATIC_VOCAB, VOCAB, encode_kinematics, pose_matrices


def trial(opposite=False):
    angle = np.zeros(160)
    ramp = 65*(1-np.cos(np.linspace(0, np.pi, 42)))/2
    angle[28:70] = ramp
    angle[70:100] = 65
    angle[100:142] = ramp[::-1]
    pose = np.zeros((len(angle), 24, 3))
    imu = np.tile(np.eye(3), (len(angle), 17, 1, 1))
    heading = Rotation.from_euler("z", np.linspace(0, 120, len(angle)), degrees=True).as_matrix()
    for n, hinge in enumerate(motion.HINGES):
        magnitude = 70-angle if opposite and n % 2 else angle
        pose[:, hinge.joint] = np.deg2rad(magnitude[:, None])*np.array(hinge.flexion_axis)
        imu[:, hinge.proximal] = heading
        imu[:, hinge.distal] = heading @ Rotation.from_rotvec(pose[:,hinge.joint]).as_matrix()
    return pose_matrices(pose), imu, np.ones((len(angle),17), dtype=bool)


def test_anatomical_directions_phases_and_bilateral_observations():
    rotations, imu, measured = trial()
    labels = motion.frame_labels(rotations, imu, measured, 60)
    for hinge in motion.HINGES:
        sensor = hinge.distal
        assert labels[46, sensor, 0] == motion.FLEXING
        assert labels[122, sensor, 0] == motion.EXTENDING
        assert labels[46, sensor, 2] == motion.SAME
        assert all((labels[:, sensor, 1] == stage).any()
                   for stage in (motion.ONSET, motion.PROGRESS, motion.SETTLING, motion.HOLD))
    assert not labels[:, [0, 1, 2, 13, 14]].any()

    labels = motion.frame_labels(*trial(opposite=True), 60)
    assert labels[46, 7, 0] == motion.FLEXING
    assert labels[46, 8, 0] == motion.EXTENDING
    assert all(labels[46, [7, 8], 2] == motion.OPPOSITE)


def test_guard_on_repaired_frames_disagreement_and_off_axis_rotation():
    rotations, imu, measured = trial()
    measured[46, 5] = False
    imu[:, 12] = imu[:, 10]
    labels = motion.frame_labels(rotations, imu, measured, 60)
    assert not labels[43:50, 7].any()
    assert not labels[43:50, 8, 2].any()
    assert not labels[:, 12].any()
    assert not labels[:, 11, 2].any()
    x = Rotation.from_euler("x", np.linspace(0, 80, len(rotations)), degrees=True).as_matrix()
    rotations[:, 18] = x
    imu[:, 7] = imu[:, 5] @ x
    assert not motion.frame_labels(rotations, imu, measured, 60)[:, 7].any()


def test_independent_record_support_and_window_rejection():
    labels = motion.frame_labels(*trial(), 60)
    train = [{"file": f"m{i}", "sha256": f"record{i}", "subject": f"person{i}"} for i in range(3)]
    cache = {row["file"]: labels.copy() for row in train}
    # Treat the same recording repeated in multiple intervals as one source.
    repeated = [dict(row, sha256="same", subject="same") for row in train]
    assert not motion.supported_tokens(motion.corpus_support(repeated, cache), 60).any()
    allowed = motion.supported_tokens(motion.corpus_support(train, cache), 60)
    supported = motion.filter_tokens(labels, allowed)
    assert supported[46, 7, 0] == motion.FLEXING
    assert any(supported[:, 7, 1] == motion.ONSET)

    sample = np.zeros((30, 17, 3), dtype=np.uint8)
    sample[:15, 7, 0] = motion.FLEXING
    sample[15:, 7, 0] = motion.EXTENDING
    sample[4:8, 7, 1] = motion.ONSET
    summary = motion.window_labels(sample, 30)
    assert summary[7, 0] == 0
    assert summary[7, 1] == motion.ONSET
    sample[21:25, 7, 1] = motion.SETTLING
    assert motion.window_labels(sample, 30)[7, 1] == 0
    assert not motion.window_labels(sample[:20], 30).any()
    encoded = encode_kinematics(summary)
    assert KINEMATIC_VOCAB[encoded[7,1]] == "joint_motion_onset"
    assert VOCAB[encoded[7,-1]] == "left_elbow"
    assert not encoded[13].any()
