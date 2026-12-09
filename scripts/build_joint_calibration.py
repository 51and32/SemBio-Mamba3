"""Derive the project's soft joint limits from documented model ranges."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
from scipy.spatial.transform import Rotation

PROJECT = Path(__file__).resolve().parents[1]
OPENSIM = "https://github.com/opensim-org/opensim-models/blob/master/Models/Rajagopal/Rajagopal2016.osim"
SKEL = "https://github.com/MarilynKeller/SKEL/blob/master/skel/kin_skel.py"
SMPLIFY = "https://github.com/vchoutas/smplify-x/blob/master/smplifyx/prior.py"
KNEE_EXTENSION = "https://doi.org/10.1101/2020.07.02.20144741"
ELBOW_EXTENSION = "https://pmc.ncbi.nlm.nih.gov/articles/PMC11535235/"

# OpenSim anterior/up/right to the template's left/up/anterior orientation.
OPENSIM_TO_SMPL = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]])
IDENTITY = np.eye(3)
HIP = ((-30, 120), (-50, 30), (-40, 40))
SHOULDER = ((-90, 90), (-120, 90), (-90, 90))
NECK = ((-45, 45),) * 3


def orthogonal_basis(primary, reference):
    """Return a right-handed basis with the primary motion axis first."""
    x = primary / np.linalg.norm(primary)
    y = reference - (reference @ x) * x
    y /= np.linalg.norm(y)
    return np.column_stack((x, y, np.cross(x, y)))


def joint_entry(joint, name, basis, lower, upper, source, references):
    return {
        "joint": joint,
        "name": name,
        "basis": basis.tolist(),
        "min_deg": list(lower),
        "max_deg": list(upper),
        "source": source,
        "references": references,
    }


def hinge(joint, name, positive_axis, lower, upper, source, references):
    basis = orthogonal_basis(np.asarray(positive_axis, dtype=float), np.array([0, 0, 1]))
    return joint_entry(joint, name, basis, (lower, -180, -180), (upper, 180, 180),
                       source, references)


def sampled_envelope(basis, axes, intervals, neutral):
    """Project a source-model angle grid into the principal SMPL rotation vector."""
    grid = [np.arange(lo, hi + 1, dtype=float) for lo, hi in intervals]
    angles = np.stack(np.meshgrid(*grid, indexing="ij"), axis=-1).reshape(-1, 3)
    rotations = Rotation.from_rotvec(np.deg2rad(angles[:, 0, None]) * axes[0])
    for index in (1, 2):
        rotations = rotations * Rotation.from_rotvec(np.deg2rad(angles[:, index, None]) * axes[index])
    rotations = rotations * neutral
    components_deg = rotations.as_rotvec(degrees=True) @ basis
    # Outward rounding at 1 degree includes the sampled numerical endpoints.
    lower = np.maximum(-180, np.floor(np.minimum(0, components_deg.min(0)))).astype(int)
    upper = np.minimum(180, np.ceil(np.maximum(0, components_deg.max(0)))).astype(int)
    return lower.tolist(), upper.tolist()


def swing_to_down(direction):
    """Relate the SMPL T-pose humerus to the arm-at-side neutral convention."""
    direction = direction / np.linalg.norm(direction)
    down = np.array([0, -1, 0])
    normal = np.cross(direction, down)
    angle = np.arctan2(np.linalg.norm(normal), direction @ down)
    return Rotation.from_rotvec(normal / np.linalg.norm(normal) * angle)


def build_limits(rest):
    limits = []
    for side, sign, hip, knee, shoulder, elbow in (
        ("left", -1, 1, 4, 16, 18), ("right", 1, 2, 5, 17, 19),
    ):
        opensim_axes = np.array([[0, 0, 1], [sign, 0, 0], [0, sign, 0]])
        axes = opensim_axes @ OPENSIM_TO_SMPL.T
        hip_basis = np.column_stack((axes[0], axes[1], np.cross(axes[0], axes[1])))
        hip_range = sampled_envelope(hip_basis, axes, HIP, Rotation.identity())
        limits.append(joint_entry(
            hip, f"{side}_hip", hip_basis, *hip_range,
            "OpenSim Rajagopal2016 hip coordinate ranges; sample intrinsic rotations "
            "in XML order, map model frames and bound principal rotation-vector components.",
            [OPENSIM],
        ))
        limits.append(hinge(
            knee, f"{side}_knee", [1, 0, 0], -15, 135,
            "SKEL knee flexion limit 135 deg; lower soft threshold -15 deg is an "
            "engineering allowance anchored to the asymptomatic recurvatum cohort's "
            "reported passive hyperextension 12 +/- 3 deg. SMPLify-X X-axis sign and "
            "local SMPL forward kinematics were checked.",
            [SKEL, KNEE_EXTENSION, SMPLIFY],
        ))
        arm_direction = rest[elbow] - rest[shoulder]
        shoulder_basis = np.column_stack((axes[0], axes[1], np.cross(axes[0], axes[1])))
        shoulder_entry = joint_entry(
            shoulder, f"{side}_shoulder", shoulder_basis,
            [bounds[0] for bounds in SHOULDER], [bounds[1] for bounds in SHOULDER],
            "OpenSim Rajagopal2016 acromial intrinsic angle limits in XML order. Map "
            "OpenSim axes to SMPL and remove the fixed shortest swing that puts the "
            "T-pose arm at the side. Scapular motion is represented separately in SMPL.",
            [OPENSIM],
        )
        shoulder_entry["representation"] = "intrinsic_xyz"
        shoulder_entry["reference_rotation"] = swing_to_down(arm_direction).as_matrix().tolist()
        limits.append(shoulder_entry)
        limits.append(hinge(
            elbow, f"{side}_elbow", [0, sign, 0], -10, 150,
            "OpenSim Rajagopal2016 upper flexion 150 deg and healthy elbow imaging cohort "
            "observed extension to -10 deg. SMPLify-X Y-axis flexion is negative on the "
            "left and positive on the right.",
            [OPENSIM, ELBOW_EXTENSION, SMPLIFY],
        ))

    neck_axes = np.array([[1, 0, 0], [0, 0, 1], [0, 1, 0]])
    neck_range = sampled_envelope(IDENTITY, neck_axes, NECK, Rotation.identity())
    limits.append(joint_entry(
        12, "neck", IDENTITY, *neck_range,
        "SKEL head bend, extension and twist ranges sampled at one-degree spacing, "
        "used as a broad proxy on SMPL neck joint 12. Head and neck are distributed "
        "across separate SMPL joints, so this is a single-joint approximation.",
        [SKEL],
    ))
    return sorted(limits, key=lambda entry: entry["joint"])


def add_joint_limits(record):
    rest = np.asarray(record["rest_joints_m"], dtype=float)
    if rest.shape != (24, 3) or not np.isfinite(rest).all():
        raise ValueError("Candidate rest joints must be finite and shaped [24,3]")
    record["joint_limits"] = build_limits(rest)
    record["joint_limit_status"] = (
        "Research soft priors derived from published musculoskeletal-model ranges "
        "and measured extension evidence. Hip and neck use sampled component envelopes. Shoulder uses neutral-adjusted "
        "intrinsic angles. Coupled degrees of freedom are approximated by independent bounds."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path,
                        default=PROJECT / "assets/calibration/dipimu.candidate.json")
    parser.add_argument("--output", type=Path,
                        default=PROJECT / "assets/calibration/dipimu.json")
    args = parser.parse_args()
    raw = args.candidate.read_bytes()
    record = json.loads(raw)
    add_joint_limits(record)
    record["joint_limit_candidate_sha256"] = hashlib.sha256(raw).hexdigest()
    # Create the derived file exclusively so a reference calibration cannot be overwritten.
    payload = json.dumps(record, indent=2, ensure_ascii=False, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
