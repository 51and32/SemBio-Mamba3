import json
import os

import numpy as np
import pytest
import torch

from sembio.calibration import check_mounts
from sembio.config import ROOT, load, paths, sensor_config
from sembio.data import Windows
from sembio.generator import Generator, pack
from sembio.kinematics import Biomechanics
from sembio.rotation import axis_to_matrix


def test_biomechanics_gradients(tmp_path):
    config=load(ROOT/"configs/main.yaml")
    file=tmp_path/"dummy_calibration.json"
    rest=torch.randn(24,3)*0.01
    identity=torch.eye(3)
    file.write_text(json.dumps({"frame":"DIP-IMU SMPL inertial","source":"synthetic unit test",
                                "rest_joints_m":rest.tolist(),"offset_m":torch.zeros(6,3).tolist(),
                                "mount_R":identity.repeat(6,1,1).tolist(),
                                "kinematic_reference":{"orientation_rad":0.2, "acceleration_mps2":1.5},
                                "joint_limits":[{"joint":18,"basis":identity.tolist(),
                                                 "min_deg":[0,0,0],"max_deg":[0,0,0],
                                                 "source":"synthetic unit test"}]}))
    config["paths"]["calibration"]=str(file)
    model=Biomechanics(config,[18,19,4,5,15,0])
    prediction=(torch.randn(2,12,24,3)*0.2).requires_grad_()
    truth=torch.randn_like(prediction)*0.1
    signal=torch.randn(2,12,6,3,requires_grad=True)
    target=axis_to_matrix(torch.randn(2,12,6,3))
    observed=torch.ones(2,6,dtype=torch.bool)
    observed[0,5]=False
    observed[1,3]=False
    mask=torch.arange(12)[None]<torch.tensor([12,10])[:,None]
    diagnostics = {}
    terms=model.losses(axis_to_matrix(prediction),truth,signal,target,observed,mask,diagnostics=diagnostics)
    assert diagnostics["kin_orientation_deg"] > 0 and diagnostics["kin_acc_rmse_mps2"] > 0
    assert float(terms[1].detach()) == pytest.approx(
        (diagnostics["kin_orientation_normalized"]+diagnostics["kin_acc_normalized"])/2)
    assert all(term.isfinite() and term > 0 for term in terms)
    sum(terms).backward()
    assert prediction.grad.isfinite().all() and signal.grad.isfinite().all()


def test_real_window_cpu_debug_forward_and_backward():
    formal=load(os.environ.get("SEMBIO_TEST_CONFIG", ROOT/"configs/main.yaml"))
    if not (paths(formal)["processed"]/"manifest.json").is_file():
        pytest.skip("Real processed DIP-IMU absent")
    data=Windows(formal,"train")[0]
    model=Generator(load(ROOT/"configs/debug.yaml")["model"],[18,19,4,5,15,0],False)
    indices=[7,8,11,12,0,2]
    acc=torch.tensor(data["acc"][None,:12,indices])
    ori=torch.tensor(data["ori"][None,:12,indices])
    observed=torch.tensor([[True,True,True,True,True,False]])
    valid=torch.tensor(data["valid"][None,:12])
    x=pack(acc,ori,observed,torch.zeros(6,3),torch.ones(6,3))
    a,r,*_=model(x,observed,valid)
    assert a.shape==(1,12,6,3) and r.shape==(1,12,6,3,3)
    a[:,:,5].square().mean().backward()
    assert model.acc.weight.grad.isfinite().all()

def test_shoulder_limit_accepts_equivalent_and_singular_angles():
    from sembio.kinematics import intrinsic_xyz_penalty

    lo = torch.tensor([-90., -120., -90.]).deg2rad()
    hi = torch.tensor([90., 90., 90.]).deg2rad()
    valid_angles = ([35., 10., -30.], [70., -105., 55.], [90., -90., 90.])
    invalid_angles = ([0., -140., 0.], [120., 0., 0.], [0., 0., 120.])
    for angles, expected_valid in [(v, True) for v in valid_angles] + [(v, False) for v in invalid_angles]:
        x, y, z = axis_to_matrix(torch.diag(torch.tensor(angles).deg2rad()))
        rotation = (x @ y @ z).requires_grad_()
        penalty = intrinsic_xyz_penalty(rotation, lo, hi)
        assert bool(penalty < 1e-8) == expected_valid
        penalty.backward()
        assert rotation.grad.isfinite().all()



def test_frozen_mount_validation_separates_angle_and_acceleration(tmp_path):
    from sembio.kinematics import acceleration, fk
    config = load(ROOT/"configs/main.yaml")
    spec = sensor_config(config)
    indices, joints = spec["indices"], spec["joints"]
    n, hz = 25, 60
    time = torch.arange(n) / hz
    pose = torch.zeros(n,24,3)
    for i,joint in enumerate(joints[:5], start=1):
        pose[:,joint,0] = torch.sin(time*8+i)
    rotation = axis_to_matrix(pose)
    rest = torch.zeros(24,3)
    offset = torch.tensor([[0.0, 0.15, -0.03]]).repeat(6,1)
    mount = torch.eye(3).expand(6,3,3)
    r, p = fk(rotation, rest)
    ori = torch.eye(3).repeat(n,17,1,1)
    ori[:,indices] = r[:,joints] @ mount
    virtual = p[:,joints]+(r[:,joints] @ offset[..., None]).squeeze(-1)
    acc = torch.zeros(n,17,3)
    acc[2:-2,indices] = acceleration(virtual[None], hz)[0] + torch.tensor([1.,2.,3.])
    measured = torch.ones(n,17,dtype=torch.bool)
    measured[9,indices[0]] = False
    file = tmp_path/"validation.npz"
    row = {"split":"val", "source":"s_08/reference.pkl", "file":file.name, "subject":"s_08"}
    calibration = {"rest_joints_m":rest.tolist(), "mount_R":mount.tolist(),
                   "offset_m":offset.tolist(), "acceleration_scale_to_mps2":1.0}

    def run():
        np.savez(file, pose=pose.numpy(), acc=acc.numpy(), ori=ori.numpy(), measured=measured.numpy())
        return check_mounts(tmp_path, [row], spec, hz, calibration)

    results = run()
    angular = results["orientation"]
    linear = results["relative_acceleration_all_pairs"]
    assert angular["frames"] == n*6-1
    assert angular["mean_deg"] < 1e-5
    assert linear["fitted_offset"]["pairs"] == (n-4)*15-3*5
    assert linear["fitted_offset"]["component_rmse_mps2"] < 1e-5
    assert linear["zero_offset"]["component_rmse_mps2"] > 0.1
    acc[2:-2,indices[1],1] += 2
    changed = run()
    assert changed["orientation"] == angular
    assert changed["relative_acceleration_all_pairs"]["fitted_offset"]["component_rmse_mps2"] > 0.1
