import json
import os

import pytest
import torch

from sembio.config import ROOT, load, paths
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
    terms=model.losses(axis_to_matrix(prediction),truth,signal,target,observed,mask)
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
