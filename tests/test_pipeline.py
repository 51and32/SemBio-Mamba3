import os
from copy import deepcopy
from collections import defaultdict

import numpy as np
import pytest
import torch

from sembio.config import ROOT, load, paths, semantic_dir, sensor_config
from sembio.data import discover, load_manifest, read_raw, windows, Windows
from sembio.ddpg import DDPG, reward
from sembio.evaluation import signal_metrics
from sembio.generator import Generator, pack, restore
from sembio.kinematics import acceleration, fk
from sembio.losses import correlations, reconstruction
from sembio.predict import Experiment
from sembio.rotation import axis_to_matrix, from_6d, geodesic, matrix_to_axis, quat_to_matrix, matrix_to_quat, to_6d
from sembio.semantic import SignalEncoder
from sembio.temporal import Bidirectional


@pytest.fixture
def config():
    return load(ROOT/"configs/debug.yaml")


@pytest.fixture
def batch():
    torch.manual_seed(42)
    b,t=2,13
    return {"acc": torch.randn(b,t,6,3), "ori": axis_to_matrix(torch.randn(b,t,6,3)),
            "pose": torch.randn(b,t,24,3)*0.2, "valid":torch.arange(t)[None]<torch.tensor([13,7])[:,None],
            "measured":torch.ones(b,t,6,dtype=torch.bool)}


def test_real_archive_and_splits():
    c=load(os.environ.get("SEMBIO_TEST_CONFIG", ROOT/"configs/main.yaml"))
    if not paths(c)["raw"].exists():
        pytest.skip("Official DIP-IMU absent")
    files=discover(paths(c)["raw"])
    _,acc,ori,pose=read_raw(files[0])
    assert acc.shape[1:]==(17,3)
    assert ori.shape[1:]==(17,3,3)
    assert pose.shape[1:]==(24,3)
    assert sensor_config(c)["indices"]==[7,8,11,12,0,2]
    if not (paths(c)["processed"]/"manifest.json").is_file():
        pytest.skip("Processed DIP-IMU absent")
    manifest=load_manifest(c)
    sets=defaultdict(set)
    recordings={}
    segment_names=set()
    for row in manifest["sequences"]:
        assert row["file"] not in segment_names
        segment_names.add(row["file"])
        assert recordings.setdefault(row["sha256"], (row["source"], row["split"])) == (row["source"], row["split"])
        sets[row["split"]].add(row["subject"])
    assert sets["train"].isdisjoint(sets["val"]|sets["test"])
    assert sets["feedback"] <= set(c["data"]["train"])
    assert sets["test"].isdisjoint(sets["val"])
    assert len(files)==len(recordings)+len(manifest["rejected"])


def test_semantic_alignment_and_feedback_exclusion():
    c=load(os.environ.get("SEMBIO_TEST_CONFIG", ROOT/"configs/main.yaml"))
    if not semantic_dir(c).is_dir():
        pytest.skip("Real derived semantics absent")
    dataset=Windows(c,"train",semantics=True)
    for i in (0,len(dataset)-1):
        row,start,stop=dataset.samples[i]
        item=dataset[i]
        assert row["split"]=="train"
        assert item["valid"].sum()==stop-start
        enriched = c["model"].get("use_directional_semantics", False)
        assert item["frame_token"].shape == (240, 17, 12 if enriched else 7)
        assert item["window_token"].shape == (8, 17, 12 if enriched else 8)
        assert not item["label_mask"][stop-start:].any()
    feedback={row["file"] for row,_,_ in Windows(c,"feedback").samples}
    assert not feedback & {row["file"] for row,_,_ in dataset.samples}


def test_so3_roundtrips():
    v=torch.randn(32,3)
    r=axis_to_matrix(v)
    for x in (from_6d(to_6d(r)),quat_to_matrix(matrix_to_quat(r)),axis_to_matrix(matrix_to_axis(r))):
        torch.testing.assert_close(x,r,atol=2e-6,rtol=2e-6)
    r0=from_6d(torch.zeros(5,6))
    torch.testing.assert_close(torch.linalg.det(r0),torch.ones(5))
    torch.testing.assert_close(geodesic(torch.eye(3),axis_to_matrix(torch.tensor([torch.pi,0,0]))),
                               torch.tensor(torch.pi))


def test_missing_pelvis_and_padding_and_graph(config,batch):
    m=config["model"]
    model=Generator(m,[18,19,4,5,15,0],True).eval()
    student=SignalEncoder(6,m,4).eval()
    observed=torch.ones(2,6,dtype=torch.bool)
    observed[:,5]=False
    mean,std=torch.zeros(6,3),torch.ones(6,3)
    x=pack(batch["acc"],batch["ori"],observed,mean,std)
    changed=deepcopy(batch)
    changed["acc"][:,:,5]=torch.nan
    changed["ori"][:,:,5]=torch.nan
    changed["acc"][1,7:]=999
    y=pack(changed["acc"],changed["ori"],observed,mean,std)
    assert not torch.isnan(y).any() and observed.sum(1).tolist()==[5,5]
    assert torch.equal(x[batch["valid"]],y[batch["valid"]])
    outputs=[]
    for values in (x,y):
        s=student(values,observed,batch["valid"])
        s["static"]=s["static"][0]
        s["window_aligned"]=s["window"][:,torch.arange(13)//4]
        outputs.append(model(values,observed,batch["valid"],s))
    for left,right in zip(outputs[0][:3],outputs[1][:3]):
        torch.testing.assert_close(left[batch["valid"]],right[batch["valid"]])
    a,r=restore(outputs[0],changed["acc"],changed["ori"],observed,mean,std)
    assert torch.equal(a[:,:,:5],changed["acc"][:,:,:5])
    assert torch.equal(r[:,:,:5],changed["ori"][:,:,:5])
    adj=outputs[0][-1]
    assert (adj[...,5]==0).all()
    torch.testing.assert_close(adj.sum(-1),torch.ones_like(adj[...,0]))
    terms,_=reconstruction(outputs[0],batch,observed,mean,std,coord=True)
    terms.sum().backward()
    assert all(p.grad.isfinite().all() for p in model.parameters() if p.grad is not None)


def test_pearson_constant():
    x=torch.ones(2,8,3,requires_grad=True)
    corr,valid=correlations(x,x,torch.ones(2,8,1,dtype=torch.bool))
    assert not valid.any() and corr.isfinite().all()
    corr.sum().backward()
    assert x.grad.isfinite().all()


def test_fk_and_common_acceleration_invariance():
    points=torch.rand(24,3)
    pose=(torch.randn(1,12,24,3)*0.2).requires_grad_()
    _,position=fk(axis_to_matrix(pose),points)
    shift=torch.arange(12)[None,:,None].float().square()/100
    relative=position[:,:,3]-position[:,:,8]
    moved=(position[:,:,3]+shift)-(position[:,:,8]+shift)
    torch.testing.assert_close(acceleration(relative,60),acceleration(moved,60),atol=1e-3,rtol=1e-3)
    relative.square().mean().backward()
    assert pose.grad.isfinite().all()


def test_ddpg_action_gradients_and_restore(config):
    rl=DDPG(config["rl"],torch.device("cpu"))
    before=torch.ones(5)
    after=before*0.9
    state=torch.ones(11)
    action=rl.act(state)
    assert ((action>=0)&(action<=1)).all()
    x=rl.weights(torch.zeros(6),torch.ones(6))
    y=rl.weights(torch.ones(6),torch.ones(6))
    g=torch.nn.Parameter(torch.ones(6))
    grads=[torch.autograd.grad((g.square()*w).sum(),g)[0] for w in (x,y)]
    assert not torch.equal(*grads)
    for i in range(2):
        stats=rl.observe(state,action,reward(before,after,before,config["rl"]),state*0.9,i==1)
    assert set(stats)=={"critic_loss","actor_loss"}
    copy=DDPG(config["rl"],torch.device("cpu"))
    copy.load_state_dict(rl.state_dict())
    torch.testing.assert_close(copy.actor(state),rl.actor(state))
    assert len(copy.replay)==2


def test_overlap_and_signal_metrics():
    assert list(windows(19,8,4))==[(0,8),(4,12),(8,16),(12,19)]
    assert list(windows(7,8,4))==[(0,7)]
    a=torch.ones(19,3)
    r=torch.eye(3).expand(19,3,3)
    keep=torch.ones(19,dtype=torch.bool)
    keep[0]=False
    b=a.clone()
    b[0]=100
    m=signal_metrics(a,r,b,r,60,keep)
    assert m["acc_mae"]==0 and m["orientation_deg"]==0


@pytest.mark.skipif(not torch.cuda.is_available(),reason="Official Mamba-3 requires Linux CUDA")
def test_official_bimamba3():
    pytest.importorskip("mamba_ssm")
    cfg=load(ROOT/"configs/main.yaml")["model"]
    layer=Bidirectional(64,cfg).cuda()
    x=torch.randn(2,20,64,device="cuda",requires_grad=True)
    out=layer(x,torch.tensor([20,13],device="cuda"))
    assert out.shape==x.shape and out[1,13:].eq(0).all()
    out.square().mean().backward()
    assert x.grad.isfinite().all()
