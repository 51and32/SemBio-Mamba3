from types import SimpleNamespace

import pytest
import torch

from sembio.config import ROOT, load
from sembio.ddpg import DDPG
from sembio.training import Stage


def test_ddpg_transitions_require_real_optimizer_steps(tmp_path):
    cfg=load(ROOT/"configs/debug.yaml")
    cfg["train"]["accumulation"]=2
    cfg["rl"]["steps"]=1
    stage=Stage.__new__(Stage)
    stage.cfg=cfg
    stage.name="ddpg"
    stage.ex=SimpleNamespace(device=torch.device("cpu"),run=tmp_path,batch=lambda x:x)
    stage.model=torch.nn.ModuleDict({"generator":torch.nn.Linear(2,6)})
    stage.rl=DDPG(cfg["rl"],stage.ex.device,size=36)
    stage.weights=torch.ones(6)
    stage.feedback_reference=stage.current=stage.previous=None
    stage.control_weights=stage.weights
    snapshots=[]
    def feedback():
        snapshots.append(stage.model["generator"].weight.detach().clone())
        score=stage.model["generator"](torch.ones(1,2)).square().mean().detach()
        return {"metrics":torch.ones(5)+score, "losses":torch.ones(6)+score,
                "positions":torch.ones(6,2)+score}
    def reconstruction(batch, observed, weights):
        value=stage.model["generator"](torch.ones(len(observed),2))
        return (value.square()*weights).mean(), {}
    stage.feedback=feedback
    stage.step=reconstruction
    optimizer=torch.optim.SGD(stage.model.parameters(),lr=0.1)
    inputs=[{"valid":torch.ones(2,4,dtype=torch.bool)} for _ in range(4)]
    _,updates=stage.epoch(inputs,0,optimizer)
    assert updates==2 and len(stage.rl.replay)==2
    assert len(snapshots)==3
    assert all(not torch.equal(a,b) for a,b in zip(snapshots,snapshots[1:]))
    assert [int(row[-1]) for row in stage.rl.replay]==[0,1]
