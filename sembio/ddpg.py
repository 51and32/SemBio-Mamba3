from collections import deque
from copy import deepcopy
import random

import torch
from torch import nn
import torch.nn.functional as F


def reward(before, after, reference, config, after_positions=None, reference_positions=None):
    scale = reference.clamp_min(config.get("normalization_floor", 0.01))
    improvement = (before - after) / scale
    degradation = ((after[:2]-reference[:2])/scale[:2]-config["tolerance"]).relu().sum()
    if after_positions is not None:
        position_scale = reference_positions.clamp_min(config.get("normalization_floor", 0.01))
        degeneration = (after_positions-reference_positions)/position_scale
        degradation = degradation + (degeneration-config["tolerance"]).relu().mean()
    return (config["signal_weight"]*improvement[:3].mean()
            + config["pose_weight"]*improvement[3:].mean() - config["penalty"]*degradation)


class DDPG:
    def __init__(self, config, device, size=11):
        self.cfg, self.device = config, device
        h = config["hidden"]
        self.actor = nn.Sequential(nn.Linear(size,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),
                                   nn.Linear(h,6),nn.Sigmoid()).to(device)
        self.critic = nn.Sequential(nn.Linear(size+6,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),
                                    nn.Linear(h,1)).to(device)
        self.target_actor = deepcopy(self.actor).requires_grad_(False)
        self.target_critic = deepcopy(self.critic).requires_grad_(False)
        self.aopt = torch.optim.Adam(self.actor.parameters(),lr=config["actor_lr"])
        self.copt = torch.optim.Adam(self.critic.parameters(),lr=config["critic_lr"])
        self.replay = deque(maxlen=config["capacity"])

    @torch.no_grad()
    def act(self, state):
        action = self.actor(state)
        return (action + torch.randn_like(action)*self.cfg["noise"]).clamp(0,1)

    def weights(self, action, base):
        return base*(self.cfg["lower"] + (self.cfg["upper"]-self.cfg["lower"])*action)

    def observe(self, state, action, value, next_state, done):
        self.replay.append(tuple(x.detach().cpu() for x in
                                 (state,action,value,next_state,torch.tensor(float(done)))))
        if len(self.replay) < self.cfg["warmup_replay"]:
            return {}
        sample = random.sample(list(self.replay), min(len(self.replay), self.cfg['batch']))
        s,a,r,n,d = (torch.stack(x).to(self.device) for x in zip(*sample))
        with torch.no_grad():
            target = r + self.cfg["gamma"]*(1-d)*self.target_critic(torch.cat((n,self.target_actor(n)),-1)).squeeze(-1)
        loss_c = F.mse_loss(self.critic(torch.cat((s,a),-1)).squeeze(-1),target)
        self.copt.zero_grad()
        loss_c.backward()
        self.copt.step()
        self.critic.requires_grad_(False)
        loss_a = -self.critic(torch.cat((s,self.actor(s)),-1)).mean()
        self.aopt.zero_grad()
        loss_a.backward()
        self.aopt.step()
        self.critic.requires_grad_(True)
        with torch.no_grad():
            for target, model in ((self.target_actor,self.actor),(self.target_critic,self.critic)):
                for to, source in zip(target.parameters(),model.parameters()):
                    to.lerp_(source,self.cfg["tau"])
        return {"actor_loss": float(loss_a.detach()), "critic_loss": float(loss_c.detach())}

    def state_dict(self):
        return {k: getattr(self,k).state_dict() for k in ("actor","critic","target_actor","target_critic","aopt","copt")} | {
            "replay": list(self.replay)}

    def load_state_dict(self, data):
        for k in ("actor","critic","target_actor","target_critic","aopt","copt"):
            getattr(self,k).load_state_dict(data[k])
        self.replay.extend(data["replay"])
