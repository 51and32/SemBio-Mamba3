from collections import deque
from copy import deepcopy
import math
import random

import torch
from torch import nn

from .feedback import ACTION_DIM, LOSSES, METRICS, OVERALL, POSE_OBJECTIVE, POSITION, SIGNAL_OBJECTIVE
from .motion_state import FAILURES, STATES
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


SCHEMA = 2


def motion_enabled(config):
    return config.get("motion_aware", {}).get("enabled", False)


def state_size(config):
    base = len(OVERALL) + 3*ACTION_DIM + FAILURES*len(POSITION) + 1
    # Current cost, cost change, share, relative frame/window support, and position coverage.
    return base + (6*len(STATES) if motion_enabled(config) else 0)


def checkpoint_schema(config, size=None):
    return {"schema": SCHEMA, "state_dim": state_size(config) if size is None else size,
            "action_dim": ACTION_DIM, "motion_aware": motion_enabled(config), "action_order": list(LOSSES)}


def require_checkpoint_schema(data, expected):
    if any(data.get(k) != v for k, v in expected.items()):
        raise ValueError("Incompatible DDPG checkpoint schema. Start a new run from the pretrained generator and student.")


def validate_motion_config(config):
    if not motion_enabled(config):
        return
    options = config["motion_aware"]
    if options["insufficient_support"] not in ("error", "skip"):
        raise ValueError("Expected motion feedback insufficient_support: error or skip")
    positive = [options[key] for key in ("min_windows", "min_frames", "min_recordings", "pcc_min_std")]
    positive += [options["state_weights"][name] for name in STATES]
    positive += [options["metric_floors"][name] for name in METRICS]
    nonnegative = [options[key] for key in ("degradation_weight", "smooth_weight", "position_tolerance")]
    nonnegative += [options["tolerance"][name] for name in STATES]
    mix = [config["signal_weight"], config["pose_weight"]]
    if (any(not math.isfinite(x) or x <= 0 for x in positive + mix)
            or any(not math.isfinite(x) or x < 0 for x in nonnegative)
            or not math.isclose(sum(mix), 1.)
            or options["pcc_min_frames"] < 2 or options["spectrum_min_frames"] < 2):
        raise ValueError("Invalid motion feedback support, normalization or reward settings")


def metric_floors(reference, config):
    return reference.new_tensor([config["motion_aware"]["metric_floors"][name] for name in METRICS])


def motion_cost(feedback, reference, config):
    # Dimensionless [failure, state] costs using a fixed, per-metric reference.
    result, valid = [], []
    ref = reference["state_metrics"]
    normalized = feedback["state_metrics"] / (ref + metric_floors(ref, config))
    supported = feedback["state_valid"] & reference["state_valid"]
    pose = [METRICS.index(name) for name in POSE_OBJECTIVE]
    for state, metrics in enumerate(SIGNAL_OBJECTIVE):
        signal = [METRICS.index(name) for name in metrics]
        signal_score = normalized[:, state, signal].mean(-1)
        pose_score = normalized[:, state, pose].mean(-1)
        result.append(config["signal_weight"]*signal_score + config["pose_weight"]*pose_score)
        valid.append(supported[:, state, signal + pose].all(-1))
    return torch.stack(result, 1), torch.stack(valid, 1)


def masked_average(values, valid, dim):
    return torch.where(valid, values, 0.).sum(dim) / valid.sum(dim).clamp_min(1)


def motion_reward(before, after, reference, old_weights, weights, config):
    # Compare the same supported cells against both baselines.
    opts = config["motion_aware"]
    prior, prior_valid = motion_cost(before, reference, config)
    current, current_valid = motion_cost(after, reference, config)
    baseline, _ = motion_cost(reference, reference, config)
    valid = prior_valid & current_valid
    unsupported = (~valid).nonzero().tolist()
    if unsupported and opts["insufficient_support"] == "error":
        cells = [f"{position}/{STATES[state]}" for position, state in unsupported]
        raise ValueError(f"Insufficient motion feedback for failure/state cells: {', '.join(cells)}")
    state_valid = valid.any(0)
    improvement = prior - current
    by_state = masked_average(improvement, valid, 0)
    state_weights = current.new_tensor([opts["state_weights"][name] for name in STATES])
    eligible_weights = state_weights * state_valid
    mean_improvement = (by_state * eligible_weights).sum() / eligible_weights.sum().clamp_min(
        state_weights.min())

    # Check the largest normalized deterioration at every aggregation level.
    # Taking maxima across the two baselines before thresholding retains the
    # larger regression even if the model has already drifted from its start.
    tolerances = current.new_tensor([opts["tolerance"][name] for name in STATES])
    position_tolerance = opts["position_tolerance"]

    def regress(against):
        delta = current - against
        state = (masked_average(delta, valid, 0) - tolerances).relu() * state_valid
        position = (masked_average(delta, valid, 1) - position_tolerance).relu() * valid.any(1)
        cell = (delta - tolerances).relu() * valid
        return torch.stack((state.max(), position.max(), cell.max()))

    penalties = regress(prior).maximum(regress(baseline))
    degradation = penalties.max()
    smooth = (weights - old_weights).square().sum()
    total = mean_improvement - opts["degradation_weight"]*degradation - opts["smooth_weight"]*smooth
    if unsupported or (opts["prevent_positive_on_degradation"] and degradation > 0):
        total = total.clamp_max(0.)
    report = {
        "state_improvement": {s: float(x) if ok else None for s, x, ok in zip(STATES, by_state, state_valid)},
        "improvement": float(mean_improvement) if valid.any() else None,
        "degradation": float(degradation) if valid.any() else None,
        "worst_state_degradation": float(penalties[0]) if valid.any() else None,
        "worst_position_degradation": float(penalties[1]) if valid.any() else None,
        "worst_cell_degradation": float(penalties[2]) if valid.any() else None,
        "weight_change_squared": float(smooth),
        "weight_smooth_penalty": float(opts["smooth_weight"]*smooth),
        "unsupported_cells": [[p, STATES[s]] for p, s in unsupported],
    }
    return total if valid.any() else None, report


def build_state(feedback, previous, reference, weights, base_weights, progress, config):
    floor = config.get("normalization_floor", 0.01)
    scale = reference["losses"].abs().clamp_min(floor)
    if motion_enabled(config):
        floors = metric_floors(reference["state_metrics"], config)

        def scaled(key, names):
            denominator = reference[key] + floors[[METRICS.index(name) for name in names]]
            available = feedback[f"{key}_valid"] & reference[f"{key}_valid"]
            return torch.where(available, feedback[key] / denominator, 0.)

        overall, positions = scaled("metrics", OVERALL), scaled("positions", POSITION)
    else:
        overall = feedback["metrics"]/reference["metrics"].clamp_min(floor)
        positions = feedback["positions"]/reference["positions"].clamp_min(floor)
    fields = [overall, feedback["losses"]/scale, (feedback["losses"]-previous["losses"])/scale,
              weights/base_weights.clamp_min(floor), positions.flatten(), weights.new_tensor([progress])]
    if motion_enabled(config):
        current, valid = motion_cost(feedback, reference, config)
        prior, prior_valid = motion_cost(previous, reference, config)
        fields += [masked_average(current, valid, 0),
                   masked_average(current-prior, valid & prior_valid, 0), feedback["state_shares"].mean(0)]
        for key in ("state_frames", "state_windows"):
            # Use acceleration support as the observation count, separate from objective validity.
            now = feedback[key][..., METRICS.index("acc_mae")].sum(0)
            initial = reference[key][..., METRICS.index("acc_mae")].sum(0)
            fields.append(now.log1p() / initial.log1p().clamp_min(1.))
        fields.append(valid.float().mean(0))
    state = torch.cat(fields)
    if state.numel() != state_size(config) or not state.isfinite().all():
        raise ValueError("Invalid DDPG state vector")
    return state


class DDPG:
    def __init__(self, config, device, size=None):
        self.cfg, self.device = config, device
        validate_motion_config(config)
        size = state_size(config) if size is None else size
        self.state_dim, self.action_dim = size, ACTION_DIM
        h = config["hidden"]
        self.actor = nn.Sequential(nn.Linear(size,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),
                                   nn.Linear(h,self.action_dim),nn.Sigmoid()).to(device)
        self.critic = nn.Sequential(nn.Linear(size+self.action_dim,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),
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

    def checkpoint_schema(self):
        return checkpoint_schema(self.cfg, self.state_dim)

    def state_dict(self):
        keys = ("actor", "critic", "target_actor", "target_critic", "aopt", "copt")
        return {**self.checkpoint_schema(), **{k: getattr(self, k).state_dict() for k in keys},
                "replay": list(self.replay)}

    def load_state_dict(self, data):
        require_checkpoint_schema(data, self.checkpoint_schema())
        shapes = ((self.state_dim,), (self.action_dim,), (), (self.state_dim,), ())
        for transition in data["replay"]:
            if len(transition) != len(shapes) or any(
                    x.shape != shape or not x.isfinite().all() for x, shape in zip(transition, shapes)):
                raise ValueError("DDPG checkpoint contains an invalid replay transition")
        for k in ("actor", "critic", "target_actor", "target_critic", "aopt", "copt"):
            getattr(self, k).load_state_dict(data[k])
        self.replay.clear()
        self.replay.extend(tuple(x.cpu() for x in transition) for transition in data["replay"])
