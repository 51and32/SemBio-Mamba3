import torch
import torch.nn.functional as F

from .generator import restore
from .rotation import from_6d, geodesic


def correlations(a, b, valid):
    n = valid.sum(1,keepdim=True).clamp_min(1e-8)
    scale = valid.float().sqrt()
    x = (a - (a*valid).sum(1,keepdim=True)/n)*scale
    y = (b - (b*valid).sum(1,keepdim=True)/n)*scale
    xx, yy = x.square().sum(1), y.square().sum(1)
    corr = (x*y).sum(1)/((xx+1e-8)*(yy+1e-8)).sqrt()
    supported = (valid > 0).sum(1) >= 2
    return corr, supported & (xx > 1e-6) & (yy > 1e-6)


def missing_only(x, observed):
    return x[torch.arange(len(x),device=x.device), :, (~observed).long().argmax(1)]


def coordination(a, r, target_a, target_r, observed, measured, semantic):
    mr, tr = missing_only(r, observed), missing_only(target_r, observed)
    relative = geodesic(mr[:, :, None].transpose(-1, -2) @ r,
                        tr[:, :, None].transpose(-1, -2) @ target_r)
    target_measured = missing_only(measured, observed)[:, :, None]
    affinity = torch.ones_like(measured, dtype=a.dtype)
    if semantic is not None:
        value = semantic["window_aligned"]
        sim = F.cosine_similarity(missing_only(value, observed)[:, :, None], value, dim=-1)
        confidence = semantic["confidence"]
        affinity = 1 + 0.5*sim*confidence*missing_only(confidence, observed)[:, :, None]
    weight = (observed[:, None] & measured & target_measured) * affinity
    loss = (relative * weight).sum() / weight.sum().clamp_min(1)
    x, y = missing_only(a, observed)[:, :, None], missing_only(target_a, observed)[:, :, None]
    shifts = range(-min(2, a.shape[1]-1), min(2, a.shape[1]-1)+1)
    for lag in shifts:
        left = slice(max(0, -lag), a.shape[1]-max(0, lag))
        right = slice(max(0, lag), a.shape[1]-max(0, -lag))
        pair = observed[:, None] & target_measured[:, left] & measured[:, right]
        w = (pair * affinity[:, right])[..., None]
        cx, _ = correlations(x[:, left], a[:, right], w)
        cy, ok = correlations(y[:, left], target_a[:, right], w)
        loss = loss + ((cx-cy).abs()*ok).sum()/ok.sum().clamp_min(1)/len(shifts)
    if a.shape[1] > 1:
        rate = geodesic(r[:,1:],r[:,:-1])[...,None]
        truth = geodesic(target_r[:,1:],target_r[:,:-1])[...,None]
        w = ((weight[:, 1:] > 0) & (weight[:, :-1] > 0))[..., None]*affinity[:, 1:, :, None]
        cr, _ = correlations(missing_only(rate,observed)[:,:,None], rate, w)
        ct, ok = correlations(missing_only(truth,observed)[:,:,None], truth, w)
        loss = loss + ((cr-ct).abs()*ok).sum()/ok.sum().clamp_min(1)
    return loss


def coordination_prior(acc, observed, measured, probabilities, biomech):
    magnitude = acc.norm(dim=-1)
    target = missing_only(magnitude, observed)[..., None]
    target_measured = missing_only(measured, observed)[..., None]
    probability = probabilities.float()
    availability = torch.einsum("bc,clij->blij", probability, biomech.coord_available)
    mean_sum = torch.einsum("bc,clij->blij", probability, biomech.coord_mean*biomech.coord_available)
    spread_sum = torch.einsum("bc,clij->blij", probability, biomech.coord_spread*biomech.coord_available)
    missing = (~observed).long().argmax(1)
    batch = torch.arange(len(observed), device=acc.device)
    terms = []
    for i, lag in enumerate(biomech.coord_lags):
        if lag >= acc.shape[1]:
            continue
        end = acc.shape[1]-lag
        act, ok = correlations(target[:, :end], magnitude[:, lag:],
                               target_measured[:, :end] & measured[:, lag:])
        support = availability[batch, i, missing]
        expected = mean_sum[batch, i, missing]/support.clamp_min(1e-6)
        spread = spread_sum[batch, i, missing]/support.clamp_min(1e-6)
        reliable = ok & observed & (support > 0.5)
        penalty = ((act-expected).abs() - spread.clamp_min(0.15)).relu()
        terms.append((penalty*reliable).sum()/reliable.sum().clamp_min(1))
    return torch.stack(terms).mean() if terms else acc.sum()*0


def reconstruction(pred, batch, observed, mean, std, biomech=None, semantic=None, coord=False, diagnostics=None):
    a, r, pose, _ = pred
    valid = batch["valid"]
    measured = missing_only(batch["measured"],observed) & valid
    target_a = (batch["acc"]-mean)/std
    ma, ta = missing_only(a,observed), missing_only(target_a,observed)
    error = (ma-ta).abs().mean(-1)
    loss_acc = (error*measured).sum()/measured.sum().clamp_min(1)
    mrad = geodesic(missing_only(r,observed),missing_only(batch["ori"],observed))
    loss_ori = (mrad*measured).sum()/measured.sum().clamp_min(1)
    pcc, ok = correlations(ma, ta, measured[...,None])
    loss_pcc = ((1-pcc)*ok).sum()/ok.sum().clamp_min(1)
    joint = kin = aux = coord_loss = loss_acc*0
    restored_a, restored_r = restore(pred,batch["acc"],batch["ori"],observed,mean,std)
    if pose is not None and biomech is not None:
        joint, kin, aux = biomech.losses(from_6d(pose), batch["pose"], restored_a, restored_r,
                                        observed, valid, batch["measured"], diagnostics)
    if coord:
        available = valid[..., None] & batch["measured"]
        coord_loss = coordination(restored_a, restored_r, batch["acc"], batch["ori"],
                                  observed, available, semantic)
        if hasattr(biomech, "coord_lags") and semantic is not None and "coord_probabilities" in semantic:
            coord_loss = coord_loss + 0.1*coordination_prior(restored_a, observed, available,
                                                           semantic["coord_probabilities"], biomech)
    return torch.stack((loss_acc,loss_ori,loss_pcc,joint,kin,coord_loss)), aux
