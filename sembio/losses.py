import torch
import torch.nn.functional as F

from .generator import restore
from .rotation import from_6d, geodesic


def correlations(a, b, valid):
    n = valid.sum(1,keepdim=True).clamp_min(1)
    x = (a - (a*valid).sum(1,keepdim=True)/n)*valid
    y = (b - (b*valid).sum(1,keepdim=True)/n)*valid
    xx, yy = x.square().sum(1), y.square().sum(1)
    corr = (x*y).sum(1)/((xx+1e-8)*(yy+1e-8)).sqrt()
    return corr, (xx > 1e-6) & (yy > 1e-6)


def missing_only(x, observed):
    return x[torch.arange(len(x),device=x.device), :, (~observed).long().argmax(1)]


def coordination(a, r, target_a, target_r, observed, valid, semantic):
    mr = missing_only(r,observed)
    tr = missing_only(target_r,observed)
    relative = geodesic(mr[:,:,None].transpose(-1,-2) @ r, tr[:,:,None].transpose(-1,-2) @ target_r)
    weight = observed[:,None].float() * valid[...,None]
    if semantic is not None:
        value = semantic["window_aligned"]
        affinity = F.cosine_similarity(missing_only(value,observed)[:,:,None], value, dim=-1)
        weight = weight*(1+0.5*affinity*semantic["confidence"])
    loss = (relative*weight).sum()/weight.sum().clamp_min(1)
    x, y = missing_only(a,observed)[:,:,None], missing_only(target_a,observed)[:,:,None]
    w = valid[...,None,None]
    for lag in range(min(3,a.shape[1])):
        end = a.shape[1]-lag
        cx, _ = correlations(x[:,:end],a[:,lag:],w[:,lag:])
        cy, ok = correlations(y[:,:end],target_a[:,lag:],w[:,lag:])
        mask = ok & observed[...,None]
        loss = loss + ((cx-cy).abs()*mask).sum()/mask.sum().clamp_min(1)
    if a.shape[1] > 1:
        rate = geodesic(r[:,1:],r[:,:-1])[...,None]
        truth = geodesic(target_r[:,1:],target_r[:,:-1])[...,None]
        cr, _ = correlations(missing_only(rate,observed)[:,:,None], rate, w[:,1:])
        ct, ok = correlations(missing_only(truth,observed)[:,:,None], truth, w[:,1:])
        mask = ok & observed[...,None]
        loss = loss + ((cr-ct).abs()*mask).sum()/mask.sum().clamp_min(1)
    return loss


def reconstruction(pred, batch, observed, mean, std, biomech=None, semantic=None, coord=False):
    a, r, pose, _ = pred
    valid = batch["valid"]
    measured = missing_only(batch["measured"],observed) & valid
    target_a = (batch["acc"]-mean)/std
    ma, ta = missing_only(a,observed), missing_only(target_a,observed)
    error = F.smooth_l1_loss(ma,ta,reduction="none").mean(-1)
    loss_acc = (error*measured).sum()/measured.sum().clamp_min(1)
    mrad = geodesic(missing_only(r,observed),missing_only(batch["ori"],observed))
    loss_ori = (mrad*measured).sum()/measured.sum().clamp_min(1)
    pcc, ok = correlations(ma, ta, measured[...,None])
    loss_pcc = ((1-pcc)*ok).sum()/ok.sum().clamp_min(1)
    joint = kin = aux = coord_loss = loss_acc*0
    restored_a, restored_r = restore(pred,batch["acc"],batch["ori"],observed,mean,std)
    if pose is not None and biomech is not None:
        joint, kin, aux = biomech.losses(from_6d(pose),batch["pose"],restored_a,restored_r,observed,valid)
    if coord:
        coord_loss = coordination(a*std+mean,restored_r,batch["acc"],batch["ori"],observed,valid,semantic)
    return torch.stack((loss_acc,loss_ori,loss_pcc,joint,kin,coord_loss)), aux
