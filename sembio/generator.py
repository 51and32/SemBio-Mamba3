import math

import torch
from torch import nn
import torch.nn.functional as F

from .rotation import from_6d, to_6d
from .temporal import Temporal

PARENTS = (-1,0,0,0,1,2,3,4,5,6,7,8,9,9,9,12,13,14,16,17,18,19,20,21)


def topology(joints):
    ancestry = []
    for node in joints:
        chain = []
        while node >= 0:
            chain.append(node)
            node = PARENTS[node]
        ancestry.append(chain)
    return torch.tensor([[-len(set(a)^set(b))/4 for b in ancestry] for a in ancestry])


def pack(acc, ori, observed, mean, std):
    # Discard missing readings before any arithmetic and preserve physical units outside this representation.
    mask = observed[:,None,:,None]
    a = (torch.where(mask, acc.float(), mean) - mean) / std
    r = torch.where(mask[...,None], ori.float(), torch.eye(3, device=ori.device))
    return torch.where(mask, torch.cat((a, to_6d(r)), -1), 0)


class Graph(nn.Module):
    def __init__(self, width, config, joints):
        super().__init__()
        self.cfg = config
        self.h = config["heads"]
        self.qkv = nn.Linear(width, width*3)
        self.out = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(config["dropout"])
        self.register_buffer("prior", topology(joints))

    def forward(self, x, visible, semantic):
        q,k,v = (z.unflatten(-1, (self.h,-1)).transpose(2,3) for z in self.qkv(x).chunk(3, -1))
        logits = x.new_zeros(*q.shape[:-1], x.shape[2])
        if self.cfg["use_signal_graph"]:
            logits = logits + (q @ k.transpose(-1,-2))/math.sqrt(q.shape[-1])
        if self.cfg["use_static_graph"]:
            logits = logits + self.prior
        if self.cfg["use_semantic_graph"] and semantic is not None:
            s = F.normalize(semantic, dim=-1)
            logits = logits + (s @ s.transpose(-1,-2))[:,:,None]
        adjacency = logits.masked_fill(~visible[:,None,None,None,:], -torch.inf).softmax(-1)
        update = (self.dropout(adjacency).to(v.dtype) @ v).transpose(2,3).flatten(-2)
        return self.norm(x + self.out(update)), adjacency


class WindowAttention(nn.Module):
    def __init__(self, width, cfg):
        super().__init__()
        self.projection = nn.Linear(cfg["dim"], width)
        self.attention = nn.MultiheadAttention(width, cfg["heads"], batch_first=True, dropout=cfg["dropout"])

    def forward(self, x, semantics):
        b,t,n,c = x.shape
        source = self.projection(semantics["window"]).transpose(1,2).reshape(b*n,-1,c)
        q = x.transpose(1,2).reshape(b*n,t,c)
        mask = ~semantics["window_valid"].repeat_interleave(n, 0)
        update = self.attention(q, source, source, key_padding_mask=mask, need_weights=False)[0]
        return update.reshape(b,n,t,c).transpose(1,2)


class FrameAttention(nn.Module):
    def __init__(self, width, cfg):
        super().__init__()
        self.projection = nn.Linear(cfg["dim"], width)
        self.attention = nn.MultiheadAttention(width, cfg["heads"], batch_first=True)

    def forward(self, x, frame, valid):
        b,t,n,c = x.shape
        time = torch.arange(t, device=x.device)
        index = (time[:,None] + torch.arange(-1,2,device=x.device)).clamp(0,t-1)
        source = self.projection(frame)[:,index].transpose(2,3).reshape(b*t*n,3,c)
        mask = (~valid[:,index]).clone()
        mask[...,1] &= valid  # Allow one key for padding queries to avoid an all-masked row.
        mask = mask[:,:,None].expand(b,t,n,3).reshape(-1,3)
        return self.attention(x.reshape(-1,1,c), source, source, key_padding_mask=mask,
                              need_weights=False)[0].reshape(b,t,n,c)


class Generator(nn.Module):
    def __init__(self, config, joints, full):
        super().__init__()
        self.cfg, self.full = config, full
        c = config["base"]
        self.input = nn.Linear(9,c)
        self.node = nn.Parameter(torch.randn(6,c)*0.02)
        self.missing = nn.Parameter(torch.randn(6,c)*0.02)
        self.fusion = nn.Linear(c,c)
        self.e1, self.e2, self.e3 = [Temporal(w, config) for w in (c,2*c,4*c)]
        self.middle = Temporal(4*c, config, (3,5,7,9))
        self.d2, self.d1 = Temporal(2*c,config), Temporal(c,config)
        self.down1, self.down2 = nn.Linear(c,2*c), nn.Linear(2*c,4*c)
        self.up2, self.up1 = nn.Linear(6*c,2*c), nn.Linear(3*c,c)
        self.acc, self.ori = nn.Linear(c,3), nn.Linear(c,6)
        if full and config["use_graph"]:
            self.graph = Graph(c, config, joints)
        if full and config["use_static_semantic"]:
            self.static = nn.Linear(config["dim"], c)
        if full and config["use_cross_attention"]:
            if config["use_global_semantic"]:
                self.condition = nn.Linear(config["dim"], 8*c)
            if config["use_window_semantic"]:
                self.window_enc, self.window_dec = WindowAttention(2*c,config), WindowAttention(2*c,config)
            if config["use_frame_semantic"]:
                self.frame = FrameAttention(c,config)
        if full and config["use_auxiliary_smpl"]:
            self.pose = nn.Linear(c,24*6)

    def forward(self, x, observed, valid, semantic=None, auxiliary=True):
        visible = observed[:,None,:,None]
        x = torch.where(visible, self.input(torch.where(visible,x,0)), self.missing) + self.node
        x = x + self.fusion((x*visible).sum(2,keepdim=True)/visible.sum(2,keepdim=True))
        adjacency = None
        confidence = semantic["confidence"][...,None] if semantic is not None else None
        if semantic is not None and hasattr(self, "static"):
            x = x + self.static(semantic["static"])[None,None]
        if hasattr(self,"graph"):
            local = None if semantic is None or not self.cfg["use_window_semantic"] else semantic["window_aligned"]
            x, adjacency = self.graph(x, observed, local)
        length = valid.sum(1)
        e1 = self.e1(x,length)
        e2 = self.e2(self.down1(e1[:,::2]),(length+1)//2)
        if semantic is not None and hasattr(self,"window_enc"):
            e2 = e2 + confidence[:,::2]*self.window_enc(e2,semantic)
        e3 = self.e3(self.down2(e2[:,::2]),(length+3)//4)
        if semantic is not None and hasattr(self,"condition"):
            scale, bias = self.condition(semantic["global"]).chunk(2,-1)
            e3 = e3 + confidence[:,::4]*(e3*scale[:,None,None].tanh()+bias[:,None,None])
        y = self.middle(e3,(length+3)//4)
        y = self.up2(torch.cat((y.repeat_interleave(2,1)[:,:e2.shape[1]],e2),-1))
        y = self.d2(y,(length+1)//2)
        if semantic is not None and hasattr(self,"window_dec"):
            y = y + confidence[:,::2]*self.window_dec(y,semantic)
        y = self.up1(torch.cat((y.repeat_interleave(2,1)[:,:e1.shape[1]],e1),-1))
        y = self.d1(y,length)
        if semantic is not None and hasattr(self,"frame"):
            y = y + confidence*self.frame(y,semantic["frame"],valid)
        identity = y.new_tensor([1,0,0,0,1,0])
        pose = self.pose(y.mean(2)).unflatten(-1,(24,6)) + identity if auxiliary and hasattr(self,"pose") else None
        return self.acc(y).float(), from_6d(self.ori(y)+identity), pose, adjacency


def restore(predicted, acc, ori, observed, mean, std):
    a, r = predicted[:2]
    mask = observed[:,None,:,None]
    return torch.where(mask,acc,a*std+mean), torch.where(mask[...,None],ori,r)
