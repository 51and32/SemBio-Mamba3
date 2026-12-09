import torch
from torch import nn
import torch.nn.functional as F

from .labels import semantic_schema
from .temporal import Temporal, pool_windows


class TextEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        dim = config["dim"]
        _, vocabulary, token_count = semantic_schema(config)
        self.embedding = nn.Embedding(len(vocabulary), dim, padding_idx=0)
        self.position = nn.Parameter(torch.randn(token_count, dim)*0.02)
        layer = nn.TransformerEncoderLayer(dim, config["heads"], dim*4, config["dropout"], batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, config["layers"], enable_nested_tensor=False)
        self.projection = nn.Linear(dim, dim)

    def forward(self, tokens):
        shape, length = tokens.shape[:-1], tokens.shape[-1]
        # Encode repeated strings just once per call, including frame-level structured phrases.
        unique, idx = tokens.reshape(-1, length).unique(dim=0, return_inverse=True)
        encoded = self.embedding(unique) + self.position[:length]
        valid = unique.ne(0)
        attention = valid.clone()
        attention[:, 0] = True
        hidden = self.encoder(encoded, src_key_padding_mask=~attention)
        pooled = self.projection((hidden * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp_min(1))
        return pooled[idx].reshape(*shape, -1)

    def levels(self, batch):
        return {key: self(batch[f"{key}_token"]) for key in ("global", "static", "window", "frame")}


class SignalEncoder(nn.Module):
    def __init__(self, nodes, config, step):
        super().__init__()
        dim = config["dim"]
        self.step = step
        self.proj = nn.Linear(9, dim)
        self.sensor = nn.Parameter(torch.randn(nodes, dim)*0.02)
        self.missing = nn.Parameter(torch.randn(nodes, dim)*0.02)
        self.temporal = Temporal(dim, config)
        self.context = nn.Linear(dim, dim)
        self.frame = nn.Linear(dim, dim)
        self.window = nn.Linear(dim, dim)
        self.global_head = nn.Linear(dim, dim)
        self.static = nn.Linear(dim, dim)
        self.confidence = nn.Linear(dim, 1)

    def forward(self, x, observed, valid):
        visible = observed[:, None, :, None]
        values = torch.where(visible, self.proj(torch.where(visible, x, 0)), self.missing) + self.sensor
        y = self.temporal(values, valid.sum(1))
        context = (y * visible).sum(2, keepdim=True) / visible.sum(2, keepdim=True)
        y = y + self.context(context)
        pooled, window_valid = pool_windows(y, valid, self.step)
        per_node = (y * valid[..., None, None]).sum(1) / valid.sum(1)[:, None, None]
        return {"frame": self.frame(y), "window": self.window(pooled), "window_valid": window_valid,
                "global": self.global_head(per_node.mean(1)), "static": self.static(per_node),
                "confidence": self.confidence(y).sigmoid().squeeze(-1)}


def contrastive(signals, texts, tokens, valid, limit=512, priority=None):
    x, y, labels = signals[valid].float(), texts[valid].float(), tokens[valid]
    if not len(x):
        return signals.sum()*0, signals.new_zeros(())
    if len(x) > limit:
        permutation = torch.randperm(len(x), device=x.device)
        if priority is not None:
            ordered_priority = priority[valid][permutation]
            events = permutation[ordered_priority == 2][:limit//16]
            used = torch.zeros(len(x), dtype=torch.bool, device=x.device)
            used[events] = True
            additional = permutation[(ordered_priority > 0) & ~used[permutation]]
            additional = additional[:limit//4-len(events)]
            used[additional] = True
            remainder = permutation[~used[permutation]][:limit-len(events)-len(additional)]
            selected = torch.cat((events, additional, remainder))
        else:
            selected = permutation[:limit]
        x, y, labels = x[selected], y[selected], labels[selected]
    score = F.normalize(x, dim=-1) @ F.normalize(y, dim=-1).T / 0.07
    positive = (labels[:, None] == labels[None]).all(-1)
    matched = score.masked_fill(~positive, -torch.inf)
    loss = sum((score.logsumexp(dim)-matched.logsumexp(dim)).mean() for dim in (0, 1)) / 2
    hits = positive[torch.arange(len(x), device=x.device), score.argmax(-1)].float().mean()
    return loss, hits


def distillation(student, teacher, indices, observed, valid, step, label_mask):
    weights = torch.where(observed, 1., 2.)[:,None,:]
    frame_valid = label_mask[:, :, indices] & valid[...,None]
    window_valid = pool_windows(frame_valid[...,None].float(), valid, step)[0].squeeze(-1) > 0
    errors = []
    for key, weight in (("global", torch.ones_like(valid[:,0], dtype=torch.float)),
                        ("window", weights*window_valid), ("frame", weights*frame_valid)):
        target = teacher[key] if key == "global" else teacher[key][..., indices, :]
        value = student[key].float()
        error = 1-F.cosine_similarity(value, target.float(), dim=-1) + (value-target).square().mean(-1)
        errors.append((error*weight).sum()/weight.sum().clamp_min(1))
    quality = ((1 + F.cosine_similarity(student["frame"].detach(), teacher["frame"][:,:,indices], dim=-1))/2)
    confidence = (student["confidence"]-quality).square()
    confidence_loss = (confidence*frame_valid).sum()/frame_valid.sum().clamp_min(1)
    return sum(errors) / len(errors) + confidence_loss
