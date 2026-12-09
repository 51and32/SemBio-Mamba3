"""Length-aware bidirectional temporal blocks. All inputs have contiguous valid prefixes."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


class Bidirectional(nn.Module):
    def __init__(self, width, config):
        super().__init__()
        backend = config["backend"]
        if backend == "mamba3":
            try:
                from mamba_ssm import Mamba3
            except ImportError as exc:
                raise RuntimeError("Install the official Linux Mamba-3 release. See README.") from exc

            def build():
                return Mamba3(d_model=width, d_state=64, expand=2, headdim=32,
                              chunk_size=32, is_mimo=False)
        elif backend == "debug-gru":
            def build():
                return nn.GRU(width, width, batch_first=True)
        else:
            raise ValueError(f"Unknown temporal backend: {backend}")
        self.forward_net, self.backward_net = build(), build()
        self.projection = nn.Linear(width*2, width)
        self.norm = nn.LayerNorm(width)
        self.debug = backend == "debug-gru"
        self.checkpoint = config["checkpoint"]

    def _run(self, x):
        forward = self.forward_net(x)
        backward = self.backward_net(x.flip((1,)).contiguous())
        if self.debug:
            forward, backward = forward[0], backward[0]
        return self.norm(x + self.projection(torch.cat((forward, backward.flip((1,))), -1)))

    def forward(self, x, lengths):
        # Batch examples of equal length so neither scan ever sees padding.
        out = torch.zeros_like(x)
        for length in lengths.unique().tolist():
            index = torch.where(lengths == length)[0]
            y = x[index, :length].contiguous()
            if self.training and self.checkpoint and y.requires_grad:
                # The official Mamba-3 SISO backward reads saved_tensors twice.
                y = checkpoint(self._run, y, use_reentrant=not self.debug)
            else:
                y = self._run(y)
            out[index, :length] = y.to(out.dtype)
        return out


class Temporal(nn.Module):
    def __init__(self, width, config, kernels=(3,)):
        super().__init__()
        self.conv = nn.ModuleList(nn.Conv1d(width, width, k, padding=k//2) for k in kernels)
        self.bidirectional = Bidirectional(width, config)

    def forward(self, x, lengths):
        # [B,T,N,C] -> [B*N,T,C]
        b,t,n,c = x.shape
        values = x.transpose(1,2).reshape(b*n,t,c)
        lengths = lengths.repeat_interleave(n)
        mask = torch.arange(t, device=x.device)[None, :, None] < lengths[:, None, None]
        values = torch.where(mask, values, 0)
        local = sum(layer(values.transpose(1,2)) for layer in self.conv) / len(self.conv)
        mixed = self.bidirectional(values + torch.nn.functional.gelu(local.transpose(1,2)), lengths)
        return mixed.reshape(b,n,t,c).transpose(1,2)


def pool_windows(x, valid, size):
    b,t,n,c = x.shape
    padding = (-t) % size
    values = torch.nn.functional.pad(x, (0,0,0,0,0,padding)).reshape(b,-1,size,n,c)
    mask = torch.nn.functional.pad(valid, (0,padding)).reshape(b,-1,size)
    return (values * mask[...,None,None]).sum(2) / mask.sum(2).clamp_min(1)[...,None,None], mask.any(2)
