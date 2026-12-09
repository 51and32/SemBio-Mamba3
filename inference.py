from pathlib import Path

import numpy as np
import torch

from sembio.config import cli
from sembio.predict import Experiment, device_for, from_bundle, models


def options(p):
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--bundle",type=Path,help="Standalone package generated alongside a selected checkpoint")
    p.add_argument("--failed",type=int,choices=range(6),required=True)
    p.add_argument("--model",choices=["baseline","generator","ddpg"],default="ddpg")


if __name__=="__main__":
    a,c = cli("Reconstruct one wholly missing sensor from a sequence NPZ",options)
    if a.bundle is not None:
        ex, g = from_bundle(a.bundle)
    else:
        ex = Experiment(c, device_for(c))
        g = models(ex, [a.model])[a.model]
    with np.load(a.input) as item:
        acc,ori = (torch.tensor(item[k],device=ex.device) for k in ("acc","ori"))
    if not acc.is_floating_point() or not ori.is_floating_point():
        raise ValueError('Input NPZ acceleration and rotations must use floating-point values')
    pa,pr = ex.reconstruct(g,acc,ori,a.failed)
    with a.output.open("xb") as stream:
        np.savez_compressed(stream,acc=pa.cpu().numpy(),ori=pr.cpu().numpy())
