"""Process-isolated runner for the upstream PIP environment."""
import _bootstrap
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np
import torch

from sembio.smpl import legacy_smpl_numpy


def main():
    p=ArgumentParser()
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--smpl",type=Path,required=True)
    args=p.parse_args()
    sys.path.insert(0,str(Path.cwd()))
    from config import paths
    from net import PIP
    paths.smpl_file=str(args.smpl.resolve())
    with np.load(args.input) as data:
        acc,ori=(torch.as_tensor(data[k],dtype=torch.float32) for k in ("acc","ori"))
    with torch.no_grad():
        with legacy_smpl_numpy():
            model=PIP().eval().requires_grad_(False)
        # Use the same neutral start for every reconstruction condition.
        init=torch.eye(3).repeat(1,24,1,1)
        pose,_=model.predict(acc,ori,init)
    np.savez_compressed(args.output,pose=pose.cpu().numpy())


if __name__=="__main__":
    main()
