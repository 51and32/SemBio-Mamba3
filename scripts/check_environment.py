import _bootstrap
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
import shutil

from sembio.config import ROOT, cli, paths


def main():
    args, cfg = cli("Report runtime and project assets",
                    lambda p: p.add_argument("--require-formal", action="store_true"))
    formal = args.require_formal and cfg["model"]["backend"] == "mamba3"
    print(platform.platform(), sys.version, sys.executable)
    if shutil.which("nvidia-smi"):
        import subprocess
        subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv"],check=False)
    for name in ("torch","mamba-ssm","triton","tilelang","numpy","PyYAML","scipy","chumpy"):
        try:
            print(name, version(name))
        except PackageNotFoundError:
            print(name,"missing")
    if find_spec("torch"):
        import torch
        print("CUDA",torch.cuda.is_available(),"torch CUDA",torch.version.cuda)
        if torch.cuda.is_available():
            print("GPU",torch.cuda.get_device_name(),"bytes",torch.cuda.get_device_properties(0).total_memory,
                  "BF16",torch.cuda.is_bf16_supported())
    if formal:
        from sembio.predict import device_for
        device_for(cfg)
        if cfg["train"]["bf16"] and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 is enabled but unavailable on this CUDA GPU")
        from mamba_ssm import Mamba3
        print("Official temporal backend", Mamba3.__name__)
    for key,path in paths(cfg).items():
        print(key,path,"exists" if path.exists() else "missing")
    for name,spec in cfg["pose"].items():
        for key in ("root","weights"):
            if key in spec:
                p = ROOT/spec[key]
                print(name,key,p,"exists" if p.exists() else "missing")


if __name__=="__main__":
    main()
