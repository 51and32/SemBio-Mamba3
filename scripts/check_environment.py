import _bootstrap
import platform
import sys
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
import shutil

from sembio.config import ROOT, cli, paths


def main():
    _, cfg = cli("Report runtime and project assets")
    print(platform.platform(), sys.version, sys.executable)
    if shutil.which("nvidia-smi"):
        import subprocess
        subprocess.run(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv"],check=False)
    for name in ("torch","mamba-ssm","triton","numpy","PyYAML"):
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
    for key,path in paths(cfg).items():
        print(key,path,"exists" if path.exists() else "missing")
    for name,spec in cfg["pose"].items():
        for key in ("root","weights"):
            if key in spec:
                p = ROOT/spec[key]
                print(name,key,p,"exists" if p.exists() else "missing")


if __name__=="__main__":
    main()
