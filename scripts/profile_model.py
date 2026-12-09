import _bootstrap
from sembio.config import cli
from sembio.training import execute

if __name__ == "__main__":
    args,cfg = cli("Measure memory for one actual optimizer update",
                   lambda p:p.add_argument("--stage",choices=["semantic","distillation","baseline","generator","ddpg"],default="baseline"))
    execute(cfg,args.stage,profile=True)
