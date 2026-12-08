import _bootstrap
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sembio.config import cli, paths


def render(config):
    run=paths(config)["run"]
    out=run/"figures"
    out.mkdir(parents=True,exist_ok=True)
    for path in sorted(run.glob("*_history.jsonl")):
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        fig,(loss,lr)=plt.subplots(2,1,layout="constrained",sharex=True)
        for key in ("train","val"):
            loss.plot([r["epoch"]+1 for r in rows],[r[key]["objective"] for r in rows],label=key)
        loss.legend()
        loss.set_ylabel("Objective")
        lr.plot([r["epoch"]+1 for r in rows],[r["lr"] for r in rows])
        lr.set(xlabel="Epoch",ylabel="Learning rate")
        for ext in ("png","svg"):
            fig.savefig(out/f"{path.stem}.{ext}",dpi=150)
        plt.close(fig)
    path=run/"ddpg_transitions.jsonl"
    if path.exists():
        rows=[json.loads(line) for line in path.read_text().splitlines()]
        fig,axes=plt.subplots(3,1,sharex=True,layout="constrained",figsize=(8,8))
        axes[0].plot([r["reward"] for r in rows])
        axes[0].set_ylabel("Reward")
        for i,key in enumerate(["acc","ori","pcc","joint","kin","coord"]):
            axes[1].plot([r["weights"][i] for r in rows],label=key)
        axes[1].legend()
        axes[1].set_ylabel("Loss weight")
        for key in ("actor_loss","critic_loss"):
            axes[2].plot([r.get(key,float("nan")) for r in rows],label=key)
        axes[2].legend()
        axes[2].set(xlabel="Decision step",ylabel="DDPG objective")
        for ext in ("png","svg"):
            fig.savefig(out/f"ddpg.{ext}",dpi=150)
        plt.close(fig)
    print(out)


if __name__=="__main__":
    render(cli("Plot training histories")[1])
