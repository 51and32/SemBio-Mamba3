import _bootstrap
import json
from pathlib import Path
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sembio.config import cli, paths, sensor_config
from sembio.data import load_manifest
from sembio.labels import angle, pose_matrices


def render(config):
    loc=paths(config)
    subject=random.Random(config["train"]["seed"]).choice(
        [r for r in load_manifest(config)["sequences"] if r["split"]=="train"])
    source=loc["processed"]/subject["file"]
    label_path=source.parent/"semantic"/Path(subject["file"]).with_suffix(".jsonl")
    with label_path.open(encoding="utf-8") as stream:
        label=json.loads(next(stream))
    start,stop=label["frame_slice"]
    with np.load(source) as item:
        acc=item["acc"][start:stop]
        pose=pose_matrices(item["pose"][start:stop])
    indices=sensor_config(config)["indices"]
    t=np.arange(start,stop)/config["data"]["fps"]
    name=sensor_config(config)["labels"]
    fig,ax=plt.subplots(3,1,figsize=(13,8),sharex=True,layout="constrained")
    ax[0].plot(t,np.linalg.norm(acc[:,indices],axis=-1),label=name)
    ax[0].set_ylabel("Acceleration magnitude\n(archive units)")
    ax[0].legend(ncol=3,fontsize=8)
    speed=np.rad2deg(angle(pose[:-1],pose[1:]))*config["data"]["fps"]
    ax[1].plot(t[1:],speed[:,[18,19,4,5,15]],label=["L elbow","R elbow","L knee","R knee","Head"])
    ax[1].set_ylabel("SMPL joint rotation\nchange (deg/s)")
    ax[1].legend(ncol=5,fontsize=8)
    for i,row in enumerate(label["window_text"]):
        at=i*config["data"]["semantic_window"]
        ts=t[min(at,len(t)-1)]
        ax[2].axvline(ts,color="0.8")
        ax[2].text(ts+0.015,0.5,"\n".join(row[indices[0]].split()[:3]),fontsize=7,va="center")
    ax[2].set_yticks([])
    ax[2].set_xlim(t[0],t[-1]+1/config["data"]["fps"])
    ax[2].set_xlabel("Time within trimmed sequence (s)")
    ax[2].set_ylabel("Left forearm\npseudo-labels")
    fig.suptitle(f"{subject['source']}  |  {label['global_text']}  |  source frames {label['start_frame']}–{label['end_frame']-1}")
    out=loc["run"]/"semantic_check"
    out.mkdir(parents=True,exist_ok=True)
    for ext in ("png","svg"):
        fig.savefig(out/f"alignment.{ext}",dpi=160)
    print(out)


if __name__=="__main__":
    render(cli("Inspect train-only semantic alignment")[1])
