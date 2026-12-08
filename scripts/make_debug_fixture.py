import _bootstrap
import pickle

import numpy as np

from sembio.config import cli, paths
from sembio.labels import pose_matrices

if __name__=="__main__":
    _,cfg = cli("Create isolated synthetic test data")
    root = paths(cfg)["raw"]
    if cfg["model"]["backend"]!="debug-gru" or root.parent.name!="debug":
        raise ValueError("Use configs/debug.yaml")
    if root.exists() and list(root.rglob("*.pkl")):
        raise FileExistsError(root)
    rng=np.random.default_rng(10)
    for subject in cfg["data"]["train"]+cfg["data"]["val"]+cfg["data"]["test"]:
        subject_path=root/subject
        subject_path.mkdir(parents=True,exist_ok=True)
        for i,length in enumerate((15,22)):
            pose=rng.normal(0,0.15,(length,24,3)).astype(np.float32)
            angle=rng.normal(0,0.4,(length,17,3)).astype(np.float32)
            acc=rng.normal(0,1,(length,17,3)).astype(np.float32)
            with (subject_path/f"{i}.pkl").open("wb") as stream:
                pickle.dump({"imu_acc":acc,"imu_ori":pose_matrices(angle),"gt":pose,"fps":60},stream)
