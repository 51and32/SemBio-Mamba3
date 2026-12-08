"""Run the official DIP model in its isolated TensorFlow 1.x environment."""
from argparse import ArgumentParser
from pathlib import Path
import sys

import numpy as np


def main():
    p=ArgumentParser()
    p.add_argument("input",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--model-dir",type=Path,required=True)
    args=p.parse_args()
    root=Path.cwd()
    sys.path[:0]=[str(root/"live_demo"),str(root/"train_and_eval")]
    import tensorflow as tf
    from inference_server import load_model, normalize
    from utils import smpl_reduced_to_full
    with np.load(str(args.input)) as data:
        ori=data["ori"].astype(np.float32)
        acc=data["acc"].astype(np.float32)
    a,r = acc.reshape(len(acc),18),ori.reshape(len(acc),54)
    r,a = normalize(r,a,5)
    with tf.Session(config=tf.ConfigProto(device_count={"GPU":0})) as sess:
        model=load_model(sess,str(args.model_dir.resolve()))
        estimate,_,_=model.inference_step(r,a,previous_state=None)
    pose=smpl_reduced_to_full(estimate).reshape(-1,24,3,3)
    pose[:,0]=ori[:,5]
    u,_,vh=np.linalg.svd(pose)
    u[..., :, -1] *= np.linalg.det(u@vh)[...,None]
    np.savez_compressed(str(args.output),pose=(u@vh).astype(np.float32))


if __name__=="__main__":
    main()
