"""Export reconstruction diagnostics in PNG and SVG."""
import numpy as np
import torch

from .rotation import geodesic


def plot_sample(output, name, acc, ori, truth_acc, truth_ori, fps, acceleration_unit="archive units"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    time = np.arange(len(acc))/fps
    acc, truth_acc = (x.detach().cpu().numpy() for x in (acc,truth_acc))
    error = geodesic(ori,truth_ori).rad2deg().detach().cpu().numpy()
    frequency = np.fft.rfftfreq(len(acc),1/fps)
    fig,ax = plt.subplots(3,1,figsize=(9,7),layout="constrained")
    for i, axis in enumerate("xyz"):
        ax[0].plot(time,truth_acc[:,i],label=f"{axis} observed")
        ax[0].plot(time,acc[:,i],ls="--",color=ax[0].lines[-1].get_color(),label=f"{axis} reconstructed")
    ax[0].legend(ncol=3,fontsize=8)
    ax[0].set(xlabel="Time (s)",ylabel=f"Acceleration\n({acceleration_unit})")
    ax[1].plot(time,error,color="tab:red")
    ax[1].set(xlabel="Time (s)",ylabel="Orientation error (deg)")
    for data,label in ((truth_acc,"Observed"),(acc,"Reconstructed")):
        magnitude=np.linalg.norm(np.fft.rfft(data,axis=0),axis=-1)/len(acc)
        ax[2].plot(frequency,magnitude,label=label)
    ax[2].legend()
    ax[2].set(xlabel="Frequency (Hz)",ylabel="FFT magnitude")
    fig.suptitle(name)
    for ext in ("png","svg"):
        fig.savefig(output/f"{name}.{ext}",dpi=150)
    plt.close(fig)


def plot_graph(output, name, adjacency, labels):
    import matplotlib.pyplot as plt
    fig, ax=plt.subplots(figsize=(6,5),layout="constrained")
    a=adjacency.float().mean((0,1,2)).cpu().numpy()
    image=ax.imshow(a,vmin=0,vmax=1)
    ax.set_xticks(range(len(labels)),labels,rotation=40,ha="right")
    ax.set_yticks(range(len(labels)),labels)
    ax.set(xlabel="Observed source node",ylabel="Destination node",title="Mean graph attention")
    fig.colorbar(image,ax=ax)
    for ext in ("png","svg"):
        fig.savefig(output/f"{name}_graph.{ext}",dpi=150)
    plt.close(fig)


def plot_pose(output,name,reference,pred,rest,fps):
    import matplotlib.pyplot as plt
    from .kinematics import fk
    from .generator import PARENTS
    _, truth=fk(reference,rest)
    _, predicted=fk(pred,rest)
    frames=torch.linspace(0,len(truth)-1,4,device=truth.device).long()
    fig,axes=plt.subplots(1,4,figsize=(12,4),layout="constrained",sharey=True)
    for ax,t in zip(axes,frames.tolist()):
        for xyz,color in ((truth[t],"tab:blue"),(predicted[t],"tab:orange")):
            xy=xyz.detach().cpu().numpy()[:,:2]
            for j,parent in enumerate(PARENTS):
                if parent>=0:
                    ax.plot(xy[[j,parent],0],xy[[j,parent],1],color=color)
        ax.set_aspect("equal")
        ax.set_title(f"{t/fps:.2f} s")
    fig.suptitle("SIP reference (blue) and estimated pose (orange)")
    for ext in ("png","svg"):
        fig.savefig(output/f"{name}_pose.{ext}",dpi=150)
    plt.close(fig)
