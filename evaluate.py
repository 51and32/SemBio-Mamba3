from sembio.config import cli
from sembio.evaluation import evaluate


def options(p):
    p.add_argument("--models",nargs="+",default=["complete","placeholder","baseline","generator","ddpg"])
    p.add_argument("--pose",nargs="+",choices=["transpose","dip","pip"],default=[])
    p.add_argument("--split",choices=["val","test"],default="test")
    p.add_argument('--output',default='evaluation')
    p.add_argument('--plots',action='store_true')


if __name__=="__main__":
    a,c = cli("Evaluate full DIP-IMU sequences",options)
    evaluate(c,a.models,a.pose,a.split,a.output,a.plots)
