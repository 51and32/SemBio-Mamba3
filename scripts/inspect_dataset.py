import _bootstrap
from sembio.config import cli
from sembio.data import audit

if __name__=="__main__":
    audit(cli("inspect_dataset")[1])
