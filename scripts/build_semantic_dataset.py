import _bootstrap
from sembio.config import cli
from sembio.labels import build

if __name__=="__main__":
    build(cli("build_semantic_dataset")[1])
