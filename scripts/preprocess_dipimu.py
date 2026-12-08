import _bootstrap
from sembio.config import cli
from sembio.data import preprocess

if __name__=="__main__":
    preprocess(cli("preprocess_dipimu")[1])
