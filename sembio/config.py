from pathlib import Path
import argparse
import json

import yaml

ROOT = Path(__file__).resolve().parents[1]


def merge(base, update):
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge(base[key], value)
        else:
            base[key] = value
    return base


def load(path):
    path = Path(path).resolve()
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    if parent := values.pop("extends", None):
        values = merge(load(path.parent / parent), values)
    return values


def cli(description, configure=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/main.yaml")
    if configure:
        configure(parser)
    args = parser.parse_args()
    return args, load(args.config)


def paths(config):
    return {key: ROOT / value for key, value in config["paths"].items()}


def semantic_dir(config):
    loc = paths(config)
    return loc.get("semantics", loc["processed"]/"semantic")


def sensor_config(config):
    values = load(paths(config)["sensors"])
    if len(set(values["indices"])) != 6 or not all(0 <= i < 17 for i in values["indices"]):
        raise ValueError("Expected six distinct DIP-IMU indices in [0, 17)")
    return values


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)
