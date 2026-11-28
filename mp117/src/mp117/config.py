"""Load params.yaml and give every module the same settings."""
from pathlib import Path
import hashlib
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_params(path=None):
    path = Path(path) if path else ROOT / "params.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(rel_path):
    """Turn a path from params.yaml into an absolute path inside the repo."""
    return ROOT / rel_path


def sha256_of(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()
