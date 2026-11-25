"""Locate shared datasets and accept paths used by standalone experiments."""

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_data_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    # Preserve custom paths relative to the experiment's parent directory.
    relative = Path("..") / path
    if relative.is_file():
        return relative
    return REPO_ROOT / path
