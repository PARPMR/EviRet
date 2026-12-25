"""Filesystem paths used for experiment artifacts."""

import os
from pathlib import Path


def artifact_directory(path: str | Path) -> Path:
    """Allow dated runs, trial names and figure filenames beyond Windows MAX_PATH."""
    if os.name != "nt":
        return Path(path)
    absolute = os.path.abspath(path)
    if absolute.startswith("\\\\?\\"):
        return Path(absolute)
    if absolute.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + absolute[2:])
    return Path("\\\\?\\" + absolute)
