
from pathlib import Path

def project_root() -> Path:
    """Returns the root directory of the project."""
    # This file is in src/utils/paths.py, so we go up 3 levels
    return Path(__file__).resolve().parents[2]