"""
config.py -- load and resolve the project configuration.

Why a dedicated module?
-----------------------
Every script needs the same settings (paths, seed, core count, parameters).
Centralising them here means:
  * you change a setting in ONE place (config/config.yaml), and
  * the code never hard-codes a path, so the repo runs on any machine.

Typical use inside a script:

    from newlang.config import load_config, set_seed
    cfg = load_config()          # reads config/config.yaml
    set_seed(cfg["random_seed"]) # 412, for reproducibility
    raw = cfg["paths"]["raw_corpus"]   # already an absolute path
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import yaml

# ---------------------------------------------------------------------------
# Repository layout
# ---------------------------------------------------------------------------
# This file lives at  <repo>/src/newlang/config.py , so the repository root is
# three levels up. Resolving it this way means scripts work no matter what the
# current working directory is.
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "config.yaml"


def _resolve(path_like: str) -> str:
    """Turn a possibly-relative config path into an absolute path.

    Relative paths are interpreted relative to the repository root, so
    "data/sample/sample_posts.csv" becomes
    "<repo>/data/sample/sample_posts.csv". Absolute paths (e.g. a file on your
    external RAID volume) are returned unchanged.
    """
    p = Path(path_like).expanduser()
    if not p.is_absolute():
        p = REPO_ROOT / p
    return str(p)


def load_config(config_path: str | os.PathLike | None = None) -> dict:
    """Read config/config.yaml and return it as a dict with resolved paths.

    Every entry under the top-level ``paths:`` key is converted to an absolute
    path for you, so downstream code can use it directly.
    """
    config_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    # Resolve all configured paths to absolute paths.
    cfg.setdefault("paths", {})
    cfg["paths"] = {key: _resolve(val) for key, val in cfg["paths"].items()}

    # Stash the repo root so callers can build extra paths if they need to.
    cfg["repo_root"] = str(REPO_ROOT)
    return cfg


def set_seed(seed: int = 412) -> None:
    """Seed every random source the pipeline touches.

    We seed Python's ``random`` and (if installed) NumPy. scikit-learn and YAKE
    both derive their randomness from these, so a single call makes the whole
    run reproducible. 412 is the project's canonical seed.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:  # numpy should be installed, but never hard-fail here
        pass


def get_n_cores(requested: int | None = None) -> int:
    """Return a safe worker count.

    You can ask for 10 cores in config.yaml, but if you run the code on a
    laptop with 4 cores this clamps it to 4 so nothing oversubscribes. Always
    leaves at least 1 core.
    """
    available = os.cpu_count() or 1
    if requested is None or requested <= 0:
        return available
    return max(1, min(requested, available))
