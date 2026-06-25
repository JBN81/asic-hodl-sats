"""
utils.py -- small shared helpers used by every stage.

Contains:
  * get_logger   -- consistent, timestamped console logging
  * ensure_dir   -- create a folder if it does not exist
  * save_csv     -- write a DataFrame and log where it went
  * save_json    -- write a dict/list as pretty JSON
  * checkpointing-- skip a stage whose output already exists (resume support)
  * Timer        -- context manager that prints how long a block took

These exist so the analysis modules can stay focused on the *method* rather
than on bookkeeping, and so that every long-running step saves its
intermediate results (a hard project requirement).
"""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def get_logger(name: str = "newlang") -> logging.Logger:
    """Return a logger that prints clean, timestamped messages once."""
    logger = logging.getLogger(name)
    if not logger.handlers:  # avoid duplicate handlers on re-import
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT, "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        # Don't also bubble up to ancestor loggers (prevents double-printing
        # when both "newlang" and "newlang.<module>" have handlers).
        logger.propagate = False
    return logger


log = get_logger()


# ---------------------------------------------------------------------------
# Filesystem helpers
# ---------------------------------------------------------------------------
def ensure_dir(path: str | Path) -> Path:
    """Create ``path`` (and parents) if needed; return it as a Path.

    Accepts either a directory or a file path -- if given a file path it
    creates the *parent* directory.
    """
    p = Path(path)
    target = p if (p.suffix == "" and not p.exists()) else p
    directory = target if target.suffix == "" else target.parent
    directory.mkdir(parents=True, exist_ok=True)
    return p


def save_csv(df: pd.DataFrame, path: str | Path, **to_csv_kwargs) -> Path:
    """Save a DataFrame to CSV, creating the folder and logging the result."""
    path = Path(path)
    ensure_dir(path)
    to_csv_kwargs.setdefault("index", False)
    df.to_csv(path, **to_csv_kwargs)
    log.info("Saved %s rows -> %s", f"{len(df):,}", path)
    return path


def save_json(obj, path: str | Path) -> Path:
    """Save a dict/list to pretty-printed JSON."""
    path = Path(path)
    ensure_dir(path)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=str)
    log.info("Saved JSON -> %s", path)
    return path


# ---------------------------------------------------------------------------
# Checkpointing  (lets you resume a long pipeline without redoing finished work)
# ---------------------------------------------------------------------------
def checkpoint_done(path: str | Path, overwrite: bool = False) -> bool:
    """Return True if ``path`` already exists and we should NOT recompute it.

    Use at the top of a stage:

        if checkpoint_done(out_path):
            log.info("Skipping -- already done.")
            return out_path
    """
    exists = Path(path).exists()
    if exists and not overwrite:
        log.info("Checkpoint exists, skipping recompute: %s", path)
        return True
    return False


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------
@contextmanager
def Timer(label: str = "step"):
    """Context manager that logs how long the enclosed block took.

        with Timer("TF-IDF"):
            run_tfidf(...)
    """
    start = time.perf_counter()
    log.info("[start] %s", label)
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        log.info("[done ] %s in %.2fs", label, elapsed)


# ---------------------------------------------------------------------------
# Multi-core helper
# ---------------------------------------------------------------------------
def parallel_map_chunks(df: pd.DataFrame, worker, n_cores: int, desc: str = "processing"):
    """Split ``df`` into ``n_cores`` row-chunks and run ``worker`` on each in
    parallel, then concatenate the results back into one DataFrame.

    ``worker`` must be a *module-level* function (or ``functools.partial`` of
    one) that takes a DataFrame chunk and returns a processed DataFrame chunk.
    Module-level is required because Python ships chunks to worker processes by
    pickling, and closures/lambdas can't be pickled.

    Falls back to a simple serial pass when ``n_cores == 1`` or the frame is
    tiny -- that keeps the synthetic-sample run fast and easy to debug.
    """
    if n_cores <= 1 or len(df) < 2 * n_cores:
        log.info("%s: running serially on %s rows", desc, f"{len(df):,}")
        return worker(df.copy())

    # Manual row-slicing (avoids a numpy/pandas array_split deprecation warning).
    size = (len(df) + n_cores - 1) // n_cores
    chunks = [df.iloc[i:i + size] for i in range(0, len(df), size)]
    chunks = [c for c in chunks if len(c)]
    log.info("%s: %s rows across %d cores", desc, f"{len(df):,}", len(chunks))
    results = [None] * len(chunks)
    with ProcessPoolExecutor(max_workers=n_cores) as executor:
        futures = {executor.submit(worker, chunk): i for i, chunk in enumerate(chunks)}
        for future in as_completed(futures):
            results[futures[future]] = future.result()
    return pd.concat(results, ignore_index=True)
