"""
Stage 2 -- word_mapping
=======================
Consolidate the many spelling/spacing variants of each new-language term onto
one canonical form (see config/word_mappings.yaml for the why).

Example: "altcoin", "altcoins", "alt coin", "alt coins"  -->  "altcoin".

We deliberately avoid stemming/lemmatizing (which would erase the very
neologisms we are studying); this explicit, curated mapping is the controlled
substitute.

Performance note
----------------
The original code looped `re.sub` once per variation (150+ passes over the
whole corpus). Here we compile ONE alternation regex and replace every variant
in a single pass per row, then run that across all CPU cores. Same result,
dramatically faster on the full 2.2M-post corpus.

Output: data/interim/02_corpus_wordmapped.csv
"""

from __future__ import annotations

import re
from functools import partial
from pathlib import Path

import pandas as pd
import yaml

from .config import get_n_cores
from .utils import get_logger, parallel_map_chunks, save_csv

log = get_logger(__name__)


def load_mappings(cfg: dict) -> dict[str, list[str]]:
    """Read the variation->canonical table from config/word_mappings.yaml."""
    with open(cfg["paths"]["word_mappings"], "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data["mappings"]


def _build_lookup(mappings: dict[str, list[str]]):
    """Return (sorted_variations, {variation: canonical}).

    Variations are sorted longest-first so multi-word forms ("alt coins") win
    over their shorter prefixes ("alt coin") during alternation matching.
    """
    lookup = {}
    for canonical, variations in mappings.items():
        for v in variations:
            lookup[v.lower()] = canonical
    sorted_variations = sorted(lookup.keys(), key=len, reverse=True)
    return sorted_variations, lookup


# -- module-level worker (must be importable for multiprocessing) -------------
def _map_chunk(chunk: pd.DataFrame, text_col: str, variations: list[str],
               lookup: dict[str, str]) -> pd.DataFrame:
    """Apply the canonical-form substitution to one chunk of rows."""
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(v) for v in variations) + r")\b",
        flags=re.IGNORECASE,
    )

    def replace(text: str) -> str:
        return pattern.sub(lambda m: lookup[m.group(0).lower()], text)

    chunk = chunk.copy()
    chunk[text_col] = chunk[text_col].astype(str).map(replace)
    return chunk


def apply_word_mapping(df: pd.DataFrame, cfg: dict, overwrite: bool = False) -> pd.DataFrame:
    """Standardise term variants across the whole corpus (multi-core)."""
    text_col = cfg["corpus"]["text_col"]
    out_path = Path(cfg["paths"]["interim_dir"]) / "02_corpus_wordmapped.csv"

    if out_path.exists() and not overwrite:
        log.info("Loading existing word-mapped corpus: %s", out_path)
        return pd.read_csv(out_path, parse_dates=[cfg["corpus"]["date_col"]])

    mappings = load_mappings(cfg)
    variations, lookup = _build_lookup(mappings)
    log.info("Mapping %d variants onto %d canonical forms",
             len(variations), len(mappings))

    worker = partial(_map_chunk, text_col=text_col, variations=variations, lookup=lookup)
    n_cores = get_n_cores(cfg.get("n_cores"))
    df = parallel_map_chunks(df, worker, n_cores, desc="word-mapping")

    save_csv(df, out_path)
    return df
