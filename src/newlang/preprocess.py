"""
Stage 4 -- preprocess
=====================
Produce the `processed_text` column the keyword extractors consume.

Steps (per post), matching the paper's description:
  * strip URLs;
  * remove any token containing "bitcoin" (the study term itself);
  * remove punctuation, emoji, and numerals  -> keep only a-z and spaces;
  * tokenize on whitespace (NO stemming/lemmatizing -- we must preserve the
    exact new-language forms);
  * drop stopwords and 1-character tokens.

Runs across all CPU cores. Output: data/processed/corpus_processed.csv
"""

from __future__ import annotations

import re
from functools import partial
from pathlib import Path

import pandas as pd

from .config import get_n_cores
from .utils import get_logger, parallel_map_chunks, save_csv

log = get_logger(__name__)

_URL_RE = re.compile(r"(https?://\S+|www\.\S+|\b(?:http|https|ftp|www)\b)", re.IGNORECASE)
_BITCOIN_TOKEN_RE = re.compile(r"\b\S*bitcoin\S*\b", re.IGNORECASE)
# Keep only lowercase letters and whitespace -> removes punctuation, digits,
# emoji and any non-Latin characters in one pass.
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_MULTISPACE_RE = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lowercase + strip URLs, the study term, punctuation, digits and emoji."""
    text = text.lower()
    text = _URL_RE.sub(" ", text)
    text = _BITCOIN_TOKEN_RE.sub(" ", text)
    text = _NON_ALPHA_RE.sub(" ", text)
    text = _MULTISPACE_RE.sub(" ", text).strip()
    return text


# -- module-level worker (importable for multiprocessing) ---------------------
def _preprocess_chunk(chunk: pd.DataFrame, text_col: str, out_col: str,
                      stop: set[str], min_len: int) -> pd.DataFrame:
    def process(text: str) -> str:
        cleaned = clean_text(str(text))
        tokens = [
            t for t in cleaned.split()
            if len(t) >= min_len and t not in stop
        ]
        return " ".join(tokens)

    chunk = chunk.copy()
    chunk[out_col] = chunk[text_col].map(process)
    return chunk


def preprocess_corpus(df: pd.DataFrame, cfg: dict, stop: set[str],
                      overwrite: bool = False) -> pd.DataFrame:
    """Create `processed_text` for every post (multi-core) and save it."""
    text_col = cfg["corpus"]["text_col"]
    out_col = cfg["corpus"]["processed_col"]
    min_len = int(cfg["keywords"].get("min_token_len", 2))
    out_path = Path(cfg["paths"]["processed_corpus"])

    if out_path.exists() and not overwrite:
        log.info("Loading existing processed corpus: %s", out_path)
        return pd.read_csv(out_path, parse_dates=[cfg["corpus"]["date_col"]])

    worker = partial(_preprocess_chunk, text_col=text_col, out_col=out_col,
                     stop=stop, min_len=min_len)
    n_cores = get_n_cores(cfg.get("n_cores"))
    df = parallel_map_chunks(df, worker, n_cores, desc="preprocessing")

    # Drop posts that became empty after cleaning.
    df = df[df[out_col].str.strip().ne("")].reset_index(drop=True)
    save_csv(df, out_path)
    return df
