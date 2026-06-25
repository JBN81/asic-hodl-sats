"""
Stage 8 -- first_appearance  (Figure 2)
=======================================
Track WHEN each new-language word entered the conversation, then count how many
new words appear in each calendar quarter -- the emergence timeline (Figure 2).

A word is considered "to have appeared" only once it reaches a small threshold
of uses (default 5), so a single typo doesn't count as the birth of a word.

Outputs (outputs/tables/):
  * first_appearance.csv        -- word, first_appearance_date
  * new_words_per_quarter.csv   -- quarter, n_new_words  (drives Figure 2)
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import yaml

from .utils import get_logger, save_csv

log = get_logger(__name__)

_NORM_RE = re.compile(r"[^a-z]")


def _tracked_terms(cfg: dict) -> set[str]:
    """Single-token new-language forms whose first appearance we track."""
    terms: set[str] = set()
    dic = pd.read_csv(cfg["paths"]["dictionary"])
    for t in dic["term"].astype(str):
        norm = _NORM_RE.sub("", t.lower())
        if norm:
            terms.add(norm)
    with open(cfg["paths"]["word_mappings"], "r", encoding="utf-8") as fh:
        for canonical in yaml.safe_load(fh)["mappings"]:
            norm = _NORM_RE.sub("", canonical.lower())
            if norm:
                terms.add(norm)
    terms.discard("bitcoin")
    return terms


def find_first_appearances(cfg: dict) -> pd.DataFrame:
    """Return a DataFrame of (word, first_appearance_date)."""
    date_col = cfg["corpus"]["date_col"]
    processed_col = cfg["corpus"]["processed_col"]
    required = int(cfg["first_appearance"].get("occurrences_required", 5))

    corpus = pd.read_csv(cfg["paths"]["processed_corpus"], parse_dates=[date_col])
    corpus = corpus.sort_values(date_col)

    tracked = _tracked_terms(cfg)
    counts: dict[str, int] = {t: 0 for t in tracked}
    first_date: dict[str, pd.Timestamp] = {}

    for date, text in zip(corpus[date_col], corpus[processed_col].astype(str)):
        # set() so multiple uses in one post count once toward the threshold
        for tok in set(text.split()):
            if tok in counts and tok not in first_date:
                counts[tok] += 1
                if counts[tok] >= required:
                    first_date[tok] = date

    out = (pd.DataFrame({"word": list(first_date.keys()),
                         "first_appearance_date": list(first_date.values())})
           .sort_values("first_appearance_date")
           .reset_index(drop=True))
    log.info("Recorded first appearance for %d / %d tracked words",
             len(out), len(tracked))
    return out


def quarterly_counts(first_df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Count distinct new words appearing per calendar quarter."""
    freq = cfg["first_appearance"].get("resample", "Q")
    df = first_df.copy()
    df["first_appearance_date"] = pd.to_datetime(df["first_appearance_date"])
    df["quarter"] = df["first_appearance_date"].dt.to_period(freq).dt.to_timestamp()
    counts = (df.groupby("quarter")["word"].nunique()
              .reset_index(name="n_new_words"))
    return counts


def run(cfg: dict) -> pd.DataFrame:
    out_dir = Path(cfg["paths"]["tables_dir"])
    first_df = find_first_appearances(cfg)
    save_csv(first_df, out_dir / "first_appearance.csv")
    counts = quarterly_counts(first_df, cfg)
    save_csv(counts, out_dir / "new_words_per_quarter.csv")
    return first_df
