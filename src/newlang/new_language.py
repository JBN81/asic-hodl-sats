"""
Stage 7 -- new_language
=======================
Measure the paper's central quantity: of the top-N keywords in each window, how
many are *new language* drawn from the dictionary?

How matching works
-------------------
The keyword lists are single words. A keyword counts as "new language" if its
normalised form is in the new-language match set, which we build from:
  * every term in data/dictionary/dictionary_new_language.csv, and
  * every canonical form + single-word variation in config/word_mappings.yaml.
Normalisation strips everything but a-z (so "cold wallet" and the mapped token
"coldwallet" both reduce to "coldwallet", and they match). Multi-word phrases
that have no single-token form simply never match a one-word keyword -- which is
the correct behaviour and avoids crediting generic words like "market".

Outputs (outputs/tables/):
  * new_language_by_window.csv     -- per method x window x sensitivity level
  * new_language_by_paradox.csv    -- per paradox x method (mirrors Tables 3-7)
  * new_language_overall.csv       -- headline averages (the ">=~11%" result)
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import yaml

from .utils import get_logger, save_csv

log = get_logger(__name__)

_NORM_RE = re.compile(r"[^a-z]")


def _normalise(term: str) -> str:
    """Lowercase and strip everything but a-z (drops spaces, hyphens, digits)."""
    return _NORM_RE.sub("", str(term).lower())


def build_match_set(cfg: dict) -> set[str]:
    """Construct the set of normalised new-language tokens to match against."""
    match: set[str] = set()

    # (a) dictionary terms
    dic = pd.read_csv(cfg["paths"]["dictionary"])
    for term in dic["term"].astype(str):
        norm = _normalise(term)
        if norm:
            match.add(norm)

    # (b) word-mapping canonical forms + single-word variations
    with open(cfg["paths"]["word_mappings"], "r", encoding="utf-8") as fh:
        mappings = yaml.safe_load(fh)["mappings"]
    for canonical, variations in mappings.items():
        match.add(_normalise(canonical))
        for v in variations:
            if " " not in v:                 # single-token variation
                match.add(_normalise(v))

    match.discard("")
    match.discard("bitcoin")                 # study term, never counted
    log.info("New-language match set: %d normalised tokens", len(match))
    return match


def score_keywords(combined_long: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Score % new language per method x window x sensitivity level."""
    match = build_match_set(cfg)
    levels = sorted(set(cfg["keywords"].get("sensitivity_levels", [cfg["keywords"]["top_n"]])),
                    reverse=True)

    rows = []
    grouped = combined_long.groupby(["method", "window_key"], sort=False)
    for (method, key), g in grouped:
        g = g.sort_values("rank")
        meta = g.iloc[0]
        for level in levels:
            top = g[g["rank"] <= level]
            matched = [kw for kw in top["keyword"] if _normalise(kw) in match]
            n_kw = len(top)
            rows.append({
                "method": method,
                "window_key": key,
                "paradox_id": meta["paradox_id"],
                "event_id": meta["event_id"],
                "period": meta["period"],
                "sensitivity_level": level,
                "n_keywords": n_kw,
                "n_new_language": len(matched),
                "pct_new_language": round(100 * len(matched) / n_kw, 2) if n_kw else 0.0,
                "matched_terms": "; ".join(matched),
            })
    return pd.DataFrame(rows)


def summarise(scores: pd.DataFrame, cfg: dict) -> dict[str, pd.DataFrame]:
    """Build the paradox-level and overall summaries reported in the paper."""
    top_n = int(cfg["keywords"]["top_n"])
    main = scores[scores["sensitivity_level"] == top_n]

    by_paradox = (main.groupby(["paradox_id", "method"])
                  .agg(mean_pct_new_language=("pct_new_language", "mean"),
                       mean_n_new_language=("n_new_language", "mean"),
                       n_windows=("window_key", "nunique"))
                  .reset_index()
                  .round(2))

    overall = (scores.groupby(["method", "sensitivity_level"])
               .agg(mean_pct_new_language=("pct_new_language", "mean"),
                    mean_n_new_language=("n_new_language", "mean"))
               .reset_index()
               .round(2))

    # Pre- vs post-event comparison at the headline level.
    pre_post = (main.groupby(["period", "method"])
                .agg(mean_pct_new_language=("pct_new_language", "mean"))
                .reset_index()
                .round(2))

    return {"by_paradox": by_paradox, "overall": overall, "pre_post": pre_post}


def run(cfg: dict) -> pd.DataFrame:
    """Full scoring stage: read keyword lists, score, save tables."""
    out_dir = Path(cfg["paths"]["tables_dir"])
    combined = pd.read_csv(Path(cfg["paths"]["keywords_dir"]) / "all_keywords_long.csv")

    scores = score_keywords(combined, cfg)
    save_csv(scores, out_dir / "new_language_by_window.csv")

    summaries = summarise(scores, cfg)
    save_csv(summaries["by_paradox"], out_dir / "new_language_by_paradox.csv")
    save_csv(summaries["overall"], out_dir / "new_language_overall.csv")
    save_csv(summaries["pre_post"], out_dir / "new_language_pre_post.csv")

    headline = summaries["overall"]
    main = headline[headline["sensitivity_level"] == cfg["keywords"]["top_n"]]
    log.info("Headline (top-%d) mean %% new language by method:", cfg["keywords"]["top_n"])
    for _, r in main.iterrows():
        log.info("   %-10s %5.2f%%", r["method"], r["mean_pct_new_language"])
    return scores
