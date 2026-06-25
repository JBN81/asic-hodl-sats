"""
Stage 3 -- stopwords
====================
Build the stopword list used to filter out non-meaningful tokens before
keyword extraction.

The paper's list grew to 375,000+ tokens because the Bitcoin-Talk scrape glued
forum *artefacts* onto the post text: user rank labels ("newbie", "member",
"legendary"), merit scores in parentheses, "meritedby<username>", thread
navigation ("Re:", "Quote from:"), month names, URLs, and tens of thousands of
usernames. None of those are "new language", so they must be removed.

This module reproduces that logic in two parts:
  * a small, explicit STATIC list (ranks, nav words, months); plus
  * an automatic HARVEST that scans the corpus vocabulary and adds any token
    matching a forum-artefact pattern (merit tags, rank-fused usernames, ...).
The union (plus NLTK's English stopwords) is saved to
data/interim/custom_stopwords.csv so later stages just load it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .utils import get_logger, save_csv

log = get_logger(__name__)

# Forum rank labels (and the words they are built from).
_RANKS = [
    "brand new", "newbie", "jr. member", "jr member", "member", "full member",
    "sr. member", "sr member", "hero member", "legendary", "founder", "staff",
    "moderator", "global moderator", "administrator", "copper member", "vip",
]

# Thread-navigation / metadata words injected by the board + scraper.
_NAV = [
    "re", "quote", "from", "reply", "topic", "posts", "post", "posted", "on",
    "merit", "merited", "meritedby", "activity", "offlineactivity", "offline",
    "online", "pm", "am", "repost", "edit", "ignore", "rank", "title",
    "rebrand", "user", "users", "username",
]

_MONTHS = [
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
]

STATIC_STOPWORDS = set(
    w for phrase in (_RANKS + _NAV + _MONTHS) for w in phrase.split()
) | set(_RANKS + _NAV + _MONTHS)

# Patterns that flag a token as a forum artefact (and therefore a stopword).
_ARTIFACT_PATTERNS = [
    re.compile(r"meritedby", re.IGNORECASE),
    re.compile(r"offlineactivity", re.IGNORECASE),
    re.compile(r"buybitcoin", re.IGNORECASE),
    re.compile(r"\d", re.IGNORECASE),                 # any token containing a digit
    re.compile(r"(newbie|member|legendary|founder|moderator)", re.IGNORECASE),
    re.compile(r"(https?|ftp|www)", re.IGNORECASE),
]


def ensure_nltk_stopwords() -> set[str]:
    """Return NLTK's English stopwords, downloading them once if necessary."""
    try:
        from nltk.corpus import stopwords
        return set(stopwords.words("english"))
    except (LookupError, ImportError):
        try:
            import nltk
            nltk.download("stopwords", quiet=True)
            from nltk.corpus import stopwords
            return set(stopwords.words("english"))
        except Exception as exc:  # pragma: no cover - offline fallback
            log.warning("NLTK stopwords unavailable (%s); using a small fallback.", exc)
            return {
                "the", "a", "an", "and", "or", "but", "if", "then", "of", "to",
                "in", "on", "for", "with", "as", "is", "are", "was", "were", "be",
                "this", "that", "it", "i", "you", "he", "she", "they", "we", "my",
                "at", "by", "from", "so", "do", "does", "did", "not", "no", "yes",
            }


def build_custom_stopwords(df: pd.DataFrame, cfg: dict, overwrite: bool = False) -> set[str]:
    """Harvest forum-artefact tokens from the corpus and persist the full list.

    Scans the *unique* vocabulary (not every token) for speed, flags artefacts,
    and unions them with the static list and NLTK English stopwords.
    """
    text_col = cfg["corpus"]["text_col"]
    out_path = Path(cfg["paths"]["custom_stopwords"])

    if out_path.exists() and not overwrite:
        log.info("Loading existing custom stopwords: %s", out_path)
        return set(pd.read_csv(out_path)["stopword"].astype(str))

    log.info("Building stopword list (harvesting forum artefacts)...")
    vocab: set[str] = set()
    for text in df[text_col].astype(str):
        vocab.update(text.split())
    log.info("Corpus vocabulary: %s unique tokens", f"{len(vocab):,}")

    harvested = {
        tok for tok in vocab
        if any(p.search(tok) for p in _ARTIFACT_PATTERNS)
    }
    log.info("Flagged %s artefact tokens as stopwords", f"{len(harvested):,}")

    stop = harvested | STATIC_STOPWORDS | ensure_nltk_stopwords()
    stop = {w.strip().lower() for w in stop if w.strip()}

    save_csv(pd.DataFrame(sorted(stop), columns=["stopword"]), out_path)
    log.info("Final stopword list: %s tokens", f"{len(stop):,}")
    return stop


def load_stopwords(cfg: dict) -> set[str]:
    """Load the saved stopword list, or fall back to static + NLTK if absent."""
    path = Path(cfg["paths"]["custom_stopwords"])
    if path.exists():
        stop = set(pd.read_csv(path)["stopword"].astype(str))
    else:
        log.warning("No custom stopword file at %s; using static + NLTK only.", path)
        stop = STATIC_STOPWORDS | ensure_nltk_stopwords()
    # Always make sure the study term and obvious tokens are excluded.
    for extra in cfg["keywords"].get("drop_terms", []):
        stop.add(extra)
    return {w.strip().lower() for w in stop if w.strip()}
