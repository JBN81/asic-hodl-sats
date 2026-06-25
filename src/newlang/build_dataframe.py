"""
Stage 1 -- build_dataframe
==========================
Turn the raw scrape into ONE clean corpus DataFrame that every later stage
consumes.

What it does (mirrors the original `TextMappingRawBTCTalk` / `UncleanedDFCreation`
loading logic):
  * read the raw CSV (date, title, text, source);
  * keep only Bitcoin-Talk-forum rows (configurable);
  * join the thread TITLE onto the post TEXT (the title carries meaning too);
  * lowercase the text;
  * parse dates to timezone-naive datetimes;
  * drop empty/NaN posts;
  * sort chronologically.

Output: data/interim/01_corpus_combined.csv  (a checkpoint).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .utils import get_logger, save_csv

log = get_logger(__name__)


def build_corpus(cfg: dict, overwrite: bool = False) -> pd.DataFrame:
    """Load + clean the raw corpus and return it as a DataFrame."""
    cols = cfg["corpus"]
    raw_path = cfg["paths"]["raw_corpus"]
    out_path = Path(cfg["paths"]["interim_dir"]) / "01_corpus_combined.csv"

    if out_path.exists() and not overwrite:
        log.info("Loading existing combined corpus: %s", out_path)
        return pd.read_csv(out_path, parse_dates=[cols["date_col"]])

    log.info("Reading raw corpus: %s", raw_path)
    # Only read the columns we actually need (huge memory saving on 8 GB files).
    usecols = [c for c in
               [cols["date_col"], cols["title_col"], cols["text_col"], cols["source_col"]]
               if c]
    df = pd.read_csv(raw_path, usecols=lambda c: c in usecols, encoding="utf-8")

    # Optional: keep only forum posts (the study's unit of analysis).
    if cols.get("source_filter") and cols["source_col"] in df.columns:
        before = len(df)
        df = df[df[cols["source_col"]] == cols["source_filter"]].copy()
        log.info("Source filter '%s': kept %s / %s rows",
                 cols["source_filter"], f"{len(df):,}", f"{before:,}")

    # Join title onto text so thread titles (which carry new language too) count.
    if cols.get("title_col") and cols["title_col"] in df.columns:
        df[cols["text_col"]] = (
            df[cols["title_col"]].fillna("").astype(str)
            + " "
            + df[cols["text_col"]].fillna("").astype(str)
        )

    # Normalise text + dates.
    df[cols["text_col"]] = df[cols["text_col"]].astype(str).str.lower()
    df[cols["date_col"]] = pd.to_datetime(df[cols["date_col"]], errors="coerce")
    # Strip any timezone so all comparisons are naive (matches original code).
    try:
        df[cols["date_col"]] = df[cols["date_col"]].dt.tz_localize(None)
    except (TypeError, AttributeError):
        pass  # already tz-naive

    # Drop rows with no usable date or text.
    df = df.dropna(subset=[cols["date_col"], cols["text_col"]])
    df = df[df[cols["text_col"]].str.strip().ne("")]

    # Keep only the two columns the pipeline needs downstream.
    df = df[[cols["date_col"], cols["text_col"]]].sort_values(cols["date_col"])
    df = df.reset_index(drop=True)

    save_csv(df, out_path)
    log.info("Combined corpus: %s posts from %s to %s",
             f"{len(df):,}",
             df[cols["date_col"]].min().date(),
             df[cols["date_col"]].max().date())
    return df
