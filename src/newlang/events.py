"""
Stage 5 -- events
=================
Slice the processed corpus into a 6-month BEFORE and 6-month AFTER window
around each of the 20 touchstone events (5 paradoxes x 4 events).

That yields 40 datasets; each becomes one keyword list per extraction method.

Window definition (matches the original code):
    pre  = (event_date - 6 months, event_date]
    post = (event_date, event_date + 6 months]

Outputs:
  * data/interim/windows/pre_<event_id>.csv  and  post_<event_id>.csv
  * data/interim/windows/_manifest.csv   (one row per window: dates + counts)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml
from dateutil.relativedelta import relativedelta

from .utils import get_logger, save_csv

log = get_logger(__name__)


def load_events(cfg: dict) -> list[dict]:
    """Flatten config/events.yaml into a list of event records."""
    with open(cfg["paths"]["events"], "r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)

    events = []
    for paradox in data["paradoxes"]:
        for ev in paradox["events"]:
            events.append({
                "paradox_id": paradox["id"],
                "paradox_name": paradox["name"],
                "event_id": ev["id"],
                "date": pd.to_datetime(ev["date"]),
                "label": ev.get("label", ""),
            })
    log.info("Loaded %d events across %d paradoxes",
             len(events), len(data["paradoxes"]))
    return events


def make_windows(df: pd.DataFrame, cfg: dict, overwrite: bool = False) -> pd.DataFrame:
    """Write pre/post window CSVs for every event; return the manifest."""
    date_col = cfg["corpus"]["date_col"]
    months_before = int(cfg["events_window"]["months_before"])
    months_after = int(cfg["events_window"]["months_after"])
    windows_dir = Path(cfg["paths"]["windows_dir"])
    manifest_path = windows_dir / "_manifest.csv"

    if manifest_path.exists() and not overwrite:
        log.info("Loading existing window manifest: %s", manifest_path)
        return pd.read_csv(manifest_path)

    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col]).dt.tz_localize(None)

    manifest = []
    for ev in load_events(cfg):
        date = ev["date"]
        start = date - relativedelta(months=months_before)
        end = date + relativedelta(months=months_after)

        pre = df[(df[date_col] >= start) & (df[date_col] <= date)].copy()
        post = df[(df[date_col] > date) & (df[date_col] <= end)].copy()

        for period, part in (("pre", pre), ("post", post)):
            key = f"{period}_{ev['event_id']}"
            path = windows_dir / f"{key}.csv"
            save_csv(part, path)
            manifest.append({
                "window_key": key,
                "paradox_id": ev["paradox_id"],
                "event_id": ev["event_id"],
                "period": period,
                "event_date": date.date(),
                "window_start": start.date() if period == "pre" else date.date(),
                "window_end": date.date() if period == "pre" else end.date(),
                "n_posts": len(part),
                "path": str(path),
            })

    manifest_df = pd.DataFrame(manifest)
    save_csv(manifest_df, manifest_path)
    log.info("Built %d windows (avg %.0f posts each)",
             len(manifest_df), manifest_df["n_posts"].mean())
    return manifest_df
