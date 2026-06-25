"""
Stage 8b -- viz
===============
Turn the result tables into the paper's figures.

  * Figure 2  -- number of NEW words first appearing each quarter (emergence).
  * % new-language by paradox and method (the Table 3-7 story, as a chart).
  * % new-language pre- vs post-event (the "spike after events" observation).

Uses a non-interactive matplotlib backend so it runs on a headless server.
Figures are written to outputs/figures/.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # no display needed; just write PNGs
import matplotlib.pyplot as plt
import pandas as pd

from .utils import ensure_dir, get_logger

log = get_logger(__name__)


def plot_new_words_per_quarter(cfg: dict) -> Path:
    """Figure 2: bar chart of new-word arrivals per quarter."""
    path = Path(cfg["paths"]["tables_dir"]) / "new_words_per_quarter.csv"
    counts = pd.read_csv(path, parse_dates=["quarter"])
    out = Path(cfg["paths"]["figures_dir"]) / "fig2_new_words_per_quarter.png"
    ensure_dir(out)

    plt.figure(figsize=(14, 7))
    plt.bar(counts["quarter"], counts["n_new_words"], width=70, color="#2b6cb0")
    plt.xlabel("Quarter")
    plt.ylabel("Number of new words first appearing")
    plt.title("Emergence of New Language Over Time (Figure 2)")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    log.info("Saved figure -> %s", out)
    return out


def plot_newlang_by_paradox(cfg: dict) -> Path:
    """Grouped bars: mean % new language by paradox, one series per method."""
    path = Path(cfg["paths"]["tables_dir"]) / "new_language_by_paradox.csv"
    df = pd.read_csv(path)
    out = Path(cfg["paths"]["figures_dir"]) / "newlang_by_paradox.png"
    ensure_dir(out)

    pivot = df.pivot(index="paradox_id", columns="method",
                     values="mean_pct_new_language").fillna(0)
    ax = pivot.plot(kind="bar", figsize=(11, 6))
    ax.set_xlabel("Paradox")
    ax.set_ylabel("Mean % of top-25 keywords that are new language")
    ax.set_title("New Language by Paradox and Method")
    ax.legend(title="Method")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    log.info("Saved figure -> %s", out)
    return out


def plot_newlang_pre_post(cfg: dict) -> Path:
    """Bars comparing pre- vs post-event mean % new language by method."""
    path = Path(cfg["paths"]["tables_dir"]) / "new_language_pre_post.csv"
    df = pd.read_csv(path)
    out = Path(cfg["paths"]["figures_dir"]) / "newlang_pre_vs_post.png"
    ensure_dir(out)

    pivot = df.pivot(index="method", columns="period",
                     values="mean_pct_new_language").fillna(0)
    ax = pivot.plot(kind="bar", figsize=(9, 6))
    ax.set_xlabel("Method")
    ax.set_ylabel("Mean % new language (top-25)")
    ax.set_title("New Language: Pre- vs Post-Event")
    ax.legend(title="Period")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    log.info("Saved figure -> %s", out)
    return out


def generate_all(cfg: dict) -> list[Path]:
    """Produce every figure, skipping any whose source table is missing."""
    figs = []
    for fn in (plot_new_words_per_quarter, plot_newlang_by_paradox, plot_newlang_pre_post):
        try:
            figs.append(fn(cfg))
        except FileNotFoundError as exc:
            log.warning("Skipping a figure (missing input): %s", exc)
    return figs
