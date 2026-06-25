"""
run_all -- execute the entire pipeline end-to-end, in order.

    python scripts/run_all.py                 # uses config/config.yaml
    python scripts/run_all.py --overwrite      # recompute every stage
    python scripts/run_all.py --config my.yaml # point at the real 8 GB corpus

If the configured raw corpus is missing, the bundled synthetic sample is
generated automatically so a fresh clone "just works".
"""
import argparse
import runpy
from pathlib import Path

import _paths  # noqa: F401
import pandas as pd

from newlang.build_dataframe import build_corpus
from newlang.config import load_config, set_seed
from newlang.events import make_windows
from newlang.keywords import extract_all
from newlang.preprocess import preprocess_corpus
from newlang.stopwords import build_custom_stopwords
from newlang.utils import Timer, get_logger
from newlang.word_mapping import apply_word_mapping
from newlang import first_appearance, new_language, viz

log = get_logger("run_all")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["random_seed"])
    ow = args.overwrite

    # Auto-generate the synthetic sample if the raw corpus is missing.
    if not Path(cfg["paths"]["raw_corpus"]).exists():
        log.info("Raw corpus not found -- generating synthetic sample first.")
        runpy.run_path(str(Path(__file__).parent / "00_make_sample_data.py"),
                       run_name="__main__")

    with Timer("FULL PIPELINE"):
        with Timer("01 build corpus"):
            df = build_corpus(cfg, overwrite=ow)
        with Timer("02 word mapping"):
            df = apply_word_mapping(df, cfg, overwrite=ow)
        with Timer("03 stopwords"):
            build_custom_stopwords(df, cfg, overwrite=ow)
        with Timer("04 preprocess"):
            from newlang.stopwords import load_stopwords
            df = preprocess_corpus(df, cfg, load_stopwords(cfg), overwrite=ow)
        with Timer("05 event windows"):
            make_windows(df, cfg, overwrite=ow)
        with Timer("06 keyword extraction"):
            extract_all(cfg)
        with Timer("07 new-language scoring"):
            new_language.run(cfg)
        with Timer("08 first appearance"):
            first_appearance.run(cfg)
        with Timer("09 figures"):
            viz.generate_all(cfg)

    # Print the headline result.
    overall = pd.read_csv(Path(cfg["paths"]["tables_dir"]) / "new_language_overall.csv")
    main_lvl = overall[overall["sensitivity_level"] == cfg["keywords"]["top_n"]]
    log.info("=" * 60)
    log.info("HEADLINE: mean %% of top-%d keywords that are NEW LANGUAGE",
             cfg["keywords"]["top_n"])
    for _, r in main_lvl.iterrows():
        log.info("    %-10s %5.2f%%", r["method"], r["mean_pct_new_language"])
    log.info("Outputs in: %s", cfg["paths"]["tables_dir"])
    log.info("=" * 60)


if __name__ == "__main__":
    main()
