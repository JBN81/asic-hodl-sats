"""01 -- build the clean combined corpus from the raw scrape."""
import argparse

import _paths  # noqa: F401
from newlang.build_dataframe import build_corpus
from newlang.config import load_config, set_seed


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None, help="path to config.yaml")
    ap.add_argument("--overwrite", action="store_true", help="recompute even if output exists")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["random_seed"])
    build_corpus(cfg, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
