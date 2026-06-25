"""02 -- consolidate spelling/spacing variants onto canonical forms."""
import argparse

import _paths  # noqa: F401
from newlang.build_dataframe import build_corpus
from newlang.config import load_config, set_seed
from newlang.word_mapping import apply_word_mapping


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["random_seed"])
    df = build_corpus(cfg)                       # loads stage-1 checkpoint
    apply_word_mapping(df, cfg, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
