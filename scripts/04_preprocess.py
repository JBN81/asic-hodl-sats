"""04 -- clean text + remove stopwords -> `processed_text`."""
import argparse

import _paths  # noqa: F401
from newlang.build_dataframe import build_corpus
from newlang.config import load_config, set_seed
from newlang.preprocess import preprocess_corpus
from newlang.stopwords import load_stopwords
from newlang.word_mapping import apply_word_mapping


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["random_seed"])
    df = apply_word_mapping(build_corpus(cfg), cfg)   # loads checkpoints
    stop = load_stopwords(cfg)                         # built in stage 3
    preprocess_corpus(df, cfg, stop, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
