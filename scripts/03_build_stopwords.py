"""03 -- build the NLTK + custom (forum-artefact) stopword list."""
import argparse

import _paths  # noqa: F401
from newlang.build_dataframe import build_corpus
from newlang.config import load_config, set_seed
from newlang.stopwords import build_custom_stopwords
from newlang.word_mapping import apply_word_mapping


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["random_seed"])
    df = apply_word_mapping(build_corpus(cfg), cfg)   # loads stage-1/2 checkpoints
    build_custom_stopwords(df, cfg, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
