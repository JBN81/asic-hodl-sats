"""06 -- extract top-25 keywords per window with Frequency, TF-IDF and YAKE."""
import argparse

import _paths  # noqa: F401
from newlang.config import load_config, set_seed
from newlang.keywords import extract_all


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["random_seed"])
    extract_all(cfg)


if __name__ == "__main__":
    main()
