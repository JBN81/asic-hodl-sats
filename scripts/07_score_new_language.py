"""07 -- score what % of each keyword list is new language (the core result)."""
import argparse

import _paths  # noqa: F401
from newlang.config import load_config, set_seed
from newlang import new_language


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["random_seed"])
    new_language.run(cfg)


if __name__ == "__main__":
    main()
