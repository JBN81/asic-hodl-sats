"""08 -- find when each new word first appears (Figure 2 data)."""
import argparse

import _paths  # noqa: F401
from newlang.config import load_config, set_seed
from newlang import first_appearance


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["random_seed"])
    first_appearance.run(cfg)


if __name__ == "__main__":
    main()
