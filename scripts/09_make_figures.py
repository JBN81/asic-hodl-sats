"""09 -- render the figures (Figure 2 + new-language summaries)."""
import argparse

import _paths  # noqa: F401
from newlang.config import load_config, set_seed
from newlang import viz


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["random_seed"])
    viz.generate_all(cfg)


if __name__ == "__main__":
    main()
