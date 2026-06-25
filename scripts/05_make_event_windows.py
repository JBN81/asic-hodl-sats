"""05 -- slice the processed corpus into 6-month pre/post event windows."""
import argparse

import _paths  # noqa: F401
import pandas as pd
from newlang.config import load_config, set_seed
from newlang.events import make_windows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["random_seed"])
    df = pd.read_csv(cfg["paths"]["processed_corpus"],
                     parse_dates=[cfg["corpus"]["date_col"]])
    make_windows(df, cfg, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
