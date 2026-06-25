"""
00 -- make a small SYNTHETIC bitcointalk-style corpus.

The real study uses ~2.2 million posts (~8 GB) that cannot ship in a public
repo. This script fabricates a small, realistic-looking sample so the entire
pipeline runs end-to-end out of the box and produces non-trivial results.

The synthetic posts deliberately contain:
  * new-language terms (and their spelling variants, to exercise word-mapping);
  * the word "bitcoin" (to verify it is removed);
  * forum artefacts -- rank labels, "merited by", merit scores, month names,
    usernames -- (to exercise the stopword builder);
  * dates spread across 2009-2022 (so every event window has posts).

Output: data/sample/sample_posts.csv   (the default `raw_corpus` in config.yaml)
"""
import random
from datetime import datetime, timedelta

import _paths  # noqa: F401  (puts src/ on the path)
import pandas as pd

from newlang.config import load_config, set_seed
from newlang.utils import get_logger, save_csv

log = get_logger("make_sample")

N_POSTS = 6000
START = datetime(2009, 8, 1)
END = datetime(2022, 9, 30)

COMMON = ("the a to of and i you it is are for in on this that with we they my "
          "people think really good time market price money buy sell trade "
          "value system network use just like want need know about more").split()

# New-language terms WITH natural surface variants (word-mapping will unify them)
NEWLANG = ["hodl", "wallet", "wallets", "cold wallet", "hot wallet", "mining",
           "mine", "altcoin", "alt coins", "blockchain", "block chain", "block",
           "satoshi", "sats", "exchange", "exchanges", "fud", "fomo", "coin",
           "coins", "market cap", "smart contract", "fork", "node", "ledger",
           "whale", "shill", "stablecoin", "dapp", "defi", "ethereum", "eth",
           "nft", "crypto", "cryptocurrency", "address", "addresses", "halving",
           "diamond hands", "paper hands", "rekt", "lambo", "dyor", "mooning"]

RANKS = ["Newbie", "Jr. Member", "Member", "Full Member", "Sr. Member",
         "Hero Member", "Legendary"]
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
TITLES = ["Why do you use Bitcoin?", "Is this a bubble?", "Regulation thread",
          "I AM HODLING", "Best wallet?", "Mining rig help", "Price discussion",
          "Anonymity vs trust", "Store of value debate", "ETF good or bad?"]


def random_date() -> datetime:
    span = (END - START).days
    # Mild skew toward later years (more activity over time), but full coverage.
    frac = random.random() ** 0.7
    return START + timedelta(days=int(frac * span),
                             seconds=random.randint(0, 86399))


def make_post(date: datetime) -> dict:
    user = f"user{random.randint(1000, 9999)}"
    rank = random.choice(RANKS)
    # Earlier posts get a slightly higher dose of new language.
    years_in = (date - START).days / 365.25
    n_newlang = random.randint(4, 9) if years_in < 6 else random.randint(2, 6)

    words = random.choices(COMMON, k=random.randint(20, 45))
    words += random.choices(NEWLANG, k=n_newlang)
    if random.random() < 0.6:
        words.append("bitcoin")
    if random.random() < 0.3:
        words.append("btc")
    random.shuffle(words)

    # Forum artefacts the stopword builder must strip.
    artefacts = f"{rank} merited by {user} (3) {random.choice(MONTHS)}"
    text = artefacts + " " + " ".join(words)
    return {
        "date": date.strftime("%Y-%m-%d %H:%M:%S"),
        "title": random.choice(TITLES),
        "text": text,
        "source": "bitcoin talk forum",
        "author": user,
        "rank": rank,
    }


def main():
    cfg = load_config()
    set_seed(cfg["random_seed"])
    rows = [make_post(random_date()) for _ in range(N_POSTS)]
    df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    save_csv(df, cfg["paths"]["raw_corpus"])
    log.info("Wrote %s synthetic posts spanning %s to %s",
             f"{len(df):,}", df['date'].min()[:10], df['date'].max()[:10])


if __name__ == "__main__":
    main()
