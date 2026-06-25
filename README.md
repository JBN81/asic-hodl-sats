# ASIC, Hodl, Sats — New Language & the Diffusion of Innovation

A clean, reproducible reconstruction of the computational pipeline behind the paper:

> **ASIC, Hodl, Sats: New Language, Common Ground, and the Diffusion of Innovation**
> Jesse-Burton Nicholson, Sharon A. Alvarez, Arielle Newman, Narayan Ramasubbu

![python](https://img.shields.io/badge/python-3.10%2B-blue) ![license](https://img.shields.io/badge/license-MIT-green) ![status](https://img.shields.io/badge/reproducible-seed%20412-success)

---

## What this project does

The paper asks a question about how brand-new innovations spread: **does the
community around an innovation literally invent new language to make sense of
it, and does that new language show up most where the innovation is most
contested?**

To answer it empirically, this pipeline takes ~2.2 million Bitcoin-Talk forum
posts (2009–2022), zooms in on **6-month windows before and after 20 historical
"touchstone" events** (organized around five recurring *paradoxes*), extracts
the most important keywords in each window using **three independent methods**,
and measures **how many of those keywords are "new language"** drawn from a
hand-built 90-term dictionary of crypto neologisms (*hodl, sats, wallet,
blockchain, altcoin, …*).

The headline finding in the paper: across all three methods and all time
windows, **at least ~11% of the most important keywords are new language**, and
that share *rises* right after contentious events — evidence that communities
mint and adopt new words precisely when they need to negotiate meaning.

This repository reproduces every step of that measurement, end-to-end, with a
small synthetic dataset bundled so it runs out of the box.

---

## Quickstart (runs on bundled sample data in ~5 seconds)

```bash
# 1. install dependencies
pip install -r requirements.txt

# 2. run the entire pipeline (auto-generates a synthetic sample on first run)
python scripts/run_all.py
```

You'll see a final summary like:

```
HEADLINE: mean % of top-25 keywords that are NEW LANGUAGE
    frequency  24.00%
    tfidf      23.70%
    yake       48.70%
```

(The synthetic sample is deliberately dense with new-language terms, so its
percentages run higher than the real corpus's ~11%. Point the pipeline at the
real data — see below — to reproduce the paper's numbers.)

All results land in `outputs/` (keyword lists, scored tables, and figures).

---

## Running on the real corpus

The real corpus (~8 GB, 2.2M posts) is **not** included. To run on it, edit one
line in `config/config.yaml`:

```yaml
paths:
  raw_corpus: "/Volumes/YourDrive/BitcoinComplete.csv"   # <- point here
```

The raw CSV needs these columns (extra columns are ignored):

| column   | meaning                                   |
|----------|-------------------------------------------|
| `date`   | post timestamp                            |
| `title`  | thread title (joined onto the post text)  |
| `text`   | post body                                 |
| `source` | data source label (filtered to forum)     |

Then run `python scripts/run_all.py --overwrite`. Every stage checkpoints to
disk, so a long run can be stopped and resumed without losing work.

> Don't have a corpus yet? `src/newlang/scrape.py` is a documented, polite,
> resumable Bitcoin-Talk scraper that produces exactly this schema.

---

## Repository structure

```
asic-hodl-sats/
├── config/
│   ├── config.yaml              # all paths + parameters (edit here, not the code)
│   ├── events.yaml              # the 5 paradoxes × 4 touchstone events
│   └── word_mappings.yaml       # spelling/spacing variants → canonical forms
├── data/
│   ├── dictionary/
│   │   └── dictionary_new_language.csv   # the 90 new-language terms
│   └── sample/                  # small synthetic corpus (committed)
├── src/newlang/                 # the analysis package (one module per stage)
│   ├── config.py  utils.py
│   ├── scrape.py                # 0  (optional) data collection
│   ├── build_dataframe.py       # 1  raw scrape → clean corpus
│   ├── word_mapping.py          # 2  consolidate term variants
│   ├── stopwords.py             # 3  NLTK + custom forum-artefact stopwords
│   ├── preprocess.py            # 4  clean text → processed_text
│   ├── events.py                # 5  6-month pre/post windows
│   ├── keywords.py              # 6  Frequency / TF-IDF / YAKE
│   ├── new_language.py          # 7  % of keywords that are new language
│   ├── first_appearance.py      # 8  when each new word first appears (Fig 2)
│   └── viz.py                   # figures
├── scripts/                     # thin, numbered command-line runners
│   ├── 00_make_sample_data.py … 09_make_figures.py
│   └── run_all.py               # runs the whole pipeline in order
├── outputs/                     # keyword lists, scored tables, figures
├── docs/
│   ├── METHODOLOGY.md           # how each method works + what it measures
│   └── PIPELINE.md              # map of the original dissertation scripts → here
├── requirements.txt   LICENSE   CITATION.cff
```

---

## The pipeline at a glance

| # | Stage | Module | What it produces |
|---|-------|--------|------------------|
| 0 | Scrape (optional) | `scrape.py` | raw forum posts CSV |
| 1 | Build corpus | `build_dataframe.py` | one clean post per row |
| 2 | Word mapping | `word_mapping.py` | variants unified (`alt coins`→`altcoin`) |
| 3 | Stopwords | `stopwords.py` | NLTK + forum-artefact stoplist |
| 4 | Preprocess | `preprocess.py` | `processed_text` (no punctuation/numbers/stopwords) |
| 5 | Event windows | `events.py` | 40 pre/post window datasets |
| 6 | Keywords | `keywords.py` | top-25 keywords per window × 3 methods |
| 7 | New-language scoring | `new_language.py` | % new language per window/paradox |
| 8 | First appearance | `first_appearance.py` | new-word emergence timeline (Fig 2) |

See **[docs/METHODOLOGY.md](docs/METHODOLOGY.md)** for *how* and *why* each
method works, and **[docs/PIPELINE.md](docs/PIPELINE.md)** for how this clean
repo maps onto the original dissertation scripts.

---

## Reproducibility & engineering notes

- **Single random seed (412)** is set in every script (`numpy`, `random`,
  scikit-learn, YAKE) so runs are byte-for-byte reproducible.
- **Every intermediate result is saved** to `data/interim/`, `data/processed/`,
  and `outputs/` — nothing is computed and thrown away.
- **Checkpointing**: each stage skips work whose output already exists; pass
  `--overwrite` to force recomputation.
- **Multi-core**: text-heavy stages run across all CPU cores (`n_cores` in
  config; auto-clamped to what your machine has). The workload is CPU-bound, so
  it scales with cores rather than GPU.
- **Config-driven**: paths, event dates, the dictionary, and every parameter
  live in `config/` — you rarely need to touch the Python.

---

## Citation

If you use this software or its methodology, please cite the paper (see
`CITATION.cff`).

## License

MIT — see [LICENSE](LICENSE).
