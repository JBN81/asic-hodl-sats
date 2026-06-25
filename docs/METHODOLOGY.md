# Methodology

This document explains *how* each step of the pipeline works and *what it
measures*. It is written to stand on its own, so a reader who has not seen the
paper can understand the logic.

## 1. The research logic

The study treats the spread of an innovation as a *communication* problem.
When something genuinely new appears, the words needed to describe it often do
not yet exist, so a community has to invent them. The paper argues that this
**new language** is the mechanism through which communities resolve the
*paradoxes* an innovation raises (privacy vs. trust, freedom vs. regulation,
currency vs. store-of-value, etc.), and that resolving those paradoxes is what
lets the innovation diffuse.

To test this empirically we need to (a) identify moments when a paradox was
most active, (b) read what the community said around those moments, (c) find
the most important words in that conversation, and (d) measure how many of
those words are new language. The pipeline operationalises exactly that:

- **Five paradoxes**, each tied to **four touchstone events** (20 events total)
  — see `config/events.yaml`.
- For each event, a **6-month window before** and a **6-month window after**
  (40 windows total).
- **Three keyword methods** per window, for robustness.
- A **new-language dictionary** to score the keyword lists.

## 2. Data collection

Posts come from the *Bitcoin Discussion* board of `bitcointalk.org`, the forum
started by Bitcoin's creator. They are real-time conversations among adopters,
potential adopters, and developers — an unusually transparent record of an
innovation diffusing. The paper collected ~2.2M posts (~8 GB) through Q3 2022
with custom Python web-scraping. `src/newlang/scrape.py` reproduces this with a
polite, resumable scraper.

## 3. The dictionary of new language

The list of "new language" is not invented ad hoc. Following lexicographic
practice, the authors built a **Language-for-Specific-Purposes (LSP)
dictionary**: they gathered 20+ published crypto glossaries ("source
dictionaries") and kept only terms that appeared in **at least three** of them.
This guards against idiosyncratic or fringe terms. The study term *bitcoin*
itself is excluded (it is the search criterion); *crypto* is kept as a common
shorthand. The result is the **90 terms** in
`data/dictionary/dictionary_new_language.csv`.

## 4. Word mapping (not stemming)

The same concept appears in many surface forms while a community is still
negotiating spelling and spacing: `altcoin`, `altcoins`, `alt coin`,
`alt coins`. Standard NLP would *stem* or *lemmatize* to collapse these — but
that would also distort or destroy the very neologisms we are studying (e.g.
stemming could merge or mangle `hodl`, `mooning`, `rekt`). So instead we use an
explicit, curated **word-mapping table** (`config/word_mappings.yaml`) that
unifies known variants onto a canonical form and leaves everything else
untouched.

## 5. Stopwords

"Stopwords" are non-meaningful tokens we remove before counting. Two sources:

1. **NLTK's English stopword list** (`the`, `a`, `is`, …).
2. **A large custom list** of forum artefacts. The scrape glued board metadata
   onto post text: user rank labels (`newbie`, `member`, `legendary`), merit
   scores in parentheses, `meritedby<username>`, thread navigation (`Re:`,
   `Quote from:`), month names, URLs, and tens of thousands of usernames. In
   the paper this list grew past **375,000 tokens**. `stopwords.py` rebuilds it
   by scanning the corpus vocabulary for artefact patterns and unioning with
   NLTK.

## 6. Preprocessing

Each post is lowercased; URLs and any token containing `bitcoin` are removed;
punctuation, emoji, and numerals are stripped (keeping only `a–z` and spaces);
the text is tokenized on whitespace (**no** stemming/lemmatizing); and
stopwords and 1-character tokens are dropped. The result is the
`processed_text` column the extractors consume.

## 7. Keyword extraction (three methods)

Using three methods that range from naive to modern makes the central finding
hard to dismiss as an artefact of any single technique.

### 7.1 Frequency
The simplest baseline: count tokens in a window and keep the 25 most common.
Transparent and assumption-free; the paper controls for document length and
corpus size when comparing across windows of different sizes.

### 7.2 TF-IDF (Term Frequency × Inverse Document Frequency)
TF-IDF scores a word high when it is **frequent in this window** but **rare
across the whole corpus**, which surfaces words that are *distinctive* to a
moment rather than just globally common.

- **TF**: how often a term appears in a document.
- **IDF**: `log(N / df)`, where `N` is the number of documents and `df` is how
  many documents contain the term — large when the term is rare.
- **TF-IDF = TF × IDF**, summed across the posts in a window; the 25
  highest-scoring terms are kept.

Crucially, the vectorizer is **fit on the entire corpus** so that "rare"
reflects all of Bitcoin's history, then each window is scored against that
global vocabulary (implemented with scikit-learn's `TfidfVectorizer`).

### 7.3 YAKE (Yet Another Keyword Extractor)
An **unsupervised** extractor that needs no training corpus. For each candidate
word it combines five statistical features — **casing, position in the text,
term frequency, how varied its surrounding context is, and how many different
sentences it appears in** — into a single score. **Lower scores mean more
important**, so we sort ascending and keep the top 25. We use single-word
keywords (`n=1`), deduplication threshold `0.9`, and seed `412` for
reproducibility.

## 8. New-language scoring (the core measurement)

For each window and method we take the top-N keywords and count how many are
new language. A keyword counts as new language if its normalised form (lowercase,
letters only) is in the **match set** built from the dictionary plus the
canonical word-mapping forms. We report, per window:

- `n_new_language` — how many of the top-N keywords are new language;
- `pct_new_language` — that as a percentage.

We then average across windows and paradoxes (`new_language_by_paradox.csv`,
`new_language_overall.csv`) and compare **pre- vs post-event**
(`new_language_pre_post.csv`). A **sensitivity analysis** repeats the scoring at
the top-25, 20, 15, and 10 thresholds to confirm the result is not an artefact
of the cutoff.

The paper's robust finding: **≥ ~11% of the most important keywords are new
language**, in every window and under every method, and the share **rises after
contentious events** — consistent with the theory that communities mobilise new
language to negotiate paradoxes.

## 9. First appearance / emergence (Figure 2)

To see *when* the language was born, we record the date each dictionary word
reaches a small usage threshold (default 5 uses, so a single typo doesn't
count) and then count how many new words first appear each calendar quarter.
The bar chart of those counts is the emergence timeline (Figure 2).

## 10. Diffusion proxies (Figures 3–4)

The paper also illustrates Bitcoin's overall diffusion with two external
series — Google Search interest and the number of active Bitcoin addresses.
These come from outside the forum corpus; drop those series into
`data/` and extend `viz.py` to chart them if you want to reproduce Figures 3–4.

## 11. Reproducibility

Seed **412** everywhere; every intermediate artefact is written to disk; each
stage checkpoints so runs can resume; and all behaviour is governed by
`config/`. Two people running the same config on the same data get the same
numbers.
