"""
Stage 6 -- keywords
===================
Extract the top-N keywords from every event window using THREE methods, exactly
as in the paper:

  1. Frequency  -- the N most common tokens (a transparent baseline).
  2. TF-IDF     -- Term Frequency x Inverse Document Frequency. The vectorizer
                   is fit on the WHOLE corpus so that "inverse document
                   frequency" reflects how rare a word is across all of Bitcoin
                   history; each window is then scored against that global
                   vocabulary and the highest-summed terms are kept.
  3. YAKE       -- an unsupervised, statistics-based keyword extractor. It needs
                   no training corpus and returns LOW scores for the MOST
                   important words (we sort ascending).

Each method writes:
  * <method>_keywords_wide.csv  -- one column per window, keywords down the rows
  * <method>_keywords_long.csv  -- tidy: method, window, rank, keyword, score
And everything is concatenated into outputs/keywords/all_keywords_long.csv.

Why three methods? Robustness. The paper's central claim -- that >=~11% of the
most important keywords are *new language* -- holds across all three, from a
naive frequency count to modern ML, which makes the finding hard to dismiss as
a method artefact.
"""

from __future__ import annotations

from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from .config import get_n_cores
from .utils import get_logger, save_csv

log = get_logger(__name__)


# ---------------------------------------------------------------------------
# 1. Frequency
# ---------------------------------------------------------------------------
def frequency_keywords(texts: list[str], top_n: int) -> list[tuple[str, float]]:
    """Return the ``top_n`` most frequent tokens and their raw counts."""
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(str(text).split())
    return [(w, float(c)) for w, c in counter.most_common(top_n)]


# ---------------------------------------------------------------------------
# 2. TF-IDF  (fit globally, score per window)
# ---------------------------------------------------------------------------
def tfidf_keywords(corpus_texts: list[str],
                   window_texts: dict[str, list[str]],
                   top_n: int, cfg: dict) -> dict[str, list[tuple[str, float]]]:
    """Fit one TF-IDF model on the full corpus, then rank each window."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    params = cfg["keywords"].get("tfidf", {})
    vectorizer = TfidfVectorizer(
        sublinear_tf=params.get("sublinear_tf", False),
        norm=params.get("norm", "l2"),
    )
    # Fit on the whole corpus so IDF reflects global rarity (paper's approach).
    safe_corpus = [t if isinstance(t, str) else "" for t in corpus_texts]
    vectorizer.fit(safe_corpus)
    features = np.array(vectorizer.get_feature_names_out())

    results: dict[str, list[tuple[str, float]]] = {}
    for key, texts in window_texts.items():
        safe = [t if isinstance(t, str) else "" for t in texts]
        if not any(safe):
            results[key] = []
            continue
        matrix = vectorizer.transform(safe)
        # Sum each term's TF-IDF across all posts in the window.
        scores = np.asarray(matrix.sum(axis=0)).ravel()
        order = np.argsort(scores)[::-1][:top_n]
        results[key] = [(features[i], float(scores[i])) for i in order if scores[i] > 0]
    return results


# ---------------------------------------------------------------------------
# 3. YAKE  (per-window, parallelised across cores)
# ---------------------------------------------------------------------------
def _yake_window(args: tuple, processed_col: str, top_n: int,
                 language: str, max_ngram: int, dedup: float,
                 seed: int) -> tuple[str, list[tuple[str, float]]]:
    """Worker: extract YAKE keywords for one window CSV. Module-level so it can
    be pickled and sent to a worker process."""
    import random
    import yake

    key, path = args
    random.seed(seed)  # reproducibility inside each worker (seed 412)
    df = pd.read_csv(path)
    if processed_col not in df.columns or df.empty:
        return key, []
    text = " ".join(df[processed_col].astype(str).tolist())

    extractor = yake.KeywordExtractor(
        lan=language, n=max_ngram, dedupLim=dedup, top=top_n, features=None
    )
    keywords = extractor.extract_keywords(text)         # [(kw, score), ...]
    keywords.sort(key=lambda kw: kw[1])                 # LOW score = MORE important
    return key, [(kw, float(score)) for kw, score in keywords[:top_n]]


def yake_keywords(manifest: pd.DataFrame, cfg: dict) -> dict[str, list[tuple[str, float]]]:
    """Run YAKE on every window in parallel."""
    from concurrent.futures import ProcessPoolExecutor, as_completed

    yk = cfg["keywords"]["yake"]
    worker = partial(
        _yake_window,
        processed_col=cfg["corpus"]["processed_col"],
        top_n=cfg["keywords"]["top_n"],
        language=yk.get("language", "en"),
        max_ngram=yk.get("max_ngram_size", 1),
        dedup=yk.get("deduplication_threshold", 0.9),
        seed=cfg.get("random_seed", 412),
    )
    items = list(zip(manifest["window_key"], manifest["path"]))
    n_cores = get_n_cores(cfg.get("n_cores"))

    results: dict[str, list[tuple[str, float]]] = {}
    if n_cores <= 1:
        for it in items:
            key, kws = worker(it)
            results[key] = kws
        return results

    with ProcessPoolExecutor(max_workers=n_cores) as executor:
        futures = {executor.submit(worker, it): it[0] for it in items}
        for future in as_completed(futures):
            key, kws = future.result()
            results[key] = kws
    return results


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
def _to_wide(results: dict[str, list[tuple[str, float]]],
             ordered_keys: list[str], top_n: int) -> pd.DataFrame:
    """Wide layout: one column per window, keywords ranked down the rows."""
    data = {}
    for key in ordered_keys:
        kws = [kw for kw, _ in results.get(key, [])][:top_n]
        kws += [""] * (top_n - len(kws))
        data[key] = kws
    return pd.DataFrame(data, index=[f"rank_{i+1}" for i in range(top_n)])


def _to_long(results: dict[str, list[tuple[str, float]]], method: str,
             manifest: pd.DataFrame) -> pd.DataFrame:
    """Tidy layout: one row per (method, window, rank, keyword, score)."""
    meta = manifest.set_index("window_key")[["paradox_id", "event_id", "period"]].to_dict("index")
    rows = []
    for key, kws in results.items():
        info = meta.get(key, {})
        for rank, (kw, score) in enumerate(kws, start=1):
            rows.append({
                "method": method,
                "window_key": key,
                "paradox_id": info.get("paradox_id"),
                "event_id": info.get("event_id"),
                "period": info.get("period"),
                "rank": rank,
                "keyword": kw,
                "score": score,
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def extract_all(cfg: dict) -> pd.DataFrame:
    """Run all three extractors over all windows and save every output."""
    processed_col = cfg["corpus"]["processed_col"]
    date_col = cfg["corpus"]["date_col"]
    top_n = int(cfg["keywords"]["top_n"])
    out_dir = Path(cfg["paths"]["keywords_dir"])

    # Load the processed corpus (needed to fit the global TF-IDF model).
    corpus = pd.read_csv(cfg["paths"]["processed_corpus"])
    corpus_texts = corpus[processed_col].astype(str).tolist()

    # Load the window manifest and each window's processed text.
    manifest = pd.read_csv(Path(cfg["paths"]["windows_dir"]) / "_manifest.csv")
    ordered_keys = manifest["window_key"].tolist()
    window_texts: dict[str, list[str]] = {}
    for key, path in zip(manifest["window_key"], manifest["path"]):
        wdf = pd.read_csv(path)
        window_texts[key] = (wdf[processed_col].astype(str).tolist()
                             if processed_col in wdf.columns else [])

    long_frames = []

    # 1. Frequency
    log.info("Extracting FREQUENCY keywords...")
    freq = {k: frequency_keywords(t, top_n) for k, t in window_texts.items()}
    save_csv(_to_wide(freq, ordered_keys, top_n),
             out_dir / "frequency_keywords_wide.csv", index=True)
    fl = _to_long(freq, "frequency", manifest)
    save_csv(fl, out_dir / "frequency_keywords_long.csv")
    long_frames.append(fl)

    # 2. TF-IDF
    log.info("Extracting TF-IDF keywords (global fit)...")
    tfidf = tfidf_keywords(corpus_texts, window_texts, top_n, cfg)
    save_csv(_to_wide(tfidf, ordered_keys, top_n),
             out_dir / "tfidf_keywords_wide.csv", index=True)
    tl = _to_long(tfidf, "tfidf", manifest)
    save_csv(tl, out_dir / "tfidf_keywords_long.csv")
    long_frames.append(tl)

    # 3. YAKE
    log.info("Extracting YAKE keywords (parallel)...")
    yake_res = yake_keywords(manifest, cfg)
    save_csv(_to_wide(yake_res, ordered_keys, top_n),
             out_dir / "yake_keywords_wide.csv", index=True)
    yl = _to_long(yake_res, "yake", manifest)
    save_csv(yl, out_dir / "yake_keywords_long.csv")
    long_frames.append(yl)

    combined = pd.concat(long_frames, ignore_index=True)
    save_csv(combined, out_dir / "all_keywords_long.csv")
    log.info("Keyword extraction complete: %s keyword rows across 3 methods",
             f"{len(combined):,}")
    return combined
