"""
Stage 0 (optional) -- scrape
============================
A documented reference implementation of the Bitcoin-Talk scraper described in
the paper ("custom Python web-scraping scripts", following Mitchell 2018). It
collects posts from the "Bitcoin Discussion" board of bitcointalk.org.

You usually do NOT need to run this -- the analysis pipeline starts from a CSV.
It is included so the data-collection step is fully reproducible and auditable.

Design goals
------------
  * Polite: a real User-Agent, a configurable delay between requests, and
    retries with backoff. Please respect the site's robots.txt and Terms of
    Service, and keep the request rate low.
  * Resumable: every topic already scraped is recorded in a checkpoint file, so
    you can stop and restart without losing or duplicating work.
  * Incremental: rows are appended to the output CSV as they are collected, so a
    crash never loses everything.

Output columns (the schema the rest of the pipeline expects):
    date, title, text, source, author, rank, topic_url

NOTE: HTML structure changes over time. The CSS selectors below reflect the
classic bitcointalk layout; if the site changes, update `parse_topic_page`.
"""

from __future__ import annotations

import csv
import time
from pathlib import Path

from .utils import ensure_dir, get_logger

log = get_logger(__name__)

BASE_URL = "https://bitcointalk.org/index.php"
SOURCE_LABEL = "bitcoin talk forum"
DEFAULT_HEADERS = {
    "User-Agent": "Mozilla/5.0 (research scraper; contact: you@example.com)"
}


def _get(session, url: str, params: dict | None = None,
         delay: float = 1.5, retries: int = 3):
    """GET a URL politely, with delay and exponential backoff on failure."""
    import requests  # imported lazily so the analysis pipeline needs no network deps

    for attempt in range(1, retries + 1):
        try:
            time.sleep(delay)  # be polite: never hammer the server
            resp = session.get(url, params=params, headers=DEFAULT_HEADERS, timeout=30)
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            wait = delay * (2 ** attempt)
            log.warning("Request failed (%s); retry %d/%d in %.1fs", exc, attempt, retries, wait)
            time.sleep(wait)
    log.error("Giving up on %s", url)
    return None


def parse_topic_page(html: str) -> list[dict]:
    """Extract posts from one topic page. Returns a list of post dicts.

    Selectors target the classic bitcointalk table layout. Each post lives in a
    row with the poster column (.poster_info) and the message column (.post).
    """
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")
    title_el = soup.select_one("title")
    title = title_el.get_text(strip=True) if title_el else ""

    posts = []
    for row in soup.select("td.poster_info"):
        author_el = row.select_one("b")
        author = author_el.get_text(strip=True) if author_el else ""
        # The poster_info cell also carries the rank label (Newbie, Member, ...).
        rank = row.get_text(" ", strip=True)

        # The message body is in the sibling .post cell of the same table block.
        block = row.find_parent("tr")
        body_el = block.select_one("div.post") if block else None
        text = body_el.get_text(" ", strip=True) if body_el else ""

        # The post date typically appears in a .smalltext element near the body.
        date_el = block.select_one("div.smalltext") if block else None
        date = date_el.get_text(" ", strip=True) if date_el else ""

        if text:
            posts.append({
                "date": date, "title": title, "text": text,
                "source": SOURCE_LABEL, "author": author, "rank": rank,
            })
    return posts


def scrape_board(board_id: int, out_csv: str, checkpoint_csv: str,
                 max_topics: int | None = None, delay: float = 1.5) -> Path:
    """Scrape a board's topics into ``out_csv`` (resumable via ``checkpoint_csv``).

    Parameters
    ----------
    board_id : the numeric board id (Bitcoin Discussion is board 1).
    out_csv : where post rows are appended.
    checkpoint_csv : records already-scraped topic URLs so reruns skip them.
    max_topics : stop after this many topics (handy for testing); None = all.
    delay : seconds to wait between requests (politeness).
    """
    import requests

    out_csv, checkpoint_csv = Path(out_csv), Path(checkpoint_csv)
    ensure_dir(out_csv)
    ensure_dir(checkpoint_csv)

    done: set[str] = set()
    if checkpoint_csv.exists():
        done = set(line.strip() for line in checkpoint_csv.read_text().splitlines() if line.strip())
        log.info("Resuming: %d topics already scraped", len(done))

    fieldnames = ["date", "title", "text", "source", "author", "rank", "topic_url"]
    new_file = not out_csv.exists()

    session = requests.Session()
    scraped = 0
    with open(out_csv, "a", newline="", encoding="utf-8") as fh, \
         open(checkpoint_csv, "a", encoding="utf-8") as ck:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        if new_file:
            writer.writeheader()

        board_offset = 0
        while True:
            board_resp = _get(session, BASE_URL,
                              params={"board": f"{board_id}.{board_offset}"}, delay=delay)
            if board_resp is None:
                break

            from bs4 import BeautifulSoup
            soup = BeautifulSoup(board_resp.text, "html.parser")
            topic_links = [a["href"] for a in soup.select("a[href*='topic=']")
                           if "topic=" in a.get("href", "")]
            topic_links = list(dict.fromkeys(topic_links))  # de-duplicate, keep order
            if not topic_links:
                log.info("No more topics found; stopping.")
                break

            for url in topic_links:
                if url in done:
                    continue
                resp = _get(session, url, delay=delay)
                if resp is None:
                    continue
                for post in parse_topic_page(resp.text):
                    post["topic_url"] = url
                    writer.writerow(post)
                ck.write(url + "\n")
                ck.flush()
                fh.flush()
                done.add(url)
                scraped += 1
                if scraped % 25 == 0:
                    log.info("Scraped %d topics so far...", scraped)
                if max_topics and scraped >= max_topics:
                    log.info("Reached max_topics=%d; stopping.", max_topics)
                    return out_csv

            board_offset += 40  # bitcointalk paginates boards in steps of 40

    log.info("Done. Scraped %d new topics into %s", scraped, out_csv)
    return out_csv
