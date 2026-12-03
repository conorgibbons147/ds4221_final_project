"""
ingest.py -- STAGE 1: load source documents into the `documents` table.

Two sources:
  1. SQuAD v1.1 (train + dev): 490 Wikipedia articles. These are the
     articles our evaluation questions are about.
  2. Distractors: other Wikipedia articles that the questions are NOT about.
     They make the search harder (and realistic): the index has to find the
     right article among ~200,000 paragraphs, not among 20,000.

Usage:
    python -m rag.ingest                      # full size (~200k distractor paragraphs)
    python -m rag.ingest --distractors 5000   # small, fast version for development

Documents are written once and never rewritten: re-running this script
skips any doc_id that is already in the table.
"""

import argparse
import json
from datetime import datetime
from urllib.parse import quote, unquote

import pandas as pd
import requests
from tqdm import tqdm

from rag import config
from rag.db import connect


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def download(url: str, dest) -> None:
    """Download `url` to the file `dest`, unless we already have it."""
    if dest.exists():
        print(f"  already downloaded: {dest.name}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  downloading {url}")
    # stream=True downloads in pieces so a big file doesn't need to fit in RAM.
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
            for piece in r.iter_content(chunk_size=1 << 20):
                f.write(piece)
                bar.update(len(piece))
        tmp.rename(dest)  # only rename when complete, so a crash never leaves half a file


def clean_title(raw_title: str) -> str:
    """SQuAD titles look like 'Super_Bowl_50' or 'Beyonc%C3%A9'.
    Turn them into normal text: 'Super Bowl 50', 'Beyoncé'."""
    return unquote(raw_title).replace("_", " ").strip()


def make_doc_id(title: str, version: str) -> str:
    """Stable document id: 'wiki:<Title_With_Underscores>@<version>'.
    The version is part of the id so that a newer copy of the same article
    would get a different id instead of silently replacing the old one."""
    return f"wiki:{title.replace(' ', '_')}@{version}"


def wiki_url(title: str) -> str:
    return "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"))


def one_line(text: str) -> str:
    """Collapse all whitespace (including newlines) inside a paragraph to
    single spaces. We use a blank line to separate paragraphs inside
    documents.body, so a paragraph must never contain a newline itself."""
    return " ".join(text.split())


def insert_documents(con, rows: list[dict]) -> int:
    """Insert document rows, skipping doc_ids that already exist.

    Instead of inserting row by row (slow), we put the rows into a pandas
    DataFrame and let DuckDB read the whole DataFrame in one SQL statement.
    DuckDB can query a pandas DataFrame directly by its Python variable name.
    """
    if not rows:
        return 0
    new_docs = pd.DataFrame(rows)  # noqa: F841 -- used by name inside the SQL below
    before = con.execute("SELECT count(*) FROM documents").fetchall()[0][0]
    con.execute("""
        INSERT OR IGNORE INTO documents
            (doc_id, source, title, ingested_at, squad_split, url, body)
        SELECT doc_id, source, title, ingested_at, squad_split, url, body
        FROM new_docs
    """)
    after = con.execute("SELECT count(*) FROM documents").fetchall()[0][0]
    return after - before


# ---------------------------------------------------------------------------
# 1. SQuAD articles
# ---------------------------------------------------------------------------

def load_squad_articles() -> list[dict]:
    """Read train + dev SQuAD JSON and return one dict per article."""
    rows = []
    now = datetime.now()
    for split, url in config.SQUAD_URLS.items():
        path = config.RAW_DIR / f"squad-{split}-{config.SQUAD_VERSION}.json"
        download(url, path)
        squad = json.loads(path.read_text(encoding="utf-8"))

        # SQuAD format: data -> list of articles; each article has a title
        # and a list of paragraphs; each paragraph has a "context" (the text)
        # and the questions asked about it.
        for article in squad["data"]:
            title = clean_title(article["title"])
            paragraphs = [one_line(p["context"]) for p in article["paragraphs"]]
            rows.append({
                "doc_id": make_doc_id(title, config.SQUAD_VERSION),
                "source": "squad",
                "title": title,
                "ingested_at": now,
                "squad_split": split,
                "url": wiki_url(title),
                # Paragraphs separated by a blank line. The paragraph chunker
                # splits on exactly this separator.
                "body": "\n\n".join(paragraphs),
            })
    return rows


# ---------------------------------------------------------------------------
# 2. Distractor articles
# ---------------------------------------------------------------------------

def load_distractors(con, target_paragraphs: int, squad_titles: set[str]) -> list[dict]:
    """Take articles from one shard of a Wikipedia dump until we have
    `target_paragraphs` usable paragraphs.

    Articles whose title matches a SQuAD article are skipped. Otherwise the
    same article would be in the corpus twice under two doc_ids, and a
    "correct" retrieval of the distractor copy would be scored as a miss.
    """
    path = config.RAW_DIR / "wikipedia-shard-00000.parquet"
    download(config.WIKI_PARQUET_URL, path)

    # DuckDB reads parquet files directly with read_parquet(); no pandas needed.
    # We pull rows in batches of 1,000 so we never hold the whole shard in memory.
    # We use a separate cursor because DuckDB won't let the main connection do
    # other work while this half-read result is still open.
    result = con.cursor()
    result.execute("SELECT title, url, text FROM read_parquet(?)", [str(path)])

    rows = []
    n_paragraphs = 0
    now = datetime.now()
    with tqdm(total=target_paragraphs, desc="distractor paragraphs") as bar:
        while n_paragraphs < target_paragraphs:
            batch = result.fetchmany(1000)
            if not batch:
                print("  WARNING: ran out of articles in this shard before reaching the target.")
                break
            for title, url, text in batch:
                if title.lower() in squad_titles:
                    continue
                # In this dump each paragraph is on its own line; headings and
                # list items are short lines, which the word-count filter drops.
                paragraphs = [
                    one_line(line)
                    for line in text.split("\n")
                    if len(line.split()) >= config.MIN_WORDS_PER_PARAGRAPH
                ]
                paragraphs = paragraphs[: config.MAX_PARAGRAPHS_PER_DISTRACTOR]
                paragraphs = paragraphs[: target_paragraphs - n_paragraphs]  # don't overshoot
                if not paragraphs:
                    continue
                rows.append({
                    "doc_id": make_doc_id(title, config.WIKI_DUMP_VERSION),
                    "source": "wikipedia_distractor",
                    "title": title,
                    "ingested_at": now,
                    "squad_split": None,
                    "url": url,
                    "body": "\n\n".join(paragraphs),
                })
                n_paragraphs += len(paragraphs)
                bar.update(len(paragraphs))
                if n_paragraphs >= target_paragraphs:
                    break
    result.close()
    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--distractors", type=int, default=config.DEFAULT_DISTRACTOR_PARAGRAPHS,
                        help="number of distractor paragraphs to add (default: %(default)s)")
    args = parser.parse_args()

    con = connect()

    print("1) SQuAD articles")
    squad_rows = load_squad_articles()
    added = insert_documents(con, squad_rows)
    print(f"  added {added} SQuAD documents ({len(squad_rows)} in the files)")

    print("2) Distractor articles")
    already = con.execute(
        "SELECT count(*) FROM documents WHERE source = 'wikipedia_distractor'"
    ).fetchall()[0][0]
    if already:
        # Documents are never rewritten. To change the number of distractors,
        # delete data/rag.duckdb and run the pipeline again.
        print(f"  {already} distractor documents already ingested -- skipping.")
    else:
        squad_titles = {r["title"].lower() for r in squad_rows}
        distractor_rows = load_distractors(con, args.distractors, squad_titles)
        added = insert_documents(con, distractor_rows)
        print(f"  added {added} distractor documents")

    print("\nDocuments table now contains:")
    print(con.sql("""
        SELECT source, squad_split, count(*) AS n_documents
        FROM documents GROUP BY ALL ORDER BY ALL
    """))
    con.close()


if __name__ == "__main__":
    main()
