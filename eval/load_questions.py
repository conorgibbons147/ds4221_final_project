"""
load_questions.py -- fill the `eval_questions` table.

Three question sets:
  team       eval/questions/team.jsonl     -- written by us, after reading the articles
  partner    eval/questions/partner.jsonl  -- the 10 questions from our partner team
  squad_dev  ~500 questions sampled from the official SQuAD dev set (supplementary)

JSONL = one JSON object per line. Each line of team.jsonl / partner.jsonl:
  {"q_id": "team-001",
   "question": "In what country is Normandy located?",
   "relevant_titles": ["Normans"],          # article titles, OR give "relevant_doc_ids"
   "gold_answers": ["France"],
   "author": "Will Wert"}

Titles are easier to write by hand than doc_ids, so we look them up here.
For a question that is NOT answerable from the corpus (the system should
decline), use "relevant_titles": [] and "gold_answers": [].

DuckDB can't enforce a foreign key on a list column, so this script does the
check itself: every relevant document must exist in `documents`, or we stop.

Usage:
    python -m eval.load_questions
"""

import json
import random
import re

import pandas as pd

from rag import config
from rag.db import connect

N_SQUAD_DEV = 500


def read_jsonl(path) -> list[dict]:
    if not path.exists():
        print(f"  (no file {path.name} -- skipping)")
        return []
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if line and not line.startswith("//"):     # allow blank lines and // comments
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path.name} line {line_no} is not valid JSON: {e}")
    return rows


def resolve_doc_ids(con, q: dict) -> list[str]:
    """Turn 'relevant_titles' into doc_ids (or check given doc_ids exist)."""
    if "relevant_doc_ids" in q:
        doc_ids = q["relevant_doc_ids"]
    else:
        doc_ids = []
        for title in q.get("relevant_titles", []):
            # Only SQuAD articles: those are the ones the questions are written about.
            found = con.execute(
                "SELECT doc_id FROM documents WHERE lower(title) = lower(?) AND source = 'squad'",
                [title],
            ).fetchall()
            if not found:
                raise SystemExit(f"Question {q['q_id']}: no SQuAD article titled {title!r}")
            doc_ids.append(found[0][0])

    # The "foreign key" check.
    for doc_id in doc_ids:
        if not con.execute("SELECT 1 FROM documents WHERE doc_id = ?", [doc_id]).fetchall():
            raise SystemExit(f"Question {q['q_id']}: doc_id {doc_id!r} is not in documents")
    return doc_ids


def hand_written_questions(con, filename: str, question_set: str) -> list[dict]:
    rows = []
    for q in read_jsonl(config.QUESTIONS_DIR / filename):
        rows.append({
            "q_id": q["q_id"],
            "question": q["question"],
            "relevant_doc_ids": resolve_doc_ids(con, q),
            "author": q["author"],
            "gold_answers": q.get("gold_answers", []),
            "question_set": question_set,
        })
    print(f"  {question_set}: {len(rows)} questions")
    return rows


def squad_dev_questions() -> list[dict]:
    """Sample SQuAD dev questions.

    SQuAD questions were written by people LOOKING AT one paragraph, so some
    only make sense with that paragraph in front of you ("What did the
    article say about ..."). We filter out the obviously context-dependent
    ones and very short ones, and take at most one question per paragraph so
    the sample covers many different paragraphs.
    """
    path = config.RAW_DIR / f"squad-dev-{config.SQUAD_VERSION}.json"
    squad = json.loads(path.read_text(encoding="utf-8"))
    context_words = re.compile(r"\b(passage|paragraph|article|text|author)\b", re.IGNORECASE)

    # Imported here to reuse the same title -> doc_id rules as ingestion.
    from rag.ingest import clean_title, make_doc_id

    rng = random.Random(config.SEED)
    candidates = []
    for article in squad["data"]:
        doc_id = make_doc_id(clean_title(article["title"]), config.SQUAD_VERSION)
        for paragraph in article["paragraphs"]:
            good = [qa for qa in paragraph["qas"]
                    if len(qa["question"].split()) >= 6 and not context_words.search(qa["question"])]
            if good:
                qa = rng.choice(good)              # one question per paragraph
                candidates.append({
                    "q_id": f"squad-{qa['id']}",
                    "question": qa["question"].strip(),
                    "relevant_doc_ids": [doc_id],
                    "author": "SQuAD",
                    # Deduplicate answers but keep their order.
                    "gold_answers": list(dict.fromkeys(a["text"] for a in qa["answers"])),
                    "question_set": "squad_dev",
                })
    sample = rng.sample(candidates, min(N_SQUAD_DEV, len(candidates)))
    print(f"  squad_dev: {len(sample)} questions (sampled from {len(candidates)} candidates)")
    return sample


def main():
    con = connect()
    print("Loading evaluation questions:")
    rows = (hand_written_questions(con, "team.jsonl", "team")
            + hand_written_questions(con, "partner.jsonl", "partner")
            + squad_dev_questions())

    ids = [r["q_id"] for r in rows]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise SystemExit(f"duplicate q_ids: {sorted(duplicates)}")

    # Replace the whole table: the JSONL files are the source of truth.
    con.execute("DELETE FROM eval_questions")
    new_questions = pd.DataFrame(rows)  # noqa: F841 -- referenced by name in the SQL
    con.execute("""
        INSERT INTO eval_questions
        SELECT q_id, question, relevant_doc_ids, author, gold_answers, question_set
        FROM new_questions
    """)
    print(con.execute("""
        SELECT question_set,
               count(*) AS n,
               count(*) FILTER (WHERE len(relevant_doc_ids) = 0) AS n_should_decline
        FROM eval_questions GROUP BY 1 ORDER BY 1
    """).df().to_string(index=False))
    con.close()


if __name__ == "__main__":
    main()
