"""
common.py -- small helpers shared by the evaluation scripts.
"""

from rag import config


def load_questions(con, question_sets: list[str] | None = None) -> list[dict]:
    """Read eval_questions from DuckDB as a list of dicts."""
    sql = "SELECT q_id, question, relevant_doc_ids, author, gold_answers, question_set FROM eval_questions"
    params = []
    if question_sets:
        sql += " WHERE question_set IN (SELECT unnest(?))"
        params = [question_sets]
    sql += " ORDER BY question_set, q_id"
    columns = ["q_id", "question", "relevant_doc_ids", "author", "gold_answers", "question_set"]
    questions = [dict(zip(columns, row)) for row in con.execute(sql, params).fetchall()]
    if not questions:
        raise SystemExit("No evaluation questions found -- run `python -m eval.load_questions` first.")
    return questions


def results_path(filename: str, question_sets: list[str] | None = None):
    """Where to save a result file. If the evaluation ran on only some
    question sets, their names are added to the file name
    (e.g. retrieval_summary_team.csv) so it doesn't overwrite the full run."""
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if question_sets:
        stem, dot, ext = filename.rpartition(".")
        filename = f"{stem}_{'_'.join(sorted(question_sets))}{dot}{ext}"
    return config.RESULTS_DIR / filename


def add_sets_argument(parser) -> None:
    """The --sets option shared by all evaluation scripts."""
    parser.add_argument("--sets", nargs="+", default=None,
                        choices=["team", "partner", "squad_dev"],
                        help="only evaluate these question sets (default: all)")
