"""
run_answers.py -- end-to-end answer quality (retrieval + LLM).

For every question we generate an answer with rag/generate.py and score it:

  exact_match, f1    SQuAD's official metrics against the gold answers
                     (citation markers like [1] are removed first).
  judge              An LLM grades the answer against the gold answers:
                       2 = correct, 1 = partially correct, 0 = wrong / declined.
                     EM is strict (e.g. "the Denver Broncos" vs "Denver
                     Broncos" is fine, but "Broncos, from Denver" scores 0), so
                     the judge catches correct answers phrased differently.
                     LLM judges make mistakes too: spot-check by hand!
                     (filter the CSV and read ~20 rows; report the agreement)
  citation_ok        Did the answer cite at least one chunk from a relevant
                     document?
  declined           Did the system say "I don't know based on the corpus"?
                     For questions with NO relevant document, declining is
                     the CORRECT behavior (decline_correct = 1).

Outputs (one pair of files per configuration, e.g. bge_para_hnsw):
    results/answers_per_question_<model>_<chunker>_<index>.csv
    results/answers_summary_<model>_<chunker>_<index>.csv

Usage:
    python -m eval.run_answers                          # all questions (slow: 1-2 LLM calls each)
    python -m eval.run_answers --sets team partner      # just the hand-written ones
    python -m eval.run_answers --limit 50 --no-judge    # quick check
"""

import argparse
import re

import pandas as pd
from tqdm import tqdm

from eval.common import add_sets_argument, load_questions, results_path
from eval.metrics import (best_over_golds, cited_source_numbers, exact_match,
                          strip_citations, token_f1)
from rag import config
from rag.generate import answer_question, call_llm, get_llm_client
from rag.retrieve import Retriever

JUDGE_PROMPT = """You are grading a question-answering system.

Question: {question}
Correct answer(s): {gold}
System's answer: {answer}

Grade the system's answer:
2 = correct (means the same as a correct answer, even if worded differently)
1 = partially correct (contains the right answer plus wrong information, or is incomplete)
0 = wrong, or the system said it doesn't know

Reply with only the digit 0, 1 or 2."""


def judge(client, question: str, golds: list[str], answer: str) -> int | None:
    reply = call_llm(client,
                     JUDGE_PROMPT.format(question=question, gold=" | ".join(golds),
                                         answer=strip_citations(answer)),
                     system_prompt="You are a strict, fair grader.", max_tokens=5)
    match = re.search(r"[012]", reply)
    return int(match.group()) if match else None   # None = the judge replied nonsense


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=config.DEFAULT_MODEL, choices=list(config.MODELS))
    parser.add_argument("--chunker", default=config.DEFAULT_CHUNKER, choices=config.CHUNKERS)
    parser.add_argument("--index", default="hnsw", choices=["flat", "hnsw"])
    add_sets_argument(parser)
    parser.add_argument("--limit", type=int, default=None, help="max questions PER SET")
    parser.add_argument("--no-judge", action="store_true", help="skip the LLM judge")
    args = parser.parse_args()

    retriever = Retriever(args.model, args.chunker, args.index)
    client = get_llm_client()
    questions = load_questions(retriever.con, args.sets)
    if args.limit:
        questions = (pd.DataFrame(questions).groupby("question_set").head(args.limit)
                     .to_dict("records"))

    rows = []
    for q in tqdm(questions, desc=f"answering with {retriever.name}"):
        result = answer_question(q["question"], retriever, client)
        answer, hits = result["answer"], result["hits"]
        golds = list(q["gold_answers"])
        relevant = set(q["relevant_doc_ids"])
        answerable = bool(relevant)

        # Which documents did the answer cite? [n] refers to hits[n-1].
        # A declined answer ("I don't know ... [1-5]") cites nothing as evidence.
        cited_docs = set() if result["declined"] else {
            hits[n - 1]["doc_id"] for n in cited_source_numbers(answer) if 1 <= n <= len(hits)}

        row = {
            "question_set": q["question_set"], "q_id": q["q_id"], "author": q["author"],
            "question": q["question"], "gold_answers": " | ".join(golds),
            "answer": answer, "declined": int(result["declined"]),
            "decline_reason": result["decline_reason"],
            "answerable": int(answerable),
            "top1_score": round(hits[0]["score"], 4) if hits else None,
            "retrieved_docs": " | ".join(dict.fromkeys(h["doc_id"] for h in hits)),
            "relevant_doc_ids": " | ".join(relevant),
            "retrieval_hit@5": int(bool(relevant & {h["doc_id"] for h in hits})) if answerable else None,
            "citation_ok": int(bool(relevant & cited_docs)) if answerable else None,
            "retrieval_ms": round(result["retrieval_ms"], 1),
            "llm_ms": round(result["llm_ms"], 1),
        }
        if answerable:
            row["exact_match"] = best_over_golds(exact_match, strip_citations(answer), golds)
            row["f1"] = best_over_golds(token_f1, strip_citations(answer), golds)
            row["judge"] = None if args.no_judge else (
                0 if result["declined"] else judge(client, q["question"], golds, answer))
        else:
            row["decline_correct"] = int(result["declined"])
        rows.append(row)

    df = pd.DataFrame(rows)
    df.insert(0, "config", retriever.name)
    df.insert(1, "llm", config.LLM_MODEL)
    tag = f"{args.model}_{args.chunker}_{args.index}"   # so each configuration gets its own files
    df.to_csv(results_path(f"answers_per_question_{tag}.csv", args.sets), index=False)

    # One summary row per question set. (mean() skips empty cells, so EM/F1
    # are averaged over answerable questions only, decline_correct over the rest.)
    summary_cols = {"n": ("q_id", "count"), "answerable": ("answerable", "sum")}
    for col in ["exact_match", "f1", "judge", "citation_ok", "retrieval_hit@5",
                "declined", "decline_correct", "retrieval_ms", "llm_ms"]:
        if col in df:
            summary_cols[col] = (col, "mean")
    summary = df.groupby("question_set").agg(**summary_cols).round(3).reset_index()
    if "judge" in summary:
        summary = summary.rename(columns={"judge": "judge_mean_0to2"})
    summary.insert(0, "config", retriever.name)
    summary.insert(1, "llm", config.LLM_MODEL)
    summary.to_csv(results_path(f"answers_summary_{tag}.csv", args.sets), index=False)
    print()
    print(summary.to_string(index=False))
    print(f"\nwrote {results_path(f'answers_summary_{tag}.csv', args.sets)} (+ per-question file)")


if __name__ == "__main__":
    main()
