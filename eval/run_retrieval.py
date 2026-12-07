"""
run_retrieval.py -- retrieval quality for every configuration.

For each configuration (embedding model x chunker x index type) and each
question set (team / partner / squad_dev) we compute:
    recall@5, recall@10, MRR      (document level -- see eval/metrics.py)

Questions with no relevant documents (the "should decline" ones) are
skipped here: there is nothing to retrieve for them.

Outputs:
    results/retrieval_summary.csv       one row per (configuration, question set)
    results/retrieval_per_question.csv  one row per (configuration, question)
                                        -> use this for the failure analysis

Usage:
    python -m eval.run_retrieval
    python -m eval.run_retrieval --models bge --chunkers para --indexes flat
"""

import argparse

import pandas as pd

from eval.common import add_sets_argument, load_questions, results_path
from eval.metrics import recall_at_k, reciprocal_rank
from rag import config
from rag.db import connect
from rag.embed import load_model
from rag.retrieve import Retriever

K_MAX = 10   # retrieve 10 chunks once, then compute @5 and @10 from them


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(config.MODELS), choices=list(config.MODELS))
    parser.add_argument("--chunkers", nargs="+", default=config.CHUNKERS, choices=config.CHUNKERS)
    parser.add_argument("--indexes", nargs="+", default=["flat", "hnsw"], choices=["flat", "hnsw"])
    parser.add_argument("--ef", type=int, default=config.DEFAULT_EF_SEARCH, help="HNSW efSearch")
    add_sets_argument(parser)
    args = parser.parse_args()

    con = connect(read_only=True)
    questions = [q for q in load_questions(con, args.sets) if q["relevant_doc_ids"]]
    texts = [q["question"] for q in questions]

    per_question = []
    for model_key in args.models:
        encoder = load_model(model_key)            # load each model once
        for chunker in args.chunkers:
            for index_kind in args.indexes:
                retriever = Retriever(model_key, chunker, index_kind, args.ef, con=con, encoder=encoder)
                print(f"evaluating {retriever.name} on {len(questions)} questions")
                all_hits = retriever.search_many(texts, K_MAX)

                for q, hits in zip(questions, all_hits):
                    relevant = q["relevant_doc_ids"]
                    first_hit = next((h for h in hits if h["doc_id"] in relevant), None)
                    per_question.append({
                        "model": model_key, "chunker": chunker, "index": index_kind,
                        "question_set": q["question_set"], "q_id": q["q_id"],
                        "question": q["question"],
                        "relevant_doc_ids": "|".join(relevant),
                        "recall@5": recall_at_k(hits, relevant, 5),
                        "recall@10": recall_at_k(hits, relevant, 10),
                        "rr": reciprocal_rank(hits, relevant),
                        "first_relevant_rank": first_hit["rank"] if first_hit else None,
                        "top1_doc": hits[0]["doc_id"] if hits else None,
                        "top1_chunk": hits[0]["chunk_id"] if hits else None,
                        "top1_score": hits[0]["score"] if hits else None,
                    })

    df = pd.DataFrame(per_question)
    df.to_csv(results_path("retrieval_per_question.csv", args.sets), index=False)

    # Average per (configuration, question set). The mean of the reciprocal ranks is the MRR.
    summary = (df.groupby(["model", "chunker", "index", "question_set"])
                 .agg(n=("q_id", "count"),
                      recall_at_5=("recall@5", "mean"),
                      recall_at_10=("recall@10", "mean"),
                      mrr=("rr", "mean"))
                 .round(3)
                 .reset_index())
    summary.to_csv(results_path("retrieval_summary.csv", args.sets), index=False)
    print()
    print(summary.to_string(index=False))
    print(f"\nwrote {results_path('retrieval_summary.csv', args.sets)} (+ per-question file)")


if __name__ == "__main__":
    main()
