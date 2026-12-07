"""
tune_threshold.py -- pick the similarity threshold for declining.

The system declines without asking the LLM when the best chunk's cosine
similarity is below config.DECLINE_THRESHOLD[model]. To choose that number,
we look at the top-1 similarity for:
    * answerable questions   (we want to KEEP these: score above threshold)
    * unanswerable questions (we want to DECLINE these: score below threshold)
and print, for a range of thresholds, what fraction of each group would be
handled correctly. Pick a threshold that declines most unanswerable
questions while losing very few answerable ones, then put it in config.py.

This needs some unanswerable questions in eval/questions/team.jsonl
(relevant_titles: []). Without them we can only show the answerable side.

The LLM itself also declines when the sources don't contain the answer, so
the threshold only has to catch the clearly off-topic questions; keep it
on the low side.

Usage:
    python -m eval.tune_threshold --model bge --chunker para
"""

import argparse

import numpy as np

from eval.common import add_sets_argument, load_questions
from rag import config
from rag.retrieve import Retriever


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=config.DEFAULT_MODEL, choices=list(config.MODELS))
    parser.add_argument("--chunker", default=config.DEFAULT_CHUNKER, choices=config.CHUNKERS)
    add_sets_argument(parser)
    args = parser.parse_args()

    retriever = Retriever(args.model, args.chunker, "flat")
    questions = load_questions(retriever.con, args.sets)
    hits = retriever.search_many([q["question"] for q in questions], 1)
    top1 = np.array([h[0]["score"] for h in hits])
    answerable = np.array([bool(q["relevant_doc_ids"]) for q in questions])

    print(f"Top-1 cosine similarity, {retriever.name}")
    for label, mask in [("answerable", answerable), ("unanswerable", ~answerable)]:
        if mask.any():
            p = np.percentile(top1[mask], [5, 25, 50, 75, 95])
            print(f"  {label:13s} n={mask.sum():4d}  5%={p[0]:.3f} 25%={p[1]:.3f} "
                  f"median={p[2]:.3f} 75%={p[3]:.3f} 95%={p[4]:.3f}")
        else:
            print(f"  {label:13s} n=   0  (add some to eval/questions/team.jsonl!)")

    print("\nthreshold | answerable kept | unanswerable declined")
    for t in np.arange(0.20, 0.80, 0.05):
        kept = (top1[answerable] >= t).mean()
        declined = (top1[~answerable] < t).mean() if (~answerable).any() else float("nan")
        marker = "  <- current" if abs(t - config.DECLINE_THRESHOLD[args.model]) < 1e-9 else ""
        print(f"   {t:.2f}   |      {kept:6.1%}     |       {declined:6.1%}{marker}")


if __name__ == "__main__":
    main()
