"""
metrics.py -- the scoring functions used by the evaluation scripts.

Retrieval metrics (labels are at the DOCUMENT level):
  recall@k : of the relevant documents, what fraction appear among the
             documents of the top-k retrieved chunks?
             (Most questions have exactly one relevant document, so this is
             1 if the right article shows up in the top k, else 0.)
  MRR      : 1 / (rank of the first chunk that comes from a relevant
             document), or 0 if none does. Averaged over questions.
             Rewards putting the right article FIRST, not just in the top k.

Answer metrics (the official SQuAD v1.1 definitions):
  exact match : 1 if the normalized answer equals a normalized gold answer.
  token F1    : word overlap between answer and gold answer (partial credit).
  "Normalized" = lowercase, no punctuation, no a/an/the, single spaces.
"""

import re
import string
from collections import Counter


# ---------------------------------------------------------------------------
# Retrieval
# ---------------------------------------------------------------------------

def recall_at_k(hits: list[dict], relevant_doc_ids: list[str], k: int) -> float:
    """hits = ranked list of {"doc_id": ...} (one per retrieved chunk)."""
    retrieved_docs = {h["doc_id"] for h in hits[:k]}
    relevant = set(relevant_doc_ids)
    return len(relevant & retrieved_docs) / len(relevant)


def reciprocal_rank(hits: list[dict], relevant_doc_ids: list[str]) -> float:
    relevant = set(relevant_doc_ids)
    for rank, h in enumerate(hits, start=1):
        if h["doc_id"] in relevant:
            return 1.0 / rank
    return 0.0


# ---------------------------------------------------------------------------
# Answers (copied in spirit from the official SQuAD v1.1 evaluation script)
# ---------------------------------------------------------------------------

# A citation marker: square brackets holding numbers, commas, spaces and
# ranges, e.g. [1]  [2, 3]  [1-5]
CITATION = r"\[([\d,\s\-–]+)\]"


def strip_citations(answer: str) -> str:
    """Remove citation markers like [1], [2, 3] or [1-5] before scoring."""
    return re.sub(CITATION, "", answer).strip()


def normalize_answer(text: str) -> str:
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, gold: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(gold))


def token_f1(prediction: str, gold: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(gold).split()
    common = Counter(pred_tokens) & Counter(gold_tokens)   # words in both (with counts)
    n_same = sum(common.values())
    if n_same == 0:
        return 0.0
    precision = n_same / len(pred_tokens)
    recall = n_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def best_over_golds(metric, prediction: str, golds: list[str]) -> float:
    """SQuAD gives several acceptable answers; we take the best score."""
    return max((metric(prediction, g) for g in golds), default=0.0)


def cited_source_numbers(answer: str) -> list[int]:
    """'Denver Broncos [1][3]' -> [1, 3];  '... [2-4]' -> [2, 3, 4]"""
    numbers = []
    for group in re.findall(CITATION, answer):
        for part in group.split(","):
            ends = [int(n) for n in re.findall(r"\d+", part)]
            if len(ends) == 2:                       # a range like 2-4
                numbers += list(range(ends[0], ends[1] + 1))
            else:
                numbers += ends
    return numbers
