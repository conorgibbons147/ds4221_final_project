"""
bench_index.py -- brute force vs HNSW: speed, accuracy, and build time.

For one configuration (model + chunker) we measure:

  * build time       flat (just copies vectors) vs HNSW (builds the graph)
  * queries/second   searching ONE query at a time, like a live system would
  * ANN recall@10    of the true top-10 neighbors (from brute force), how
                     many did HNSW also return? 1.0 = identical to brute force.
                     This isolates the error the approximate index adds.
  * doc recall@5     the end-to-end metric: did a relevant ARTICLE come back
                     in the top 5? (Same as eval/run_retrieval.py.)

...for brute force and for HNSW at each efSearch value in
config.EF_SEARCH_SWEEP. Plotting QPS against ANN recall shows the
recall-vs-speed tradeoff, and which efSearch we should pick.

Query embedding time is measured separately: it is the same for both index
types, so we report it once instead of mixing it into the index QPS.

Outputs:
    results/index_benchmark_<model>_<chunker>.csv
    results/index_benchmark_<model>_<chunker>.png

Usage:
    python -m eval.bench_index --model bge --chunker para
"""

import argparse
import time

import faiss
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")   # draw to a file, no window needed
import matplotlib.pyplot as plt  # noqa: E402

from eval.common import add_sets_argument, load_questions, results_path  # noqa: E402
from eval.metrics import recall_at_k  # noqa: E402
from rag import config  # noqa: E402
from rag.embed import embed_queries  # noqa: E402
from rag.index import build_flat, build_hnsw, load_vectors  # noqa: E402
from rag.retrieve import Retriever  # noqa: E402

K = 10


def time_queries(index, query_vectors: np.ndarray, k: int, repeats: int = 3):
    """Search the queries one at a time; return (queries per second, results).
    We repeat the whole loop a few times so the timing isn't just noise."""
    start = time.perf_counter()
    for _ in range(repeats):
        rows = [index.search(query_vectors[i: i + 1], k)[1][0] for i in range(len(query_vectors))]
    seconds = time.perf_counter() - start
    return repeats * len(query_vectors) / seconds, np.array(rows)


def doc_recall_at_5(rows: np.ndarray, row_to_doc: list[str], questions: list[dict]) -> float:
    scores = []
    for q, ranked_rows in zip(questions, rows):
        hits = [{"doc_id": row_to_doc[r]} for r in ranked_rows if r != -1]
        scores.append(recall_at_k(hits, q["relevant_doc_ids"], 5))
    return float(np.mean(scores))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=config.DEFAULT_MODEL, choices=list(config.MODELS))
    parser.add_argument("--chunker", default=config.DEFAULT_CHUNKER, choices=config.CHUNKERS)
    parser.add_argument("--threads", type=int, default=1,
                        help="CPU threads for FAISS (1 = measure a single query stream)")
    add_sets_argument(parser)
    args = parser.parse_args()

    # We reuse a flat Retriever just for its model and its row -> doc lookup.
    retriever = Retriever(args.model, args.chunker, "flat")
    questions = [q for q in load_questions(retriever.con, args.sets) if q["relevant_doc_ids"]]
    vectors = load_vectors(args.model, args.chunker)
    print(f"{args.model}/{args.chunker}: {len(vectors)} vectors, {len(questions)} queries")

    # Query embedding time (same for every index type).
    start = time.perf_counter()
    for q in questions[:100]:
        embed_queries(retriever.encoder, args.model, [q["question"]])
    embed_ms = (time.perf_counter() - start) / min(100, len(questions)) * 1000
    query_vectors = embed_queries(retriever.encoder, args.model, [q["question"] for q in questions])
    print(f"query embedding: {embed_ms:.1f} ms per query")

    rows = []

    # --- Brute force baseline -------------------------------------------------
    start = time.perf_counter()
    flat = build_flat(vectors)
    flat_build = time.perf_counter() - start
    # Index BUILDS use all CPU cores, but we time QUERIES on --threads cores
    # (default 1) to measure one stream of live queries.
    build_threads = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(args.threads)
    flat_qps, true_rows = time_queries(flat, query_vectors, K)
    rows.append({"index": "flat", "efSearch": None, "build_s": flat_build, "qps": flat_qps,
                 "ann_recall@10": 1.0,
                 "doc_recall@5": doc_recall_at_5(true_rows, retriever.row_to_doc, questions)})
    print(f"flat: build {flat_build:.2f}s, {flat_qps:.0f} QPS")

    # --- HNSW at different efSearch values -------------------------------------
    faiss.omp_set_num_threads(build_threads)   # build with all cores
    start = time.perf_counter()
    hnsw = build_hnsw(vectors)
    hnsw_build = time.perf_counter() - start
    print(f"hnsw: build {hnsw_build:.1f}s (M={config.HNSW_M}, efConstruction={config.HNSW_EF_CONSTRUCTION})")

    faiss.omp_set_num_threads(args.threads)    # back to single-stream for timing
    for ef in config.EF_SEARCH_SWEEP:
        hnsw.hnsw.efSearch = ef
        qps, ann_rows = time_queries(hnsw, query_vectors, K)
        # Overlap between HNSW's top-10 and the true top-10, averaged over queries.
        overlap = np.mean([len(set(a) & set(t)) / K for a, t in zip(ann_rows, true_rows)])
        rows.append({"index": "hnsw", "efSearch": ef, "build_s": hnsw_build, "qps": qps,
                     "ann_recall@10": overlap,
                     "doc_recall@5": doc_recall_at_5(ann_rows, retriever.row_to_doc, questions)})
        print(f"hnsw efSearch={ef:4d}: {qps:8.0f} QPS, ANN recall@10 {overlap:.3f}")

    df = pd.DataFrame(rows)
    df.insert(0, "model", args.model)
    df.insert(1, "chunker", args.chunker)
    df.insert(2, "n_vectors", len(vectors))
    df["query_embed_ms"] = embed_ms
    df = df.round(4)
    out_csv = results_path(f"index_benchmark_{args.model}_{args.chunker}.csv", args.sets)
    df.to_csv(out_csv, index=False)

    # --- Plot: speed vs accuracy ------------------------------------------------
    fig, ax = plt.subplots(figsize=(6, 4))
    h = df[df["index"] == "hnsw"]
    ax.plot(h["ann_recall@10"], h["qps"], marker="o", label="HNSW (label = efSearch)")
    for _, r in h.iterrows():
        ax.annotate(str(int(r["efSearch"])), (r["ann_recall@10"], r["qps"]),
                    textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.scatter([1.0], [flat_qps], color="red", zorder=3, label="Brute force (IndexFlatIP)")
    ax.set_xlabel("ANN recall@10 (vs. brute force)")
    ax.set_ylabel("queries per second (log scale)")
    ax.set_yscale("log")
    ax.set_title(f"Recall vs speed: {args.model}/{args.chunker}, {len(vectors):,} vectors")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_png = results_path(f"index_benchmark_{args.model}_{args.chunker}.png", args.sets)
    fig.savefig(out_png, dpi=150)

    print()
    print(df.to_string(index=False))
    print(f"\nwrote {out_csv} and {out_png.name}")


if __name__ == "__main__":
    main()
