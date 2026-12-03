"""
index.py -- STAGE 4: build the vector indexes with FAISS.

Two kinds of index, both using inner product (= cosine for our unit vectors):

  "flat"  faiss.IndexFlatIP  -- BRUTE FORCE. Compares the query with every
          single vector. Always returns the exact true top-k, but the work
          grows linearly with the corpus. This is our BASELINE.

  "hnsw"  faiss.IndexHNSWFlat -- APPROXIMATE nearest neighbor search (ANN).
          Builds a multi-layer graph where each vector links to ~M close
          neighbors. A query starts at the top layer and greedily walks
          toward closer and closer vectors, so it only looks at a small part
          of the corpus. Much less work per query, but it can occasionally
          miss a true neighbor. efSearch controls how many candidates the
          walk keeps around: higher = more accurate, slower. This is the
          index our system actually uses (the "product").

Same idea as the microvector index from Lab 9, but FAISS's C++ version.

Usage:
    python -m rag.index     # build + save HNSW indexes for every (model, chunker)
"""

import argparse
import csv
import time

import faiss
import numpy as np

from rag import config
from rag.embed import vector_path


def build_flat(vectors: np.ndarray) -> faiss.Index:
    """Brute-force index: just stores the vectors."""
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index


def build_hnsw(vectors: np.ndarray, m: int = config.HNSW_M,
               ef_construction: int = config.HNSW_EF_CONSTRUCTION) -> faiss.Index:
    """HNSW graph index."""
    index = faiss.IndexHNSWFlat(vectors.shape[1], m, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    index.add(vectors)   # this is where the graph gets built (the slow part)
    return index


def hnsw_path(model_key: str, chunker: str):
    return config.INDEX_DIR / f"{model_key}__{chunker}__hnsw_M{config.HNSW_M}.faiss"


def load_vectors(model_key: str, chunker: str) -> np.ndarray:
    path = vector_path(model_key, chunker)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found -- run `python -m rag.embed` first.")
    return np.load(path)


def get_index(model_key: str, chunker: str, kind: str,
              ef_search: int = config.DEFAULT_EF_SEARCH) -> faiss.Index:
    """Return a ready-to-search index.

    flat: rebuilt from the .npy file each time (that only copies the vectors,
          it takes well under a second, so we don't bother saving it).
    hnsw: loaded from disk, or built and saved if it doesn't exist yet.
    """
    if kind == "flat":
        return build_flat(load_vectors(model_key, chunker))

    if kind == "hnsw":
        path = hnsw_path(model_key, chunker)
        if path.exists():
            index = faiss.read_index(str(path))
        else:
            print(f"  building HNSW index for {model_key}/{chunker} (first time only) ...")
            index = build_hnsw(load_vectors(model_key, chunker))
            config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
            faiss.write_index(index, str(path))
        index.hnsw.efSearch = ef_search
        return index

    raise ValueError(f"unknown index kind {kind!r} (use 'flat' or 'hnsw')")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(config.MODELS), choices=list(config.MODELS))
    parser.add_argument("--chunkers", nargs="+", default=config.CHUNKERS, choices=config.CHUNKERS)
    args = parser.parse_args()

    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for model_key in args.models:
        for chunker in args.chunkers:
            vectors = load_vectors(model_key, chunker)

            start = time.perf_counter()
            build_flat(vectors)
            flat_seconds = time.perf_counter() - start

            start = time.perf_counter()
            hnsw = build_hnsw(vectors)
            hnsw_seconds = time.perf_counter() - start
            faiss.write_index(hnsw, str(hnsw_path(model_key, chunker)))

            print(f"[{model_key} / {chunker}] {len(vectors)} vectors: "
                  f"flat build {flat_seconds:.2f}s, HNSW build {hnsw_seconds:.1f}s")
            rows.append({"model": model_key, "chunker": chunker, "n_vectors": len(vectors),
                         "flat_build_s": round(flat_seconds, 3), "hnsw_build_s": round(hnsw_seconds, 2),
                         "hnsw_M": config.HNSW_M, "hnsw_efConstruction": config.HNSW_EF_CONSTRUCTION})

    # Save build times for the report.
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.RESULTS_DIR / "index_build_times.csv"
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"build times written to {out}")


if __name__ == "__main__":
    main()
