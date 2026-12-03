"""
embed.py -- STAGE 3: turn every chunk into a 384-number vector.

For each (model, chunker) pair we:
  1. read the chunks from DuckDB in a fixed order (ORDER BY chunk_id),
  2. run them through the sentence-embedding model,
  3. save the vectors as one matrix in data/vectors/<model>__<chunker>.npy
     (row i of the matrix = the i-th chunk),
  4. write one row per chunk into the `embeddings` table, including
     faiss_row = i. That row is how we get from "FAISS says row 1234 is
     close to the query" back to a chunk_id (and from there to a document).

Vectors are L2-normalized (length 1). For unit vectors, the inner product
IS the cosine similarity, so FAISS's fast inner-product search gives us
cosine search for free.

Usage:
    python -m rag.embed                          # all models x all chunkers
    python -m rag.embed --models bge --chunkers para
"""

import argparse
import csv
import time

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

from rag import config
from rag.db import connect


# ---------------------------------------------------------------------------
# Functions the rest of the pipeline also uses
# ---------------------------------------------------------------------------

def load_model(model_key: str) -> SentenceTransformer:
    """Load an embedding model by its short name ('minilm' or 'bge')."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(config.MODELS[model_key], device=device)
    # By default MiniLM silently cuts inputs at 256 tokens (incl. the 2
    # special tokens), which would chop the end off our 256-token windows
    # and off long paragraphs. Both models support 512 positions, so we
    # let both read up to 512 tokens to treat them the same way.
    model.max_seq_length = 512
    # On a GPU, use 16-bit floats inside the model: roughly 2-3x faster and
    # the resulting similarities differ only in the 3rd-4th decimal place.
    # (The vectors we save are still converted to float32 in embed_texts.)
    if device == "cuda":
        model.half()
    return model


def embed_texts(model: SentenceTransformer, texts: list[str], show_progress: bool = False) -> np.ndarray:
    """Embed passages (chunks). Returns a float32 matrix, one unit-length row per text."""
    vectors = model.encode(
        texts,
        batch_size=config.EMBED_BATCH_SIZE,
        normalize_embeddings=True,   # length 1 -> inner product == cosine similarity
        convert_to_numpy=True,
        show_progress_bar=show_progress,
    )
    return vectors.astype(np.float32)


def embed_queries(model: SentenceTransformer, model_key: str, queries: list[str]) -> np.ndarray:
    """Embed questions. Same as embed_texts, but BGE wants an instruction
    prefix in front of queries (and only queries)."""
    prefix = config.QUERY_PREFIX[model_key]
    return embed_texts(model, [prefix + q for q in queries])


def vector_path(model_key: str, chunker: str):
    return config.VECTOR_DIR / f"{model_key}__{chunker}.npy"


# ---------------------------------------------------------------------------
# Main: embed all chunks
# ---------------------------------------------------------------------------

def embed_config(model, model_key: str, chunker: str, force: bool) -> dict | None:
    # Embedding can take a long time. DuckDB allows only ONE process to have
    # the database open for writing, so we do NOT keep it open while the
    # model runs: open read-only -> read the chunks -> close -> embed ->
    # open for writing -> save the rows -> close. That way other scripts
    # (retrieval, the demo) can still use the database during embedding.
    con = connect(read_only=True)
    rows = con.execute(
        "SELECT chunk_id, text FROM chunks WHERE chunker = ? ORDER BY chunk_id", [chunker]
    ).fetchall()
    if not rows:
        print(f"[{model_key} / {chunker}] no chunks -- run `python -m rag.chunk` first.")
        con.close()
        return None

    # Skip if the vectors file exists and the table has a row for every chunk.
    n_recorded = con.execute("""
        SELECT count(*) FROM embeddings e JOIN chunks c USING (chunk_id)
        WHERE e.model = ? AND c.chunker = ?
    """, [model_key, chunker]).fetchall()[0][0]
    con.close()
    if vector_path(model_key, chunker).exists() and n_recorded == len(rows) and not force:
        print(f"[{model_key} / {chunker}] already embedded ({n_recorded} vectors) -- skipping.")
        return None

    chunk_ids = [r[0] for r in rows]
    texts = [r[1] for r in rows]

    print(f"[{model_key} / {chunker}] embedding {len(texts)} chunks on {model.device} ...")
    start = time.perf_counter()
    vectors = embed_texts(model, texts, show_progress=True)
    seconds = time.perf_counter() - start
    print(f"  done in {seconds:.1f}s ({len(texts) / seconds:.0f} chunks/s)")

    config.VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    np.save(vector_path(model_key, chunker), vectors)

    # Replace this (model, chunker)'s rows in the embeddings table.
    con = connect()
    con.execute("""
        DELETE FROM embeddings
        WHERE model = ? AND chunk_id IN (SELECT chunk_id FROM chunks WHERE chunker = ?)
    """, [model_key, chunker])
    new_rows = pd.DataFrame({  # noqa: F841 -- referenced by name in the SQL
        "chunk_id": chunk_ids,
        "model": model_key,
        "dim": vectors.shape[1],
        "faiss_row": np.arange(len(chunk_ids)),   # row i of the matrix <-> chunk_ids[i]
    })
    con.execute("""
        INSERT INTO embeddings (chunk_id, model, dim, faiss_row)
        SELECT chunk_id, model, dim, faiss_row FROM new_rows
    """)
    con.close()
    return {"model": model_key, "chunker": chunker, "n_chunks": len(texts),
            "embed_seconds": round(seconds, 2), "device": str(model.device)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=list(config.MODELS), choices=list(config.MODELS))
    parser.add_argument("--chunkers", nargs="+", default=config.CHUNKERS, choices=config.CHUNKERS)
    parser.add_argument("--force", action="store_true", help="re-embed even if vectors exist")
    args = parser.parse_args()

    connect().close()   # make sure the database and tables exist
    timings = []
    for model_key in args.models:
        model = load_model(model_key)
        for chunker in args.chunkers:
            result = embed_config(model, model_key, chunker, args.force)
            if result:
                timings.append(result)

    # Save embedding times for the report.
    if timings:
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out = config.RESULTS_DIR / "embed_times.csv"
        write_header = not out.exists()
        with open(out, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(timings[0]))
            if write_header:
                writer.writeheader()
            writer.writerows(timings)
        print(f"embedding times appended to {out}")


if __name__ == "__main__":
    main()
