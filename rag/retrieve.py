"""
retrieve.py -- STAGE 5: given a question, find the top-k most similar chunks.

Path of a query:
  question --(embedding model)--> query vector
           --(FAISS index)------> top-k row numbers + similarity scores
           --(row -> chunk_id)--> chunk ids        (from the embeddings table)
           --(SQL JOIN)---------> chunk text + document title + URL
                                  (chunks.doc_id -> documents.doc_id)

That last JOIN is why the foreign key chunks.doc_id -> documents.doc_id
matters: every retrieved chunk can name the article it came from, so every
answer can cite its source.

Command-line usage (the "retrieval milestone"):
    python -m rag.retrieve "In what country is Normandy located?"
    python -m rag.retrieve "Who won Super Bowl 50?" --model minilm --chunker win256o32 --index flat -k 10
"""

import argparse
import time

from rag import config
from rag.db import connect
from rag.embed import embed_queries, load_model
from rag.index import get_index


class Retriever:
    """Holds everything needed to search one configuration:
    an embedding model + a chunking + an index type (flat or hnsw)."""

    def __init__(self, model_key: str = config.DEFAULT_MODEL,
                 chunker: str = config.DEFAULT_CHUNKER,
                 index_kind: str = "hnsw",
                 ef_search: int = config.DEFAULT_EF_SEARCH,
                 con=None, encoder=None):
        self.model_key = model_key
        self.chunker = chunker
        self.index_kind = index_kind
        # Callers may pass in an open connection / loaded model to share them
        # between several Retrievers (saves memory and loading time).
        self.con = con if con is not None else connect(read_only=True)
        self.encoder = encoder if encoder is not None else load_model(model_key)
        self.index = get_index(model_key, chunker, index_kind, ef_search)

        # Load the "row number -> (chunk_id, doc_id)" lookup ONCE, in faiss_row
        # order, so row_to_chunk[i] is the chunk whose vector is row i.
        rows = self.con.execute("""
            SELECT e.faiss_row, e.chunk_id, c.doc_id
            FROM embeddings e
            JOIN chunks c USING (chunk_id)
            WHERE e.model = ? AND c.chunker = ?
            ORDER BY e.faiss_row
        """, [model_key, chunker]).fetchall()
        self.row_to_chunk = [r[1] for r in rows]
        self.row_to_doc = [r[2] for r in rows]

        # Sanity check: the index and the table must describe the same vectors.
        # If someone re-chunked without re-embedding, this catches it.
        if len(rows) != self.index.ntotal or (rows and rows[-1][0] != len(rows) - 1):
            raise RuntimeError(
                f"embeddings table ({len(rows)} rows) does not match the index "
                f"({self.index.ntotal} vectors) for {model_key}/{chunker}. "
                "Re-run `python -m rag.embed --force` and `python -m rag.index`."
            )

    @property
    def name(self) -> str:
        return f"{self.model_key}/{self.chunker}/{self.index_kind}"

    def set_ef_search(self, ef: int) -> None:
        if self.index_kind == "hnsw":
            self.index.hnsw.efSearch = ef

    def search_many(self, questions: list[str], k: int) -> list[list[dict]]:
        """Search many questions at once (used by the evaluation).
        Returns, per question, a ranked list of {rank, chunk_id, doc_id, score}.
        No text -- that keeps it fast."""
        query_vectors = embed_queries(self.encoder, self.model_key, questions)
        scores, rows = self.index.search(query_vectors, k)
        results = []
        for score_row, index_row in zip(scores, rows):
            hits = []
            for rank, (score, r) in enumerate(zip(score_row, index_row), start=1):
                if r == -1:      # FAISS uses -1 for "no result" (fewer than k found)
                    continue
                hits.append({"rank": rank, "chunk_id": self.row_to_chunk[r],
                             "doc_id": self.row_to_doc[r], "score": float(score)})
            results.append(hits)
        return results

    def search(self, question: str, k: int = config.TOP_K_CONTEXT) -> list[dict]:
        """Search one question and return full details for citing:
        rank, score, chunk_id, doc_id, title, url, text."""
        hits = self.search_many([question], k)[0]
        if not hits:
            return []
        # The citation JOIN: chunk -> its document's title and URL.
        details = self.con.execute("""
            SELECT c.chunk_id, c.doc_id, d.title, d.url, c.text
            FROM chunks c
            JOIN documents d ON c.doc_id = d.doc_id
            WHERE c.chunk_id IN (SELECT unnest(?))
        """, [[h["chunk_id"] for h in hits]]).fetchall()
        by_id = {row[0]: row for row in details}
        for h in hits:
            _, _, h["title"], h["url"], h["text"] = by_id[h["chunk_id"]]
        return hits


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--model", default=config.DEFAULT_MODEL, choices=list(config.MODELS))
    parser.add_argument("--chunker", default=config.DEFAULT_CHUNKER, choices=config.CHUNKERS)
    parser.add_argument("--index", default="hnsw", choices=["flat", "hnsw"])
    parser.add_argument("--ef", type=int, default=config.DEFAULT_EF_SEARCH, help="HNSW efSearch")
    parser.add_argument("-k", type=int, default=5)
    args = parser.parse_args()

    retriever = Retriever(args.model, args.chunker, args.index, args.ef)
    start = time.perf_counter()
    hits = retriever.search(args.question, args.k)
    ms = (time.perf_counter() - start) * 1000

    print(f"\nQ: {args.question}   [{retriever.name}, {ms:.0f} ms]\n")
    for h in hits:
        text = h["text"] if len(h["text"]) < 300 else h["text"][:300] + " ..."
        print(f"#{h['rank']}  score={h['score']:.3f}  {h['title']}  ({h['chunk_id']})")
        print(f"    {text}\n")


if __name__ == "__main__":
    main()
