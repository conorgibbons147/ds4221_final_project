"""
chunk.py -- STAGE 2: split documents into chunks (the `chunks` table).

We compare two chunking strategies:

  "para"       One chunk per paragraph. SQuAD paragraphs are natural units
               of meaning (one topic each, ~140 tokens on average), and our
               documents store paragraphs separated by a blank line.

  "win256o32"  Fixed windows of 256 tokens, each overlapping the previous
               window by 32 tokens. This ignores paragraph boundaries. The
               overlap means a fact that sits on a window boundary still
               appears whole in at least one window.

Chunk ids encode document + version (inside doc_id), chunking config, and
ordinal, e.g.  wiki:Normans@v1.1:para:3  or  wiki:Normans@v1.1:win256o32:3
so the same id always means the same text, even after we re-chunk with a
different strategy.

All chunking code here is our own (no LangChain / LlamaIndex), as required.

Usage:
    python -m rag.chunk              # build both chunkings
    python -m rag.chunk --rebuild    # delete and rebuild them
"""

import argparse

import pandas as pd
from tqdm import tqdm
from transformers import AutoTokenizer
from transformers.utils import logging as hf_logging

from rag import config
from rag.db import connect

# The tokenizer prints a warning for every text longer than 512 tokens.
# We only use it to COUNT tokens (not to run a model), so long texts are fine.
hf_logging.set_verbosity_error()


def make_chunk_id(doc_id: str, chunker: str, ordinal: int) -> str:
    return f"{doc_id}:{chunker}:{ordinal}"


# ---------------------------------------------------------------------------
# Strategy 1: one chunk per paragraph
# ---------------------------------------------------------------------------

def chunk_paragraphs(doc_id: str, body: str, tokenizer) -> list[dict]:
    """Split on the blank line between paragraphs."""
    paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
    # Tokenize all paragraphs of this document in one call (faster than a loop).
    token_ids = tokenizer(paragraphs, add_special_tokens=False)["input_ids"]
    return [
        {
            "chunk_id": make_chunk_id(doc_id, "para", i),
            "doc_id": doc_id,
            "chunker": "para",
            "ordinal": i,
            "text": text,
            "n_tokens": len(ids),
        }
        for i, (text, ids) in enumerate(zip(paragraphs, token_ids))
    ]


# ---------------------------------------------------------------------------
# Strategy 2: sliding token windows with overlap
# ---------------------------------------------------------------------------

def chunk_windows(doc_id: str, body: str, tokenizer,
                  size: int = config.WINDOW_TOKENS,
                  overlap: int = config.WINDOW_OVERLAP) -> list[dict]:
    """Cut the document into windows of `size` tokens; consecutive windows
    share `overlap` tokens.

    Trick: the tokenizer can tell us, for every token, which characters of
    the original text it came from ("offset mapping"). So we choose windows
    in TOKEN space but cut the ORIGINAL text by character positions. That
    keeps capital letters, accents and punctuation exactly as written
    (decoding the tokens back would give lowercased text).
    """
    chunker = f"win{size}o{overlap}"
    # offsets[i] = (start_char, end_char) of token i inside `body`
    offsets = tokenizer(body, add_special_tokens=False,
                        return_offsets_mapping=True)["offset_mapping"]
    if not offsets:
        return []

    step = size - overlap        # how far each window moves forward (224 tokens)
    chunks = []
    start = 0
    while True:
        window = offsets[start: start + size]           # up to `size` tokens
        first_char = window[0][0]
        last_char = window[-1][1]
        ordinal = len(chunks)
        chunks.append({
            "chunk_id": make_chunk_id(doc_id, chunker, ordinal),
            "doc_id": doc_id,
            "chunker": chunker,
            "ordinal": ordinal,
            "text": body[first_char:last_char].strip(),
            "n_tokens": len(window),
        })
        if start + size >= len(offsets):   # this window reached the end of the document
            break
        start += step
    return chunks


CHUNKER_FUNCTIONS = {
    "para": chunk_paragraphs,
    "win256o32": chunk_windows,
}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_chunks(con, chunker: str, tokenizer, rebuild: bool) -> None:
    existing = con.execute("SELECT count(*) FROM chunks WHERE chunker = ?", [chunker]).fetchall()[0][0]
    if existing and not rebuild:
        print(f"[{chunker}] {existing} chunks already exist -- skipping (use --rebuild to redo).")
        return
    if existing:
        print(f"[{chunker}] deleting {existing} old chunks and their embedding rows")
        # Delete children before parents: embeddings reference chunks.
        con.execute("""
            DELETE FROM embeddings
            WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE chunker = ?)
        """, [chunker])
        con.execute("DELETE FROM chunks WHERE chunker = ?", [chunker])

    chunk_fn = CHUNKER_FUNCTIONS[chunker]
    docs = con.execute("SELECT doc_id, body FROM documents ORDER BY doc_id").fetchall()

    all_chunks = []
    for doc_id, body in tqdm(docs, desc=f"chunking [{chunker}]"):
        all_chunks.extend(chunk_fn(doc_id, body, tokenizer))

    # Bulk insert through a DataFrame (one SQL statement instead of 200k).
    new_chunks = pd.DataFrame(all_chunks)  # noqa: F841 -- referenced by name in the SQL
    con.execute("""
        INSERT INTO chunks (chunk_id, doc_id, chunker, ordinal, text, n_tokens)
        SELECT chunk_id, doc_id, chunker, ordinal, text, n_tokens FROM new_chunks
    """)
    print(f"[{chunker}] inserted {len(all_chunks)} chunks")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chunkers", nargs="+", default=config.CHUNKERS, choices=config.CHUNKERS)
    parser.add_argument("--rebuild", action="store_true", help="delete and rebuild existing chunks")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(config.TOKENIZER_NAME)
    con = connect()
    for chunker in args.chunkers:
        build_chunks(con, chunker, tokenizer, args.rebuild)

    print("\nChunk statistics:")
    print(con.sql("""
        SELECT chunker,
               count(*)                    AS n_chunks,
               round(avg(n_tokens), 1)     AS avg_tokens,
               max(n_tokens)               AS max_tokens,
               count(*) FILTER (WHERE n_tokens > 256) AS over_256_tokens
        FROM chunks GROUP BY chunker ORDER BY chunker
    """))
    con.close()


if __name__ == "__main__":
    main()
