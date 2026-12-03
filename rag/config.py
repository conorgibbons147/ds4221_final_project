"""
config.py -- every setting for the pipeline lives here.

If you want to change a model, a chunk size, or where data is stored,
change it HERE and nowhere else. Every other file imports from this one,
so the whole pipeline always agrees on the same settings.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Where things live on disk
# ---------------------------------------------------------------------------

# The repo root is the folder that contains this "rag" folder.
REPO_ROOT = Path(__file__).resolve().parent.parent

# All generated data (downloads, the DuckDB file, vectors, FAISS indexes)
# goes into DATA_DIR. It is NOT committed to git (see .gitignore).
#
# By default it is "data/" inside the repo. If your repo sits in a synced
# folder (OneDrive, Dropbox) you should point this somewhere else, because
# the data is a few GB, e.g.:
#     export RAG_DATA_DIR=~/ds4221_data
DATA_DIR = Path(os.environ.get("RAG_DATA_DIR", REPO_ROOT / "data")).expanduser()

RAW_DIR = DATA_DIR / "raw"            # downloaded source files
VECTOR_DIR = DATA_DIR / "vectors"     # one .npy matrix per (model, chunker)
INDEX_DIR = DATA_DIR / "indexes"      # saved FAISS HNSW indexes
DB_PATH = DATA_DIR / "rag.duckdb"     # the DuckDB database with our 4 tables

# Results (CSVs and plots) ARE committed, because the report uses them.
RESULTS_DIR = REPO_ROOT / "results"

# The SQL file that creates our four tables.
SCHEMA_PATH = REPO_ROOT / "schema.sql"

# Folder with the human-written evaluation questions (JSONL files).
QUESTIONS_DIR = REPO_ROOT / "eval" / "questions"

# ---------------------------------------------------------------------------
# Source data
# ---------------------------------------------------------------------------

# SQuAD v1.1 is the same data as the Kaggle dataset in our proposal; we just
# download it from the official Stanford page so the pipeline is one command.
SQUAD_URLS = {
    "train": "https://rajpurkar.github.io/SQuAD-explorer/dataset/train-v1.1.json",
    "dev": "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v1.1.json",
}
SQUAD_VERSION = "v1.1"

# Distractor paragraphs come from a Wikipedia dump hosted on Hugging Face.
# We download ONE parquet shard (one slice of the dump) and read it with DuckDB.
WIKI_DUMP_VERSION = "enwiki-20231101"
WIKI_PARQUET_URL = (
    "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/"
    "20231101.en/train-00000-of-00041.parquet"
)

# How many distractor paragraphs we want in total (proposal: ~200,000).
# Use a smaller number (e.g. --distractors 5000) while developing.
DEFAULT_DISTRACTOR_PARAGRAPHS = 200_000

# We only keep at most this many paragraphs from each distractor article,
# so the distractors cover many different topics instead of a few long ones.
MAX_PARAGRAPHS_PER_DISTRACTOR = 8

# A distractor paragraph must have at least this many words. This drops
# section headings, one-line list items, and other junk.
MIN_WORDS_PER_PARAGRAPH = 40

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

# Two chunking strategies (see rag/chunk.py):
#   "para"       -> one chunk per paragraph
#   "win256o32"  -> sliding windows of 256 tokens that overlap by 32 tokens
CHUNKERS = ["para", "win256o32"]
WINDOW_TOKENS = 256
WINDOW_OVERLAP = 32

# We count tokens with the same tokenizer the embedding models use.
# MiniLM and BGE-small both use the standard BERT uncased word-piece vocab,
# so one tokenizer gives the right count for both.
TOKENIZER_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# ---------------------------------------------------------------------------
# Embedding models
# ---------------------------------------------------------------------------

# Short name (used in file names and the embeddings.model column)
#   -> Hugging Face model id.
MODELS = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge": "BAAI/bge-small-en-v1.5",
}

# BGE was trained to see this instruction in front of *queries* (not in
# front of passages). MiniLM was not trained with any prefix.
QUERY_PREFIX = {
    "minilm": "",
    "bge": "Represent this sentence for searching relevant passages: ",
}

EMBED_DIM = 384           # both models output 384-dimensional vectors
EMBED_BATCH_SIZE = 256    # how many chunks we embed at once on the GPU

# ---------------------------------------------------------------------------
# FAISS index settings
# ---------------------------------------------------------------------------

# HNSW graph settings:
#   M               = how many neighbors each node links to (bigger = more
#                     accurate, more memory, slower build)
#   efConstruction  = how hard the builder searches when inserting a node
#   efSearch        = how hard a query searches (the knob we sweep in the
#                     benchmark: bigger = more accurate but slower)
HNSW_M = 32
HNSW_EF_CONSTRUCTION = 200
DEFAULT_EF_SEARCH = 64
EF_SEARCH_SWEEP = [8, 16, 32, 64, 128, 256, 512]

# ---------------------------------------------------------------------------
# Retrieval + generation
# ---------------------------------------------------------------------------

TOP_K_CONTEXT = 5   # chunks we hand to the LLM (proposal: top-5)

# The configuration the demo uses by default. Change this to whichever
# configuration wins the evaluation.
DEFAULT_MODEL = "bge"
DEFAULT_CHUNKER = "para"

# If the BEST retrieved chunk has a cosine similarity below this number we
# decline WITHOUT asking the LLM ("this is not in our corpus").
# The two models produce differently-scaled scores, so each needs its own
# threshold. Re-tune these with:  python -m eval.tune_threshold
DECLINE_THRESHOLD = {
    "minilm": 0.40,
    "bge": 0.55,
}

# The sentence the system says when it declines. The evaluation looks for
# this exact text to decide whether an answer was a decline.
DECLINE_TEXT = "I don't know based on the corpus."

# LLM endpoint. Any OpenAI-compatible server works (the course endpoint,
# or a local Ollama server). Set these as environment variables, e.g.:
#     export LLM_BASE_URL=https://<course endpoint>/v1
#     export LLM_API_KEY=<key>
#     export LLM_MODEL=<model name>
# The defaults below point at a local Ollama install.
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")
LLM_API_KEY = os.environ.get("LLM_API_KEY", "ollama")
LLM_MODEL = os.environ.get("LLM_MODEL", "llama3.2:3b")

# Random seed so sampling (e.g. the 500 SQuAD dev questions) is repeatable.
SEED = 4221
