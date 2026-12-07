# DS 4221 Final Project: Question Answering over Wikipedia with SQuAD

**Team:** Conor Gibbons, Will Wert, Dylan Dietrich

A retrieval-augmented generation (RAG) system. You ask a factual question, it
finds the relevant Wikipedia paragraphs among about 220,000 candidates (SQuAD's
490 articles plus distractor articles), and an LLM answers by citing the
article and chunk it used. If the corpus doesn't contain the answer, the
system declines instead of guessing.

```
question ─► embed (MiniLM / BGE) ─► FAISS (HNSW or brute force) ─► top-5 chunk ids
        ─► DuckDB JOIN chunks → documents (text, title, URL) ─► LLM prompt ─► answer + [citations]
```

## Repository layout

| Path | What it does |
|---|---|
| `schema.sql` | The four tables (`documents`, `chunks`, `embeddings`, `eval_questions`) with keys |
| `rag/config.py` | **Every setting** (models, chunk sizes, HNSW parameters, thresholds, LLM endpoint) |
| `rag/db.py` | Opens the DuckDB database and creates the tables |
| `rag/ingest.py` | Stage 1: SQuAD + distractor articles → `documents` |
| `rag/chunk.py` | Stage 2: paragraph chunks and 256-token windows (32-token overlap) → `chunks` |
| `rag/embed.py` | Stage 3: chunk vectors (`.npy`) + `embeddings` rows |
| `rag/index.py` | Stage 4: FAISS brute force (`IndexFlatIP`) and HNSW (`IndexHNSWFlat`) |
| `rag/retrieve.py` | Stage 5: question → top-k chunks with titles and URLs (also a CLI) |
| `rag/generate.py` | Stage 6: prompt the LLM with the top 5 chunks, cite sources, decline when unsure |
| `demo.py` | Ask a question, get an answer with cited chunks |
| `eval/questions/*.jsonl` | Our hand-written questions and the partner team's questions |
| `eval/load_questions.py` | Fills `eval_questions` (team + partner + 500 SQuAD dev questions) |
| `eval/run_retrieval.py` | recall@5, recall@10 and MRR for every configuration |
| `eval/bench_index.py` | Brute force vs HNSW: build time, QPS and recall at each efSearch |
| `eval/tune_threshold.py` | Chooses the similarity threshold for declining |
| `eval/run_answers.py` | Exact match, F1, LLM judge, citation accuracy and decline accuracy |
| `eval/metrics.py` | The metric functions |
| `results/` | CSVs and plots produced by the evaluation (used in the report) |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The pipeline writes a few GB to `data/`, which is gitignored. If the repo is
in OneDrive or Dropbox, store the data outside the synced folder:

```bash
export RAG_DATA_DIR=~/ds4221_data
```

LLM endpoint: any OpenAI-compatible server works, such as the course
endpoint or a local Ollama install. Our results use a local Ollama server
running `llama3.2:3b`, which is the default in `rag/config.py`, so no
environment variables are needed for it. Ollama can be installed without
admin rights:

```bash
mkdir -p ~/ollama && cd ~/ollama
curl -fsSL -o ollama.tar.zst https://ollama.com/download/ollama-linux-amd64.tar.zst
pip install zstandard && python -c "import zstandard, tarfile; tarfile.open(fileobj=zstandard.ZstdDecompressor().stream_reader(open('ollama.tar.zst','rb')), mode='r|').extractall('.', filter='data')"
~/ollama/bin/ollama serve &          # starts the server on localhost:11434
~/ollama/bin/ollama pull llama3.2:3b
```

To use a different server instead, set these variables:

```bash
export LLM_BASE_URL=https://<course-endpoint>/v1
export LLM_API_KEY=<key>
export LLM_MODEL=<model-name>
```

## Reproduce everything

```bash
bash run_all.sh            # full size: ~200k distractor paragraphs
bash run_all.sh 5000       # small corpus for a quick test
```

Or run the steps one at a time (each script's docstring explains it):

```bash
python -m rag.ingest --distractors 200000   # 1. documents
python -m rag.chunk                          # 2. chunks (para + win256o32)
python -m rag.embed                          # 3. embeddings (minilm + bge)   <- the slow step
python -m rag.index                          # 4. HNSW indexes + build times
python -m eval.load_questions                # 5. eval_questions
python -m eval.run_retrieval                 # 6. retrieval metrics, 2 models x 2 chunkers x {flat, hnsw}
python -m eval.bench_index --model bge --chunker para   # 7. recall-vs-speed sweep
python -m eval.tune_threshold                # 8. check the decline threshold
python -m eval.run_answers                   # 9. answer quality (calls the LLM)
```

Every step skips work it has already done, so you can safely re-run it.

**Embedding time:** step 3 runs four model × chunker combinations over
roughly 360k chunks each. A recent NVIDIA GPU (or a free Colab T4) does this
in minutes. A CPU or a small laptop GPU can take hours, so start the full run
early or run it on the fastest machine available. For development, use
`bash run_all.sh 5000`.

## Demo

```bash
python demo.py "Which NFL team represented the AFC at Super Bowl 50?"
python demo.py                       # interactive mode
python demo.py --no-llm "..."        # retrieval only, if the LLM endpoint is down
python -m rag.retrieve "In what country is Normandy located?" -k 5   # raw top-k chunks
```

## Design decisions

- **Tables first.** All four tables live in one DuckDB file. `chunks.doc_id`
  is a foreign key to `documents.doc_id`, and that is the JOIN that gives each
  answer its citation. Vectors are stored in `.npy`/FAISS files, and the
  `embeddings` table records which FAISS row belongs to each
  `(chunk_id, model)`.
- **Stable IDs.** `doc_id = wiki:<Title>@<version>`;
  `chunk_id = <doc_id>:<chunker>:<ordinal>`, e.g. `wiki:Normans@v1.1:para:3`.
  Evaluation labels are at the document level, so re-chunking never
  invalidates them.
- **Distractors** come from one shard of the 2023-11-01 English Wikipedia
  dump. Articles with the same title as a SQuAD article are skipped so that
  no article appears twice under two different IDs. We keep at most 8
  paragraphs of at least 40 words from each article.
- **Two chunkers.** `para` uses the natural SQuAD paragraphs. `win256o32`
  uses 256-token windows that overlap by 32 tokens; windows are counted in
  tokens but cut from the original text using the tokenizer's offset
  mapping, so the text keeps its case and accents.
- **Two embedders, both 384-dimensional.** We compare `all-MiniLM-L6-v2` and
  `bge-small-en-v1.5`. BGE gets its query instruction prefix on queries
  only. Vectors are normalized, so inner product equals cosine similarity.
- **Indexes.** `IndexFlatIP` is the exact brute-force baseline;
  `IndexHNSWFlat` (M=32, efConstruction=200) is the product. The efSearch
  value is chosen from the benchmark sweep.
- **Declining.** The system declines in two places. If the top-1 similarity
  is below a per-model threshold (`eval/tune_threshold.py`), it declines
  without calling the LLM. Otherwise the prompt tells the LLM to answer
  exactly *"I don't know based on the corpus."* when the sources don't
  contain the answer.
- **No LangChain or LlamaIndex.** Chunking, indexing and retrieval are our
  own code. The `openai` package is only an HTTP client for the LLM.

## Evaluation questions

Add questions to `eval/questions/team.jsonl` (format explained at the top of
that file), then run `python -m eval.load_questions`. Every question must be
written by a team member who read the source article. For questions the
corpus can't answer, use `"relevant_titles": []`. Put the partner team's 10
questions in `eval/questions/partner.jsonl`.

## AI assistance

The pipeline and evaluation code were written with assistance from Claude Code (Anthropic).
The evaluation questions were written by the team.
