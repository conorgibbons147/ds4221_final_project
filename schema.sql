-- schema.sql -- the four tables of our RAG system (DuckDB dialect).
--
-- Every script in the pipeline reads and writes THESE tables, so documents,
-- chunks, embeddings and evaluation questions can never drift apart.
-- "IF NOT EXISTS" means running this file twice is harmless.

-- ---------------------------------------------------------------------------
-- documents: one row per source Wikipedia article.
-- Written once at ingestion and never rewritten.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS documents (
    doc_id       VARCHAR PRIMARY KEY,   -- e.g. 'wiki:Normans@v1.1'
    source       VARCHAR NOT NULL,      -- 'squad' or 'wikipedia_distractor'
    title        VARCHAR NOT NULL,      -- human-readable title, e.g. 'Normans'
    ingested_at  TIMESTAMP NOT NULL,    -- when we loaded it
    squad_split  VARCHAR,               -- 'train' / 'dev' for SQuAD, NULL for distractors
    url          VARCHAR,               -- link to the Wikipedia article
    body         VARCHAR NOT NULL       -- full article text; paragraphs separated by a blank line
);

-- ---------------------------------------------------------------------------
-- chunks: the retrievable units, cut from documents.body by rag/chunk.py.
-- The FOREIGN KEY on doc_id lets every retrieved chunk name its source
-- article, which is how answers cite documents.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id  VARCHAR PRIMARY KEY,      -- e.g. 'wiki:Normans@v1.1:para:3'
    doc_id    VARCHAR NOT NULL REFERENCES documents (doc_id),
    chunker   VARCHAR NOT NULL,         -- 'para' or 'win256o32' (also inside chunk_id)
    ordinal   INTEGER NOT NULL,         -- position of the chunk inside its document (0, 1, 2, ...)
    text      VARCHAR NOT NULL,
    n_tokens  INTEGER NOT NULL          -- length in model tokens
);

-- ---------------------------------------------------------------------------
-- embeddings: a record that a chunk has a vector for a given model.
-- The vectors themselves live in a .npy file / FAISS index (fast to search);
-- faiss_row says which row of that matrix belongs to this chunk.
-- Primary key (chunk_id, model) lets us store two models for the same chunks.
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id   VARCHAR NOT NULL REFERENCES chunks (chunk_id),
    model      VARCHAR NOT NULL,        -- 'minilm' or 'bge'
    dim        INTEGER NOT NULL,        -- 384 for both models
    faiss_row  INTEGER NOT NULL,        -- row number in the (model, chunker) vector matrix
    PRIMARY KEY (chunk_id, model)
);

-- ---------------------------------------------------------------------------
-- eval_questions: questions with known answers, labeled at the DOCUMENT level
-- so that re-chunking never invalidates a label.
-- DuckDB cannot put a foreign key on a list column, so eval/load_questions.py
-- checks that every id in relevant_doc_ids exists in documents before inserting.
-- An empty relevant_doc_ids list means "not in the corpus: the system should decline".
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS eval_questions (
    q_id              VARCHAR PRIMARY KEY,   -- e.g. 'team-007', 'squad-dev-0123'
    question          VARCHAR NOT NULL,
    relevant_doc_ids  VARCHAR[] NOT NULL,    -- list of documents.doc_id
    author            VARCHAR NOT NULL,      -- who wrote it (team member, partner team, 'SQuAD')
    gold_answers      VARCHAR[] NOT NULL,    -- acceptable answer strings (empty for decline questions)
    question_set      VARCHAR NOT NULL       -- 'team', 'partner', or 'squad_dev'
);
