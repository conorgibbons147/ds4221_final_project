#!/usr/bin/env bash
# run_all.sh -- rebuild everything from scratch, in order.
# Usage:  bash run_all.sh            (full size: ~200k distractor paragraphs)
#         bash run_all.sh 5000       (small corpus for a quick test)
set -euo pipefail
DISTRACTORS="${1:-200000}"

python -m rag.ingest --distractors "$DISTRACTORS"   # 1. documents table
python -m rag.chunk                                  # 2. chunks table (both chunkers)
python -m rag.embed                                  # 3. vectors + embeddings table (both models)
python -m rag.index                                  # 4. HNSW indexes + build times
python -m eval.load_questions                        # 5. eval_questions table
python -m eval.run_retrieval                         # 6. recall@k / MRR for every configuration
python -m eval.bench_index                           # 7. brute force vs HNSW speed/recall
python -m eval.tune_threshold                        # 8. check the decline threshold
python -m eval.run_answers                           # 9. answer quality (needs the LLM endpoint)
