"""
demo.py -- ask the system a question, get an answer with cited chunks.

Usage:
    python demo.py "Which NFL team represented the AFC at Super Bowl 50?"
    python demo.py                       # interactive: keep asking questions
    python demo.py --no-llm "..."        # retrieval only (if the LLM endpoint is down)
    python demo.py --model minilm --chunker win256o32 --index flat "..."
"""

import argparse
import textwrap
import time

from rag import config
from rag.generate import answer_question, get_llm_client
from rag.retrieve import Retriever


def show(result: dict) -> None:
    print("\n" + "=" * 80)
    print(f"Q: {result['question']}")
    print(f"A: {result['answer']}")
    if result.get("declined") and result.get("decline_reason"):
        print(f"   (declined: {result['decline_reason']})")
    print(f"   [retrieval {result['retrieval_ms']:.0f} ms, LLM {result['llm_ms']:.0f} ms]")
    print("\nSources:")
    for i, h in enumerate(result["hits"], start=1):
        print(f"  [{i}] {h['title']}  (score {h['score']:.3f})")
        print(f"      chunk: {h['chunk_id']}")
        print(f"      {h['url']}")
        snippet = h["text"] if len(h["text"]) < 240 else h["text"][:240] + " ..."
        print(textwrap.indent(textwrap.fill(snippet, 74), "      "))
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question", nargs="?", help="leave out for interactive mode")
    parser.add_argument("--model", default=config.DEFAULT_MODEL, choices=list(config.MODELS))
    parser.add_argument("--chunker", default=config.DEFAULT_CHUNKER, choices=config.CHUNKERS)
    parser.add_argument("--index", default="hnsw", choices=["flat", "hnsw"])
    parser.add_argument("--no-llm", action="store_true", help="only show retrieved chunks")
    args = parser.parse_args()

    print(f"Loading {args.model}/{args.chunker}/{args.index} ...")
    retriever = Retriever(args.model, args.chunker, args.index)
    client = None if args.no_llm else get_llm_client()

    def ask(question: str) -> None:
        if args.no_llm:
            start = time.perf_counter()
            hits = retriever.search(question)
            show({"question": question, "answer": "(LLM disabled -- retrieved chunks only)",
                  "hits": hits, "retrieval_ms": (time.perf_counter() - start) * 1000, "llm_ms": 0})
        else:
            show(answer_question(question, retriever, client))

    if args.question:
        ask(args.question)
    else:
        print("Type a question (empty line to quit).")
        while True:
            try:
                question = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not question:
                break
            ask(question)


if __name__ == "__main__":
    main()
