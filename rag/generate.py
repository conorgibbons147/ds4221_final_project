"""
generate.py -- STAGE 6: answer a question with an LLM, citing retrieved chunks.

Steps:
  1. Retrieve the top-5 chunks.
  2. If even the best chunk is a weak match (similarity below the threshold
     in config.DECLINE_THRESHOLD), DECLINE without calling the LLM: the
     question is probably about something that isn't in our corpus.
  3. Otherwise put the chunks into the prompt as numbered sources [1]..[5]
     and ask the LLM for a short answer that cites them. The prompt also
     tells the LLM to decline if the sources don't contain the answer.

The LLM is reached through the OpenAI-compatible chat API, which both the
course endpoint and local servers (Ollama, vLLM, LM Studio) speak.
We use the `openai` package only as an HTTP client -- no LangChain needed.
"""

import time

from openai import OpenAI

from rag import config

SYSTEM_PROMPT = f"""You answer factual questions using ONLY the numbered sources you are given.
Rules:
- Reply with the shortest answer that fully answers the question (usually a few words: a name, date, number or phrase), not a full sentence.
- After the answer, cite the source number(s) you used in square brackets, e.g. "Denver Broncos [1]".
- If the sources do not contain the answer, reply with exactly: {config.DECLINE_TEXT}
- Never use outside knowledge."""


def get_llm_client() -> OpenAI:
    return OpenAI(base_url=config.LLM_BASE_URL, api_key=config.LLM_API_KEY)


def build_prompt(question: str, hits: list[dict]) -> str:
    """Number the chunks so the LLM can cite them as [1], [2], ..."""
    sources = "\n\n".join(
        f"[{i}] (from the Wikipedia article \"{h['title']}\")\n{h['text']}"
        for i, h in enumerate(hits, start=1)
    )
    return f"Sources:\n\n{sources}\n\nQuestion: {question}\nAnswer:"


def call_llm(client: OpenAI, user_prompt: str, system_prompt: str = SYSTEM_PROMPT,
             max_tokens: int = 100) -> str:
    response = client.chat.completions.create(
        model=config.LLM_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0,          # deterministic-ish answers, so evaluation is repeatable
        max_tokens=max_tokens,
    )
    return (response.choices[0].message.content or "").strip()


def answer_question(question: str, retriever, client: OpenAI,
                    k: int = config.TOP_K_CONTEXT) -> dict:
    """Full RAG answer. Returns a dict with the answer, whether we declined
    (and why), the cited chunks, and timings."""
    t0 = time.perf_counter()
    hits = retriever.search(question, k)
    t1 = time.perf_counter()

    result = {"question": question, "hits": hits,
              "retrieval_ms": (t1 - t0) * 1000, "llm_ms": 0.0}

    # Step 2: decline early if nothing in the corpus is similar enough.
    threshold = config.DECLINE_THRESHOLD[retriever.model_key]
    top_score = hits[0]["score"] if hits else 0.0
    if top_score < threshold:
        result.update(answer=config.DECLINE_TEXT, declined=True,
                      decline_reason=f"top similarity {top_score:.3f} < threshold {threshold}")
        return result

    # Step 3: ask the LLM.
    answer = call_llm(client, build_prompt(question, hits))
    result["llm_ms"] = (time.perf_counter() - t1) * 1000
    declined = config.DECLINE_TEXT.lower().rstrip(".") in answer.lower()
    result.update(answer=answer, declined=declined,
                  decline_reason="LLM said the sources don't contain the answer" if declined else "")
    return result
