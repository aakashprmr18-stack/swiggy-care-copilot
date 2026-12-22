"""Part D: prompt builder, deterministic mock LLM and the retrieve-then-answer function.

No network, no API key: mock_llm is plain Python that answers from the first context chunk only.
"""
import os
import re

from src.data import ROOT
from src.rag import retrieve

PROMPT_PATH = os.path.join(ROOT, "prompts", "system_prompt.md")
NO_ANSWER = "No policy found for this question."
INSUFFICIENT = "INSUFFICIENT: no policy in the handbook is relevant to this question."
MAX_WORDS = 80

# Minimum top-1 cosine score for the context to count as sufficient. Chosen from the evidence in
# docs/rag_report.md (section 6): it separates the 12 in-scope from the 3 out-of-scope questions.
MIN_SCORE = 0.30


def _template():
    with open(PROMPT_PATH, encoding="utf-8") as f:
        return f.read()


def _one_line(s):
    return re.sub(r"\s+", " ", str(s)).strip()


def build_prompt(query, chunks, history):
    """Build the prompt string with the labelled sections Goal, Context, Constraint, Format, Example
    (static text from prompts/system_prompt.md) plus History and Question.

    chunks: list of dicts with "tag" (or "chunk_id") and "text"; the first chunk is the most important.
            An empty list marks the context as insufficient.
    history: list of strings or {"role","text"} dicts (recent turns), may be empty.
    """
    if chunks:
        lines = [f"[{c.get('tag') or c.get('chunk_id')}] {_one_line(c['text'])}" for c in chunks]
        context = "\n".join(lines)
    else:
        context = INSUFFICIENT
    hist_lines = []
    for h in history or []:
        hist_lines.append(f"{h['role']}: {_one_line(h['text'])}" if isinstance(h, dict) else _one_line(h))
    history_txt = "\n".join(hist_lines) if hist_lines else "(no earlier turns)"
    return (_template().replace("{{CONTEXT}}", context).replace("{{HISTORY}}", history_txt)
            .replace("{{QUESTION}}", _one_line(query)))


def _context_section(prompt):
    m = re.search(r"^## Context\n(.*?)\n## Constraint", prompt, flags=re.S | re.M)
    return m.group(1).strip() if m else ""


def mock_llm(prompt):
    """Deterministic stand-in for an LLM.

    Parses the Context section of the prompt. If the context is marked insufficient it returns exactly
    "No policy found for this question."; otherwise it returns the text of the FIRST context chunk (at most
    80 words including the tag) followed by that chunk's source tag in square brackets, e.g. [P05] or [MEMORY].
    """
    ctx = _context_section(prompt)
    if not ctx or ctx.startswith("INSUFFICIENT"):
        return NO_ANSWER
    first = ctx.splitlines()[0]
    m = re.match(r"^\[([^\]]+)\]\s*(.*)$", first)
    if not m:
        return NO_ANSWER
    tag, text = m.group(1), m.group(2)
    words = text.split()
    if len(words) > MAX_WORDS - 2:
        words = words[:MAX_WORDS - 2]
        text = " ".join(words).rstrip(",;:") + "..."
    return f"{text} [{tag}]"


def answer_details(query, k=3, history=None):
    """Retrieve, decide sufficiency with MIN_SCORE, build the prompt, call the mock LLM; return a dict."""
    results = retrieve(query, k=k)
    top = results[0]
    sufficient = top["score"] >= MIN_SCORE
    chunks = [{"tag": r["chunk_id"], "text": r["text"]} for r in results] if sufficient else []
    prompt = build_prompt(query, chunks, history or [])
    return {"query": query, "answer": mock_llm(prompt), "top_id": top["chunk_id"], "top_score": top["score"],
            "sufficient": sufficient, "prompt": prompt, "results": results}


def answer(query, k=3, history=None):
    """Grounded answer string for a policy question (or "No policy found for this question.")."""
    return answer_details(query, k=k, history=history)["answer"]
