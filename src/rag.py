"""Part D: chunking, cosine similarity, a plain-file vector store and retrieval over the policy handbook."""
import json
import math
import os
import re

import numpy as np

from src.data import ROOT, RAW_POLICIES
from src.text import STOP_WORDS, clean_text, embed_texts

PROCESSED = os.path.join(ROOT, "data", "processed")
SECTION_STORE = os.path.join(PROCESSED, "policy_chunks_section.jsonl")
FIXED_STORE = os.path.join(PROCESSED, "policy_chunks_fixed.jsonl")
FIXED_SIZE = 200

_SECTION_RE = re.compile(r"^## (P\d{2}) - (.+)$", re.M)


def load_policies(path=RAW_POLICIES):
    with open(path, encoding="utf-8") as f:
        return f.read()


def section_chunks(text=None):
    """One chunk per policy section. Each chunk: id (P01..P12), title, text (the body), start, end (character span
    of the whole section in the handbook)."""
    text = load_policies() if text is None else text
    heads = list(_SECTION_RE.finditer(text))
    chunks = []
    for i, m in enumerate(heads):
        end = heads[i + 1].start() if i + 1 < len(heads) else len(text)
        body = text[m.end():end].strip()
        chunks.append({"id": m.group(1), "title": m.group(2), "text": body, "start": m.start(), "end": end})
    return chunks


def fixed_chunks(text=None, size=FIXED_SIZE):
    """Cut the whole handbook into consecutive chunks of `size` characters (ignores words and sentences)."""
    text = load_policies() if text is None else text
    return [{"id": f"F{n:02d}", "title": "", "text": text[i:i + size], "start": i, "end": min(i + size, len(text))}
            for n, i in enumerate(range(0, len(text), size))]


def chunk_embedding_text(chunk):
    """What gets embedded: the policy title plus its body (the fixed chunks have no title)."""
    return (chunk["title"] + ". " + chunk["text"]) if chunk.get("title") else chunk["text"]


def cosine_sim(a, b):
    """Cosine similarity from the dot product and the vector magnitudes (written by hand)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    denom = math.sqrt(float(np.dot(a, a))) * math.sqrt(float(np.dot(b, b)))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b)) / denom


# ------------------------------------------------------------------------- store
def build_store(chunks, path):
    """Embed the chunks and write one JSON line per chunk: chunk_id, text and vector (plain file, no vector DB)."""
    vecs = embed_texts([chunk_embedding_text(c) for c in chunks])
    assert vecs.shape[1] == 384
    with open(path, "w", encoding="utf-8") as f:
        for c, v in zip(chunks, vecs):
            f.write(json.dumps({"chunk_id": c["id"], "title": c["title"], "text": c["text"], "start": c["start"],
                                "end": c["end"], "vector": [float(x) for x in v]}) + "\n")
    return vecs


def load_store(path=SECTION_STORE):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def retrieve(query, k=3, store=None):
    """Top-k chunks for a query: embed the query with the same model, score every chunk by cosine similarity.

    store: a list of entries, a path to a store file, or None for the section store (built if missing).
    Returns [{"chunk_id", "text", "score", ...}] in descending score order.
    """
    if store is None:
        if not os.path.exists(SECTION_STORE):
            build_store(section_chunks(), SECTION_STORE)
        store = load_store(SECTION_STORE)
    elif isinstance(store, str):
        store = load_store(store)
    q = embed_texts([query])[0]
    scored = [{"chunk_id": e["chunk_id"], "title": e.get("title", ""), "text": e["text"],
               "start": e.get("start"), "end": e.get("end"), "score": cosine_sim(q, e["vector"])} for e in store]
    scored.sort(key=lambda r: -r["score"])
    return scored[:k]


# ----------------------------------------------------------------- keyword baseline
def keyword_retrieve(query, chunks, k=3):
    """Score = number of distinct query words (lowercased, stop words removed) that the chunk contains."""
    qwords = {w for w in clean_text(query) if w not in STOP_WORDS}
    scored = []
    for c in chunks:
        cwords = set(clean_text(chunk_embedding_text(c)))
        scored.append({"chunk_id": c["id"], "text": c["text"], "score": float(len(qwords & cwords)),
                       "start": c["start"], "end": c["end"]})
    scored.sort(key=lambda r: -r["score"])  # stable: ties keep handbook order
    return scored[:k]


def overlaps(chunk, section):
    """True if the chunk's character span overlaps the section's span."""
    return chunk["start"] < section["end"] and section["start"] < chunk["end"]
