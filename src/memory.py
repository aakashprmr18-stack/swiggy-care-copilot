"""Part E: conversation memory = buffer + key facts + vector memory, with a context-window guard."""
import re

import numpy as np

from src.rag import cosine_sim
from src.text import embed_texts

MAX_CONTEXT_TOKENS = 150  # tokens approximated as whitespace-separated words

_NAME_RE = re.compile(r"\b(?:[Ii] am|[Ii]'m|[Mm]y name is)\s+([A-Z][A-Za-z]+)")
_CITY_RE = re.compile(r"\bfrom\s+([A-Z][A-Za-z]+(?:\s[A-Z][A-Za-z]+)?)")
_ORDER_RE = re.compile(r"\bORD\d{6}\b", re.I)


def count_tokens(text):
    """Approximate token count: number of whitespace-separated words."""
    return len(str(text).split())


class Memory:
    """buffer: every turn as {"role": "user"|"AI", "text": ...};
    facts: name, city and last_order_id (read them only with .get() and a default);
    vectors: embedding of each user turn with its turn number (never dropped)."""

    def __init__(self):
        self.buffer = []
        self.facts = {}
        self.vectors = []        # (turn_number, text, vector)
        self.turn = 0            # number of user turns so far

    # ---- writing
    def add_user_turn(self, text):
        self.turn += 1
        self.buffer.append({"role": "user", "text": text})
        self._update_facts(text)
        if text and text.strip():
            self.vectors.append((self.turn, text, embed_texts([text])[0]))
        return self.turn

    def add_ai_turn(self, text):
        self.buffer.append({"role": "AI", "text": text})

    def _update_facts(self, text):
        m = _NAME_RE.search(text)
        if m:
            self.facts["name"] = m.group(1)
        m = _CITY_RE.search(text)
        if m:
            self.facts["city"] = m.group(1)
        ids = _ORDER_RE.findall(text)
        if ids:
            self.facts["last_order_id"] = ids[-1].upper()

    # ---- reading
    def get_fact(self, key, default=None):
        return self.facts.get(key, default)

    def recall(self, query, k=2):
        """The k most similar past user turns by cosine similarity: [{"turn", "text", "score"}]."""
        if not self.vectors or not query or not query.strip():
            return []
        q = embed_texts([query])[0]
        scored = [{"turn": n, "text": t, "score": cosine_sim(q, v)} for n, t, v in self.vectors]
        scored.sort(key=lambda r: -r["score"])
        return scored[:k]

    def history_for_prompt(self, max_tokens=MAX_CONTEXT_TOKENS):
        """The most recent buffer turns whose total word count fits in max_tokens (oldest dropped from this view only)."""
        view, total = [], 0
        for turn in reversed(self.buffer):
            n = count_tokens(turn["text"])
            if total + n > max_tokens:
                break
            view.append(turn)
            total += n
        return list(reversed(view))

    def buffer_tokens(self):
        return sum(count_tokens(t["text"]) for t in self.history_for_prompt())

    def dropped_turns(self):
        return len(self.buffer) - len(self.history_for_prompt())

    def key_facts_text(self):
        return (f"Key facts: name {self.facts.get('name', 'unknown')}; city {self.facts.get('city', 'unknown')}; "
                f"last order {self.facts.get('last_order_id', 'none')}.")
