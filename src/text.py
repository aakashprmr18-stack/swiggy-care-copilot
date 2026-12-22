"""Part C: ticket text cleaning, TF-IDF helpers, sentence embeddings and classify_ticket.

clean_text / preprocess return lists of tokens; use " ".join(...) for a string (see preprocess_text).
"""
import math
import os
import re
from collections import Counter
from functools import lru_cache

import joblib
import numpy as np
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from src.data import ROOT

MODELS_DIR = os.path.join(ROOT, "models")
TFIDF_MODEL = os.path.join(MODELS_DIR, "ticket_tfidf_v1.pkl")
MLP_MODEL = os.path.join(MODELS_DIR, "ticket_mlp_v1.pt")
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
CATEGORIES = ["app_or_account", "food_quality", "late_delivery", "payment_failure", "refund_status",
              "wrong_or_missing_item"]

# Router used by classify_ticket: "tfidf" or "mlp" (chosen in docs/text_report.md section 6).
CHOSEN_CLASSIFIER = "tfidf"

# Negations stay: "payment not confirmed" must not become "payment confirmed".
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS) - {"not", "no", "never", "cannot", "nothing", "nobody"}
_stemmer = PorterStemmer()

_URL = re.compile(r"https?://\S+|www\.\S+")
_ORDER_REF = re.compile(r"\border\s*#\s*ord\d+")
_MENTION = re.compile(r"@\w+")
_HASHTAG = re.compile(r"#\w+")
_BARE_ORDER = re.compile(r"\bord\d+\b")
_NON_LETTER = re.compile(r"[^a-z\s]")


def clean_text(s):
    """Lowercase; remove web addresses, mentions, hashtags and order references; remove punctuation and digits;
    tokenise into words. Returns a list of tokens."""
    s = str(s).lower()
    s = _URL.sub(" ", s)
    s = _ORDER_REF.sub(" ", s)
    s = _MENTION.sub(" ", s)
    s = _HASHTAG.sub(" ", s)
    s = _BARE_ORDER.sub(" ", s)
    s = _NON_LETTER.sub(" ", s)
    return s.split()


def stem(word):
    """Porter stem of one word."""
    return _stemmer.stem(word)


def preprocess(s):
    """clean_text, then remove stop words, then Porter-stem. Returns a list of stems."""
    return [stem(w) for w in clean_text(s) if w not in STOP_WORDS]


def preprocess_text(s):
    """preprocess() joined into one string (what the vectorisers consume)."""
    return " ".join(preprocess(s))


def light_clean(s):
    """Lightly cleaned text for sentence embeddings: clean_text joined, no stop-word removal, no stemming."""
    return " ".join(clean_text(s))


def _tokens_of(doc):
    return doc.split() if isinstance(doc, str) else list(doc)


def tfidf_manual(corpus, doc_index, term):
    """tf = count(term in doc) / total terms in doc;  idf = ln(N / number of docs containing term);  returns tf*idf.

    corpus: list of documents, each a string of space-separated tokens or a list of tokens.
    """
    docs = [_tokens_of(d) for d in corpus]
    doc = docs[doc_index]
    if not doc:
        return 0.0
    tf = doc.count(term) / len(doc)
    df = sum(1 for d in docs if term in d)
    if df == 0:
        return 0.0
    return tf * math.log(len(docs) / df)


# ----------------------------------------------------------------------- embeddings
@lru_cache(maxsize=1)
def get_embedder():
    """The free all-MiniLM-L6-v2 sentence-transformer (downloaded once from the Hugging Face hub, then cached)."""
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL_NAME)


def embed_texts(texts):
    """Embed a list of strings; returns an array of shape (n, 384)."""
    vecs = get_embedder().encode(list(texts), convert_to_numpy=True, show_progress_bar=False)
    assert vecs.shape[1] == 384, vecs.shape
    return vecs


# ----------------------------------------------------------------------- the MLP
def build_mlp(in_dim=384, hidden=128, n_classes=6, dropout=0.3):
    """Two nn.Linear layers with ReLU between them, plus dropout for regularisation."""
    import torch.nn as nn
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, n_classes))


@lru_cache(maxsize=1)
def _load_tfidf():
    return joblib.load(TFIDF_MODEL)


@lru_cache(maxsize=1)
def _load_mlp():
    import torch
    ckpt = torch.load(MLP_MODEL, map_location="cpu", weights_only=False)
    net = build_mlp(ckpt["in_dim"], ckpt["hidden"], len(ckpt["classes"]), ckpt["dropout"])
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    return net, ckpt["classes"]


def classify_ticket(text, method=None):
    """Return (category, confidence) for one ticket text using the classifier chosen for routing."""
    method = method or CHOSEN_CLASSIFIER
    if method == "tfidf":
        pipe = _load_tfidf()
        proba = pipe.predict_proba([text])[0]
        i = int(np.argmax(proba))
        return str(pipe.classes_[i]), float(proba[i])
    import torch
    net, classes = _load_mlp()
    x = torch.tensor(embed_texts([light_clean(text)]), dtype=torch.float32)
    with torch.no_grad():
        proba = torch.softmax(net(x), dim=1)[0].numpy()
    i = int(np.argmax(proba))
    return classes[i], float(proba[i])
