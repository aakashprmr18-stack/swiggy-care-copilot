"""Parts B and F: load the saved refund-risk models and score one order or a whole file.

predict_one and predict_batch share the same code path (_score_frame), so they agree exactly.
"""
import os
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.data import ROOT
from src.features import build_features
from src.segments import CUSTOMER_SEGMENTS, SEGMENTER, assign_segment, SEG_COLS

MODELS_DIR = os.path.join(ROOT, "models")
MODEL_FILES = {"v1": "model_v1.pkl", "v2": "model_v2.pkl"}

# Cheapest threshold of the cost table in docs/modelling_report.md (FP = INR 15, FN = INR 120).
RISK_THRESHOLD = 0.2


@lru_cache(maxsize=None)
def load_model(version="v2"):
    """Load model_v1.pkl or model_v2.pkl (a fitted scikit-learn / XGBoost estimator)."""
    if version not in MODEL_FILES:
        raise ValueError(f"unknown model version {version!r}; use one of {list(MODEL_FILES)}")
    return joblib.load(os.path.join(MODELS_DIR, MODEL_FILES[version]))


@lru_cache(maxsize=1)
def _segment_map():
    df = pd.read_csv(CUSTOMER_SEGMENTS)
    return dict(zip(df["customer_id"], df["segment"]))


@lru_cache(maxsize=1)
def _segmenter():
    return joblib.load(SEGMENTER)


def lookup_segments(df):
    """Segment per row: from customer_segments.csv by customer_id; unseen customers use the fitted K-Means."""
    seg = df["customer_id"].map(_segment_map())
    missing = seg.isna()
    if missing.any():
        if not all(c in df.columns for c in SEG_COLS):
            raise ValueError("unknown customer_id and no orders_last_90d/avg_order_value_inr/"
                             "customer_tenure_days to assign a segment")
        seg.loc[missing] = assign_segment(_segmenter(), df.loc[missing, SEG_COLS])
    return seg.astype(int)


def _score_frame(df, version="v2"):
    model = load_model(version)
    feats = build_features(df)
    seg = lookup_segments(feats)
    n_seg = len(_segmenter()["names"])
    for k in range(n_seg):
        feats[f"segment_{k}"] = (seg == k).astype(int).to_numpy()
    X = feats[list(model.feature_names_in_)]
    return model.predict_proba(X)[:, 1]


def predict_one(order_dict, version="v2"):
    """Risk probability (float) for one cleaned order given as a dict (all columns except refund_requested)."""
    return float(_score_frame(pd.DataFrame([order_dict]), version)[0])


def predict_batch(input_csv, output_csv=None, version="v2"):
    """Score every order of a CSV of cleaned orders.

    Writes order_id, risk_probability and risk_flag to output_csv (when given) and returns the same
    DataFrame. The returned probabilities are the in-memory values, not re-read from the CSV.
    """
    df = pd.read_csv(input_csv)
    proba = _score_frame(df, version)
    out = pd.DataFrame({"order_id": df["order_id"].to_numpy(),
                        "risk_probability": proba,
                        "risk_flag": proba >= RISK_THRESHOLD})
    if output_csv:
        out.to_csv(output_csv, index=False)
    return out
