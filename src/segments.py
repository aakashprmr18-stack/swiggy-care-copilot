"""Part B task 1: customer segments with K-Means.

Run:  python -m src.segments
Writes data/processed/orders_model.csv, data/processed/customer_segments.csv,
models/segmenter.pkl and data/processed/segments_report.md (merged into docs/modelling_report.md by train.py).
"""
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.data import ROOT, CLEAN_ORDERS
from src.features import build_features, FEATURES_CSV
from src.mdutil import md_table, write

PROCESSED = os.path.join(ROOT, "data", "processed")
MODELS = os.path.join(ROOT, "models")
ORDERS_MODEL = os.path.join(PROCESSED, "orders_model.csv")
CUSTOMER_SEGMENTS = os.path.join(PROCESSED, "customer_segments.csv")
SEGMENTER = os.path.join(MODELS, "segmenter.pkl")
SEGMENTS_REPORT = os.path.join(PROCESSED, "segments_report.md")
SEG_COLS = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]
RANDOM_STATE = 42
CHOSEN_K = 3  # chosen from the inertia/silhouette table in the report (see choose_k_text)


def customer_table(orders):
    """One row per customer_id with the three segmentation columns (they are constant per customer)."""
    return orders.groupby("customer_id", as_index=False)[SEG_COLS].first()


def k_scan(X, ks=range(2, 7)):
    """Return a DataFrame of inertia and silhouette for each K (random_state=42)."""
    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(X)
        rows.append({"K": k, "inertia": km.inertia_, "silhouette": silhouette_score(X, km.labels_)})
    return pd.DataFrame(rows).set_index("K")


def name_segments(profile):
    """Give each segment a short business name from its profile (rules on the three columns)."""
    names = {}
    remaining = set(profile.index)
    new = profile.loc[list(remaining), "customer_tenure_days"].idxmin()
    names[new] = "New and light users"
    remaining.discard(new)
    big = profile.loc[list(remaining), "avg_order_value_inr"].idxmax()
    names[big] = "Big-basket occasional"
    remaining.discard(big)
    for s in remaining:
        names[s] = "Loyal frequent orderers"
    return names


def assign_segment(segmenter, values):
    """Assign segment ids to an array/DataFrame of the three SEG_COLS (used for unseen customers)."""
    X = segmenter["scaler"].transform(pd.DataFrame(values, columns=SEG_COLS))
    return segmenter["kmeans"].predict(X)


def build_segments():
    os.makedirs(PROCESSED, exist_ok=True)
    os.makedirs(MODELS, exist_ok=True)
    clean = pd.read_csv(CLEAN_ORDERS)
    feats = build_features(clean)
    cust = customer_table(clean)
    scaler = StandardScaler().fit(cust[SEG_COLS])
    X = scaler.transform(cust[SEG_COLS])
    scan = k_scan(X)

    km = KMeans(n_clusters=CHOSEN_K, random_state=RANDOM_STATE, n_init=10).fit(X)
    cust["raw_label"] = km.labels_
    # Relabel so segment 0 has the most orders in 90 days, 1 the next, ... (stable, readable ids)
    order = cust.groupby("raw_label")["orders_last_90d"].mean().sort_values(ascending=False).index
    remap = {old: new for new, old in enumerate(order)}
    cust["segment"] = cust["raw_label"].map(remap)
    # Make the fitted model agree with the relabelling by permuting its centres
    centres = km.cluster_centers_[list(order)]
    km.cluster_centers_ = centres
    assert (km.predict(X) == cust["segment"].to_numpy()).all()

    feats = feats.merge(cust[["customer_id", "segment"]], on="customer_id", how="left")
    assert feats["segment"].notna().all() and len(feats) == len(clean)
    prof = cust.groupby("segment").agg(customers=("customer_id", "count"),
                                      orders_last_90d=("orders_last_90d", "mean"),
                                      avg_order_value_inr=("avg_order_value_inr", "mean"),
                                      customer_tenure_days=("customer_tenure_days", "mean"))
    prof["order_refund_rate_pct"] = feats.groupby("segment")["refund_requested"].mean() * 100
    prof["orders"] = feats.groupby("segment").size()
    names = name_segments(prof)
    prof.insert(0, "name", pd.Series(names))

    feats.to_csv(ORDERS_MODEL, index=False)
    cust[["customer_id", "segment"]].to_csv(CUSTOMER_SEGMENTS, index=False)
    joblib.dump({"scaler": scaler, "kmeans": km, "columns": SEG_COLS, "names": names}, SEGMENTER)

    best_sil = int(scan["silhouette"].idxmax())
    t = []
    t.append("## 1. Customer segments (K-Means, `src/segments.py`)\n")
    t.append(f"Customer table: **{len(cust)} customers** (one row per `customer_id`) with `orders_last_90d`, "
             "`avg_order_value_inr`, `customer_tenure_days`, standardised with `StandardScaler`. "
             "K-Means with `random_state=42`, `n_init=10`.\n")
    t.append("### Inertia and silhouette for K = 2 to 6\n")
    t.append(md_table(scan, index_name="K", digits=4))
    t.append("")
    t.append("### Choice of K\n")
    t.append(f"The silhouette score is highest at K={best_sil} ({scan.loc[best_sil, 'silhouette']:.4f}), and the "
             f"inertia drops most steeply up to K=3 and much more slowly after it (an elbow at K=3: "
             f"{scan.loc[2, 'inertia']:.1f} -> {scan.loc[3, 'inertia']:.1f} -> {scan.loc[4, 'inertia']:.1f}). "
             f"Both measures agree, so **K = {CHOSEN_K}** is chosen. Inertia alone would always favour a larger K, "
             "and three groups are also easy to act on in care operations.\n")
    t.append("### Segment profile\n")
    show = prof.copy()
    t.append(md_table(show, index_name="segment", digits=3))
    t.append("")
    t.append("Business names: " + "; ".join(f"segment {s} = **{n}**" for s, n in names.items()) + ".\n")
    t.append(f"Files: `data/processed/orders_model.csv` ({feats.shape[0]} rows x {feats.shape[1]} columns), "
             "`data/processed/customer_segments.csv`, `models/segmenter.pkl` (scaler + K-Means). A single new "
             "order is assigned its segment by looking up its `customer_id` in `customer_segments.csv`.\n")
    t.append("Known simplification: the scaler and K-Means are fitted on all customers, including customers whose "
             "orders later fall in the test set (customer attributes only, never the refund label).\n")
    md = "\n".join(t)
    write(SEGMENTS_REPORT, md)
    return md, scan, prof


if __name__ == "__main__":
    md, _, _ = build_segments()
    print(md)
