"""Part E: the four agent tools. Each is a plain function that returns a dictionary and never raises for bad input."""
import re
from functools import lru_cache

import pandas as pd

from src.data import CLEAN_ORDERS

ORDER_ID_RE = re.compile(r"^ORD\d{6}$")


@lru_cache(maxsize=1)
def _orders():
    return pd.read_csv(CLEAN_ORDERS).set_index("order_id", drop=False)


def _lookup(order_id):
    """Return (row, None) or (None, error_dict)."""
    if not isinstance(order_id, str) or not ORDER_ID_RE.match(order_id):
        return None, {"error": f"malformed order ID {order_id!r}: expected ORD followed by exactly six digits"}
    df = _orders()
    if order_id not in df.index:
        return None, {"error": f"order {order_id} not found"}
    return df.loc[order_id], None


def get_order_details(order_id):
    """Look an order up in data/processed/orders_clean.csv.

    Returns order_id, city, payment_mode, promised_eta_min, actual_delivery_min, delay_min, order_value_inr and
    membership_level, or {"error": ...} when the ID is malformed (not ORD + exactly six digits) or not found.
    """
    row, err = _lookup(order_id)
    if err:
        return err
    promised, actual = int(row["promised_eta_min"]), int(row["actual_delivery_min"])
    return {"order_id": order_id, "city": str(row["city"]), "payment_mode": str(row["payment_mode"]),
            "promised_eta_min": promised, "actual_delivery_min": actual, "delay_min": actual - promised,
            "order_value_inr": int(row["order_value_inr"]), "membership_level": str(row["membership_level"])}


def check_delay_compensation(order_id):
    """Apply policy P01 exactly: delay >= 60 min -> INR 100; delay >= 30 min -> INR 50; otherwise INR 0.

    Returns order_id, delay_min, compensation_inr and policy_id ("P01"), or {"error": ...}.
    """
    d = get_order_details(order_id)
    if "error" in d:
        return d
    delay = d["delay_min"]
    amount = 100 if delay >= 60 else 50 if delay >= 30 else 0
    return {"order_id": order_id, "delay_min": delay, "compensation_inr": amount, "policy_id": "P01"}


def predict_refund_risk(order_id):
    """Refund-risk probability of an order from models/model_v2.pkl (features built by the Part A functions).

    Returns order_id, risk_probability, threshold and is_high_risk (probability >= RISK_THRESHOLD), or {"error": ...}.
    """
    row, err = _lookup(order_id)
    if err:
        return err
    from src.predict import RISK_THRESHOLD, predict_one
    order = row.drop(labels=["refund_requested"]).to_dict()
    p = predict_one(order, version="v2")
    return {"order_id": order_id, "risk_probability": round(p, 4), "threshold": RISK_THRESHOLD,
            "is_high_risk": bool(p >= RISK_THRESHOLD)}


def search_policy(query):
    """Part D retrieval: the top-3 policy chunks for a query as [{"chunk_id", "text", "score"}] under "results"."""
    if not isinstance(query, str) or not query.strip():
        return {"error": "empty query"}
    from src.rag import retrieve
    res = retrieve(query, k=3)
    return {"query": query, "results": [{"chunk_id": r["chunk_id"], "text": r["text"], "score": round(r["score"], 4)}
                                        for r in res]}
