"""Part A: reading, auditing and cleaning the raw order and ticket tables."""
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_ORDERS = os.path.join(ROOT, "data", "raw", "orders.csv")
RAW_TICKETS = os.path.join(ROOT, "data", "raw", "tickets.csv")
RAW_POLICIES = os.path.join(ROOT, "data", "raw", "policies.md")
CLEAN_ORDERS = os.path.join(ROOT, "data", "processed", "orders_clean.csv")

DATE_FORMAT = "%d-%m-%Y"  # raw order_date is DD-MM-YYYY text


def read_orders(path=RAW_ORDERS):
    """Read the orders CSV into a DataFrame (no cleaning)."""
    return pd.read_csv(path)


def read_tickets(path=RAW_TICKETS):
    """Read the tickets CSV into a DataFrame."""
    return pd.read_csv(path)


def audit_orders(df):
    """Audit a raw orders table.

    Returns a dict with: shape, dtypes (Series), missing (Series), n_duplicates
    (fully duplicated rows) and describe (df.describe() of numeric columns).
    """
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "n_duplicates": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def iqr_fences(series, k=1.5):
    """Return (lower, upper) Tukey fences: Q1 - k*IQR and Q3 + k*IQR."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def clean_orders(df):
    """Clean raw orders.

    1. drop exact duplicate rows (keep first);
    2. parse order_date with the explicit format DD-MM-YYYY;
    3. fill missing restaurant_rating and customer_age with the median of the
       de-duplicated column (robust to the skew and clipping of both columns);
    4. add boolean is_high_value_order = order_value_inr outside the 1.5 x IQR
       fences (flagged, never deleted).
    """
    out = df.drop_duplicates(keep="first").reset_index(drop=True).copy()
    if not pd.api.types.is_datetime64_any_dtype(out["order_date"]):
        out["order_date"] = pd.to_datetime(out["order_date"], format=DATE_FORMAT)
    for col in ["restaurant_rating", "customer_age"]:
        out[col] = out[col].fillna(out[col].median())
    lo, hi = iqr_fences(out["order_value_inr"])
    out["is_high_value_order"] = (out["order_value_inr"] < lo) | (out["order_value_inr"] > hi)
    return out


if __name__ == "__main__":
    clean = clean_orders(read_orders())
    os.makedirs(os.path.dirname(CLEAN_ORDERS), exist_ok=True)
    clean.to_csv(CLEAN_ORDERS, index=False)
    print("cleaned orders", clean.shape, "missing", int(clean.isna().sum().sum()),
          "unique order_id", clean.order_id.nunique())
