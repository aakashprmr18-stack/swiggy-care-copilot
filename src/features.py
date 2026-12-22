"""Part A: feature engineering on the cleaned orders (no scaling here)."""
import os

import numpy as np
import pandas as pd

from src.data import ROOT, CLEAN_ORDERS

FEATURES_CSV = os.path.join(ROOT, "data", "processed", "orders_features.csv")

# Manually chosen distance bins (km). Right-closed, first bin includes the minimum.
DISTANCE_EDGES = [0, 2, 4, 6, 8, np.inf]
DISTANCE_LABELS = ["0-2km", "2-4km", "4-6km", "6-8km", "8km+"]

# Explicit ordinal mapping: Basic < Silver < Gold (alphabetical would give Basic<Gold<Silver).
MEMBERSHIP_ORDER = {"Basic": 0, "Silver": 1, "Gold": 2}

# Fixed category lists so one-hot columns are identical for a batch and for a single order.
NOMINAL_LEVELS = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["Biryani", "Chinese", "Desserts", "Fast Food", "North Indian", "South Indian"],
    "payment_mode": ["Card", "Cash on Delivery", "UPI", "Wallet"],
    "weather": ["Clear", "Rain"],
}


def _parse_dates(s):
    if pd.api.types.is_datetime64_any_dtype(s):
        return s
    parsed = pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")
    if parsed.isna().any():  # raw DD-MM-YYYY text
        parsed = pd.to_datetime(s, format="%d-%m-%Y")
    return parsed


def build_features(df):
    """Return a new DataFrame with the engineered features.

    Keeps customer_id, order_id and (when present) refund_requested. Does not scale.
    """
    out = df.copy()
    dates = _parse_dates(out["order_date"])
    out["order_date"] = dates
    out["order_month"] = dates.dt.month
    out["order_dayofweek"] = dates.dt.dayofweek
    out["is_weekend"] = (dates.dt.dayofweek >= 5).astype(int)

    out["delay_min"] = out["actual_delivery_min"] - out["promised_eta_min"]
    out["delay_ratio"] = out["delay_min"] / out["promised_eta_min"]
    out["value_per_item"] = out["order_value_inr"] / out["items_count"]

    out["distance_band"] = pd.cut(out["delivery_distance_km"], bins=DISTANCE_EDGES,
                                  labels=DISTANCE_LABELS, include_lowest=True).astype(str)
    out["membership_level_code"] = out["membership_level"].map(MEMBERSHIP_ORDER).astype(int)

    for col, levels in NOMINAL_LEVELS.items():
        for lvl in levels:
            out[f"{col}_{lvl}"] = (out[col] == lvl).astype(int)
    return out


# Columns fed to the Part B models (before the segment one-hot is added).
NUMERIC_FEATURES = [
    "order_hour", "items_count", "order_value_inr", "delivery_distance_km",
    "promised_eta_min", "actual_delivery_min", "restaurant_rating", "customer_age",
    "customer_tenure_days", "orders_last_90d", "avg_order_value_inr",
    "order_month", "order_dayofweek", "is_weekend", "delay_min", "delay_ratio",
    "value_per_item", "membership_level_code",
]
ONEHOT_FEATURES = [f"{c}_{l}" for c, lv in NOMINAL_LEVELS.items() for l in lv]
BASE_FEATURES = NUMERIC_FEATURES + ONEHOT_FEATURES


if __name__ == "__main__":
    clean = pd.read_csv(CLEAN_ORDERS)
    feats = build_features(clean)
    feats.to_csv(FEATURES_CSV, index=False)
    print("features", feats.shape, "distance_band missing", int(feats.distance_band.isna().sum()))
