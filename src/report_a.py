"""Part A report generator: writes docs/data_audit.md and docs/eda_findings.md from real runs.

Run from the repository root:  python -m src.report_a
"""
import os
import platform

import numpy as np
import pandas as pd

from src.data import (ROOT, read_orders, audit_orders, clean_orders, iqr_fences, CLEAN_ORDERS)
from src.features import (build_features, FEATURES_CSV, DISTANCE_EDGES, DISTANCE_LABELS, MEMBERSHIP_ORDER)
from src.mdutil import md_table, write

DOCS = os.path.join(ROOT, "docs")
FOUR = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]


def data_audit():
    raw = read_orders()
    a = audit_orders(raw)
    clean = clean_orders(raw)
    os.makedirs(os.path.dirname(CLEAN_ORDERS), exist_ok=True)
    clean.to_csv(CLEAN_ORDERS, index=False)
    feats = build_features(pd.read_csv(CLEAN_ORDERS))
    feats.to_csv(FEATURES_CSV, index=False)

    dedup = raw.drop_duplicates()
    med_rating = dedup["restaurant_rating"].median()
    med_age = dedup["customer_age"].median()
    lo, hi = iqr_fences(clean["order_value_inr"])
    n_hv = int(clean["is_high_value_order"].sum())
    n_extreme = int((clean["order_value_inr"] >= 4500).sum())
    cod_over_cap = clean[(clean.payment_mode == "Cash on Delivery") & (clean.order_value_inr > 2000)]
    band_counts = feats["distance_band"].value_counts().reindex(DISTANCE_LABELS)
    edges = ", ".join("inf" if np.isinf(e) else str(e) for e in DISTANCE_EDGES)

    t = []
    t.append("# Data audit (Part A)\n")
    t.append(f"Environment of this run: Python {platform.python_version()}, NumPy {np.__version__}, "
             f"pandas {pd.__version__}. Raw files in `data/raw/` come unchanged from `src/generate_data.py`.\n")
    t.append("## 1. Raw orders: `audit_orders(read_orders())`\n")
    t.append(f"- Shape: **{a['shape'][0]} rows x {a['shape'][1]} columns**")
    t.append(f"- Fully duplicated rows: **{a['n_duplicates']}** (so {a['shape'][0] - a['n_duplicates']} unique orders)")
    t.append(f"- Distinct customers: **{raw.customer_id.nunique()}**\n")
    dt = pd.DataFrame({"dtype": a["dtypes"], "missing": a["missing"]})
    t.append("### Column types and missing values\n")
    t.append(md_table(dt, index_name="column"))
    t.append("\nMissing cells exist only in `restaurant_rating` and `customer_age`. After dropping the "
             f"duplicates the missing counts are {int(dedup.restaurant_rating.isna().sum())} and "
             f"{int(dedup.customer_age.isna().sum())}.\n")
    t.append("### `df.describe()` of the numeric columns (raw, 4,080 rows)\n")
    t.append(md_table(a["describe"].T, index_name="column"))
    t.append("")
    t.append("## 2. Cleaning decisions (`clean_orders`)\n")
    t.append(f"1. **Duplicates.** The {a['n_duplicates']} fully duplicated rows are removed keeping the first "
             "occurrence, because they repeat the same order and would double-count it (and leak identical "
             "rows across a train/test split).")
    t.append("2. **Dates.** `order_date` is parsed with the explicit format `%d-%m-%Y`. An explicit format avoids "
             "silently reading 03-04-2026 as March 4 instead of 3 April.")
    t.append(f"3. **restaurant_rating** ({int(dedup.restaurant_rating.isna().sum())} missing) is filled with the "
             f"**median** ({med_rating}). Ratings are bounded to 2.5-5.0 and rounded to one decimal, so the median "
             "is a real observed rating, is not pulled by the clipped tail, and does not shrink the spread the way "
             "a mean-like value can.")
    t.append(f"4. **customer_age** ({int(dedup.customer_age.isna().sum())} missing) is filled with the **median** "
             f"({med_age}). Age is roughly uniform between 18 and 65, so the median is a typical, in-range whole "
             "age; the missing values are random (about 5 percent of customers), so a single central value adds "
             "little bias.")
    t.append(f"5. **Outliers.** `is_high_value_order` flags `order_value_inr` outside the 1.5 x IQR fences "
             f"({lo:.1f}, {hi:.1f}). It flags **{n_hv}** orders ({100 * n_hv / len(clean):.2f} percent), of which "
             f"{n_extreme} are at least INR 4,500 (the injected extreme values). Rows are **kept**: order value is "
             "right-skewed (log-normal around each customer's average), so many flagged values are legitimate big "
             "family orders; deleting them would remove real, refund-relevant orders and bias the model toward "
             "small baskets. A flag lets later code treat them separately without losing data.")
    t.append(f"6. **Policy conflict noted.** {len(cod_over_cap)} Cash on Delivery order(s) exceed the INR 2,000 cap "
             "of policy P06 (the generator injects this). They are kept and not edited: the data is a record of "
             "what happened, not of what policy allows.\n")
    t.append(f"Result: `clean_orders` returns **{clean.shape[0]} rows x {clean.shape[1]} columns**, "
             f"**{int(clean.isna().sum().sum())} missing cells**, **{clean.order_id.nunique()} unique order_id**, "
             f"saved to `data/processed/orders_clean.csv`.\n")
    t.append("## 3. Feature engineering (`build_features`)\n")
    t.append(f"Output `data/processed/orders_features.csv`: {feats.shape[0]} rows x {feats.shape[1]} columns.\n")
    t.append("- Date-time: `order_month`, `order_dayofweek` (Monday = 0), `is_weekend`.")
    t.append("- Derived: `delay_min`, `delay_ratio`, `value_per_item`.")
    t.append(f"- `distance_band`: bin edges (km) **{edges}**, right-closed with the minimum included, labels "
             f"{', '.join(DISTANCE_LABELS)}. The last band is open-ended so every row lands in a band; "
             f"missing values in the column: **{int(feats.distance_band.isna().sum())}**.\n")
    t.append(md_table(band_counts.rename("orders").to_frame(), index_name="distance_band"))
    t.append("")
    t.append(f"- `membership_level_code` uses the explicit mapping {MEMBERSHIP_ORDER}. An alphabetical integer "
             "encoding would give Basic=0, Gold=1, Silver=2, which wrongly says Gold is closer to Basic than "
             "Silver is. Distance-based and linear models would then use a number order that is not the "
             "business order.")
    t.append("- One-hot columns for `city_tier`, `cuisine_category`, `payment_mode`, `weather`, built from fixed "
             "category lists so a single order produces the same columns as a whole file.")
    t.append("- `customer_id`, `order_id`, `refund_requested` are retained for joins and the target.\n")
    t.append("### Why no scaling in `build_features`\n")
    t.append("Scaling needs a mean and standard deviation. If they were computed here on all 4,000 rows, "
             "information from the future test rows would flow into the training features. Part B fits the scaler "
             "on the training part only and applies it to the test part, which keeps the test set honest.\n")
    t.append("**Known simplification:** the cleaning statistics here (the medians and the IQR fences) and the "
             "Part B segmentation (K-Means on all customers) are computed on all rows, including future test "
             "rows. The effect is tiny for medians and fences but it is not zero.\n")
    write(os.path.join(DOCS, "data_audit.md"), "\n".join(t))
    return clean


def eda():
    raw = read_orders()
    u = raw.drop_duplicates().reset_index(drop=True)  # 4,000 unique orders, missing values left as they are
    t = []
    t.append("# EDA findings (Part A)\n")
    t.append("All numbers use the **4,000 unique orders** (duplicates removed, missing values not filled, so "
             "pandas skips them). Computed by `src/report_a.py`.\n")
    rows = []
    for c in FOUR:
        s = u[c].dropna()
        rows.append([c, s.min(), s.quantile(.25), s.median(), s.quantile(.75), s.max(), s.skew()])
    five = pd.DataFrame(rows, columns=["column", "min", "Q1", "median", "Q3", "max", "skewness"]).set_index("column")
    t.append("## (a) Five-number summary\n")
    t.append(md_table(five.drop(columns="skewness"), index_name="column"))
    most = five["skewness"].abs().idxmax()
    t.append("\nSample skewness (reported only to rank them):\n")
    t.append(md_table(five[["skewness"]], index_name="column"))
    t.append(f"\n**Most skewed: `{most}`** (skewness {five.loc[most, 'skewness']:.3f}). Its maximum is far above "
             "its Q3 because order value is log-normal around each customer's average and 8 injected extreme "
             "orders of INR 4,500 to 9,000 stretch the right tail.\n")
    t.append("## (b) Outliers by the 1.5 x IQR rule\n")
    rows = []
    for c in FOUR:
        s = u[c].dropna()
        lo, hi = iqr_fences(s)
        rows.append([c, lo, hi, int((s < lo).sum()), int((s > hi).sum()), int(((s < lo) | (s > hi)).sum())])
    t.append(md_table(pd.DataFrame(rows, columns=["column", "lower fence", "upper fence", "below", "above", "outliers"])
                      .set_index("column"), index_name="column"))
    t.append("")
    t.append("## (c) Correlation with `refund_requested` (Pearson, sorted by absolute value)\n")
    num = u.select_dtypes("number").drop(columns=["refund_requested"])
    corr = num.corrwith(u["refund_requested"])
    corr = corr.reindex(corr.abs().sort_values(ascending=False).index).rename("correlation").to_frame()
    t.append(md_table(corr, index_name="column"))
    top = corr.index[0]
    t.append(f"\nThe strongest linear link is `{top}` ({corr.iloc[0, 0]:.4f}); all correlations are small in "
             "absolute value because refunds are a rare event driven by several weak signals.\n")
    t.append("## (d) Refund rate (percent of orders with refund_requested = 1)\n")
    for col in ["city_tier", "payment_mode", "weather"]:
        g = u.groupby(col)["refund_requested"].agg(orders="count", refunds="sum", refund_rate_pct=lambda s: 100 * s.mean())
        t.append(f"### By `{col}`\n")
        t.append(md_table(g, index_name=col))
        t.append("")
    overall = 100 * u.refund_requested.mean()
    t.append(f"Overall refund rate: **{overall:.3f} percent** ({int(u.refund_requested.sum())} of {len(u)}).\n")
    write(os.path.join(DOCS, "eda_findings.md"), "\n".join(t))


if __name__ == "__main__":
    data_audit()
    eda()
    print("wrote docs/data_audit.md and docs/eda_findings.md")
