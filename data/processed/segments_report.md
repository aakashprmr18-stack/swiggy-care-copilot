## 1. Customer segments (K-Means, `src/segments.py`)

Customer table: **1048 customers** (one row per `customer_id`) with `orders_last_90d`, `avg_order_value_inr`, `customer_tenure_days`, standardised with `StandardScaler`. K-Means with `random_state=42`, `n_init=10`.

### Inertia and silhouette for K = 2 to 6

| K | inertia | silhouette |
|---|---|---|
| 2 | 1473.6338 | 0.5337 |
| 3 | 465.9061 | 0.7 |
| 4 | 362.448 | 0.5825 |
| 5 | 305.2331 | 0.5777 |
| 6 | 260.3505 | 0.4919 |

### Choice of K

The silhouette score is highest at K=3 (0.7000), and the inertia drops most steeply up to K=3 and much more slowly after it (an elbow at K=3: 1473.6 -> 465.9 -> 362.4). Both measures agree, so **K = 3** is chosen. Inertia alone would always favour a larger K, and three groups are also easy to act on in care operations.

### Segment profile

| segment | name | customers | orders_last_90d | avg_order_value_inr | customer_tenure_days | order_refund_rate_pct | orders |
|---|---|---|---|---|---|---|---|
| 0 | Loyal frequent orderers | 412 | 14.005 | 278.585 | 704.573 | 9.904 | 2605 |
| 1 | Big-basket occasional | 270 | 5.122 | 740.004 | 510.993 | 12.778 | 720 |
| 2 | New and light users | 366 | 2.221 | 325.948 | 60.986 | 11.407 | 675 |

Business names: segment 2 = **New and light users**; segment 1 = **Big-basket occasional**; segment 0 = **Loyal frequent orderers**.

Files: `data/processed/orders_model.csv` (4000 rows x 45 columns), `data/processed/customer_segments.csv`, `models/segmenter.pkl` (scaler + K-Means). A single new order is assigned its segment by looking up its `customer_id` in `customer_segments.csv`.

Known simplification: the scaler and K-Means are fitted on all customers, including customers whose orders later fall in the test set (customer attributes only, never the refund label).
