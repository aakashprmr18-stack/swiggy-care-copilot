# Data audit (Part A)

Environment of this run: Python 3.13.18, NumPy 2.5.3, pandas 3.0.5. Raw files in `data/raw/` come unchanged from `src/generate_data.py`.

## 1. Raw orders: `audit_orders(read_orders())`

- Shape: **4080 rows x 21 columns**
- Fully duplicated rows: **80** (so 4000 unique orders)
- Distinct customers: **1048**

### Column types and missing values

| column | dtype | missing |
|---|---|---|
| order_id | str | 0 |
| customer_id | str | 0 |
| order_date | str | 0 |
| order_hour | int64 | 0 |
| city | str | 0 |
| city_tier | str | 0 |
| cuisine_category | str | 0 |
| membership_level | str | 0 |
| payment_mode | str | 0 |
| weather | str | 0 |
| items_count | int64 | 0 |
| order_value_inr | int64 | 0 |
| delivery_distance_km | float64 | 0 |
| promised_eta_min | int64 | 0 |
| actual_delivery_min | int64 | 0 |
| restaurant_rating | float64 | 169 |
| customer_age | float64 | 195 |
| customer_tenure_days | int64 | 0 |
| orders_last_90d | int64 | 0 |
| avg_order_value_inr | int64 | 0 |
| refund_requested | int64 | 0 |

Missing cells exist only in `restaurant_rating` and `customer_age`. After dropping the duplicates the missing counts are 165 and 189.

### `df.describe()` of the numeric columns (raw, 4,080 rows)

| column | count | mean | std | min | 25% | 50% | 75% | max |
|---|---|---|---|---|---|---|---|---|
| order_hour | 4080 | 17.2833 | 3.7804 | 10 | 14 | 18 | 20 | 23 |
| items_count | 4080 | 3.5892 | 1.5836 | 1 | 2 | 3 | 5 | 9 |
| order_value_inr | 4080 | 397.3439 | 370.3997 | 95 | 244.75 | 312 | 430 | 8874 |
| delivery_distance_km | 4080 | 4.132 | 2.3687 | 0.4 | 2.4 | 3.7 | 5.4 | 14 |
| promised_eta_min | 4080 | 36.5123 | 9.9172 | 15 | 29 | 35 | 42 | 80 |
| actual_delivery_min | 4080 | 50.9583 | 18.8397 | 13 | 39 | 49 | 59 | 290 |
| restaurant_rating | 3911 | 4.084 | 0.4919 | 2.5 | 3.7 | 4.1 | 4.4 | 5 |
| customer_age | 3885 | 40.7977 | 13.8887 | 18 | 28 | 41 | 53 | 65 |
| customer_tenure_days | 4080 | 557.5735 | 293.4215 | 3 | 417.75 | 588 | 755 | 1309 |
| orders_last_90d | 4080 | 10.913 | 5.7751 | 1 | 5 | 13 | 15 | 22 |
| avg_order_value_inr | 4080 | 370.7203 | 184.1743 | 156 | 262 | 298.5 | 355 | 963 |
| refund_requested | 4080 | 0.1069 | 0.309 | 0 | 0 | 0 | 0 | 1 |

## 2. Cleaning decisions (`clean_orders`)

1. **Duplicates.** The 80 fully duplicated rows are removed keeping the first occurrence, because they repeat the same order and would double-count it (and leak identical rows across a train/test split).
2. **Dates.** `order_date` is parsed with the explicit format `%d-%m-%Y`. An explicit format avoids silently reading 03-04-2026 as March 4 instead of 3 April.
3. **restaurant_rating** (165 missing) is filled with the **median** (4.1). Ratings are bounded to 2.5-5.0 and rounded to one decimal, so the median is a real observed rating, is not pulled by the clipped tail, and does not shrink the spread the way a mean-like value can.
4. **customer_age** (189 missing) is filled with the **median** (41.0). Age is roughly uniform between 18 and 65, so the median is a typical, in-range whole age; the missing values are random (about 5 percent of customers), so a single central value adds little bias.
5. **Outliers.** `is_high_value_order` flags `order_value_inr` outside the 1.5 x IQR fences (-31.0, 705.0). It flags **410** orders (10.25 percent), of which 8 are at least INR 4,500 (the injected extreme values). Rows are **kept**: order value is right-skewed (log-normal around each customer's average), so many flagged values are legitimate big family orders; deleting them would remove real, refund-relevant orders and bias the model toward small baskets. A flag lets later code treat them separately without losing data.
6. **Policy conflict noted.** 1 Cash on Delivery order(s) exceed the INR 2,000 cap of policy P06 (the generator injects this). They are kept and not edited: the data is a record of what happened, not of what policy allows.

Result: `clean_orders` returns **4000 rows x 22 columns**, **0 missing cells**, **4000 unique order_id**, saved to `data/processed/orders_clean.csv`.

## 3. Feature engineering (`build_features`)

Output `data/processed/orders_features.csv`: 4000 rows x 44 columns.

- Date-time: `order_month`, `order_dayofweek` (Monday = 0), `is_weekend`.
- Derived: `delay_min`, `delay_ratio`, `value_per_item`.
- `distance_band`: bin edges (km) **0, 2, 4, 6, 8, inf**, right-closed with the minimum included, labels 0-2km, 2-4km, 4-6km, 6-8km, 8km+. The last band is open-ended so every row lands in a band; missing values in the column: **0**.

| distance_band | orders |
|---|---|
| 0-2km | 758 |
| 2-4km | 1471 |
| 4-6km | 1021 |
| 6-8km | 471 |
| 8km+ | 279 |

- `membership_level_code` uses the explicit mapping {'Basic': 0, 'Silver': 1, 'Gold': 2}. An alphabetical integer encoding would give Basic=0, Gold=1, Silver=2, which wrongly says Gold is closer to Basic than Silver is. Distance-based and linear models would then use a number order that is not the business order.
- One-hot columns for `city_tier`, `cuisine_category`, `payment_mode`, `weather`, built from fixed category lists so a single order produces the same columns as a whole file.
- `customer_id`, `order_id`, `refund_requested` are retained for joins and the target.

### Why no scaling in `build_features`

Scaling needs a mean and standard deviation. If they were computed here on all 4,000 rows, information from the future test rows would flow into the training features. Part B fits the scaler on the training part only and applies it to the test part, which keeps the test set honest.

**Known simplification:** the cleaning statistics here (the medians and the IQR fences) and the Part B segmentation (K-Means on all customers) are computed on all rows, including future test rows. The effect is tiny for medians and fences but it is not zero.
