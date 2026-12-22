# EDA findings (Part A)

All numbers use the **4,000 unique orders** (duplicates removed, missing values not filled, so pandas skips them). Computed by `src/report_a.py`.

## (a) Five-number summary

| column | min | Q1 | median | Q3 | max |
|---|---|---|---|---|---|
| order_value_inr | 95 | 245 | 311 | 429 | 8874 |
| delivery_distance_km | 0.4 | 2.4 | 3.7 | 5.4 | 14 |
| actual_delivery_min | 13 | 39 | 49 | 59 | 290 |
| restaurant_rating | 2.5 | 3.7 | 4.1 | 4.4 | 5 |

Sample skewness (reported only to rank them):

| column | skewness |
|---|---|
| order_value_inr | 12.5939 |
| delivery_distance_km | 1.0649 |
| actual_delivery_min | 2.5992 |
| restaurant_rating | -0.1368 |

**Most skewed: `order_value_inr`** (skewness 12.594). Its maximum is far above its Q3 because order value is log-normal around each customer's average and 8 injected extreme orders of INR 4,500 to 9,000 stretch the right tail.

## (b) Outliers by the 1.5 x IQR rule

| column | lower fence | upper fence | below | above | outliers |
|---|---|---|---|---|---|
| order_value_inr | -31 | 705 | 0 | 410 | 410 |
| delivery_distance_km | -2.1 | 9.9 | 0 | 105 | 105 |
| actual_delivery_min | 9 | 89 | 0 | 105 | 105 |
| restaurant_rating | 2.65 | 5.45 | 12 | 0 | 12 |

## (c) Correlation with `refund_requested` (Pearson, sorted by absolute value)

| column | correlation |
|---|---|
| actual_delivery_min | 0.3323 |
| restaurant_rating | -0.1226 |
| order_hour | 0.0784 |
| items_count | 0.0503 |
| avg_order_value_inr | 0.0366 |
| orders_last_90d | -0.0364 |
| customer_tenure_days | -0.0175 |
| delivery_distance_km | 0.0161 |
| promised_eta_min | 0.0143 |
| customer_age | -0.0074 |
| order_value_inr | 0.0032 |

The strongest linear link is `actual_delivery_min` (0.3323); all correlations are small in absolute value because refunds are a rare event driven by several weak signals.

## (d) Refund rate (percent of orders with refund_requested = 1)

### By `city_tier`

| city_tier | orders | refunds | refund_rate_pct |
|---|---|---|---|
| Metro | 3183 | 320 | 10.0534 |
| Tier-2 | 817 | 107 | 13.0967 |

### By `payment_mode`

| payment_mode | orders | refunds | refund_rate_pct |
|---|---|---|---|
| Card | 743 | 80 | 10.7672 |
| Cash on Delivery | 694 | 84 | 12.1037 |
| UPI | 2157 | 217 | 10.0603 |
| Wallet | 406 | 46 | 11.33 |

### By `weather`

| weather | orders | refunds | refund_rate_pct |
|---|---|---|---|
| Clear | 3230 | 314 | 9.7214 |
| Rain | 770 | 113 | 14.6753 |

Overall refund rate: **10.675 percent** (427 of 4000).
