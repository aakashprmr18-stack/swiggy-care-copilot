# Modelling report (Part B)

Every number below is printed by `src/segments.py` and `src/train.py` on the committed data (`random_state=42` everywhere).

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


## 2. Train / test split

80/20 split, `random_state=42`, stratified on `refund_requested`. `segment` enters the models as one-hot columns (segment_0, segment_1, segment_2). Number of model features: **35**.

| part | rows | no refund (0) | refund (1) | refund rate % |
|---|---|---|---|---|
| train | 3200 | 2858 | 342 | 10.688 |
| test | 800 | 715 | 85 | 10.625 |

## 3. Baselines and the right metric

Always predicting "no refund" gives a test accuracy of **0.8938** (715 of 800) while catching **0** of the 85 refunds. Accuracy is a poor measure here because only about one order in nine is a refund, so a model that never flags anything already looks 89 percent "accurate" while being useless. Precision, recall, F1 and ROC AUC look at the rare refund class directly.

### Logistic regression (standardised features, threshold 0.5)

|  | predicted no refund (0) | predicted refund (1) |
|---|---|---|
| actual no refund (0) | 713 | 2 |
| actual refund (1) | 67 | 18 |

| model | precision | recall | f1 | roc_auc |
|---|---|---|---|---|
| logistic regression | 0.9 | 0.2118 | 0.3429 | 0.7908 |

## 4. Ensembles and 5-fold cross-validation (untuned, threshold 0.5)

Test-set metrics at threshold 0.5, plus ROC AUC of 5-fold stratified CV on the training part (for the logistic pipeline the scaler is refitted inside each fold).

| model | precision | recall | f1 | roc_auc | cv_auc_mean | cv_auc_std | train_auc | train_minus_cv |
|---|---|---|---|---|---|---|---|---|
| logistic regression | 0.9 | 0.2118 | 0.3429 | 0.7908 | 0.764 | 0.0242 | 0.7867 | 0.0226 |
| random forest | 0.9444 | 0.2 | 0.3301 | 0.7288 | 0.7405 | 0.0184 | 1 | 0.2595 |
| XGBoost | 0.7308 | 0.2235 | 0.3423 | 0.6906 | 0.7087 | 0.0314 | 1 | 0.2913 |

Overfitting check (training AUC minus CV AUC; < 0.03 none, 0.03-0.10 mild, > 0.10 clear):

- **logistic regression**: training AUC 0.7867 vs cross-validated AUC 0.7640, a gap of 0.0226 -> no meaningful overfitting.
- **random forest**: training AUC 1.0000 vs cross-validated AUC 0.7405, a gap of 0.2595 -> clear overfitting.
- **XGBoost**: training AUC 1.0000 vs cross-validated AUC 0.7087, a gap of 0.2913 -> clear overfitting.

## 5. Hyper-parameter tuning

**Scoring metric: `roc_auc`.** The refund rate is about 11 percent, so accuracy is useless; ROC AUC measures how well the model ranks refunds above non-refunds without fixing a threshold, and the threshold is chosen separately from costs in section 6. Both searches use 5-fold stratified CV on the training part only.

- Random forest: `GridSearchCV` over {'n_estimators': [100, 200, 300], 'max_depth': [4, 8, 12], 'min_samples_leaf': [1, 5, 10]}: **27 combinations** x 5 folds = 135 fits.
- XGBoost: `RandomizedSearchCV` with `n_iter=25` drawn from a space of 2160 combinations: **25 combinations** x 5 folds = 125 fits.

Best parameters, random forest: `{'max_depth': 8, 'min_samples_leaf': 10, 'n_estimators': 200}`

Best parameters, XGBoost: `{'subsample': 1.0, 'n_estimators': 100, 'min_child_weight': 5, 'max_depth': 2, 'learning_rate': 0.03, 'colsample_bytree': 0.8}`

| model | cv_roc_auc | precision | recall | f1 | roc_auc |
|---|---|---|---|---|---|
| random forest (tuned) | 0.7606 | 1 | 0.1765 | 0.3 | 0.778 |
| XGBoost (tuned) | 0.774 | 1 | 0.1882 | 0.3168 | 0.7958 |

Test metrics are from `best_estimator_` at threshold 0.5 and are for reporting only.

**Champion: XGBoost (tuned)**, chosen because it has the higher cross-validated ROC AUC (0.7740), not because of its test score. For context, the untuned logistic regression has a CV AUC of 0.7640.

## 6. Decision threshold with a cost

Cost model: each false positive costs INR 15 (a proactive check on an order that would not have been refunded); each false negative costs INR 120 (a refund that was not prevented). Champion: XGBoost (tuned), test set.

| threshold | TP | FP | FN | TN | precision | recall | f1 | total_cost_inr |
|---|---|---|---|---|---|---|---|---|
| 0.2 | 39 | 57 | 46 | 658 | 0.4062 | 0.4588 | 0.4309 | 6375 |
| 0.3 | 23 | 11 | 62 | 704 | 0.6765 | 0.2706 | 0.3866 | 7605 |
| 0.4 | 19 | 1 | 66 | 714 | 0.95 | 0.2235 | 0.3619 | 7935 |
| 0.5 | 16 | 0 | 69 | 715 | 1 | 0.1882 | 0.3168 | 8280 |

**Cheapest threshold: 0.2** (INR 6375), recorded as `RISK_THRESHOLD` in `src/predict.py`. **Limitation:** this threshold is chosen by looking at the test set (an allowed exception in the brief), so its cost figure is slightly optimistic; with a false negative eight times as costly as a false positive, the break-even probability for well-calibrated scores is 15/(15+120) = 0.111, below every threshold in the table, which is why the lowest threshold wins when it does.

## 7. Regularisation and interpretation

### L1 versus L2 logistic regression (C = 0.1 for both)

L2 (`l1_ratio=0`) uses the default `lbfgs` solver; L1 (`l1_ratio=1`) uses `liblinear` because `lbfgs` does not support L1 and raises an error. (In scikit-learn 1.9 `l1_ratio` replaces the deprecated `penalty` argument.)

| penalty | solver | coefficients | exactly zero | test ROC AUC |
|---|---|---|---|---|
| L2 | lbfgs | 35 | 0 | 0.7921 |
| L1 | liblinear | 35 | 23 | 0.7958 |

L1 removes 23 feature(s): `order_value_inr`, `delivery_distance_km`, `promised_eta_min`, `customer_age`, `customer_tenure_days`, `order_month`, `order_dayofweek`, `is_weekend`, `delay_ratio`, `value_per_item`, `membership_level_code`, `city_tier_Metro`, `city_tier_Tier-2`, `cuisine_category_North Indian`, `cuisine_category_South Indian`, `payment_mode_Card`, `payment_mode_Cash on Delivery`, `payment_mode_Wallet`, `weather_Clear`, `weather_Rain`, `segment_0`, `segment_1`, `segment_2`.

### Random forest: out-of-bag score and feature importance

Out-of-bag score (accuracy) of the untuned random forest: **0.9044**; of the tuned random forest: **0.9038**. (OOB accuracy is close to the always-no-refund accuracy of 0.8938, which again shows accuracy is not informative here.)

Top ten features by impurity importance (untuned random forest):

| feature | importance |
|---|---|
| delay_min | 0.1084 |
| delay_ratio | 0.102 |
| actual_delivery_min | 0.0897 |
| value_per_item | 0.0566 |
| delivery_distance_km | 0.0556 |
| avg_order_value_inr | 0.0546 |
| order_value_inr | 0.053 |
| customer_tenure_days | 0.0523 |
| restaurant_rating | 0.0519 |
| promised_eta_min | 0.048 |

Permutation importance on the test set (`scoring="roc_auc"`, 20 repeats; for reporting only). A feature is read as carrying real signal when its mean AUC drop is larger than its standard deviation over the repeats; a drop at or below zero, or inside one standard deviation, is indistinguishable from noise. With only 85 positive test orders these estimates are noisy.

| feature | impurity_importance | permutation_auc_drop_mean | permutation_auc_drop_std | real_signal |
|---|---|---|---|---|
| delay_min | 0.1084 | 0.0301 | 0.0171 | yes |
| delay_ratio | 0.102 | 0.0316 | 0.0163 | yes |
| actual_delivery_min | 0.0897 | 0.0054 | 0.0108 | no |
| value_per_item | 0.0566 | -0.0069 | 0.0088 | no |
| delivery_distance_km | 0.0556 | -0.0113 | 0.009 | no |
| avg_order_value_inr | 0.0546 | -0.0036 | 0.0074 | no |
| order_value_inr | 0.053 | -0.0063 | 0.0076 | no |
| customer_tenure_days | 0.0523 | -0.0004 | 0.0054 | no |
| restaurant_rating | 0.0519 | 0.0143 | 0.01 | yes |
| promised_eta_min | 0.048 | -0.0114 | 0.0098 | no |

Features among the ten that carry no real signal: `actual_delivery_min`, `value_per_item`, `delivery_distance_km`, `avg_order_value_inr`, `order_value_inr`, `customer_tenure_days`, `promised_eta_min`.

### Do the top features make business sense?

The three most important features by impurity (`delay_min`, `delay_ratio`, `actual_delivery_min`) are delay measures, which makes business sense: a late order is the most common reason to ask for a refund (it is also the strongest correlation in `docs/eda_findings.md`), and `restaurant_rating` is the next plausible driver. Permutation importance keeps real signal for `delay_min`, `delay_ratio`, `restaurant_rating`; the remaining top-ten features (order value, distance, tenure and similar) rank high by impurity because a deep forest splits on continuous columns to memorise noise (training AUC 1.0), not because they predict refunds on unseen orders. `actual_delivery_min`, `delay_min` and `delay_ratio` share information, so shuffling one is partly covered by the others and each looks weaker under permutation than the group really is.

## 8. Fairness check (city tier)

Champion at `RISK_THRESHOLD` = 0.2, test set.

| group | test orders | actual refunds | share predicted risky | recall | precision |
|---|---|---|---|---|---|
| Metro | 634 | 67 | 0.1041 | 0.4478 | 0.4545 |
| Tier-2 | 166 | 18 | 0.1807 | 0.5 | 0.3 |

| measure | absolute gap | acceptable? |
|---|---|---|
| demographic parity (share flagged) | 0.0766 | yes (<= 0.10) |
| equalized odds: recall | 0.0522 | yes (<= 0.10) |
| equalized odds: precision | 0.1545 | no (> 0.10) |

The 0.10 cut-off is my own rule of thumb for an indicative check. **Gaps are indicative only:** Tier-2 has 166 test orders and only 18 actual refunds, so a single order moves its recall a lot. Part of any gap in the flagged share is not bias: Tier-2 orders really are later (the generator adds 7 minutes of delay) and really are refunded more often (13.1 versus 10.1 percent), so a fair model should flag them more. If a gap were unacceptable, one concrete mitigation to try is a separate threshold for the under-served group, picked by cross-validation on the training part, or re-weighting Tier-2 training rows so the model learns them as well as Metro.

### Other groups (informational, same model and threshold)

The brief asks for Metro versus Tier-2; the same three measures are shown for the other attributes in the data so that no group is left unchecked. Groups with few actual refunds are very noisy.

| attribute | group | test orders | actual refunds | share predicted risky | recall | precision |
|---|---|---|---|---|---|---|
| membership_level | Basic | 133 | 15 | 0.1128 | 0.3333 | 0.3333 |
| membership_level | Gold | 446 | 43 | 0.1054 | 0.5116 | 0.4681 |
| membership_level | Silver | 221 | 27 | 0.1538 | 0.4444 | 0.3529 |
| payment_mode | Card | 137 | 11 | 0.1168 | 0.3636 | 0.25 |
| payment_mode | Cash on Delivery | 154 | 16 | 0.1104 | 0.625 | 0.5882 |
| payment_mode | UPI | 423 | 49 | 0.1253 | 0.4082 | 0.3774 |
| payment_mode | Wallet | 86 | 9 | 0.1163 | 0.5556 | 0.5 |
| age band | age 31-45 | 268 | 32 | 0.1381 | 0.5312 | 0.4595 |
| age band | age <= 30 | 199 | 24 | 0.1206 | 0.4583 | 0.4583 |
| age band | age > 45 | 333 | 29 | 0.1051 | 0.3793 | 0.3143 |
| weather | Clear | 640 | 61 | 0.0875 | 0.4098 | 0.4464 |
| weather | Rain | 160 | 24 | 0.25 | 0.5833 | 0.35 |

## 9. Versioning

- `models/model_v1.pkl`: best untuned baseline by CV AUC = **logistic regression** (CV AUC 0.7640; test AUC 0.7908).
- `models/model_v2.pkl`: champion = **XGBoost (tuned)** (test AUC 0.7958).
- `models/model_registry.md` lists both. `src/predict.py` provides `load_model`, `predict_one` and `predict_batch`.
