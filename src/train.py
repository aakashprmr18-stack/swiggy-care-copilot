"""Part B tasks 2-9: split, baselines, ensembles, tuning, threshold, interpretation, fairness, versioning.

Run (after src.segments):  python -m src.train
Writes docs/modelling_report.md, models/model_v1.pkl, models/model_v2.pkl, models/model_registry.md.
Every choice (model, hyper-parameters) is made with 5-fold CV on the TRAINING part only. The decision
threshold table is the one stated exception that is read on the test set.
"""
import datetime
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import (GridSearchCV, RandomizedSearchCV, StratifiedKFold,
                                     cross_val_score, train_test_split)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.data import ROOT
from src.features import BASE_FEATURES
from src.mdutil import md_table, write
from src.segments import ORDERS_MODEL, SEGMENTER, SEGMENTS_REPORT

RS = 42
FP_COST, FN_COST = 15, 120
THRESHOLDS = [0.2, 0.3, 0.4, 0.5]
MODELS = os.path.join(ROOT, "models")
REPORT = os.path.join(ROOT, "docs", "modelling_report.md")


def metrics(y, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    return {"precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred), "roc_auc": roc_auc_score(y, proba)}


def conf_md(y, pred, labels=("no refund (0)", "refund (1)")):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    df = pd.DataFrame(cm, index=[f"actual {l}" for l in labels], columns=[f"predicted {l}" for l in labels])
    return md_table(df, index_name="")


def overfit_verdict(gap):
    if gap < 0.03:
        return "no meaningful overfitting"
    if gap < 0.10:
        return "mild overfitting"
    return "clear overfitting"


def load_data():
    df = pd.read_csv(ORDERS_MODEL)
    n_seg = len(joblib.load(SEGMENTER)["names"])
    seg_cols = [f"segment_{k}" for k in range(n_seg)]
    for k, c in enumerate(seg_cols):
        df[c] = (df["segment"] == k).astype(int)
    features = BASE_FEATURES + seg_cols
    return df, features


def main():
    os.makedirs(MODELS, exist_ok=True)
    df, FEATURES = load_data()
    X, y = df[FEATURES], df["refund_requested"]
    t = ["# Modelling report (Part B)\n",
         "Every number below is printed by `src/segments.py` and `src/train.py` on the committed data "
         "(`random_state=42` everywhere).\n"]
    t.append(open(SEGMENTS_REPORT, encoding="utf-8").read())

    # ---------------------------------------------------------------- 2. split
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=RS, stratify=y)
    t.append("\n## 2. Train / test split\n")
    t.append("80/20 split, `random_state=42`, stratified on `refund_requested`. `segment` enters the models as "
             f"one-hot columns ({', '.join(c for c in FEATURES if c.startswith('segment_'))}). "
             f"Number of model features: **{len(FEATURES)}**.\n")
    split = pd.DataFrame({"rows": [len(ytr), len(yte)],
                          "no refund (0)": [int((ytr == 0).sum()), int((yte == 0).sum())],
                          "refund (1)": [int(ytr.sum()), int(yte.sum())],
                          "refund rate %": [100 * ytr.mean(), 100 * yte.mean()]}, index=["train", "test"])
    t.append(md_table(split, index_name="part", digits=3))
    t.append("")

    # ------------------------------------------------- 3. baseline + logistic
    acc0 = float((yte == 0).mean())
    t.append("## 3. Baselines and the right metric\n")
    t.append(f"Always predicting \"no refund\" gives a test accuracy of **{acc0:.4f}** "
             f"({int((yte == 0).sum())} of {len(yte)}) while catching **0** of the {int(yte.sum())} refunds. "
             "Accuracy is a poor measure here because only about one order in nine is a refund, so a model that "
             "never flags anything already looks 89 percent \"accurate\" while being useless. Precision, recall, "
             "F1 and ROC AUC look at the rare refund class directly.\n")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RS)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=RS))
    lr.fit(Xtr, ytr)  # the scaler is fitted on the training part only (inside the pipeline)
    p_lr = lr.predict_proba(Xte)[:, 1]
    m_lr = metrics(yte, p_lr)
    t.append("### Logistic regression (standardised features, threshold 0.5)\n")
    t.append(conf_md(yte, (p_lr >= 0.5).astype(int)))
    t.append("\n" + md_table(pd.DataFrame([m_lr], index=["logistic regression"]), index_name="model") + "\n")

    # --------------------------------------------- 4. ensembles + cross-val
    rf = RandomForestClassifier(n_estimators=300, oob_score=True, random_state=RS, n_jobs=-1).fit(Xtr, ytr)
    xgb = XGBClassifier(n_estimators=300, eval_metric="logloss", random_state=RS, n_jobs=4).fit(Xtr, ytr)
    untuned = {"logistic regression": lr, "random forest": rf, "XGBoost": xgb}
    rows, verdicts, cv_untuned = [], [], {}
    for name, m in untuned.items():
        proba = m.predict_proba(Xte)[:, 1]
        met = metrics(yte, proba)
        cv = cross_val_score(m, Xtr, ytr, cv=skf, scoring="roc_auc", n_jobs=1)
        tr_auc = roc_auc_score(ytr, m.predict_proba(Xtr)[:, 1])
        gap = tr_auc - cv.mean()
        cv_untuned[name] = cv.mean()
        rows.append({"model": name, **met, "cv_auc_mean": cv.mean(), "cv_auc_std": cv.std(), "train_auc": tr_auc,
                     "train_minus_cv": gap})
        verdicts.append(f"- **{name}**: training AUC {tr_auc:.4f} vs cross-validated AUC {cv.mean():.4f}, a gap of "
                        f"{gap:.4f} -> {overfit_verdict(gap)}.")
    t.append("## 4. Ensembles and 5-fold cross-validation (untuned, threshold 0.5)\n")
    t.append("Test-set metrics at threshold 0.5, plus ROC AUC of 5-fold stratified CV on the training part "
             "(for the logistic pipeline the scaler is refitted inside each fold).\n")
    t.append(md_table(pd.DataFrame(rows).set_index("model"), index_name="model"))
    t.append("\nOverfitting check (training AUC minus CV AUC; < 0.03 none, 0.03-0.10 mild, > 0.10 clear):\n")
    t.append("\n".join(verdicts) + "\n")

    # --------------------------------------------------------------- 5. tuning
    rf_grid = {"n_estimators": [100, 200, 300], "max_depth": [4, 8, 12], "min_samples_leaf": [1, 5, 10]}
    gs = GridSearchCV(RandomForestClassifier(oob_score=True, random_state=RS, n_jobs=1), rf_grid, cv=skf,
                      scoring="roc_auc", n_jobs=-1).fit(Xtr, ytr)
    xgb_space = {"n_estimators": [100, 200, 300, 400], "max_depth": [2, 3, 4, 5, 6],
                 "learning_rate": [0.01, 0.03, 0.05, 0.1], "subsample": [0.7, 0.85, 1.0],
                 "colsample_bytree": [0.6, 0.8, 1.0], "min_child_weight": [1, 3, 5]}
    N_ITER = 25
    rs_ = RandomizedSearchCV(XGBClassifier(eval_metric="logloss", random_state=RS, n_jobs=1), xgb_space,
                             n_iter=N_ITER, cv=skf, scoring="roc_auc", random_state=RS, n_jobs=-1).fit(Xtr, ytr)
    n_grid = int(np.prod([len(v) for v in rf_grid.values()]))
    n_space = int(np.prod([len(v) for v in xgb_space.values()]))
    tuned = {"random forest (tuned)": gs, "XGBoost (tuned)": rs_}
    rows = []
    for name, s in tuned.items():
        met = metrics(yte, s.best_estimator_.predict_proba(Xte)[:, 1])
        rows.append({"model": name, "cv_roc_auc": s.best_score_, **met})
    champ_name = max(tuned, key=lambda n: tuned[n].best_score_)
    champ = tuned[champ_name].best_estimator_
    best_untuned_name = max(cv_untuned, key=cv_untuned.get)
    t.append("## 5. Hyper-parameter tuning\n")
    t.append("**Scoring metric: `roc_auc`.** The refund rate is about 11 percent, so accuracy is useless; ROC AUC "
             "measures how well the model ranks refunds above non-refunds without fixing a threshold, and the "
             "threshold is chosen separately from costs in section 6. Both searches use 5-fold stratified CV "
             "on the training part only.\n")
    t.append(f"- Random forest: `GridSearchCV` over {rf_grid}: **{n_grid} combinations** x 5 folds = {n_grid * 5} fits.")
    t.append(f"- XGBoost: `RandomizedSearchCV` with `n_iter={N_ITER}` drawn from a space of {n_space} combinations: "
             f"**{N_ITER} combinations** x 5 folds = {N_ITER * 5} fits.\n")
    t.append(f"Best parameters, random forest: `{gs.best_params_}`\n")
    t.append(f"Best parameters, XGBoost: `{rs_.best_params_}`\n")
    t.append(md_table(pd.DataFrame(rows).set_index("model"), index_name="model"))
    t.append("\nTest metrics are from `best_estimator_` at threshold 0.5 and are for reporting only.\n")
    t.append(f"**Champion: {champ_name}**, chosen because it has the higher cross-validated ROC AUC "
             f"({tuned[champ_name].best_score_:.4f}), not because of its test score. "
             f"For context, the untuned logistic regression has a CV AUC of {cv_untuned['logistic regression']:.4f}.\n")

    # ---------------------------------------------------------- 6. threshold
    proba_c = champ.predict_proba(Xte)[:, 1]
    rows = []
    for thr in THRESHOLDS:
        pred = (proba_c >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
        m = metrics(yte, proba_c, thr)
        rows.append({"threshold": thr, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "precision": m["precision"],
                     "recall": m["recall"], "f1": m["f1"], "total_cost_inr": FP_COST * fp + FN_COST * fn})
    thr_df = pd.DataFrame(rows).set_index("threshold")
    best_thr = float(thr_df["total_cost_inr"].idxmin())
    t.append("## 6. Decision threshold with a cost\n")
    t.append(f"Cost model: each false positive costs INR {FP_COST} (a proactive check on an order that would not "
             f"have been refunded); each false negative costs INR {FN_COST} (a refund that was not prevented). "
             f"Champion: {champ_name}, test set.\n")
    t.append(md_table(thr_df, index_name="threshold"))
    t.append(f"\n**Cheapest threshold: {best_thr}** (INR {int(thr_df.loc[best_thr, 'total_cost_inr'])}), recorded as "
             "`RISK_THRESHOLD` in `src/predict.py`. **Limitation:** this threshold is chosen by looking at the "
             "test set (an allowed exception in the brief), so its cost figure is slightly optimistic; with a "
             "false negative eight times as costly as a false positive, the break-even probability for "
             f"well-calibrated scores is {FP_COST}/({FP_COST}+{FN_COST}) = {FP_COST / (FP_COST + FN_COST):.3f}, "
             "below every threshold in the table, which is why the lowest threshold wins when it does.\n")
    from src import predict
    if abs(predict.RISK_THRESHOLD - best_thr) > 1e-12:
        print(f"!! UPDATE src/predict.py: RISK_THRESHOLD should be {best_thr} (is {predict.RISK_THRESHOLD})")

    # ------------------------------------------------ 7. regularisation etc.
    C = 0.1
    l2 = make_pipeline(StandardScaler(), LogisticRegression(l1_ratio=0.0, C=C, solver="lbfgs", max_iter=5000)).fit(Xtr, ytr)
    l1 = make_pipeline(StandardScaler(), LogisticRegression(l1_ratio=1.0, C=C, solver="liblinear", max_iter=5000)).fit(Xtr, ytr)
    c2, c1 = l2[-1].coef_.ravel(), l1[-1].coef_.ravel()
    removed = [f for f, c in zip(FEATURES, c1) if c == 0.0]
    t.append("## 7. Regularisation and interpretation\n")
    t.append(f"### L1 versus L2 logistic regression (C = {C} for both)\n")
    t.append("L2 (`l1_ratio=0`) uses the default `lbfgs` solver; L1 (`l1_ratio=1`) uses `liblinear` because `lbfgs` "
             "does not support L1 and raises an error. (In scikit-learn 1.9 `l1_ratio` replaces the deprecated "
             "`penalty` argument.)\n")
    cmp = pd.DataFrame({"penalty": ["L2", "L1"], "solver": ["lbfgs", "liblinear"],
                        "coefficients": [len(c2), len(c1)], "exactly zero": [int((c2 == 0).sum()), int((c1 == 0).sum())],
                        "test ROC AUC": [roc_auc_score(yte, l2.predict_proba(Xte)[:, 1]),
                                         roc_auc_score(yte, l1.predict_proba(Xte)[:, 1])]}).set_index("penalty")
    t.append(md_table(cmp, index_name="penalty"))
    t.append(f"\nL1 removes {len(removed)} feature(s): {', '.join('`' + f + '`' for f in removed) or 'none'}.\n")

    imp = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=False)
    top10 = imp.head(10)
    t.append("### Random forest: out-of-bag score and feature importance\n")
    t.append(f"Out-of-bag score (accuracy) of the untuned random forest: **{rf.oob_score_:.4f}**; of the tuned "
             f"random forest: **{gs.best_estimator_.oob_score_:.4f}**. (OOB accuracy is close to the "
             f"always-no-refund accuracy of {acc0:.4f}, which again shows accuracy is not informative here.)\n")
    t.append("Top ten features by impurity importance (untuned random forest):\n")
    t.append(md_table(top10.rename("importance").to_frame(), index_name="feature"))
    pi = permutation_importance(rf, Xte, yte, scoring="roc_auc", n_repeats=20, random_state=RS, n_jobs=1)
    pi_df = pd.DataFrame({"impurity_importance": top10.values,
                          "permutation_auc_drop_mean": [pi.importances_mean[FEATURES.index(f)] for f in top10.index],
                          "permutation_auc_drop_std": [pi.importances_std[FEATURES.index(f)] for f in top10.index]},
                         index=top10.index)
    pi_df["real_signal"] = np.where(pi_df.permutation_auc_drop_mean > pi_df.permutation_auc_drop_std, "yes", "no")
    t.append("\nPermutation importance on the test set (`scoring=\"roc_auc\"`, 20 repeats; for reporting only). "
             "A feature is read as carrying real signal when its mean AUC drop is larger than its standard deviation over the repeats; a drop at or below zero, or inside one standard deviation, is indistinguishable from noise. With only 85 positive test orders these estimates are noisy.\n")
    t.append(md_table(pi_df, index_name="feature"))
    noise = [f for f in pi_df.index if pi_df.loc[f, "real_signal"] == "no"]
    t.append("\nFeatures among the ten that carry no real signal: "
             + (", ".join("`" + f + "`" for f in noise) if noise else "none") + ".\n")
    top3 = list(top10.index[:3])
    sig = [f for f in pi_df.index if f not in noise]
    t.append("### Do the top features make business sense?\n")
    t.append(f"The three most important features by impurity ({', '.join('`' + f + '`' for f in top3)}) are "
             "delay measures, which makes business sense: a late order is the most common reason to ask for a "
             "refund (it is also the strongest correlation in `docs/eda_findings.md`), and `restaurant_rating` "
             "is the next plausible driver. Permutation importance keeps real signal for "
             + (", ".join("`" + f + "`" for f in sig) if sig else "none of them")
             + "; the remaining top-ten features (order value, distance, tenure and similar) rank high by "
             "impurity because a deep forest splits on continuous columns to memorise noise (training AUC 1.0), "
             "not because they predict refunds on unseen orders. `actual_delivery_min`, `delay_min` and "
             "`delay_ratio` share information, so shuffling one is partly covered by the others and each "
             "looks weaker under permutation than the group really is.\n")

    # ------------------------------------------------------------ 8. fairness
    te = df.loc[Xte.index]
    pred_c = (proba_c >= best_thr).astype(int)
    rows = []
    for g in ["Metro", "Tier-2"]:
        msk = (te["city_tier"] == g).to_numpy()
        yt, yp = yte.to_numpy()[msk], pred_c[msk]
        rows.append({"group": g, "test orders": int(msk.sum()), "actual refunds": int(yt.sum()),
                     "share predicted risky": yp.mean(), "recall": recall_score(yt, yp),
                     "precision": precision_score(yt, yp, zero_division=0)})
    fair = pd.DataFrame(rows).set_index("group")
    gaps = {c: abs(fair.loc["Metro", c] - fair.loc["Tier-2", c]) for c in ["share predicted risky", "recall", "precision"]}
    t.append("## 8. Fairness check (city tier)\n")
    t.append(f"Champion at `RISK_THRESHOLD` = {best_thr}, test set.\n")
    t.append(md_table(fair, index_name="group"))
    t.append("\n| measure | absolute gap | acceptable? |\n|---|---|---|")
    for c, lab in [("share predicted risky", "demographic parity (share flagged)"), ("recall", "equalized odds: recall"),
                   ("precision", "equalized odds: precision")]:
        ok = "yes (<= 0.10)" if gaps[c] <= 0.10 else "no (> 0.10)"
        t.append(f"| {lab} | {gaps[c]:.4f} | {ok} |")
    t.append("")
    t.append("The 0.10 cut-off is my own rule of thumb for an indicative check. **Gaps are indicative only:** "
             f"Tier-2 has {int(fair.loc['Tier-2', 'test orders'])} test orders and only "
             f"{int(fair.loc['Tier-2', 'actual refunds'])} actual refunds, so a single order moves its recall a lot. "
             "Part of any gap in the flagged share is not bias: Tier-2 orders really are later (the generator adds "
             "7 minutes of delay) and really are refunded more often (13.1 versus 10.1 percent), so a fair model "
             "should flag them more. If a gap were unacceptable, one concrete mitigation to try is a separate "
             "threshold for the under-served group, picked by cross-validation on the training part, or "
             "re-weighting Tier-2 training rows so the model learns them as well as Metro.\n")

    extra_rows = []
    age_band = pd.cut(te["customer_age"], [0, 30, 45, 200], labels=["age <= 30", "age 31-45", "age > 45"]).astype(str)
    for col, series in [("membership_level", te["membership_level"]), ("payment_mode", te["payment_mode"]),
                        ("age band", age_band), ("weather", te["weather"])]:
        for g in sorted(series.unique()):
            msk = (series == g).to_numpy()
            yt, yp = yte.to_numpy()[msk], pred_c[msk]
            extra_rows.append({"attribute": col, "group": g, "test orders": int(msk.sum()),
                               "actual refunds": int(yt.sum()), "share predicted risky": yp.mean(),
                               "recall": recall_score(yt, yp) if yt.sum() else float("nan"),
                               "precision": precision_score(yt, yp, zero_division=0)})
    t.append("### Other groups (informational, same model and threshold)\n")
    t.append("The brief asks for Metro versus Tier-2; the same three measures are shown for the other attributes "
             "in the data so that no group is left unchecked. Groups with few actual refunds are very noisy.\n")
    t.append(md_table(pd.DataFrame(extra_rows), index=False))
    t.append("")

    # ---------------------------------------------------------- 9. versioning
    best_untuned = untuned[best_untuned_name]
    joblib.dump(best_untuned, os.path.join(MODELS, "model_v1.pkl"))
    joblib.dump(champ, os.path.join(MODELS, "model_v2.pkl"))
    v1m = metrics(yte, best_untuned.predict_proba(Xte)[:, 1])
    v2m = metrics(yte, proba_c, best_thr)
    v2m_05 = metrics(yte, proba_c)
    today = datetime.date.today().isoformat()
    reg = ["# Model registry\n",
           "| version | file | training data file | model type | key hyperparameters | test ROC AUC | test F1 | date |",
           "|---|---|---|---|---|---|---|---|",
           f"| v1 | models/model_v1.pkl | data/processed/orders_model.csv (80% train part) | {best_untuned_name} (untuned) | "
           f"{'StandardScaler + LogisticRegression(max_iter=2000)' if best_untuned_name == 'logistic regression' else 'defaults, n_estimators=300'} | "
           f"{v1m['roc_auc']:.4f} | {v1m['f1']:.4f} | {today} |",
           f"| v2 | models/model_v2.pkl | data/processed/orders_model.csv (80% train part) | {champ_name} | "
           f"{tuned[champ_name].best_params_} | {v2m_05['roc_auc']:.4f} | {v2m_05['f1']:.4f} | {today} |",
           "",
           "F1 values are at threshold 0.5 for both versions (the same basis as the tables in "
           "`docs/modelling_report.md`). Served decisions use `RISK_THRESHOLD` "
           f"= {best_thr} (champion F1 there: {v2m['f1']:.4f}). Both files are fitted on the training part only "
           "(80 percent of orders, `random_state=42`).\n"]
    write(os.path.join(MODELS, "model_registry.md"), "\n".join(reg))
    t.append("## 9. Versioning\n")
    t.append(f"- `models/model_v1.pkl`: best untuned baseline by CV AUC = **{best_untuned_name}** "
             f"(CV AUC {cv_untuned[best_untuned_name]:.4f}; test AUC {v1m['roc_auc']:.4f}).")
    t.append(f"- `models/model_v2.pkl`: champion = **{champ_name}** (test AUC {v2m_05['roc_auc']:.4f}).")
    t.append("- `models/model_registry.md` lists both. `src/predict.py` provides `load_model`, `predict_one` and "
             "`predict_batch`.\n")
    text = "\n".join(t)
    write(REPORT, text)
    from src.summary import record
    record("part_b", {"champion": champ_name, "baseline": best_untuned_name,
                      "cv_auc_champion": float(tuned[champ_name].best_score_),
                      "cv_auc_baseline": float(cv_untuned[best_untuned_name]),
                      "test_at_0.5": {k: float(v) for k, v in v2m_05.items()},
                      "test_at_threshold": {k: float(v) for k, v in v2m.items()}, "threshold": best_thr,
                      "cost_at_threshold_inr": int(thr_df.loc[best_thr, "total_cost_inr"]),
                      "baseline_test": {k: float(v) for k, v in v1m.items()},
                      "fairness": {g: {c: float(fair.loc[g, c]) for c in fair.columns} for g in fair.index},
                      "fairness_gaps": {k: float(v) for k, v in gaps.items()}})
    print(text)


if __name__ == "__main__":
    main()
