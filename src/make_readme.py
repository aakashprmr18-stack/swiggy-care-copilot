"""Write README.md. All numbers in the results table and the model card are read from
data/processed/results_summary.json, which the report scripts fill when they run.

Run (last):  python -m src.make_readme
"""
import os
import platform
from importlib import metadata

from src.data import ROOT
from src.mdutil import write
from src.summary import load

PKGS = ["numpy", "pandas", "scikit-learn", "xgboost", "joblib", "torch", "sentence-transformers", "nltk",
        "simplemma", "fastapi", "uvicorn", "pydantic", "httpx"]


def versions():
    out = [f"- Python {platform.python_version()}"]
    for p in PKGS:
        out.append(f"- {p} {metadata.version(p)}")
    return "\n".join(out)


def main():
    r = load()
    missing = [k for k in ["part_b", "part_c", "part_d", "part_e", "part_f"] if k not in r]
    if missing:
        raise SystemExit(f"run the report scripts first, results missing for: {missing}")
    b, c, d, e, f = r["part_b"], r["part_c"], r["part_d"], r["part_e"], r["part_f"]
    h1, h3 = d["hit1"], d["hit3"]
    fair, gaps = b["fairness"], b["fairness_gaps"]
    thr = b["threshold"]
    t05, tth = b["test_at_0.5"], b["test_at_threshold"]
    text = f"""# Swiggy Care Copilot

## Overview

A single Python repository that (A) audits, cleans and engineers features for synthetic food-delivery orders,
(B) segments customers and predicts **refund risk**, (C) classifies **care tickets**, (D) answers policy
questions by **retrieval from the policy handbook** (RAG) with a deterministic mock LLM, (E) wraps all of it in a
**tool-using agent with memory**, and (F) serves it through a **FastAPI** service and documents it honestly.
Every later Part imports the code, data and models of the earlier ones.

**All data is synthetic.** It is written by `src/generate_data.py` (fixed seed 2604); it imitates the structure of a
care operation and contains no real customer information. Everything runs free on a laptop CPU: no paid service, no
API key, no secret in the repository. The "LLM" is `mock_llm` in `src/llm.py`. The service runs on localhost only.

Detailed reports: `docs/data_audit.md`, `docs/eda_findings.md`, `docs/modelling_report.md`, `docs/text_report.md`,
`docs/rag_report.md`, `docs/agent_report.md`, `docs/api_log.md`.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

- macOS: run `brew install libomp` before using XGBoost. On an Intel Mac the latest PyTorch is 2.2.2, which needs
  `numpy<2`, `transformers<5` and `sentence-transformers<6`; the generator output is identical either way (the
  pinned versions below are the ones this repository was run with).
- The sentence model `all-MiniLM-L6-v2` is downloaded once from the public Hugging Face hub (free, no key) the
  first time Part C, D or E runs, then cached on disk.

## How to reproduce

Run from the repository root, in this order. Each command regenerates the files named in the comment.

```bash
python src/generate_data.py      # data/raw/orders.csv, tickets.csv, policies.md  (never edited afterwards)
python -m src.report_a           # Part A: data/processed/orders_clean.csv, orders_features.csv, docs/data_audit.md, docs/eda_findings.md
python -m src.segments           # Part B: customer_segments.csv, orders_model.csv, models/segmenter.pkl
python -m src.train              # Part B: models/model_v1.pkl, model_v2.pkl, model_registry.md, docs/modelling_report.md
python -m src.train_text         # Part C: models/ticket_tfidf_v1.pkl, ticket_mlp_v1.pt, docs/text_report.md
python -m src.eval_rag           # Part D: policy chunk stores, docs/rag_report.md
python -m src.eval_agent         # Part E: docs/agent_report.md
python -m src.api_log            # Part F: starts the server itself, writes docs/api_log.md
python -m src.make_readme        # rewrites this README from the recorded results
```

Start the API by hand: `python -m uvicorn app:app --host 127.0.0.1 --port 8000` (then open
`http://127.0.0.1:8000/docs`).

## Repository layout

```
README.md, requirements.txt
app.py                          Part F  FastAPI service (/health, /predict-risk, /triage, /ask)
data/raw/                       orders.csv, tickets.csv, policies.md (exactly what the generator writes)
data/processed/                 cleaned and feature tables, segments, chunk stores, embeddings cache, results_summary.json
notebooks/                      optional exploration (not graded)
src/generate_data.py            the given generator, unchanged
src/data.py, features.py        Part A  read / audit / clean; feature engineering
src/segments.py, train.py       Part B  K-Means segments; split, models, tuning, threshold, fairness, versioning
src/predict.py                  Parts B and F  load_model, predict_one, predict_batch, RISK_THRESHOLD
src/text.py, train_text.py      Part C  text cleaning, TF-IDF, embeddings, classify_ticket; training and report
src/rag.py, llm.py              Part D  chunking, cosine_sim, store, retrieve; build_prompt, mock_llm, answer
src/tools.py, memory.py, agent.py   Part E  four tools, Memory, run_agent
src/report_a.py, eval_rag.py, eval_agent.py, api_log.py, make_readme.py, mdutil.py, summary.py   report generators
models/                         model_v1.pkl, model_v2.pkl, segmenter.pkl, ticket_tfidf_v1.pkl, ticket_mlp_v1.pt, model_registry.md
prompts/system_prompt.md        Part D  static part of the prompt
docs/                           the seven written reports
```

## Versions used

{versions()}

The reference run in the brief used NumPy 2.5.5 and pandas 3.1.1; with the versions above the generator produced the
same counts (4,080 order rows, 80 duplicates, 169 and 195 missing cells, 427 refunds among 4,000 unique orders).

## Results summary

All values are copied from the reports (they are test-set values unless marked CV).

| Part | Item | Result |
|---|---|---|
| B | Champion (chosen by CV ROC AUC) | {b['champion']}, CV ROC AUC {b['cv_auc_champion']:.4f} |
| B | Champion test ROC AUC | {t05['roc_auc']:.4f} |
| B | Champion at threshold 0.5: precision / recall / F1 | {t05['precision']:.4f} / {t05['recall']:.4f} / {t05['f1']:.4f} |
| B | Champion at RISK_THRESHOLD {thr}: precision / recall / F1 | {tth['precision']:.4f} / {tth['recall']:.4f} / {tth['f1']:.4f} |
| B | Cheapest threshold and its test cost | {thr} and INR {b['cost_at_threshold_inr']} |
| B | Untuned baseline v1 ({b['baseline']}) test ROC AUC | {b['baseline_test']['roc_auc']:.4f} |
| C | TF-IDF + logistic regression, macro-F1 | {c['tfidf_macro_f1']:.4f} |
| C | MiniLM embeddings + PyTorch MLP, macro-F1 | {c['mlp_macro_f1']:.4f} |
| C | Classifier chosen for routing | {c['chosen']} |
| D | Section chunks: hit@1 / hit@3 | {h1['section']}/12 ({100 * h1['section'] / 12:.1f}%) / {h3['section']}/12 ({100 * h3['section'] / 12:.1f}%) |
| D | Fixed-size chunks: hit@1 / hit@3 | {h1['fixed']}/12 ({100 * h1['fixed'] / 12:.1f}%) / {h3['fixed']}/12 ({100 * h3['fixed'] / 12:.1f}%) |
| D | Keyword baseline: hit@1 / hit@3 | {h1['keyword']}/12 ({100 * h1['keyword'] / 12:.1f}%) / {h3['keyword']}/12 ({100 * h3['keyword'] / 12:.1f}%) |
| D | Hallucination check (MIN_SCORE {d['min_score']}) | {d['correct_policy']}/12 correct policy, {d['refused_out_of_scope']}/3 out-of-scope refused, {d['wrongly_refused_in_scope']}/12 in-scope wrongly refused |
| E | Agent scenarios matching the expected result | {e['scenarios_matching']}/{e['scenarios_total']} |
| E | 12-turn session checks passed | {e['session_checks_passed']}/{e['session_checks_total']} |
| F | predict_one (average) / predict_batch (per order) | {f['predict_one_ms']:.3f} ms / {f['batch_ms_per_order']:.4f} ms |

## Model card

**Intended use.** Rank orders by the probability that the customer will ask for a refund so care managers can check
the riskiest ones proactively (nightly list or live chat), route incoming tickets to the right queue, and answer
policy questions with the exact policy that applies. It supports care staff; it does not decide refunds.

**Data.** Synthetic (see Overview): 4,000 unique orders from 1,048 customers (Jan to Jun 2026), 900 tickets in six
categories, 12 policies. Real-world behaviour (fraud, festival peaks, new cities) is not represented.

**Metrics.** Refund-risk champion ({b['champion']}): test ROC AUC {t05['roc_auc']:.4f}; at the served threshold
{thr}, precision {tth['precision']:.4f} and recall {tth['recall']:.4f} (about 85 refunds in the 800-order test set).
Ticket classifier: macro-F1 {c['tfidf_macro_f1']:.4f} (TF-IDF) and {c['mlp_macro_f1']:.4f} (MLP). Retrieval: hit@1
{h1['section']}/12 on the labelled policy questions. See `docs/modelling_report.md`, `docs/text_report.md`,
`docs/rag_report.md`.

**Fairness findings (city tier, test set, indicative only).** Share flagged risky: Metro
{fair['Metro']['share predicted risky']:.3f} versus Tier-2 {fair['Tier-2']['share predicted risky']:.3f} (gap
{gaps['share predicted risky']:.3f}); recall {fair['Metro']['recall']:.3f} versus {fair['Tier-2']['recall']:.3f}
(gap {gaps['recall']:.3f}); precision {fair['Metro']['precision']:.3f} versus {fair['Tier-2']['precision']:.3f} (gap
{gaps['precision']:.3f}). Tier-2 has only {int(fair['Tier-2']['actual refunds'])} actual refunds in the test set, so
these gaps are noisy. Tier-2 orders really are later and refunded more often, so part of the flagged-share gap is
expected. Details and the other groups: `docs/modelling_report.md` section 8.

**Known limitations.**
- The data is synthetic and was generated from a simple formula; real performance will differ.
- The refund model has modest discrimination (ROC AUC about {t05['roc_auc']:.2f}); at the served threshold many
  flags are false alarms and many refunds are missed.
- The threshold and the routing classifier were chosen on the test set (allowed exceptions); `MIN_SCORE` was chosen
  on the same 15 evaluation questions. Re-check all three on fresh data.
- The segmentation and cleaning statistics use all rows (a known simplification).
- Tickets are templated, so the ticket accuracy is optimistic. The mock LLM only repeats the top chunk; it cannot
  combine several policies.
- Fairness was checked on city tier (required) and on a few other attributes, with small samples.

**Human-oversight rule.** The system never rejects, refuses or pays anything automatically. A person must review
(1) every order flagged high risk before any rejection or refusal of a refund (policy P12), (2) every ticket the
classifier labels with confidence below 0.60, and (3) every refund or compensation above the policy amounts or
outside a policy. The agent's answers are drafts for care staff or customer-facing text limited to the policy
handbook.

## Monitoring and retraining

| Signal | Baseline in this project | Trigger that starts retraining or a review |
|---|---|---|
| Refund rate | 10.675 percent of orders | the 4-week rolling rate is outside 10.675 percent plus or minus 2 percentage points for 2 consecutive weeks |
| Delivery-delay distribution | share of orders at least 30 minutes late and the mean delay from `docs/eda_findings.md` | the share of orders at least 30 minutes late moves by more than 5 percentage points, or the Population Stability Index of `delay_min` exceeds 0.2 |
| Ticket category mix | 1/6 per category | any category share moves by more than 10 percentage points from its baseline, or more than 20 percent of tickets get a classifier confidence below 0.60 |
| Model quality on labelled recent orders | ROC AUC {t05['roc_auc']:.2f} (test) | ROC AUC of the last 30 days of labelled orders falls below 0.70, or the cost per order at the threshold rises by more than 20 percent |
| Policy handbook | the 12 policies now in `data/raw/policies.md` | any change to the file: rebuild the chunk store and re-run `src/eval_rag.py` (no model retraining needed) |

## Versioning

- **Under Git:** the code (`src/`, `app.py`), prompts, documentation, `requirements.txt`, the model registry and
  the small policy handbook. They are text, diff well and review well.
- **Under a data-and-model version control system such as DVC:** the data tables (`data/raw`, `data/processed`),
  embeddings caches and stores, and the model binaries (`models/*.pkl`, `*.pt`). They are large or binary, change
  with every retraining and do not diff. (In this assignment they are committed to Git because the brief requires
  everything in one repository; they are small.)
- **Why code alone cannot reproduce a model:** a trained model is a function of the exact data rows, the split, the
  random seed, the library versions and the hyper-parameter search that produced it. The same code on next month's
  data (different rows and labels) gives a different model, and an unrecorded data version means nobody can say what
  a deployed model was trained on. `models/model_registry.md` therefore records the training file, parameters and
  metrics of each version, and DVC would add the data hash.

## Responsible AI checklist

| # | Item | Status | Where / why |
|---|---|---|---|
| 1 | Data representativeness | **not met** | The data is synthetic, so it cannot be shown to represent real customers; group sizes are reported (Tier-2 is about 20 percent of orders) in `docs/eda_findings.md` and `docs/modelling_report.md` section 8. |
| 2 | Missing data and outliers handled | **met** | `docs/data_audit.md`: duplicates removed, missing values filled with justified medians, outliers flagged not deleted. |
| 3 | Bias evaluated on all groups | **met (indicative)** | `docs/modelling_report.md` section 8: Metro versus Tier-2 plus membership, payment mode, age band and weather; small groups are noisy. |
| 4 | Stability under cross-validation | **met** | `docs/modelling_report.md` sections 4 and 5: 5-fold stratified CV mean and standard deviation of ROC AUC for every model. |
| 5 | Explainability | **met** | Impurity and permutation importance and L1 coefficients (`docs/modelling_report.md` section 7); the agent shows its thought, tool calls and cited policy (`docs/agent_report.md`). |
| 6 | Privacy | **met (for synthetic data)** | No real personal data and no secrets in the repository; customer IDs are synthetic. Real deployment would need masking of ticket text and access control. |
| 7 | Human oversight for high-risk decisions | **met** | The Model card rule above and policy P12; nothing is rejected or paid automatically. |
| 8 | Continuous monitoring | **not met** | The signals and triggers are specified above, but no monitoring job or dashboard is implemented. |
"""
    write(os.path.join(ROOT, "README.md"), text)
    print("wrote README.md")


if __name__ == "__main__":
    main()
