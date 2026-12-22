# Swiggy Care Copilot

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
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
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

- Python 3.13.18
- numpy 2.5.3
- pandas 3.0.5
- scikit-learn 1.9.1
- xgboost 3.5.0
- joblib 1.6.0
- torch 2.16.0
- sentence-transformers 6.3.0
- nltk 3.10.4
- simplemma 2.0.0
- fastapi 0.168.4
- uvicorn 0.54.0
- pydantic 2.13.5
- httpx 0.29.0

The reference run in the brief used NumPy 2.5.5 and pandas 3.1.1; with the versions above the generator produced the
same counts (4,080 order rows, 80 duplicates, 169 and 195 missing cells, 427 refunds among 4,000 unique orders).

## Results summary

All values are copied from the reports (they are test-set values unless marked CV).

| Part | Item | Result |
|---|---|---|
| B | Champion (chosen by CV ROC AUC) | XGBoost (tuned), CV ROC AUC 0.7740 |
| B | Champion test ROC AUC | 0.7958 |
| B | Champion at threshold 0.5: precision / recall / F1 | 1.0000 / 0.1882 / 0.3168 |
| B | Champion at RISK_THRESHOLD 0.2: precision / recall / F1 | 0.4062 / 0.4588 / 0.4309 |
| B | Cheapest threshold and its test cost | 0.2 and INR 6375 |
| B | Untuned baseline v1 (logistic regression) test ROC AUC | 0.7908 |
| C | TF-IDF + logistic regression, macro-F1 | 0.9612 |
| C | MiniLM embeddings + PyTorch MLP, macro-F1 | 0.9779 |
| C | Classifier chosen for routing | mlp |
| D | Section chunks: hit@1 / hit@3 | 10/12 (83.3%) / 11/12 (91.7%) |
| D | Fixed-size chunks: hit@1 / hit@3 | 10/12 (83.3%) / 11/12 (91.7%) |
| D | Keyword baseline: hit@1 / hit@3 | 5/12 (41.7%) / 8/12 (66.7%) |
| D | Hallucination check (MIN_SCORE 0.22) | 10/12 correct policy, 3/3 out-of-scope refused, 0/12 in-scope wrongly refused |
| E | Agent scenarios matching the expected result | 8/8 |
| E | 12-turn session checks passed | 12/12 |
| F | predict_one (average) / predict_batch (per order) | 12.307 ms / 0.0090 ms |

## Model card

**Intended use.** Rank orders by the probability that the customer will ask for a refund so care managers can check
the riskiest ones proactively (nightly list or live chat), route incoming tickets to the right queue, and answer
policy questions with the exact policy that applies. It supports care staff; it does not decide refunds.

**Data.** Synthetic (see Overview): 4,000 unique orders from 1,048 customers (Jan to Jun 2026), 900 tickets in six
categories, 12 policies. Real-world behaviour (fraud, festival peaks, new cities) is not represented.

**Metrics.** Refund-risk champion (XGBoost (tuned)): test ROC AUC 0.7958; at the served threshold
0.2, precision 0.4062 and recall 0.4588 (about 85 refunds in the 800-order test set).
Ticket classifier: macro-F1 0.9612 (TF-IDF) and 0.9779 (MLP). Retrieval: hit@1
10/12 on the labelled policy questions. See `docs/modelling_report.md`, `docs/text_report.md`,
`docs/rag_report.md`.

**Fairness findings (city tier, test set, indicative only).** Share flagged risky: Metro
0.104 versus Tier-2 0.181 (gap
0.077); recall 0.448 versus 0.500
(gap 0.052); precision 0.455 versus 0.300 (gap
0.155). Tier-2 has only 18 actual refunds in the test set, so
these gaps are noisy. Tier-2 orders really are later and refunded more often, so part of the flagged-share gap is
expected. Details and the other groups: `docs/modelling_report.md` section 8.

**Known limitations.**
- The data is synthetic and was generated from a simple formula; real performance will differ.
- The refund model has modest discrimination (ROC AUC about 0.80); at the served threshold many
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
| Model quality on labelled recent orders | ROC AUC 0.80 (test) | ROC AUC of the last 30 days of labelled orders falls below 0.70, or the cost per order at the threshold rises by more than 20 percent |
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
