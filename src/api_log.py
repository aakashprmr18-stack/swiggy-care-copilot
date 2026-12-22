"""Part F: start the API locally, record real requests/responses and timings, write docs/api_log.md.

Run:  python -m src.api_log
"""
import json
import os
import subprocess
import sys
import time

import httpx
import numpy as np
import pandas as pd

from src.data import CLEAN_ORDERS, ROOT
from src.mdutil import md_table, write
from src.predict import RISK_THRESHOLD, predict_batch, predict_one

REPORT = os.path.join(ROOT, "docs", "api_log.md")
START_CMD = "python -m uvicorn app:app --host 127.0.0.1 --port 8000"
BASE = "http://127.0.0.1:8000"
BATCH_OUT = os.path.join(ROOT, "data", "processed", "batch_predictions.csv")
DROP = ["refund_requested", "is_high_value_order"]


def order_payload(order_id):
    df = pd.read_csv(CLEAN_ORDERS).set_index("order_id", drop=False)
    row = df.loc[order_id].drop(labels=DROP)
    return {k: (v.item() if hasattr(v, "item") else v) for k, v in row.to_dict().items()}


def call(client, method, path, payload=None):
    t0 = time.perf_counter()
    r = client.get(BASE + path) if method == "GET" else client.post(BASE + path, json=payload)
    ms = (time.perf_counter() - t0) * 1000
    return r.status_code, r.json(), ms


def block(payload, status, resp, ms, title):
    return (f"#### {title}\n\nRequest:\n```json\n{json.dumps(payload, indent=2)}\n```\n"
            f"Response (HTTP {status}, **{ms:.1f} ms**):\n```json\n{json.dumps(resp, indent=2)}\n```\n")


def main():
    proc = subprocess.Popen(START_CMD.split(), cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    t = ["# API request log (Part F)\n",
         "Produced by `src/api_log.py`: it starts the real server with the command below, sends the requests with "
         "`httpx`, and records the status, the JSON and the wall-clock time of each call in milliseconds "
         "(client side, on localhost, after the app's start-up warm-up).\n",
         "Start command (from the repository root):\n", f"```bash\n{START_CMD}\n```\n"]
    try:
        with httpx.Client(timeout=60) as client:
            for _ in range(120):
                try:
                    if client.get(BASE + "/health").status_code == 200:
                        break
                except httpx.HTTPError:
                    time.sleep(1)
            s, resp, ms = call(client, "GET", "/health")
            t.append("## GET /health\n")
            t.append(f"```json\n{json.dumps(resp, indent=2)}\n```\nHTTP {s}, {ms:.1f} ms.\n")

            # ----------------------------------------------------------- predict-risk
            t.append("## POST /predict-risk\n")
            timings = []
            for i, oid in enumerate(["ORD000266", "ORD000002"], 1):
                p = order_payload(oid)
                s, resp, ms = call(client, "POST", "/predict-risk", p)
                timings.append(("/predict-risk", f"valid ({oid})", s, ms))
                t.append(block(p, s, resp, ms, f"{i}. Valid order {oid}"))
            bad = order_payload("ORD000266")
            bad["city_tier"], bad["restaurant_rating"] = "Village", 9
            s, resp, ms = call(client, "POST", "/predict-risk", bad)
            timings.append(("/predict-risk", "invalid (rejected)", s, ms))
            t.append(block(bad, s, resp, ms, "3. Invalid request (unknown city_tier, rating 9): rejected"))
            p = order_payload("ORD000047")
            s, resp, ms = call(client, "POST", "/predict-risk", p)
            timings.append(("/predict-risk", "valid (ORD000047)", s, ms))
            t.append(block(p, s, resp, ms, "4. Valid order ORD000047"))

            # ----------------------------------------------------------------- triage
            t.append("## POST /triage\n")
            for i, (title, p) in enumerate([("Late delivery", {"text": "my order has not arrived and it is late"}),
                                            ("Payment failure", {"text": "money got debited but the order was not confirmed"}),
                                            ("Invalid request (blank text): rejected", {"text": "   "}),
                                            ("Food quality", {"text": "The biryani was cold and soggy!!!"})], 1):
                s, resp, ms = call(client, "POST", "/triage", p)
                timings.append(("/triage", title, s, ms))
                t.append(block(p, s, resp, ms, f"{i}. {title}"))

            # -------------------------------------------------------------------- ask
            t.append("## POST /ask\n")
            t.append("The first three calls use the same `session_id`, so the server keeps one `Memory` for them "
                     "(turn 3 has no order ID and relies on the remembered one).\n")
            for i, (title, p) in enumerate([
                    ("Turn 1 (introduction)", {"message": "Hi, I am Aarav from Pune.", "session_id": "demo-1"}),
                    ("Turn 2 (late order)", {"message": "My order ORD000266 was very late.", "session_id": "demo-1"}),
                    ("Turn 3 (no order ID, remembered order)", {"message": "Will I get any compensation for it?",
                                                                 "session_id": "demo-1"}),
                    ("Invalid request (missing session_id): rejected", {"message": "How long does a card refund take?"}),
                    ("New session, policy question", {"message": "How long does a card refund take?", "session_id": "demo-2"})], 1):
                s, resp, ms = call(client, "POST", "/ask", p)
                timings.append(("/ask", title, s, ms))
                t.append(block(p, s, resp, ms, f"{i}. {title}"))
            t.append("## Response-time summary of the POST calls above\n")
            t.append(md_table(pd.DataFrame(timings, columns=["endpoint", "call", "HTTP status", "time ms"]), index=False, digits=1))
            t.append("")
    finally:
        proc.terminate()
        proc.wait(timeout=20)

    # --------------------------------------------------- batch versus real time
    df = pd.read_csv(CLEAN_ORDERS)
    rng = np.random.default_rng(42)
    pick = rng.choice(len(df), 100, replace=False)
    recs = [df.iloc[i].drop(labels=DROP).to_dict() for i in pick]
    predict_one(recs[0])                                  # warm-up (model already cached by import path)
    t0 = time.perf_counter()
    for r in recs:
        predict_one(r)
    one_total = time.perf_counter() - t0
    t0 = time.perf_counter()
    out = predict_batch(CLEAN_ORDERS, BATCH_OUT)
    batch_total = time.perf_counter() - t0
    idx20 = rng.choice(len(df), 20, replace=False)
    d20 = max(abs(predict_one(df.iloc[i].drop(labels=DROP).to_dict()) - out["risk_probability"].iloc[i]) for i in idx20)
    reread = pd.read_csv(BATCH_OUT)["risk_probability"].to_numpy()
    d_csv = float(np.max(np.abs(reread - out["risk_probability"].to_numpy())))
    t.append("## Batch versus real-time prediction (`src/predict.py`)\n")
    t.append(md_table(pd.DataFrame({
        "calls": [100, 1],
        "orders scored": [100, len(df)],
        "total time (s)": [one_total, batch_total],
        "time per order (ms)": [1000 * one_total / 100, 1000 * batch_total / len(df)]},
        index=["predict_one (100 separate calls)", f"predict_batch (one call, {len(df)} orders, incl. CSV read and write)"]),
        index_name="mode", digits=4))
    t.append(f"\n- Average time of one `predict_one` call: **{1000 * one_total / 100:.3f} ms**.")
    t.append(f"- Total time of one `predict_batch` call over all {len(df)} orders: **{batch_total:.3f} s** "
             f"({1000 * batch_total / len(df):.4f} ms per order, about {one_total / 100 / (batch_total / len(df)):.0f}x cheaper per order).")
    t.append(f"- Agreement check on 20 random orders: largest |predict_one - predict_batch| = **{d20:.2e}** "
             "(in-memory values, limit 1e-9); largest difference to the re-read CSV = "
             f"{d_csv:.2e} (limit 1e-6). Flagged as high risk at RISK_THRESHOLD {RISK_THRESHOLD}: "
             f"{int(out['risk_flag'].sum())} of {len(out)} orders.\n")
    t.append("### Which mode for which care use case\n")
    t.append("- **Batch**: the nightly list of orders the care managers should check proactively (and weekly "
             "monitoring of the refund rate): thousands of orders, nobody is waiting, and one call is far cheaper per order.")
    t.append("- **Real time** (`predict_one`, `/predict-risk`): a customer in a live chat or an agent opening a ticket "
             "needs the risk of that one order in a fraction of a second, so waiting for a nightly file is not an option.")
    t.append("- Both use the same code path, so a score never depends on the mode. Late-delivery compensation "
             "and policy answers are always real time; reporting and retraining data pulls are batch.\n")
    write(REPORT, "\n".join(t))
    from src.summary import record
    record("part_f", {"predict_one_ms": 1000 * one_total / 100, "batch_total_s": batch_total,
                      "batch_ms_per_order": 1000 * batch_total / len(df), "max_diff_one_vs_batch": float(d20)})
    print("\n".join(t[-25:]))


if __name__ == "__main__":
    main()
