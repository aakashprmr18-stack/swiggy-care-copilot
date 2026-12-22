"""Part E report: rule table, validation cases, 12-turn session, eight scenarios -> docs/agent_report.md.

Run:  python -m src.eval_agent
"""
import json
import os
import re

import pandas as pd

from src.agent import run_agent
from src.data import ROOT
from src.mdutil import md_table, write
from src.memory import MAX_CONTEXT_TOKENS, Memory

REPORT = os.path.join(ROOT, "docs", "agent_report.md")

SESSION = [
    "Hi, I am Aarav from Pune.",
    "My order ORD000266 was very late.",
    "Will I get any compensation for it?",
    "Also what is the refund timeline for UPI?",
    "Can I use two promo codes next time?",
    "How do I change my registered mobile number?",
    "Do Gold members get free delivery?",
    "The app freezes on the cart page.",
    "What is the cancellation fee after the restaurant accepts?",
    "Is Cash on Delivery allowed for a 2500 rupee order?",
    "Remind me which order I complained about and what is my name?",
    "What did I ask earlier about changing my number?",
]
EXPECTED_POLICY = {4: "P02", 5: "P08", 6: "P09", 7: "P11", 8: "P10", 9: "P07", 10: "P06"}

SCENARIOS = [
    ("ORD000266 was delivered so late, what do I get? (promised 30, actual 134 minutes)", (104, 100, "P01")),
    ("Order ORD000047 arrived late (promised 41, actual 99)", (58, 50, "P01")),
    ("ORD000009 reached after a long wait (promised 37, actual 67)", (30, 50, "P01")),
    ("ORD000001 was a bit late (promised 31, actual 60)", (29, 0, None)),
    ("ORD000002 was fine, just checking the status (promised 29, actual 37)", (8, 0, None)),
    ("ORD999999 never reached me", "not_found"),
    ("Where is ORD00026?", "malformed"),
    ("How long does a card refund take?", "P02"),
]

RULES = [
    ("R1", "empty or whitespace-only message", "none", "polite refusal"),
    ("R2", "malformed order ID (ORD + digits, not exactly 6)", "none", "polite refusal"),
    ("R3", "well-formed order ID in the message (any class)", "get_order_details, then check_delay_compensation; "
     "predict_refund_risk if delay >= 30 min; search_policy too if the message is a non-lateness question",
     "if get_order_details returns an error: stop, refuse politely (only that one call is made)"),
    ("R4", "no ID, message about lateness or compensation, remembered order ID", "same as R3 on the remembered ID",
     "memory component: key facts (last_order_id)"),
    ("R5", "\"what did I ask / say earlier\" question", "vector-memory recall (k=2)", "answer from the best recalled turn, tagged [MEMORY]"),
    ("R6", "\"my name\", \"which order\", \"remind me\"", "key facts", "answer from name and last order, tagged [MEMORY]"),
    ("R7", "greeting or introduction without a question", "none", "greet using key facts, tagged [MEMORY]"),
    ("R8", "anything else (policy question or complaint)", "search_policy (top 3)",
     "answer from the top chunk if its cosine >= MIN_SCORE, else \"No policy found for this question.\""),
]


def cited(answer):
    m = re.search(r"\[([^\]]+)\]\s*$", answer)
    return m.group(1) if m else ""


def main():
    t = ["# Agent report (Part E)\n",
         "Numbers and transcripts below are produced by `src/eval_agent.py`, which calls `run_agent` from "
         "`src/agent.py`. The LLM is the deterministic `mock_llm` (no network, no key).\n"]

    t.append("## 1. Tools and the agent loop\n")
    t.append("Tools (`src/tools.py`, each a documented function returning a dictionary; a malformed or unknown ID "
             "returns `{\"error\": ...}` instead of raising): `get_order_details`, `check_delay_compensation` "
             "(policy P01), `predict_refund_risk` (`models/model_v2.pkl`, `RISK_THRESHOLD`), `search_policy` "
             "(Part D retrieval, top 3).\n")
    t.append("`run_agent(message, session)` runs four stages. **Perceive**: raw text, order IDs found by regular "
             "expression, class from `classify_ticket`. **Reason**: validate first, then pick tools by the rule "
             "table below and record a Thought. **Act**: call the tools. **Observe**: put tool results and memory "
             "into the Context of `build_prompt` and call `mock_llm`. Every trace entry has the keys `thought`, "
             "`action`, `action_input`, `observation`. The class label only informs the trace; a well-formed order "
             "ID triggers `get_order_details` and `check_delay_compensation` regardless of class.\n")
    t.append("### Rule table (matches `src/agent.py`)\n")
    t.append(md_table(pd.DataFrame(RULES, columns=["rule", "condition", "tools called", "result"]), index=False))
    t.append("")

    # --------------------------------------------------------- validation
    t.append("## 2. Validation behaviour\n")
    for title, msg in [("Malformed order ID", "Where is ORD00026?"), ("Empty / whitespace-only message", "   "),
                       ("Well-formed but unknown order ID", "ORD999999 never reached me")]:
        r = run_agent(msg, Memory())
        t.append(f"### {title}: `{msg!r}`\n")
        t.append(f"- Tools called: **{r['tools_called'] or 'none'}**")
        t.append(f"- Answer: {r['answer']}")
        t.append("- Trace:\n```json\n" + json.dumps(r["trace"], indent=1, default=str) + "\n```\n")

    # -------------------------------------------------------- memory + session
    t.append("## 3. Memory and the scripted 12-turn session\n")
    t.append(f"`src/memory.py` `Memory` has: a **conversation buffer** (every turn as `{{role, text}}`); **key facts** "
             "(name, city, last order ID, read with `.get()` and a default); and **vector memory** (every user turn "
             "embedded with all-MiniLM-L6-v2 and stored with its turn number; `recall(query, k=2)` returns the "
             f"most similar past turns by cosine). `MAX_CONTEXT_TOKENS = {MAX_CONTEXT_TOKENS}` (tokens = "
             "whitespace-separated words): `history_for_prompt()` returns only the most recent turns that fit, "
             "older turns leave the buffer view but stay in vector memory and key facts. The prompt contains the "
             "key facts, the buffer view and the recalled turns.\n")
    s = Memory()
    rows, results = [], []
    for n, msg in enumerate(SESSION, 1):
        r = run_agent(msg, s)
        results.append(r)
        rec = "; ".join(f"turn {x['turn']} ({x['score']:.3f})" for x in r["recalled"]) or "none"
        rows.append({"turn": n, "user": msg, "answer": r["answer"], "tools called": ", ".join(r["tools_called"]) or "none",
                     "buffer tokens": r["buffer_tokens"],
                     "older turns dropped": f"yes ({r['dropped_turns']} entries)" if r["dropped_turns"] else "no",
                     "recalled turns (top 2)": rec, "memory component": "; ".join(r["memory_used"]) or "none"})
    t.append(md_table(pd.DataFrame(rows), index=False))
    t.append("")
    t.append("Final key facts: `" + json.dumps(s.facts) + "`\n")
    checks = []
    checks.append(("buffer view never above 150 tokens", all(r["buffer_tokens"] <= MAX_CONTEXT_TOKENS for r in results)))
    checks.append(("older turns already dropped by turn 11", results[10]["dropped_turns"] > 0))
    a3 = results[2]["answer"]
    checks.append(("turn 3 (no order ID) states delay 104, INR 100 and ORD000266",
                   "104" in a3 and "INR 100" in a3 and "ORD000266" in a3))
    a11 = results[10]["answer"]
    checks.append(("turn 11 names ORD000266 and Aarav from key facts", "ORD000266" in a11 and "Aarav" in a11
                   and any("key_facts" in m for m in results[10]["memory_used"])))
    a12 = results[11]["answer"]
    checks.append(("turn 12 refers to the mobile-number question of turn 6 via vector memory",
                   "turn 6" in a12 and "registered mobile number" in a12
                   and any("vector_memory: turn 6" in m for m in results[11]["memory_used"])))
    for n, pid in EXPECTED_POLICY.items():
        checks.append((f"turn {n} cites {pid}", cited(results[n - 1]["answer"]) == pid))
    t.append(md_table(pd.DataFrame([{"check": c, "result": "PASS" if ok else "FAIL"} for c, ok in checks]), index=False))
    t.append("")
    t.append("Which memory component supplied what: turn 3 used the **key facts** (`last_order_id`, remembered from "
             "turn 2); turn 11 used the **key facts** (name from turn 1, order from turn 2) after the older turns had "
             f"been dropped from the buffer view; turn 12 used **vector memory** "
             f"(recalled turn {results[11]['recalled'][0]['turn']}, cosine {results[11]['recalled'][0]['score']:.3f}).\n")

    # ------------------------------------------------------------ scenarios
    t.append("## 4. Scenario evaluation (fresh session each)\n")
    rows = []
    for n, (msg, exp) in enumerate(SCENARIOS, 1):
        r = run_agent(msg, Memory())
        tools = r["tools_called"]
        comp = next((x["observation"] for x in r["trace"] if x["action"] == "check_delay_compensation"), None)
        if isinstance(exp, tuple):
            delay, inr, pid = exp
            ok = bool(comp) and comp["delay_min"] == delay and comp["compensation_inr"] == inr
            expected = f"delay {delay}, INR {inr}" + (f", policy {pid}" if pid else "")
            shown = f"delay {comp['delay_min']}, INR {comp['compensation_inr']}" if comp else "-"
        elif exp == "not_found":
            ok = tools == ["get_order_details"] and "could not find" in r["answer"]
            expected = "only get_order_details called (not-found error), then polite refusal"
            shown = "not found"
        elif exp == "malformed":
            ok = tools == [] and "does not look right" in r["answer"]
            expected = "malformed ID rejected, no tool called"
            shown = "rejected"
        else:
            ok = tools == ["search_policy"] and cited(r["answer"]) == exp
            expected = f"no order ID, search_policy used, policy {exp} cited"
            shown = f"cited {cited(r['answer'])}"
        rows.append({"#": n, "message": msg, "tools called": ", ".join(tools) or "none", "result": shown,
                     "expected": expected, "matches": "yes" if ok else "NO"})
    t.append(md_table(pd.DataFrame(rows), index=False))
    t.append("")

    # --------------------------------------------------- single vs several
    t.append("## 5. Single agent or several?\n")
    t.append("1. I built **one agent** because the whole job is one short loop: classify, validate, call at most four "
             "cheap tools, answer.")
    t.append("2. All tools share the same state (the order ID, the key facts, the buffer), so one agent passes nothing "
             "between components and cannot lose context in a hand-off.")
    t.append("3. The rule table is small enough to read, test and explain, which matters for a care workflow that a "
             "human may audit.")
    t.append("4. I would split it into several agents when the work becomes broad or long: for example when each "
             "specialism (payments, food quality, account security) has its own tools, policies and owners.")
    t.append("5. I would also split it when parts must run in parallel or at different speeds, or when a failure in "
             "one part should not stop the others.")
    t.append("6. A possible split: a **triage agent** (reads the message, returns category, order ID and urgency), a "
             "**resolution agent** per category (calls the order, policy and risk tools and drafts the answer), and "
             "a **review agent** (checks the draft against policy and escalates high-risk orders to a human, as "
             "policy P12 requires).")
    t.append("7. Handed from one to the next: the message, the order ID, the category with its confidence, the key "
             "facts, the tool results and the draft answer with its policy citation.")
    t.append("8. The price of splitting is more hand-offs, more latency and more places for context to be lost, so "
             "it is only worth it when a single prompt and rule table stop being manageable.\n")
    write(REPORT, "\n".join(t))
    from src.summary import record
    record("part_e", {"scenarios_matching": sum(r["matches"] == "yes" for r in rows), "scenarios_total": len(rows),
                      "session_checks_passed": sum(ok for _, ok in checks), "session_checks_total": len(checks)})
    print("\n".join(t))
    print("\nCHECKS:", [(c, ok) for c, ok in checks if not ok] or "all passed")


if __name__ == "__main__":
    main()
