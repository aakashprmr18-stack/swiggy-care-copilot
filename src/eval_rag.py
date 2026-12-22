"""Part D report: chunking, cosine check, retrieval evaluation, hallucination check -> docs/rag_report.md.

Run:  python -m src.eval_rag
"""
import os
import re

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src import llm
from src.data import ROOT
from src.mdutil import md_table, write
from src.rag import (FIXED_STORE, SECTION_STORE, build_store, chunk_embedding_text, cosine_sim, fixed_chunks,
                     keyword_retrieve, load_store, overlaps, retrieve, section_chunks)
from src.text import STOP_WORDS, clean_text, embed_texts

REPORT = os.path.join(ROOT, "docs", "rag_report.md")
RS = 42

QUESTIONS = [
    ("My food reached after an hour, do I get anything for the wait?", "P01"),
    ("How long until the money is back in my bank account after cancelling?", "P02"),
    ("They forgot to include my raita", "P03"),
    ("The biryani was stone cold and soggy when it arrived", "P04"),
    ("Amount debited from my UPI but the order did not go through", "P05"),
    ("Can I pay by cash for a 3000 rupee order?", "P06"),
    ("I changed my mind right after placing the order, any charge?", "P07"),
    ("Can I use two coupons together?", "P08"),
    ("I got a new SIM and need to update my registered number", "P09"),
    ("The app freezes whenever I open the cart", "P10"),
    ("Do Gold members pay delivery fee on small orders?", "P11"),
    ("Nobody solved my issue for three days, who do I talk to?", "P12"),
]
OUT_OF_SCOPE = ["What is the capital of Australia?", "Recommend a good laptop under 60000 rupees",
                "How do I invest in mutual funds?"]

# Vocabulary gaps (query wording versus policy wording) used when the keyword baseline fails.
GAP = {
    1: "the query says \"after an hour\" and \"wait\", the policy says \"60 minutes or more after the promised ETA\" and \"late delivery\"",
    2: "the query says \"money is back in my bank account\" and \"cancelling\", the policy says \"refunds go back to the original payment method\"",
    3: "the query says \"forgot to include\", the policy says \"missing\" or \"incorrect item\"",
    4: "the query says \"stone cold and soggy\", the policy lists \"cold, stale, spilled or unhygienic\"",
    5: "the query says \"debited\", the policy says \"deducted\" (and \"did not go through\" versus \"not confirmed\")",
    6: "the query says \"cash\" and \"rupee\", the policy says \"Cash on Delivery\" and \"INR\"",
    7: "the query says \"changed my mind\" and \"charge\", the policy says \"cancelled\" and \"cancellation fee\"",
    8: "the query says \"coupons\", the policy says \"promo code\"",
    9: "the query says \"new SIM\" and \"update\", the policy says \"mobile number\" and \"changed\"",
    10: "the query says \"freezes\" and \"cart\", the policy says \"freezing\" (different word form) and \"crashes, blank screens\"",
    11: "the query says \"delivery fee\" and \"small orders\", the policy says \"free delivery\" and \"orders above 199 INR\"",
    12: "the query says \"nobody solved my issue for three days\", the policy says \"ticket unresolved for 48 hours is escalated\"",
}
# Filled in after reading the results: reasons for semantic retrieval misses (question number -> reason).
SEMANTIC_MISS_REASON = {
    1: ("P04 (food complaints, cosine 0.433) outranked P01 (0.362). The question describes the situation in everyday "
        "words (\"food\", \"reached after an hour\", \"wait\"), and P04 also talks about food and \"1 hour\", whereas P01 "
        "states the rule as numbers and jargon (\"30 minutes or more after the promised ETA\", \"credit\"). The correct "
        "policy is still second, so hit@3 is correct."),
    12: ("P03 (0.320) and P10 (0.298) outranked P12, which is not in the top three. P12 is short and abstract "
         "(\"unresolved for 48 hours\", \"senior care executive\"), while the question says \"nobody solved my issue for "
         "three days, who do I talk to\"; matching \"three days\" to \"48 hours\" and \"who do I talk to\" to "
         "\"escalated to a senior executive\" needs reasoning that a small embedding model does not do, so it matched "
         "the generic complaint wording of other policies."),
}


def mid_word_examples(chunks, n=3):
    out = []
    for c in chunks:
        t = c["text"]
        starts_mid = c["start"] > 0 and t[0].isalnum() and load_text()[c["start"] - 1].isalnum()
        ends_mid = c["end"] < len(load_text()) and t[-1].isalnum() and load_text()[c["end"]].isalnum()
        if starts_mid or ends_mid:
            out.append((c, "starts" if starts_mid else "ends"))
        if len(out) == n:
            break
    return out


_TEXT = None


def load_text():
    global _TEXT
    if _TEXT is None:
        from src.rag import load_policies
        _TEXT = load_policies()
    return _TEXT


def main():
    sec, fix = section_chunks(), fixed_chunks()
    sec_by_id = {c["id"]: c for c in sec}
    t = ["# RAG report (Part D)\n",
         "Numbers come from `src/eval_rag.py`, which runs the code in `src/rag.py` and `src/llm.py` against "
         "`data/raw/policies.md`. Embeddings: `all-MiniLM-L6-v2` (free, local).\n"]

    # ------------------------------------------------------------ 1 chunking
    t.append("## 1. Chunking\n")
    t.append(f"- Section chunker: **{len(sec)} chunks**, one per policy, each carrying its policy ID "
             f"({sec[0]['id']} to {sec[-1]['id']}).")
    t.append(f"- Fixed-size chunker (200 characters over the {len(load_text())}-character handbook): "
             f"**{len(fix)} chunks**.\n")
    t.append("Three fixed-size chunks that start or end in the middle of a word:\n")
    for c, how in mid_word_examples(fix):
        t.append(f"- `{c['id']}` {how} mid-word: `{c['text']!r}`")
    t.append("\nA chunk that starts or ends inside a word or sentence loses its meaning on its own: the first words "
             "are a fragment with no subject (\"aced.\" instead of \"... replaced.\"), a phrase is cut in two "
             "(\"original paym\" in F01 and \"ent method\" in F02), and two policies can share one chunk, so the "
             "embedding is a blend of unrelated rules.\n")

    # ----------------------------------------------------- 2 embeddings, cosine
    sec_vecs = build_store(sec, SECTION_STORE)
    fix_vecs = build_store(fix, FIXED_STORE)
    assert sec_vecs.shape[1] == 384 and fix_vecs.shape[1] == 384
    allv = np.vstack([sec_vecs, fix_vecs])
    rng = np.random.default_rng(RS)
    pairs = [(rng.integers(len(allv)), rng.integers(len(allv))) for _ in range(30)]
    diffs = [abs(cosine_sim(allv[i], allv[j]) - float(cosine_similarity(allv[i:i + 1], allv[j:j + 1])[0, 0]))
             for i, j in pairs]
    assert max(diffs) < 1e-6
    t.append("## 2. Embeddings and cosine similarity\n")
    t.append(f"Section embeddings: shape {sec_vecs.shape}; fixed-size embeddings: shape {fix_vecs.shape} (384 columns, asserted in code). "
             "`cosine_sim(a, b)` is written by hand as dot(a, b) / (|a| |b|).\n")
    t.append(f"Check against `sklearn.metrics.pairwise.cosine_similarity` on {len(pairs)} random vector pairs: "
             f"**largest absolute difference = {max(diffs):.3e}** (limit 1e-6).\n")

    # -------------------------------------------------------- 3 store
    t.append("## 3. Store and retrieve\n")
    t.append(f"`data/processed/policy_chunks_section.jsonl` ({len(sec)} lines) and "
             f"`data/processed/policy_chunks_fixed.jsonl` ({len(fix)} lines): one JSON object per line with "
             "`chunk_id`, `title`, `text` (the original text), `start`/`end` (character span) and `vector` "
             "(384 floats). `retrieve(query, k=3, store=...)` embeds the query with the same model, scores every "
             "chunk with `cosine_sim` and returns `chunk_id`, `text`, `score` in descending score order. "
             "No vector-database library is used.\n")
    sec_store, fix_store = load_store(SECTION_STORE), load_store(FIXED_STORE)

    # ---------------------------------------------------- 4 evaluation
    rows, h1 = [], {"section": 0, "fixed": 0, "keyword": 0}
    h3 = dict(h1)
    sec_top1, kw_top1, fix_top1_ok, sec_ok, kw_ok = {}, {}, {}, {}, {}
    scores_in = []
    for n, (q, gold) in enumerate(QUESTIONS, 1):
        rs = retrieve(q, k=3, store=sec_store)
        rf = retrieve(q, k=3, store=fix_store)
        rk = keyword_retrieve(q, sec, k=3)
        gsec = sec_by_id[gold]
        s_ok1, s_ok3 = rs[0]["chunk_id"] == gold, gold in [r["chunk_id"] for r in rs]
        f_ok1 = overlaps(rf[0], gsec)
        f_ok3 = any(overlaps(r, gsec) for r in rf)
        k_ok1, k_ok3 = rk[0]["chunk_id"] == gold, gold in [r["chunk_id"] for r in rk]
        h1["section"] += s_ok1; h3["section"] += s_ok3
        h1["fixed"] += f_ok1; h3["fixed"] += f_ok3
        h1["keyword"] += k_ok1; h3["keyword"] += k_ok3
        sec_ok[n], kw_ok[n] = s_ok1, k_ok1
        scores_in.append(rs[0]["score"])
        fix_pol = "+".join(c["id"] for c in sec if overlaps(rf[0], c))
        rows.append({"#": n, "question": q, "correct": gold,
                     "semantic (section) top-1": f"{rs[0]['chunk_id']} ({rs[0]['score']:.3f}) {'ok' if s_ok1 else 'MISS'}",
                     "semantic (fixed) top-1": f"{rf[0]['id'] if 'id' in rf[0] else rf[0]['chunk_id']} -> {fix_pol} {'ok' if f_ok1 else 'MISS'}",
                     "keyword top-1": f"{rk[0]['chunk_id']} (score {rk[0]['score']:.0f}) {'ok' if k_ok1 else 'MISS'}"})
    pct = lambda v: f"{v}/12 = {100 * v / 12:.1f}%"
    t.append("## 4. Retrieval evaluation (12 labelled in-scope questions)\n")
    t.append("For fixed-size chunks a hit means the chunk's character span overlaps the correct policy section. "
             "The keyword baseline scores each section chunk by the number of distinct query words (lowercased, "
             "stop words removed) that it contains.\n")
    t.append(md_table(pd.DataFrame({"hit@1": [pct(h1['section']), pct(h1['fixed']), pct(h1['keyword'])],
                                    "hit@3": [pct(h3['section']), pct(h3['fixed']), pct(h3['keyword'])]},
                                   index=["semantic, section chunks", "semantic, fixed-size chunks",
                                          "keyword baseline (section chunks)"]), index_name="method"))
    t.append("\nEvery question with the top-1 result of each method:\n")
    t.append(md_table(pd.DataFrame(rows), index=False))
    t.append("")
    t.append("### Where the keyword baseline fails and semantic retrieval succeeds\n")
    gaps = [n for n in range(1, 13) if sec_ok[n] and not kw_ok[n]]
    for n in gaps:
        t.append(f"- Q{n}: vocabulary gap: {GAP[n]}.")
    if not gaps:
        t.append("- none")
    t.append("\n### Where semantic retrieval (section chunks) fails\n")
    misses = [n for n in range(1, 13) if not sec_ok[n]]
    for n in misses:
        t.append(f"- Q{n}: {SEMANTIC_MISS_REASON[n]}")
    if not misses:
        t.append("- none: every question's top-1 section chunk is the correct policy.")
    t.append("")

    # ---------------------------------------------- 5 prompt and mock LLM
    d = llm.answer_details(QUESTIONS[4][0])
    t.append("## 5. Prompt and mock LLM\n")
    t.append("`build_prompt(query, chunks, history)` fills `prompts/system_prompt.md` (sections Goal, Context, "
             "Constraint, Format, Example, then History and Question). `mock_llm(prompt)` is deterministic: it "
             "parses the Context section and answers from the first chunk only, ending with its tag, or returns "
             "exactly `No policy found for this question.` when the context is marked insufficient. Example "
             "(question 5):\n")
    t.append("```text\n" + d["prompt"] + "\n```\n")
    t.append(f"`mock_llm(prompt)` returned: `{d['answer']}`\n")
    t.append(f"Determinism check: calling `mock_llm` twice on the same prompt gives identical output: "
             f"**{llm.mock_llm(d['prompt']) == llm.mock_llm(d['prompt'])}**.\n")

    # ---------------------------------------------- 6 hallucination check
    in_scores = scores_in
    out_scores = [retrieve(q, k=1, store=sec_store)[0]["score"] for q in OUT_OF_SCOPE]
    lo_in, hi_out = min(in_scores), max(out_scores)
    if hi_out < lo_in:
        suggested = round((lo_in + hi_out) / 2, 2)
    else:
        cands = np.arange(0.0, 1.0, 0.01)
        suggested = float(max(cands, key=lambda c: sum(s >= c for s in in_scores) + sum(s < c for s in out_scores)))
    if abs(suggested - llm.MIN_SCORE) > 1e-9:
        print(f"!! UPDATE src/llm.py: MIN_SCORE should be {suggested} (is {llm.MIN_SCORE})")
    rows, correct, refused, wrong_refusals = [], 0, 0, 0
    for n, (q, gold) in enumerate(QUESTIONS, 1):
        r = llm.answer_details(q)
        ok = r["answer"].endswith(f"[{gold}]")
        correct += ok
        wrong_refusals += r["answer"] == llm.NO_ANSWER
        rows.append({"#": f"in-{n}", "query": q, "top-1 id": r["top_id"], "top-1 score": r["top_score"],
                     "answer": r["answer"] if len(r["answer"]) < 70 else r["answer"][:67] + "...",
                     "result": "correct policy" if ok else ("WRONGLY REFUSED" if r["answer"] == llm.NO_ANSWER else "wrong policy")})
    for n, q in enumerate(OUT_OF_SCOPE, 1):
        r = llm.answer_details(q)
        ok = r["answer"] == llm.NO_ANSWER
        refused += ok
        rows.append({"#": f"out-{n}", "query": q, "top-1 id": r["top_id"], "top-1 score": r["top_score"],
                     "answer": r["answer"], "result": "correctly refused" if ok else "NOT refused"})
    t.append("## 6. Hallucination check\n")
    t.append(md_table(pd.DataFrame(rows), index=False, digits=4))
    t.append("")
    t.append(f"- **MIN_SCORE = {llm.MIN_SCORE}**. Evidence: the lowest top-1 cosine among the 12 in-scope questions is "
             f"{lo_in:.4f}; the highest among the 3 out-of-scope questions is {hi_out:.4f}. "
             + ("The two ranges do not overlap, so the midpoint "
                f"({(lo_in + hi_out) / 2:.4f}, rounded to {suggested}) separates them."
                if hi_out < lo_in else
                "The ranges overlap, so the threshold maximising correct decisions on these 15 queries was used.")
             + " One threshold is applied to all 15 queries. It was chosen on these same 15 queries, so it is "
               "tuned to them and should be re-checked on new questions.")
    t.append(f"- In-scope questions answered with the correct policy ID: **{correct}/12**.")
    t.append(f"- In-scope questions wrongly refused by the threshold: **{wrong_refusals}/12**.")
    t.append(f"- Out-of-scope questions correctly refused with exactly `No policy found for this question.`: **{refused}/3**.\n")

    # ---------------------------------------------- 7 RAG vs fine-tuning
    t.append("## 7. RAG versus fine-tuning\n")
    t.append("1. The handbook changes often: the 30-minute and 60-minute delay limits or the INR 50 and INR 100 credits "
             "can be edited next month.")
    t.append("2. With retrieval, a policy change means editing `policies.md` and rebuilding the store, which takes "
             "seconds and costs nothing.")
    t.append("3. A fine-tuned model would have to be retrained and re-validated for every change, and until then it "
             "would keep stating the old numbers with full confidence.")
    t.append("4. Retrieval is traceable: every answer carries a policy ID, so a care manager can check it against the source.")
    t.append("5. It is also safer: the answer is limited to retrieved text, and when nothing matches the system can "
             "refuse (section 6) instead of inventing a rule.")
    t.append("6. Fine-tuning mainly teaches style and skills, not facts that must be exact and current, and it gives "
             "no way to point at the sentence that justified an answer.")
    t.append("7. Where a trained model is the better tool: **the refund-risk model (Part B)**. It must learn a "
             "statistical pattern from thousands of past orders (delay, rating, items), which no document states "
             "and which retrieval cannot look up.")
    t.append("8. The ticket classifier (Part C) is similar: it generalises over wording from labelled examples, "
             "which is learning rather than lookup.\n")
    write(REPORT, "\n".join(t))
    from src.summary import record
    record("part_d", {"hit1": h1, "hit3": h3, "n_questions": 12, "min_score": llm.MIN_SCORE,
                      "correct_policy": int(correct), "refused_out_of_scope": int(refused),
                      "wrongly_refused_in_scope": int(wrong_refusals), "n_section_chunks": len(sec),
                      "n_fixed_chunks": len(fix)})
    print("\n".join(t))


if __name__ == "__main__":
    main()
