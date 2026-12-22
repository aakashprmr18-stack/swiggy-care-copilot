# RAG report (Part D)

Numbers come from `src/eval_rag.py`, which runs the code in `src/rag.py` and `src/llm.py` against `data/raw/policies.md`. Embeddings: `all-MiniLM-L6-v2` (free, local).

## 1. Chunking

- Section chunker: **12 chunks**, one per policy, each carrying its policy ID (P01 to P12).
- Fixed-size chunker (200 characters over the 2976-character handbook): **15 chunks**.

Three fixed-size chunks that start or end in the middle of a word:

- `F01` ends mid-word: `' more after the\npromised ETA, the credit is 100 INR. Credits are added automatically within 24\nhours and do not need a request.\n\n## P02 - Refund Timelines\nApproved refunds go back to the original paym'`
- `F02` starts mid-word: `'ent method. Wallet refunds are\ninstant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7\nbusiness days. Refund timelines start when the refund is approved, not when the\norder was pl'`
- `F03` starts mid-word: `'aced.\n\n## P03 - Missing or Wrong Items\nA missing or incorrect item must be reported within 2 hours of delivery. Care will\neither refund the value of the affected item or arrange a replacement delivery'`

A chunk that starts or ends inside a word or sentence loses its meaning on its own: the first words are a fragment with no subject ("aced." instead of "... replaced."), a phrase is cut in two ("original paym" in F01 and "ent method" in F02), and two policies can share one chunk, so the embedding is a blend of unrelated rules.

## 2. Embeddings and cosine similarity

Section embeddings: shape (12, 384); fixed-size embeddings: shape (15, 384) (384 columns, asserted in code). `cosine_sim(a, b)` is written by hand as dot(a, b) / (|a| |b|).

Check against `sklearn.metrics.pairwise.cosine_similarity` on 30 random vector pairs: **largest absolute difference = 8.056e-08** (limit 1e-6).

## 3. Store and retrieve

`data/processed/policy_chunks_section.jsonl` (12 lines) and `data/processed/policy_chunks_fixed.jsonl` (15 lines): one JSON object per line with `chunk_id`, `title`, `text` (the original text), `start`/`end` (character span) and `vector` (384 floats). `retrieve(query, k=3, store=...)` embeds the query with the same model, scores every chunk with `cosine_sim` and returns `chunk_id`, `text`, `score` in descending score order. No vector-database library is used.

## 4. Retrieval evaluation (12 labelled in-scope questions)

For fixed-size chunks a hit means the chunk's character span overlaps the correct policy section. The keyword baseline scores each section chunk by the number of distinct query words (lowercased, stop words removed) that it contains.

| method | hit@1 | hit@3 |
|---|---|---|
| semantic, section chunks | 10/12 = 83.3% | 11/12 = 91.7% |
| semantic, fixed-size chunks | 10/12 = 83.3% | 11/12 = 91.7% |
| keyword baseline (section chunks) | 5/12 = 41.7% | 8/12 = 66.7% |

Every question with the top-1 result of each method:

| # | question | correct | semantic (section) top-1 | semantic (fixed) top-1 | keyword top-1 |
|---|---|---|---|---|---|
| 1 | My food reached after an hour, do I get anything for the wait? | P01 | P04 (0.433) MISS | F04 -> P03+P04 MISS | P04 (score 2) MISS |
| 2 | How long until the money is back in my bank account after cancelling? | P02 | P02 (0.539) ok | F02 -> P02 ok | P05 (score 1) MISS |
| 3 | They forgot to include my raita | P03 | P03 (0.305) ok | F03 -> P02+P03 ok | P01 (score 0) MISS |
| 4 | The biryani was stone cold and soggy when it arrived | P04 | P04 (0.273) ok | F04 -> P03+P04 ok | P04 (score 1) ok |
| 5 | Amount debited from my UPI but the order did not go through | P05 | P05 (0.545) ok | F05 -> P04+P05 ok | P02 (score 3) MISS |
| 6 | Can I pay by cash for a 3000 rupee order? | P06 | P06 (0.576) ok | F07 -> P06+P07 ok | P01 (score 1) MISS |
| 7 | I changed my mind right after placing the order, any charge? | P07 | P07 (0.395) ok | F08 -> P07 ok | P07 (score 3) ok |
| 8 | Can I use two coupons together? | P08 | P08 (0.497) ok | F09 -> P07+P08 ok | P01 (score 0) MISS |
| 9 | I got a new SIM and need to update my registered number | P09 | P09 (0.521) ok | F10 -> P08+P09 ok | P09 (score 2) ok |
| 10 | The app freezes whenever I open the cart | P10 | P10 (0.595) ok | F12 -> P10+P11 ok | P10 (score 1) ok |
| 11 | Do Gold members pay delivery fee on small orders? | P11 | P11 (0.704) ok | F07 -> P06+P07 MISS | P11 (score 4) ok |
| 12 | Nobody solved my issue for three days, who do I talk to? | P12 | P03 (0.320) MISS | F14 -> P12 ok | P02 (score 1) MISS |

### Where the keyword baseline fails and semantic retrieval succeeds

- Q2: vocabulary gap: the query says "money is back in my bank account" and "cancelling", the policy says "refunds go back to the original payment method".
- Q3: vocabulary gap: the query says "forgot to include", the policy says "missing" or "incorrect item".
- Q5: vocabulary gap: the query says "debited", the policy says "deducted" (and "did not go through" versus "not confirmed").
- Q6: vocabulary gap: the query says "cash" and "rupee", the policy says "Cash on Delivery" and "INR".
- Q8: vocabulary gap: the query says "coupons", the policy says "promo code".

### Where semantic retrieval (section chunks) fails

- Q1: P04 (food complaints, cosine 0.433) outranked P01 (0.362). The question describes the situation in everyday words ("food", "reached after an hour", "wait"), and P04 also talks about food and "1 hour", whereas P01 states the rule as numbers and jargon ("30 minutes or more after the promised ETA", "credit"). The correct policy is still second, so hit@3 is correct.
- Q12: P03 (0.320) and P10 (0.298) outranked P12, which is not in the top three. P12 is short and abstract ("unresolved for 48 hours", "senior care executive"), while the question says "nobody solved my issue for three days, who do I talk to"; matching "three days" to "48 hours" and "who do I talk to" to "escalated to a senior executive" needs reasoning that a small embedding model does not do, so it matched the generic complaint wording of other policies.

## 5. Prompt and mock LLM

`build_prompt(query, chunks, history)` fills `prompts/system_prompt.md` (sections Goal, Context, Constraint, Format, Example, then History and Question). `mock_llm(prompt)` is deterministic: it parses the Context section and answers from the first chunk only, ending with its tag, or returns exactly `No policy found for this question.` when the context is marked insufficient. Example (question 5):

```text
## Goal
You are the Swiggy Care assistant. Answer the customer's care question using only the facts given in the Context
section below. Be polite and brief.

## Context
[P05] If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference.
[P06] Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option.
[P07] An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled.

## Constraint
- Answer only from the Context. Do not use outside knowledge and do not invent rules, amounts or time limits.
- Cite the source tag of the context you used in square brackets at the end of the answer, for example [P05].
  Use [MEMORY] when the answer comes from remembered facts or an earlier turn of this conversation.
- If the Context does not contain the answer, say so plainly with exactly: No policy found for this question.
- Keep the answer under 80 words.

## Format
One short paragraph of plain text (no lists, no markdown), ending with the source tag in square brackets.

## Example
Example 1 (answer with a citation)
Question: Money was deducted but my order failed. What happens?
Context: [P05] If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours.
Answer: If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. [P05]

Example 2 (refusal because no policy applies)
Question: What is the capital of Australia?
Context: INSUFFICIENT: no policy in the handbook is relevant to this question.
Answer: No policy found for this question.

## History
(no earlier turns)

## Question
Amount debited from my UPI but the order did not go through

```

`mock_llm(prompt)` returned: `If money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference. [P05]`

Determinism check: calling `mock_llm` twice on the same prompt gives identical output: **True**.

## 6. Hallucination check

| # | query | top-1 id | top-1 score | answer | result |
|---|---|---|---|---|---|
| in-1 | My food reached after an hour, do I get anything for the wait? | P04 | 0.4332 | Complaints about cold, stale, spilled or unhygienic food must be ra... | wrong policy |
| in-2 | How long until the money is back in my bank account after cancelling? | P02 | 0.5389 | Approved refunds go back to the original payment method. Wallet ref... | correct policy |
| in-3 | They forgot to include my raita | P03 | 0.3054 | A missing or incorrect item must be reported within 2 hours of deli... | correct policy |
| in-4 | The biryani was stone cold and soggy when it arrived | P04 | 0.2728 | Complaints about cold, stale, spilled or unhygienic food must be ra... | correct policy |
| in-5 | Amount debited from my UPI but the order did not go through | P05 | 0.545 | If money is deducted but the order is not confirmed, the amount is ... | correct policy |
| in-6 | Can I pay by cash for a 3000 rupee order? | P06 | 0.5763 | Cash on Delivery is available only for orders up to 2000 INR. Order... | correct policy |
| in-7 | I changed my mind right after placing the order, any charge? | P07 | 0.3948 | An order can be cancelled free of charge within 60 seconds of placi... | correct policy |
| in-8 | Can I use two coupons together? | P08 | 0.4973 | Only one promo code can be applied to an order. Expired or minimum-... | correct policy |
| in-9 | I got a new SIM and need to update my registered number | P09 | 0.5212 | The registered mobile number can be changed from the account settin... | correct policy |
| in-10 | The app freezes whenever I open the cart | P10 | 0.5954 | For crashes, freezing or blank screens, customers should update the... | correct policy |
| in-11 | Do Gold members pay delivery fee on small orders? | P11 | 0.704 | Gold members get free delivery on orders above 199 INR and priority... | correct policy |
| in-12 | Nobody solved my issue for three days, who do I talk to? | P03 | 0.3204 | A missing or incorrect item must be reported within 2 hours of deli... | wrong policy |
| out-1 | What is the capital of Australia? | P11 | 0.0043 | No policy found for this question. | correctly refused |
| out-2 | Recommend a good laptop under 60000 rupees | P10 | 0.1643 | No policy found for this question. | correctly refused |
| out-3 | How do I invest in mutual funds? | P02 | 0.0437 | No policy found for this question. | correctly refused |

- **MIN_SCORE = 0.22**. Evidence: the lowest top-1 cosine among the 12 in-scope questions is 0.2728; the highest among the 3 out-of-scope questions is 0.1643. The two ranges do not overlap, so the midpoint (0.2185, rounded to 0.22) separates them. One threshold is applied to all 15 queries. It was chosen on these same 15 queries, so it is tuned to them and should be re-checked on new questions.
- In-scope questions answered with the correct policy ID: **10/12**.
- In-scope questions wrongly refused by the threshold: **0/12**.
- Out-of-scope questions correctly refused with exactly `No policy found for this question.`: **3/3**.

## 7. RAG versus fine-tuning

1. The handbook changes often: the 30-minute and 60-minute delay limits or the INR 50 and INR 100 credits can be edited next month.
2. With retrieval, a policy change means editing `policies.md` and rebuilding the store, which takes seconds and costs nothing.
3. A fine-tuned model would have to be retrained and re-validated for every change, and until then it would keep stating the old numbers with full confidence.
4. Retrieval is traceable: every answer carries a policy ID, so a care manager can check it against the source.
5. It is also safer: the answer is limited to retrieved text, and when nothing matches the system can refuse (section 6) instead of inventing a rule.
6. Fine-tuning mainly teaches style and skills, not facts that must be exact and current, and it gives no way to point at the sentence that justified an answer.
7. Where a trained model is the better tool: **the refund-risk model (Part B)**. It must learn a statistical pattern from thousands of past orders (delay, rating, items), which no document states and which retrieval cannot look up.
8. The ticket classifier (Part C) is similar: it generalises over wording from labelled examples, which is learning rather than lookup.
