# Agent report (Part E)

Numbers and transcripts below are produced by `src/eval_agent.py`, which calls `run_agent` from `src/agent.py`. The LLM is the deterministic `mock_llm` (no network, no key).

## 1. Tools and the agent loop

Tools (`src/tools.py`, each a documented function returning a dictionary; a malformed or unknown ID returns `{"error": ...}` instead of raising): `get_order_details`, `check_delay_compensation` (policy P01), `predict_refund_risk` (`models/model_v2.pkl`, `RISK_THRESHOLD`), `search_policy` (Part D retrieval, top 3).

`run_agent(message, session)` runs four stages. **Perceive**: raw text, order IDs found by regular expression, class from `classify_ticket`. **Reason**: validate first, then pick tools by the rule table below and record a Thought. **Act**: call the tools. **Observe**: put tool results and memory into the Context of `build_prompt` and call `mock_llm`. Every trace entry has the keys `thought`, `action`, `action_input`, `observation`. The class label only informs the trace; a well-formed order ID triggers `get_order_details` and `check_delay_compensation` regardless of class.

### Rule table (matches `src/agent.py`)

| rule | condition | tools called | result |
|---|---|---|---|
| R1 | empty or whitespace-only message | none | polite refusal |
| R2 | malformed order ID (ORD + digits, not exactly 6) | none | polite refusal |
| R3 | well-formed order ID in the message (any class) | get_order_details, then check_delay_compensation; predict_refund_risk if delay >= 30 min; search_policy too if the message is a non-lateness question | if get_order_details returns an error: stop, refuse politely (only that one call is made) |
| R4 | no ID, message about lateness or compensation, remembered order ID | same as R3 on the remembered ID | memory component: key facts (last_order_id) |
| R5 | "what did I ask / say earlier" question | vector-memory recall (k=2) | answer from the best recalled turn, tagged [MEMORY] |
| R6 | "my name", "which order", "remind me" | key facts | answer from name and last order, tagged [MEMORY] |
| R7 | greeting or introduction without a question | none | greet using key facts, tagged [MEMORY] |
| R8 | anything else (policy question or complaint) | search_policy (top 3) | answer from the top chunk if its cosine >= MIN_SCORE, else "No policy found for this question." |

## 2. Validation behaviour

### Malformed order ID: `'Where is ORD00026?'`

- Tools called: **none**
- Answer: The order ID ORD00026 does not look right. An order ID is ORD followed by exactly six digits, for example ORD000123. Could you check it and send it again?
- Trace:
```json
[
 {
  "thought": "R2: ORD00026 is not ORD plus six digits, so I refuse politely and call no tool.",
  "action": "reason",
  "action_input": {
   "perceived": {
    "order_ids": [
     "ORD00026"
    ],
    "category": "app_or_account"
   }
  },
  "observation": {
   "path": "refuse_malformed",
   "order_id": null
  }
 }
]
```

### Empty / whitespace-only message: `'   '`

- Tools called: **none**
- Answer: I did not receive a message. Could you tell me how I can help with your order?
- Trace:
```json
[
 {
  "thought": "R1: the message is empty, so I refuse politely and call no tool.",
  "action": "reason",
  "action_input": {
   "perceived": {
    "order_ids": [],
    "category": null
   }
  },
  "observation": {
   "path": "refuse_empty",
   "order_id": null
  }
 }
]
```

### Well-formed but unknown order ID: `'ORD999999 never reached me'`

- Tools called: **['get_order_details']**
- Answer: Sorry, I could not find order ORD999999 in our records. Please check the order ID and try again.
- Trace:
```json
[
 {
  "thought": "R3: well-formed order ID ORD999999 (class late_delivery): get_order_details first, then check_delay_compensation; the class does not change this.",
  "action": "reason",
  "action_input": {
   "perceived": {
    "order_ids": [
     "ORD999999"
    ],
    "category": "late_delivery"
   }
  },
  "observation": {
   "path": "order",
   "order_id": "ORD999999"
  }
 },
 {
  "thought": "R3: well-formed order ID ORD999999 (class late_delivery): get_order_details first, then check_delay_compensation; the class does not change this.",
  "action": "get_order_details",
  "action_input": {
   "order_id": "ORD999999"
  },
  "observation": {
   "error": "order ORD999999 not found"
  }
 }
]
```

## 3. Memory and the scripted 12-turn session

`src/memory.py` `Memory` has: a **conversation buffer** (every turn as `{role, text}`); **key facts** (name, city, last order ID, read with `.get()` and a default); and **vector memory** (every user turn embedded with all-MiniLM-L6-v2 and stored with its turn number; `recall(query, k=2)` returns the most similar past turns by cosine). `MAX_CONTEXT_TOKENS = 150` (tokens = whitespace-separated words): `history_for_prompt()` returns only the most recent turns that fit, older turns leave the buffer view but stay in vector memory and key facts. The prompt contains the key facts, the buffer view and the recalled turns.

| turn | user | answer | tools called | buffer tokens | older turns dropped | recalled turns (top 2) | memory component |
|---|---|---|---|---|---|---|---|
| 1 | Hi, I am Aarav from Pune. | Hello Aarav from Pune! I can help with late deliveries, refunds, payments and care policies. How can I help you today? [MEMORY] | none | 28 | no | none | key_facts (name, city) |
| 2 | My order ORD000266 was very late. | Order ORD000266 was 104 minutes late (promised 30, actual 134). Under policy P01 the compensation is INR 100. The credit is added automatically within 24 hours. [P01] | get_order_details, check_delay_compensation, predict_refund_risk | 61 | no | turn 1 (0.152) | none |
| 3 | Will I get any compensation for it? | Order ORD000266 was 104 minutes late (promised 30, actual 134). Under policy P01 the compensation is INR 100. The credit is added automatically within 24 hours. [P01] | get_order_details, check_delay_compensation, predict_refund_risk | 95 | no | turn 2 (0.113); turn 1 (0.045) | key_facts.last_order_id |
| 4 | Also what is the refund timeline for UPI? | Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] | search_policy | 148 | no | turn 2 (0.271); turn 3 (0.218) | none |
| 5 | Can I use two promo codes next time? | Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] | search_policy | 149 | yes (3 entries) | turn 2 (0.240); turn 3 (0.153) | none |
| 6 | How do I change my registered mobile number? | The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] | search_policy | 130 | yes (6 entries) | turn 5 (0.220); turn 2 (0.135) | none |
| 7 | Do Gold members get free delivery? | Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] | search_policy | 115 | yes (8 entries) | turn 2 (0.192); turn 3 (0.188) | none |
| 8 | The app freezes on the cart page. | For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] | search_policy | 148 | yes (9 entries) | turn 2 (0.188); turn 7 (0.130) | none |
| 9 | What is the cancellation fee after the restaurant accepts? | An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] | search_policy | 131 | yes (12 entries) | turn 4 (0.324); turn 7 (0.307) | none |
| 10 | Is Cash on Delivery allowed for a 2500 rupee order? | Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] | search_policy | 134 | yes (14 entries) | turn 7 (0.420); turn 9 (0.230) | none |
| 11 | Remind me which order I complained about and what is my name? | The order you complained about was ORD000266, and your name is Aarav. [MEMORY] | none | 118 | yes (16 entries) | turn 2 (0.492); turn 3 (0.188) | key_facts (name, last_order_id) |
| 12 | What did I ask earlier about changing my number? | Earlier, in turn 6, you asked: "How do I change my registered mobile number?" [MEMORY] | none | 142 | yes (16 entries) | turn 6 (0.555); turn 11 (0.306) | vector_memory: turn 6 (cosine 0.555) |

Final key facts: `{"name": "Aarav", "city": "Pune", "last_order_id": "ORD000266"}`

| check | result |
|---|---|
| buffer view never above 150 tokens | PASS |
| older turns already dropped by turn 11 | PASS |
| turn 3 (no order ID) states delay 104, INR 100 and ORD000266 | PASS |
| turn 11 names ORD000266 and Aarav from key facts | PASS |
| turn 12 refers to the mobile-number question of turn 6 via vector memory | PASS |
| turn 4 cites P02 | PASS |
| turn 5 cites P08 | PASS |
| turn 6 cites P09 | PASS |
| turn 7 cites P11 | PASS |
| turn 8 cites P10 | PASS |
| turn 9 cites P07 | PASS |
| turn 10 cites P06 | PASS |

Which memory component supplied what: turn 3 used the **key facts** (`last_order_id`, remembered from turn 2); turn 11 used the **key facts** (name from turn 1, order from turn 2) after the older turns had been dropped from the buffer view; turn 12 used **vector memory** (recalled turn 6, cosine 0.555).

## 4. Scenario evaluation (fresh session each)

| # | message | tools called | result | expected | matches |
|---|---|---|---|---|---|
| 1 | ORD000266 was delivered so late, what do I get? (promised 30, actual 134 minutes) | get_order_details, check_delay_compensation, predict_refund_risk | delay 104, INR 100 | delay 104, INR 100, policy P01 | yes |
| 2 | Order ORD000047 arrived late (promised 41, actual 99) | get_order_details, check_delay_compensation, predict_refund_risk | delay 58, INR 50 | delay 58, INR 50, policy P01 | yes |
| 3 | ORD000009 reached after a long wait (promised 37, actual 67) | get_order_details, check_delay_compensation, predict_refund_risk | delay 30, INR 50 | delay 30, INR 50, policy P01 | yes |
| 4 | ORD000001 was a bit late (promised 31, actual 60) | get_order_details, check_delay_compensation | delay 29, INR 0 | delay 29, INR 0 | yes |
| 5 | ORD000002 was fine, just checking the status (promised 29, actual 37) | get_order_details, check_delay_compensation | delay 8, INR 0 | delay 8, INR 0 | yes |
| 6 | ORD999999 never reached me | get_order_details | not found | only get_order_details called (not-found error), then polite refusal | yes |
| 7 | Where is ORD00026? | none | rejected | malformed ID rejected, no tool called | yes |
| 8 | How long does a card refund take? | search_policy | cited P02 | no order ID, search_policy used, policy P02 cited | yes |

## 5. Single agent or several?

1. I built **one agent** because the whole job is one short loop: classify, validate, call at most four cheap tools, answer.
2. All tools share the same state (the order ID, the key facts, the buffer), so one agent passes nothing between components and cannot lose context in a hand-off.
3. The rule table is small enough to read, test and explain, which matters for a care workflow that a human may audit.
4. I would split it into several agents when the work becomes broad or long: for example when each specialism (payments, food quality, account security) has its own tools, policies and owners.
5. I would also split it when parts must run in parallel or at different speeds, or when a failure in one part should not stop the others.
6. A possible split: a **triage agent** (reads the message, returns category, order ID and urgency), a **resolution agent** per category (calls the order, policy and risk tools and drafts the answer), and a **review agent** (checks the draft against policy and escalates high-risk orders to a human, as policy P12 requires).
7. Handed from one to the next: the message, the order ID, the category with its confidence, the key facts, the tool results and the draft answer with its policy citation.
8. The price of splitting is more hand-offs, more latency and more places for context to be lost, so it is only worth it when a single prompt and rule table stop being manageable.
