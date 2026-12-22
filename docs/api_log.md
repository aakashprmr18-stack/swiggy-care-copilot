# API request log (Part F)

Produced by `src/api_log.py`: it starts the real server with the command below, sends the requests with `httpx`, and records the status, the JSON and the wall-clock time of each call in milliseconds (client side, on localhost, after the app's start-up warm-up).

Start command (from the repository root):

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

## GET /health

```json
{
  "status": "ok",
  "model_version": "v2",
  "ticket_classifier": "mlp"
}
```
HTTP 200, 2.3 ms.

## POST /predict-risk

#### 1. Valid order ORD000266

Request:
```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338
}
```
Response (HTTP 200, **27.6 ms**):
```json
{
  "order_id": "ORD000266",
  "risk_probability": 0.811275,
  "risk_threshold": 0.2,
  "is_high_risk": true,
  "model_version": "v2"
}
```

#### 2. Valid order ORD000002

Request:
```json
{
  "order_id": "ORD000002",
  "customer_id": "C0973",
  "order_date": "2026-06-02",
  "order_hour": 16,
  "city": "Hyderabad",
  "city_tier": "Metro",
  "cuisine_category": "Fast Food",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Rain",
  "items_count": 6,
  "order_value_inr": 688,
  "delivery_distance_km": 3.5,
  "promised_eta_min": 29,
  "actual_delivery_min": 37,
  "restaurant_rating": 3.2,
  "customer_age": 26.0,
  "customer_tenure_days": 347,
  "orders_last_90d": 8,
  "avg_order_value_inr": 811
}
```
Response (HTTP 200, **18.6 ms**):
```json
{
  "order_id": "ORD000002",
  "risk_probability": 0.076103,
  "risk_threshold": 0.2,
  "is_high_risk": false,
  "model_version": "v2"
}
```

#### 3. Invalid request (unknown city_tier, rating 9): rejected

Request:
```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Village",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 9,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338
}
```
Response (HTTP 422, **2.3 ms**):
```json
{
  "detail": [
    {
      "type": "literal_error",
      "loc": [
        "body",
        "city_tier"
      ],
      "msg": "Input should be 'Metro' or 'Tier-2'",
      "input": "Village",
      "ctx": {
        "expected": "'Metro' or 'Tier-2'"
      }
    },
    {
      "type": "less_than_equal",
      "loc": [
        "body",
        "restaurant_rating"
      ],
      "msg": "Input should be less than or equal to 5",
      "input": 9,
      "ctx": {
        "le": 5.0
      }
    }
  ]
}
```

#### 4. Valid order ORD000047

Request:
```json
{
  "order_id": "ORD000047",
  "customer_id": "C0536",
  "order_date": "2026-04-27",
  "order_hour": 20,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 5,
  "order_value_inr": 751,
  "delivery_distance_km": 4.8,
  "promised_eta_min": 41,
  "actual_delivery_min": 99,
  "restaurant_rating": 4.2,
  "customer_age": 27.0,
  "customer_tenure_days": 431,
  "orders_last_90d": 7,
  "avg_order_value_inr": 746
}
```
Response (HTTP 200, **18.1 ms**):
```json
{
  "order_id": "ORD000047",
  "risk_probability": 0.379624,
  "risk_threshold": 0.2,
  "is_high_risk": true,
  "model_version": "v2"
}
```

## POST /triage

#### 1. Late delivery

Request:
```json
{
  "text": "my order has not arrived and it is late"
}
```
Response (HTTP 200, **18.3 ms**):
```json
{
  "category": "late_delivery",
  "confidence": 0.999849
}
```

#### 2. Payment failure

Request:
```json
{
  "text": "money got debited but the order was not confirmed"
}
```
Response (HTTP 200, **14.8 ms**):
```json
{
  "category": "payment_failure",
  "confidence": 0.999363
}
```

#### 3. Invalid request (blank text): rejected

Request:
```json
{
  "text": "   "
}
```
Response (HTTP 422, **2.0 ms**):
```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": [
        "body",
        "text"
      ],
      "msg": "Value error, text must not be blank",
      "input": "   ",
      "ctx": {
        "error": {}
      }
    }
  ]
}
```

#### 4. Food quality

Request:
```json
{
  "text": "The biryani was cold and soggy!!!"
}
```
Response (HTTP 200, **13.7 ms**):
```json
{
  "category": "food_quality",
  "confidence": 0.999971
}
```

## POST /ask

The first three calls use the same `session_id`, so the server keeps one `Memory` for them (turn 3 has no order ID and relies on the remembered one).

#### 1. Turn 1 (introduction)

Request:
```json
{
  "message": "Hi, I am Aarav from Pune.",
  "session_id": "demo-1"
}
```
Response (HTTP 200, **31.8 ms**):
```json
{
  "session_id": "demo-1",
  "answer": "Hello Aarav from Pune! I can help with late deliveries, refunds, payments and care policies. How can I help you today? [MEMORY]",
  "category": "late_delivery",
  "tools_called": [],
  "trace": [
    {
      "thought": "R7: a greeting or introduction, so no tool is needed.",
      "action": "reason",
      "action_input": {
        "perceived": {
          "order_ids": [],
          "category": "late_delivery"
        }
      },
      "observation": {
        "path": "greeting",
        "order_id": null
      }
    },
    {
      "thought": "Combine the tool results and memory into the prompt and answer from the first chunk.",
      "action": "mock_llm",
      "action_input": {
        "prompt_words": 272,
        "context_tags": [
          "MEMORY",
          "MEMORY"
        ]
      },
      "observation": "Hello Aarav from Pune! I can help with late deliveries, refunds, payments and care policies. How can I help you today? [MEMORY]"
    }
  ]
}
```

#### 2. Turn 2 (late order)

Request:
```json
{
  "message": "My order ORD000266 was very late.",
  "session_id": "demo-1"
}
```
Response (HTTP 200, **73.4 ms**):
```json
{
  "session_id": "demo-1",
  "answer": "Order ORD000266 was 104 minutes late (promised 30, actual 134). Under policy P01 the compensation is INR 100. The credit is added automatically within 24 hours. [P01]",
  "category": "late_delivery",
  "tools_called": [
    "get_order_details",
    "check_delay_compensation",
    "predict_refund_risk"
  ],
  "trace": [
    {
      "thought": "R3: well-formed order ID ORD000266 (class late_delivery): get_order_details first, then check_delay_compensation; the class does not change this.",
      "action": "reason",
      "action_input": {
        "perceived": {
          "order_ids": [
            "ORD000266"
          ],
          "category": "late_delivery"
        }
      },
      "observation": {
        "path": "order",
        "order_id": "ORD000266"
      }
    },
    {
      "thought": "R3: well-formed order ID ORD000266 (class late_delivery): get_order_details first, then check_delay_compensation; the class does not change this.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Apply policy P01 to the delay.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "The order was materially late, so check its refund risk.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.8113,
        "threshold": 0.2,
        "is_high_risk": true
      }
    },
    {
      "thought": "Combine the tool results and memory into the prompt and answer from the first chunk.",
      "action": "mock_llm",
      "action_input": {
        "prompt_words": 333,
        "context_tags": [
          "P01",
          "ORDER-DATA",
          "RISK-MODEL",
          "MEMORY",
          "MEMORY"
        ]
      },
      "observation": "Order ORD000266 was 104 minutes late (promised 30, actual 134). Under policy P01 the compensation is INR 100. The credit is added automatically within 24 hours. [P01]"
    }
  ]
}
```

#### 3. Turn 3 (no order ID, remembered order)

Request:
```json
{
  "message": "Will I get any compensation for it?",
  "session_id": "demo-1"
}
```
Response (HTTP 200, **59.0 ms**):
```json
{
  "session_id": "demo-1",
  "answer": "Order ORD000266 was 104 minutes late (promised 30, actual 134). Under policy P01 the compensation is INR 100. The credit is added automatically within 24 hours. [P01]",
  "category": "refund_status",
  "tools_called": [
    "get_order_details",
    "check_delay_compensation",
    "predict_refund_risk"
  ],
  "trace": [
    {
      "thought": "R4: no ID in the message but it concerns lateness/compensation, so I use the remembered order ORD000266.",
      "action": "reason",
      "action_input": {
        "perceived": {
          "order_ids": [],
          "category": "refund_status"
        }
      },
      "observation": {
        "path": "order",
        "order_id": "ORD000266"
      }
    },
    {
      "thought": "R4: no ID in the message but it concerns lateness/compensation, so I use the remembered order ORD000266.",
      "action": "get_order_details",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Apply policy P01 to the delay.",
      "action": "check_delay_compensation",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "The order was materially late, so check its refund risk.",
      "action": "predict_refund_risk",
      "action_input": {
        "order_id": "ORD000266"
      },
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.8113,
        "threshold": 0.2,
        "is_high_risk": true
      }
    },
    {
      "thought": "Combine the tool results and memory into the prompt and answer from the first chunk.",
      "action": "mock_llm",
      "action_input": {
        "prompt_words": 381,
        "context_tags": [
          "P01",
          "ORDER-DATA",
          "RISK-MODEL",
          "MEMORY",
          "MEMORY",
          "MEMORY"
        ]
      },
      "observation": "Order ORD000266 was 104 minutes late (promised 30, actual 134). Under policy P01 the compensation is INR 100. The credit is added automatically within 24 hours. [P01]"
    }
  ]
}
```

#### 4. Invalid request (missing session_id): rejected

Request:
```json
{
  "message": "How long does a card refund take?"
}
```
Response (HTTP 422, **1.9 ms**):
```json
{
  "detail": [
    {
      "type": "missing",
      "loc": [
        "body",
        "session_id"
      ],
      "msg": "Field required",
      "input": {
        "message": "How long does a card refund take?"
      }
    }
  ]
}
```

#### 5. New session, policy question

Request:
```json
{
  "message": "How long does a card refund take?",
  "session_id": "demo-2"
}
```
Response (HTTP 200, **44.3 ms**):
```json
{
  "session_id": "demo-2",
  "answer": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "category": "refund_status",
  "tools_called": [
    "search_policy"
  ],
  "trace": [
    {
      "thought": "R8: a policy question or complaint (class refund_status), so I use search_policy.",
      "action": "reason",
      "action_input": {
        "perceived": {
          "order_ids": [],
          "category": "refund_status"
        }
      },
      "observation": {
        "path": "policy",
        "order_id": null
      }
    },
    {
      "thought": "R8: a policy question or complaint (class refund_status), so I use search_policy.",
      "action": "search_policy",
      "action_input": {
        "query": "How long does a card refund take?"
      },
      "observation": {
        "query": "How long does a card refund take?",
        "results": [
          {
            "chunk_id": "P02",
            "text": "Approved refunds go back to the original payment method. Wallet refunds are\ninstant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7\nbusiness days. Refund timelines start when the refund is approved, not when the\norder was placed.",
            "score": 0.7109
          },
          {
            "chunk_id": "P05",
            "text": "If money is deducted but the order is not confirmed, the amount is reversed\nautomatically within 48 hours. If the reversal has not appeared after 48 hours,\nthe customer should contact care with the transaction reference.",
            "score": 0.4143
          },
          {
            "chunk_id": "P01",
            "text": "When an order arrives 30 minutes or more after the promised ETA, the customer\nreceives a 50 INR wallet credit. When it arrives 60 minutes or more after the\npromised ETA, the credit is 100 INR. Credits are added automatically within 24\nhours and do not need a request.",
            "score": 0.3996
          }
        ]
      }
    },
    {
      "thought": "Combine the tool results and memory into the prompt and answer from the first chunk.",
      "action": "mock_llm",
      "action_input": {
        "prompt_words": 383,
        "context_tags": [
          "P02",
          "P05",
          "P01",
          "MEMORY"
        ]
      },
      "observation": "Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]"
    }
  ]
}
```

## Response-time summary of the POST calls above

| endpoint | call | HTTP status | time ms |
|---|---|---|---|
| /predict-risk | valid (ORD000266) | 200 | 27.6 |
| /predict-risk | valid (ORD000002) | 200 | 18.6 |
| /predict-risk | invalid (rejected) | 422 | 2.3 |
| /predict-risk | valid (ORD000047) | 200 | 18.1 |
| /triage | Late delivery | 200 | 18.3 |
| /triage | Payment failure | 200 | 14.8 |
| /triage | Invalid request (blank text): rejected | 422 | 2 |
| /triage | Food quality | 200 | 13.7 |
| /ask | Turn 1 (introduction) | 200 | 31.8 |
| /ask | Turn 2 (late order) | 200 | 73.4 |
| /ask | Turn 3 (no order ID, remembered order) | 200 | 59 |
| /ask | Invalid request (missing session_id): rejected | 422 | 1.9 |
| /ask | New session, policy question | 200 | 44.3 |

## Batch versus real-time prediction (`src/predict.py`)

| mode | calls | orders scored | total time (s) | time per order (ms) |
|---|---|---|---|---|
| predict_one (100 separate calls) | 100 | 100 | 1.2307 | 12.307 |
| predict_batch (one call, 4000 orders, incl. CSV read and write) | 1 | 4000 | 0.0362 | 0.009 |

- Average time of one `predict_one` call: **12.307 ms**.
- Total time of one `predict_batch` call over all 4000 orders: **0.036 s** (0.0090 ms per order, about 1361x cheaper per order).
- Agreement check on 20 random orders: largest |predict_one - predict_batch| = **0.00e+00** (in-memory values, limit 1e-9); largest difference to the re-read CSV = 2.94e-08 (limit 1e-6). Flagged as high risk at RISK_THRESHOLD 0.2: 469 of 4000 orders.

### Which mode for which care use case

- **Batch**: the nightly list of orders the care managers should check proactively (and weekly monitoring of the refund rate): thousands of orders, nobody is waiting, and one call is far cheaper per order.
- **Real time** (`predict_one`, `/predict-risk`): a customer in a live chat or an agent opening a ticket needs the risk of that one order in a fraction of a second, so waiting for a nightly file is not an option.
- Both use the same code path, so a score never depends on the mode. Late-delivery compensation and policy answers are always real time; reporting and retraining data pulls are batch.
