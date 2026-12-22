"""Part E: the care agent. Perceive -> Reason -> Act -> Observe, with tools, memory and the mock LLM.

Rule table (also documented in docs/agent_report.md):
  R1  empty or whitespace-only message                         -> refuse politely, NO tool
  R2  a malformed order ID (ORD + digits, not exactly 6)       -> refuse politely, NO tool
  R3  well-formed order ID in the message (any class)          -> get_order_details; if not found: stop and refuse
                                                                   (that is the only tool called); else
                                                                   check_delay_compensation; predict_refund_risk when
                                                                   delay >= 30; search_policy too when the message is a
                                                                   non-lateness question
  R4  no order ID, message about lateness/compensation, and a remembered order ID -> same tools as R3 on that ID
  R5  "what did I ask/say earlier" style question              -> vector-memory recall, answer from the recalled turn
  R6  "my name / which order did I complain about" question     -> answer from the key facts
  R7  greeting or self-introduction (no question)              -> no tool, greet using the key facts
  R8  anything else (policy question or complaint)             -> search_policy
The class label (classify_ticket) is recorded and shown in the trace; it never overrides R1-R4.
"""
import re

from src import tools
from src.llm import MIN_SCORE, NO_ANSWER, build_prompt, mock_llm
from src.memory import Memory
from src.text import classify_ticket

ANY_ID_RE = re.compile(r"\bORD\d+\b", re.I)
GOOD_ID_RE = re.compile(r"^ORD\d{6}$")
LATE_RE = re.compile(r"\b(late|later|delay\w*|compensat\w*|credit|waiting|waited|wait)\b", re.I)
RECALL_RE = re.compile(r"\b(did|have) i (ask|asked|said|say|mention|mentioned|tell|told)\b|\bi asked\b|\bearlier\b", re.I)
FACTS_RE = re.compile(r"\b(my name|which order|remind me)\b", re.I)
GREETING_RE = re.compile(r"^\s*(hi|hello|hey|namaste)\b", re.I)

REFUSE_EMPTY = "I did not receive a message. Could you tell me how I can help with your order?"
REFUSE_MALFORMED = ("The order ID {bad} does not look right. An order ID is ORD followed by exactly six digits, "
                    "for example ORD000123. Could you check it and send it again?")
REFUSE_NOT_FOUND = "Sorry, I could not find order {oid} in our records. Please check the order ID and try again."


def perceive(message, session):
    """Perceive: raw text, order IDs found by regular expression, and the ticket category."""
    text = message if isinstance(message, str) else ""
    ids = [m.upper() for m in ANY_ID_RE.findall(text)]
    good = [i for i in ids if GOOD_ID_RE.match(i)]
    bad = [i for i in ids if not GOOD_ID_RE.match(i)]
    category, confidence = classify_ticket(text) if text.strip() else (None, 0.0)
    return {"text": text, "order_ids": ids, "valid_ids": good, "malformed_ids": bad,
            "category": category, "confidence": confidence}


def reason(p, session):
    """Reason: validate first, then choose the path from the rule table. Returns (path, order_id, thought)."""
    text = p["text"]
    if not text.strip():
        return "refuse_empty", None, "R1: the message is empty, so I refuse politely and call no tool."
    if p["malformed_ids"]:
        return ("refuse_malformed", None,
                f"R2: {p['malformed_ids'][0]} is not ORD plus six digits, so I refuse politely and call no tool.")
    if p["valid_ids"]:
        oid = p["valid_ids"][0]
        return "order", oid, (f"R3: well-formed order ID {oid} (class {p['category']}): get_order_details first, then "
                              "check_delay_compensation; the class does not change this.")
    if RECALL_RE.search(text):
        return "memory_recall", None, "R5: the customer asks what they said earlier, so I use vector-memory recall."
    if FACTS_RE.search(text):
        return "memory_facts", None, "R6: the customer asks about remembered details, so I answer from the key facts."
    remembered = session.facts.get("last_order_id")
    if remembered and LATE_RE.search(text):
        return "order", remembered, (f"R4: no ID in the message but it concerns lateness/compensation, so I use the "
                                     f"remembered order {remembered}.")
    if GREETING_RE.match(text) and "?" not in text:
        return "greeting", None, "R7: a greeting or introduction, so no tool is needed."
    return "policy", None, f"R8: a policy question or complaint (class {p['category']}), so I use search_policy."


def _compensation_text(comp, details):
    d, amt = comp["delay_min"], comp["compensation_inr"]
    late = (f"was {d} minutes late (promised {details['promised_eta_min']}, actual {details['actual_delivery_min']})"
            if d > 0 else f"was not late (delay {d} minutes)")
    extra = " Credit starts at a 30-minute delay." if amt == 0 else " The credit is added automatically within 24 hours."
    return f"Order {comp['order_id']} {late}. Under policy P01 the compensation is INR {amt}.{extra}"


def run_agent(message, session):
    """Run one turn. Returns {"answer", "trace", "tools_called", "category", "order_id", "recalled", "memory_used",
    "buffer_tokens", "dropped_turns", "thought"}."""
    trace, tools_called, memory_used = [], [], []

    def act(thought, action, fn, **kwargs):
        obs = fn(**kwargs)
        tools_called.append(action)
        trace.append({"thought": thought, "action": action, "action_input": kwargs, "observation": obs})
        return obs

    # ---- Perceive
    p = perceive(message, session)
    recalled = session.recall(p["text"], k=2)        # before this turn is stored, so a turn never recalls itself
    session.add_user_turn(p["text"])                 # buffer + key facts + vector memory
    # ---- Reason
    path, oid, thought = reason(p, session)
    trace.append({"thought": thought, "action": "reason", "action_input": {"perceived": {k: p[k] for k in
                  ("order_ids", "category")}}, "observation": {"path": path, "order_id": oid}})

    def finish(answer):
        session.add_ai_turn(answer)
        return {"answer": answer, "trace": trace, "tools_called": tools_called, "category": p["category"],
                "order_id": oid, "recalled": recalled, "memory_used": memory_used,
                "buffer_tokens": session.buffer_tokens(), "dropped_turns": session.dropped_turns(), "thought": thought}

    # ---- validation refusals (no LLM, no tool)
    if path == "refuse_empty":
        return finish(REFUSE_EMPTY)
    if path == "refuse_malformed":
        return finish(REFUSE_MALFORMED.format(bad=p["malformed_ids"][0]))

    chunks = []
    # ---- Act
    if path == "order":
        if oid == session.facts.get("last_order_id") and oid not in p["order_ids"]:
            memory_used.append("key_facts.last_order_id")
        details = act(thought, "get_order_details", tools.get_order_details, order_id=oid)
        if "error" in details:
            return finish(REFUSE_NOT_FOUND.format(oid=oid))
        comp = act("Apply policy P01 to the delay.", "check_delay_compensation",
                   tools.check_delay_compensation, order_id=oid)
        comp_chunk = {"tag": "P01", "text": _compensation_text(comp, details)}
        extra = [{"tag": "ORDER-DATA", "text": f"Order {oid}: {details['city']}, {details['payment_mode']}, value INR "
                  f"{details['order_value_inr']}, {details['membership_level']} member."}]
        if comp["compensation_inr"] > 0:
            risk = act("The order was materially late, so check its refund risk.", "predict_refund_risk",
                       tools.predict_refund_risk, order_id=oid)
            if "error" not in risk:
                extra.append({"tag": "RISK-MODEL", "text": f"Refund risk {risk['risk_probability']} "
                              f"({'high' if risk['is_high_risk'] else 'normal'}, threshold {risk['threshold']})."})
        policy_chunks = []
        if "?" in p["text"] and not LATE_RE.search(p["text"]):
            sp = act("The message also asks a policy question.", "search_policy", tools.search_policy, query=p["text"])
            if sp["results"][0]["score"] >= MIN_SCORE:
                policy_chunks = [{"tag": r["chunk_id"], "text": r["text"]} for r in sp["results"]]
        chunks = (policy_chunks + [comp_chunk] + extra) if policy_chunks else ([comp_chunk] + extra)
    elif path == "policy":
        sp = act(thought, "search_policy", tools.search_policy, query=p["text"])
        if sp["results"][0]["score"] >= MIN_SCORE:
            chunks = [{"tag": r["chunk_id"], "text": r["text"]} for r in sp["results"]]
    elif path == "memory_recall":
        trace.append({"thought": thought, "action": "vector_memory.recall", "action_input": {"query": p["text"], "k": 2},
                      "observation": recalled})
        if recalled:
            best = recalled[0]
            memory_used.append(f"vector_memory: turn {best['turn']} (cosine {best['score']:.3f})")
            chunks = [{"tag": "MEMORY", "text": f"Earlier, in turn {best['turn']}, you asked: \"{best['text']}\""}]
    elif path == "memory_facts":
        name, last = session.facts.get("name"), session.facts.get("last_order_id")
        memory_used.append("key_facts (name, last_order_id)")
        order_part = f"the order you complained about was {last}" if last else "you have not mentioned an order yet"
        name_part = f"your name is {name}" if name else "I do not know your name yet"
        trace.append({"thought": thought, "action": "key_facts.get", "action_input": {"keys": ["name", "last_order_id"]},
                      "observation": dict(session.facts)})
        chunks = [{"tag": "MEMORY", "text": f"{order_part[0].upper() + order_part[1:]}, and {name_part}."}]
    elif path == "greeting":
        name, city = session.facts.get("name"), session.facts.get("city")
        memory_used.append("key_facts (name, city)")
        who = (f" {name}" if name else "") + (f" from {city}" if city else "")
        chunks = [{"tag": "MEMORY", "text": f"Hello{who}! I can help with late deliveries, refunds, payments and care "
                   "policies. How can I help you today?"}]

    # ---- Observe: add memory to the context, build the prompt, call the mock LLM
    if chunks:
        chunks = chunks + [{"tag": "MEMORY", "text": session.key_facts_text()}]
        chunks += [{"tag": "MEMORY", "text": f"Recalled turn {r['turn']} (cosine {r['score']:.3f}): {r['text']}"}
                   for r in recalled]
    history = session.history_for_prompt()[:-1] if session.history_for_prompt() else []  # exclude current user turn
    prompt = build_prompt(p["text"], chunks, history)
    answer = mock_llm(prompt)
    trace.append({"thought": "Combine the tool results and memory into the prompt and answer from the first chunk.",
                  "action": "mock_llm", "action_input": {"prompt_words": len(prompt.split()),
                  "context_tags": [c["tag"] for c in chunks]}, "observation": answer})
    return finish(answer if chunks else NO_ANSWER)
