"""Part F: FastAPI service for the Swiggy Care Copilot (runs on localhost only).

Start:  python -m uvicorn app:app --host 127.0.0.1 --port 8000
Endpoints: GET /health, POST /predict-risk, POST /triage, POST /ask
Invalid payloads are rejected with HTTP 422 and a JSON error body.
"""
import re
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, load_model, predict_one
from src.text import CHOSEN_CLASSIFIER, classify_ticket, embed_texts

MODEL_VERSION = "v2"
sessions = {}  # one Memory per session_id


@asynccontextmanager
async def lifespan(app):
    load_model(MODEL_VERSION)          # warm up so the first request is not slow
    classify_ticket("warm up")
    embed_texts(["warm up"])
    yield


app = FastAPI(title="Swiggy Care Copilot", version="1.0", lifespan=lifespan)


class OrderIn(BaseModel):
    """A cleaned order (every column except refund_requested) as predict_one needs it."""
    model_config = ConfigDict(extra="ignore")
    order_id: str = Field(pattern=r"^ORD\d{6}$")
    customer_id: str = Field(pattern=r"^C\d{4}$")
    order_date: str = Field(description="YYYY-MM-DD or DD-MM-YYYY")
    order_hour: int = Field(ge=0, le=23)
    city: str = Field(min_length=1)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal["Biryani", "Chinese", "Desserts", "Fast Food", "North Indian", "South Indian"]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["Card", "Cash on Delivery", "UPI", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(ge=1, le=50)
    order_value_inr: float = Field(gt=0)
    delivery_distance_km: float = Field(gt=0, le=100)
    promised_eta_min: int = Field(ge=1)
    actual_delivery_min: int = Field(ge=0)
    restaurant_rating: float = Field(ge=1, le=5)
    customer_age: float = Field(ge=10, le=100)
    customer_tenure_days: int = Field(ge=0)
    orders_last_90d: int = Field(ge=0)
    avg_order_value_inr: float = Field(gt=0)

    @field_validator("order_date")
    @classmethod
    def _date(cls, v):
        if not (re.fullmatch(r"\d{4}-\d{2}-\d{2}", v) or re.fullmatch(r"\d{2}-\d{2}-\d{4}", v)):
            raise ValueError("order_date must be YYYY-MM-DD or DD-MM-YYYY")
        return v


class TicketIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)

    @field_validator("text")
    @classmethod
    def _not_blank(cls, v):
        if not v.strip():
            raise ValueError("text must not be blank")
        return v


class AskIn(BaseModel):
    message: str = Field(max_length=2000)
    session_id: str = Field(min_length=1, max_length=100)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MODEL_VERSION, "ticket_classifier": CHOSEN_CLASSIFIER}


@app.post("/predict-risk")
def predict_risk(order: OrderIn):
    p = predict_one(order.model_dump(), version=MODEL_VERSION)
    return {"order_id": order.order_id, "risk_probability": round(p, 6), "risk_threshold": RISK_THRESHOLD,
            "is_high_risk": bool(p >= RISK_THRESHOLD), "model_version": MODEL_VERSION}


@app.post("/triage")
def triage(ticket: TicketIn):
    category, confidence = classify_ticket(ticket.text)
    return {"category": category, "confidence": round(confidence, 6)}


@app.post("/ask")
def ask(req: AskIn):
    memory = sessions.setdefault(req.session_id, Memory())
    result = run_agent(req.message, memory)
    return {"session_id": req.session_id, "answer": result["answer"], "category": result["category"],
            "tools_called": result["tools_called"], "trace": result["trace"]}
