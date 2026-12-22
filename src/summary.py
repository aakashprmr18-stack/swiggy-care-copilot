"""Small helper: the report scripts record their headline numbers in data/processed/results_summary.json so the
README results table is copied from real runs instead of typed by hand."""
import json
import os

from src.data import ROOT

PATH = os.path.join(ROOT, "data", "processed", "results_summary.json")


def load():
    if os.path.exists(PATH):
        with open(PATH, encoding="utf-8") as f:
            return json.load(f)
    return {}


def record(key, value):
    data = load()
    data[key] = value
    with open(PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, sort_keys=True)
