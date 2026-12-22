"""Tiny helpers to write Markdown tables from DataFrames (no tabulate dependency)."""
import numpy as np
import pandas as pd


def _fmt(v, digits=4):
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "NaN"
        return f"{v:.{digits}f}".rstrip("0").rstrip(".") if abs(v) < 1e15 else str(v)
    return str(v)


def md_table(df, index=True, digits=4, index_name=""):
    """Render a DataFrame as a GitHub-flavoured Markdown table."""
    d = df.copy()
    if index:
        d = d.reset_index()
        first = d.columns[0]
        d = d.rename(columns={first: index_name or (first if first != "index" else "")})
    header = "| " + " | ".join(str(c) for c in d.columns) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    rows = ["| " + " | ".join(_fmt(v, digits) for v in r) + " |" for r in d.itertuples(index=False, name=None)]
    return "\n".join([header, sep] + rows)


def write(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text.rstrip() + "\n")
