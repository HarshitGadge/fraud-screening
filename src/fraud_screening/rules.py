"""Transparent screening rules, written in SQL and run in DuckDB."""

from __future__ import annotations

import re
from importlib.resources import files

import duckdb
import pandas as pd

RULES_SQL = files("fraud_screening").joinpath("sql/rules.sql").read_text()


def rule_flags(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per posting: job_id, fraudulent and a boolean column per rule (r1_..., r2_...)."""
    con = duckdb.connect()
    try:
        con.register("postings", frame)
        con.execute(RULES_SQL)
        flags = con.execute("SELECT * FROM rule_flags").df()
    finally:
        con.close()
    for c in rule_columns(flags):
        flags[c] = flags[c].fillna(False).astype(bool)
    return flags


def rule_columns(flags: pd.DataFrame) -> list[str]:
    return [c for c in flags.columns if re.match(r"r\d+_", c)]


def score_rules(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Precision, recall and alert volume for each rule and for 'any rule fires'."""
    flags = rule_flags(frame)
    cols = rule_columns(flags)
    y = flags["fraudulent"].astype(int)
    n_fraud = y.sum()
    rows = []
    masks = {c: flags[c] for c in cols}
    masks["ANY rule fires"] = flags[cols].any(axis=1)
    for name, f in masks.items():
        rows.append(
            {
                "rule": name,
                "flagged": int(f.sum()),
                "flag_rate": float(f.mean()),
                "precision": float(y[f].mean()) if f.any() else float("nan"),
                "recall": float(y[f].sum() / n_fraud) if n_fraud else float("nan"),
            }
        )
    return pd.DataFrame(rows).set_index("rule"), flags
