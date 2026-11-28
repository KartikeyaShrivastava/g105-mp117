"""The seven data-problem checks. Every answer in findings.yaml comes from here."""
import numpy as np
import pandas as pd

from .cleaning import normalize_level


def _num_cols(df, params):
    return params["columns"]["numeric"] + [params["columns"]["target"]]


def check_leaking_column(train, holdout, params):
    target = params["columns"]["target"]
    missing_in_holdout = [c for c in train.columns if c not in holdout.columns and c != target]
    # a numeric column that almost equals the target is also a leak
    suspects = []
    for c in params["columns"]["numeric"]:
        if train[c].corr(train[target]) > 0.98:
            suspects.append(c)
    leaks = missing_in_holdout + suspects
    if leaks:
        return {"present": True, "column": leaks[0]}
    return {"present": False, "column": None}


def check_unit_mixup(train, params):
    group = params["columns"]["group"]
    factors = params["cleaning"]["unit_factors"]
    for col in _num_cols(train, params):
        med = train.groupby(group)[col].median()
        base = med.median()
        if base == 0:
            continue
        for g, m in med.items():
            ratio = m / base
            for f in factors:
                if abs(ratio / f - 1) < 0.25:      # group is f times bigger
                    return {"present": True, "column": col, "group_value": g, "factor": f}
                if abs(ratio * f - 1) < 0.25:      # group is f times smaller
                    return {"present": True, "column": col, "group_value": g, "factor": 1 / f}
    return {"present": False, "column": None, "group_value": None, "factor": None}


def check_sentinel_value(train, later, params):
    cands = params["cleaning"]["sentinel_candidates"]
    min_count = params["cleaning"]["sentinel_min_count"]
    for col in params["columns"]["numeric"]:
        counts = train[col].value_counts()
        for v in cands:
            n = int(counts.get(v, 0))
            outside_clean_range = v < later[col].min() or v > later[col].max()
            if n >= min_count and outside_clean_range:
                return {"present": True, "column": col, "value": v, "count": n}
    return {"present": False, "column": None, "value": None, "count": None}


def check_duplicate_rows(train):
    n = int(train.duplicated().sum())
    return {"present": n > 0, "count": n if n > 0 else None}


def check_stuck_sensor(train, params):
    df = train.drop_duplicates().sort_values(["date", "record_id"], kind="stable")
    min_rows = params["cleaning"]["stuck_min_rows"]
    for col in params["columns"]["numeric"]:
        run_id = (df[col] != df[col].shift()).cumsum()
        runs = df.groupby(run_id).agg(n=(col, "size"), start=("date", "first"), end=("date", "last"))
        longest = runs.sort_values("n").iloc[-1]
        if longest["n"] >= min_rows and longest["start"] != longest["end"]:
            return {"present": True, "column": col,
                    "start_date": str(longest["start"]), "end_date": str(longest["end"])}
    return {"present": False, "column": None, "start_date": None, "end_date": None}


def check_target_typos(train, params):
    target = params["columns"]["target"]
    med = train[target].median()
    n = int((train.drop_duplicates()[target] > params["cleaning"]["typo_ratio"] * med).sum())
    return {"present": n > 0, "count": n if n > 0 else None}


def check_spelling_variants(train, later, params):
    for col in params["columns"]["categorical"]:
        true_levels = sorted(later[col].dropna().unique())
        raw_levels = train[col].dropna().unique()
        fixed = {normalize_level(v, true_levels) for v in raw_levels}
        if len(raw_levels) > len(true_levels):
            return {"present": True, "column": col, "true_levels": len(fixed - {None})}
    return {"present": False, "column": None, "true_levels": None}


def run_all_checks(train, later, holdout, params):
    return {
        "leaking_column": check_leaking_column(train, holdout, params),
        "unit_mixup": check_unit_mixup(train, params),
        "sentinel_value": check_sentinel_value(train, later, params),
        "duplicate_rows": check_duplicate_rows(train),
        "stuck_sensor": check_stuck_sensor(train, params),
        "target_typos": check_target_typos(train, params),
        "spelling_variants": check_spelling_variants(train, later, params),
    }
