"""Cleaning rules for the tea-plucking data. Used by training AND the API."""
import numpy as np
import pandas as pd

SENTINEL_COLUMN = "bush_age_yr"
SENTINEL_VALUE = -1


def normalize_level(value, canonical):
    """'FIRST', ' second', 'sec.', 'mon.' -> 'second' ... Unknown -> None."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    s = str(value).strip().lower().rstrip(".").strip()
    if len(s) < 3:
        return None
    for level in canonical:
        if level.lower().startswith(s):
            return level
    return None


def normalize_column(series, canonical):
    return series.map(lambda v: normalize_level(v, canonical))


def clean(df, params, drop_duplicates=True):
    """Return a cleaned copy.

    - drop exact duplicate rows
    - spelling variants -> canonical levels (flush, section)
    - sentinel -1 in bush_age_yr -> NaN (the model pipeline imputes it)
    """
    out = df.copy()
    if drop_duplicates:
        out = out.drop_duplicates().reset_index(drop=True)
    for col in params["columns"]["categorical"]:
        if col in out.columns:
            out[col] = normalize_column(out[col], params["levels"][col])
    if SENTINEL_COLUMN in out.columns:
        out[SENTINEL_COLUMN] = out[SENTINEL_COLUMN].where(
            out[SENTINEL_COLUMN] != SENTINEL_VALUE, np.nan
        )
    return out


def sort_by_date(df):
    return df.sort_values(["date", "record_id"], kind="stable").reset_index(drop=True)
