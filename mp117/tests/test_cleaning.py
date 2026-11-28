import numpy as np
import pandas as pd

from mp117.checks import check_duplicate_rows, check_sentinel_value, check_spelling_variants
from mp117.cleaning import clean, normalize_level


def test_normalize_level_handles_messy_spellings():
    levels = ["first", "second", "monsoon"]
    assert normalize_level(" FIRST", levels) == "first"
    assert normalize_level("sec.", levels) == "second"
    assert normalize_level("mon.", levels) == "monsoon"
    assert normalize_level("banana", levels) is None


def test_clean_removes_duplicates_sentinel_and_spelling(raw_df, params):
    dirty = raw_df.copy()
    dirty.loc[0, "bush_age_yr"] = -1
    dirty.loc[1, "flush"] = " Second"
    dirty = pd.concat([dirty, dirty.iloc[[2, 3]]], ignore_index=True)       # 2 extra copies
    out = clean(dirty, params)
    assert len(out) == len(raw_df)
    assert np.isnan(out.loc[0, "bush_age_yr"])
    assert out.loc[1, "flush"] == "second"
    assert set(out["flush"]) <= {"first", "second", "monsoon"}


def test_checks_find_planted_problems(raw_df, params):
    dirty = raw_df.copy()
    dirty.loc[:9, "bush_age_yr"] = -1                                       # 10 sentinels
    dirty.loc[:5, "flush"] = "FIRST"
    dirty = pd.concat([dirty, dirty.iloc[[5, 6, 7]]], ignore_index=True)    # 3 duplicates
    assert check_duplicate_rows(dirty) == {"present": True, "count": 3}
    s = check_sentinel_value(dirty, raw_df, params)
    assert s["present"] and s["column"] == "bush_age_yr" and s["value"] == -1
    assert check_spelling_variants(dirty, raw_df, params)["true_levels"] == 3
