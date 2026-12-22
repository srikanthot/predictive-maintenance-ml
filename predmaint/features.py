"""Point-in-time features per asset and day. Rolling windows end at the current
day and gas results are carried forward from the last sample, so nothing uses
data from after the day being scored."""

from __future__ import annotations

import numpy as np
import pandas as pd

from predmaint.simulate import GASES, faa

HORIZON_DAYS = 30
MOISTURE_BEFORE_FIRST_SAMPLE = 15.0  # fixed prior; a fleet statistic here would leak later data

FEATURES = [
    "age_years",
    "kva",
    "load_7d",
    "peak_load_30d",
    "ambient_7d",
    "hot_spot_7d",
    "hot_spot_max_7d",
    "oil_rise_ratio",
    "gradient_ratio",
    "faa_30d",
    "loss_of_life_days",
    "days_since_sample",
    "tdcg_ppm",
    "moisture_ppm",
    "moisture_change",
    *[f"{g}_log" for g in GASES],
    *[f"{g}_change" for g in GASES],
    "c2h2_present",
]


def _per_asset(df: pd.DataFrame, column: str, window: int, how: str, shift: int = 0) -> pd.Series:
    g = df.groupby("asset_id", sort=False)[column]
    return g.transform(lambda s: s.shift(shift).rolling(window, min_periods=1).agg(how))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["asset_id", "date"], kind="stable")
    f = pd.DataFrame(index=df.index)
    f["age_years"] = df["age_years"]
    f["kva"] = df["kva"]
    f["load_7d"] = _per_asset(df, "load_pu", 7, "mean")
    f["peak_load_30d"] = _per_asset(df, "peak_load_pu", 30, "max")
    f["ambient_7d"] = _per_asset(df, "ambient_c", 7, "mean")
    f["hot_spot_7d"] = _per_asset(df, "hot_spot_c", 7, "mean")
    f["hot_spot_max_7d"] = _per_asset(df, "hot_spot_c", 7, "max")

    # thermal behaviour normalised by load, against the asset's own history:
    # last 7 days compared with the median of days 30-120 ago
    w = df[["asset_id"]].copy()
    w["oil_k"] = (df["top_oil_c"] - df["ambient_c"]) / df["load_pu"].clip(lower=0.2) ** 2
    w["grad_k"] = (df["hot_spot_c"] - df["top_oil_c"]) / df["load_pu"].clip(lower=0.2) ** 1.6
    for name, col in (("oil_rise_ratio", "oil_k"), ("gradient_ratio", "grad_k")):
        recent = _per_asset(w, col, 7, "mean")
        baseline = _per_asset(w, col, 90, "median", shift=30)
        f[name] = (recent / baseline).fillna(1.0).clip(0.3, 4)

    w["faa"] = faa(df["hot_spot_c"].to_numpy())
    f["faa_30d"] = _per_asset(w, "faa", 30, "mean")
    f["loss_of_life_days"] = w.groupby("asset_id", sort=False)["faa"].cumsum()

    # dissolved gas: carry the last result forward, and compare with the sample before it
    sampled = df["h2_ppm"].notna()
    sample_no = sampled.groupby(df["asset_id"]).cumsum()
    last_sample_day = df["date"].where(sampled).groupby(df["asset_id"]).ffill()
    f["days_since_sample"] = (df["date"] - last_sample_day).dt.days.fillna(365)
    for g in [*GASES, "moisture"]:
        col = f"{g}_ppm"
        values = df.loc[sampled, ["asset_id", col]]
        previous = values.groupby("asset_id")[col].shift()
        last = df[col].groupby(df["asset_id"]).ffill()
        prev = previous.reindex(df.index).groupby(df["asset_id"]).ffill()
        change = np.log1p(last) - np.log1p(prev)
        if g == "moisture":
            f["moisture_ppm"] = last.fillna(MOISTURE_BEFORE_FIRST_SAMPLE)
            f["moisture_change"] = (last - prev).fillna(0)
        else:
            f[f"{g}_log"] = np.log1p(last).fillna(0)
            f[f"{g}_change"] = change.fillna(0)
    f["tdcg_ppm"] = sum(np.expm1(f[f"{g}_log"]) for g in ("h2", "ch4", "c2h4", "c2h2", "co"))
    f["c2h2_present"] = (np.expm1(f["c2h2_log"]) > 1.0).astype(int)
    f.loc[sample_no.eq(0), [c for c in f.columns if c.endswith(("_log", "_change"))]] = 0
    return f.loc[df.index, FEATURES].reindex(df.index)


def label(df: pd.DataFrame, horizon: int = HORIZON_DAYS) -> pd.Series:
    """1 if the asset fails within the next ``horizon`` days (the failure day itself excluded)."""
    fail_date = df.loc[df["failed"] == 1].set_index("asset_id")["date"]
    days_to_fail = (df["asset_id"].map(fail_date) - df["date"]).dt.days
    return days_to_fail.between(1, horizon).astype(int)
