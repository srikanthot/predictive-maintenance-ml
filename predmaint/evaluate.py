"""Fleet-level evaluation. A maintenance planner cares less about per-day accuracy
than about: how many failures got a warning, how many days ahead, and how many
inspections were spent on units that were fine."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

INSPECTION_COST = 800.0  # crew visit, oil sample, thermal scan
FAILURE_COST = 60_000.0  # emergency replacement, outage, overtime


def asset_outcomes(frame: pd.DataFrame, alert: np.ndarray, horizon: int = 30, lead_window: int = 90) -> dict:
    """``frame`` needs asset_id, date, failed, and is restricted to the evaluation period.

    A failure counts as caught if the asset was alerted at least once in the
    ``horizon`` days before it failed. Lead time is measured from the first alert in
    the ``lead_window`` days before a caught failure.
    An alert is false if that asset does not fail within ``horizon`` days of it.
    Repeated daily alerts on the same asset are counted as one inspection per 30 days.
    """
    df = frame[["asset_id", "date", "failed"]].copy()
    df["alert"] = alert
    fail_date = df.loc[df["failed"] == 1].groupby("asset_id")["date"].first()
    df["fail_date"] = df["asset_id"].map(fail_date.to_dict()).astype("datetime64[ns]")
    days_to_fail = (df["fail_date"] - df["date"]).dt.days
    in_window = days_to_fail.between(1, horizon)

    caught, lead = [], []
    in_lead_window = days_to_fail.between(1, lead_window)
    for asset, fd in fail_date.items():
        mine = (df["asset_id"] == asset) & df["alert"]
        hit = bool((mine & in_window).any())
        caught.append(hit)
        if hit:
            lead.append(int((fd - df.loc[mine & in_lead_window, "date"].min()).days))

    # inspections: first alert per asset per 30-day block
    alerted = df[df["alert"]].copy()
    alerted["block"] = (alerted["date"] - df["date"].min()).dt.days // horizon
    visits = alerted.groupby(["asset_id", "block"]).agg(date=("date", "min"), fail_date=("fail_date", "first"))
    useful = ((visits["fail_date"] - visits["date"]).dt.days.between(0, horizon)).sum()
    n_visits = len(visits)
    months = max((df["date"].max() - df["date"].min()).days / 30, 1)
    n_assets = df["asset_id"].nunique()
    missed = len(fail_date) - sum(caught)
    return {
        "failures": int(len(fail_date)),
        "caught": int(sum(caught)),
        "recall": round(sum(caught) / max(len(fail_date), 1), 3),
        "median_lead_days": float(np.median(lead)) if lead else 0.0,
        "inspections": int(n_visits),
        "inspection_precision": round(useful / n_visits, 3) if n_visits else 0.0,
        "false_inspections_per_100_assets_month": round((n_visits - useful) / n_assets * 100 / months, 2),
        "cost": round(INSPECTION_COST * n_visits + FAILURE_COST * missed),
    }


def pr_auc(y: np.ndarray, score: np.ndarray) -> float:
    return round(float(average_precision_score(y, score)), 3)


def best_threshold(frame: pd.DataFrame, score: np.ndarray, candidates: int = 60) -> float:
    """Threshold with the lowest inspection + missed-failure cost on validation data."""
    grid = np.unique(np.quantile(score, np.linspace(0.80, 0.9995, candidates)))
    costs = [asset_outcomes(frame, score >= t)["cost"] for t in grid]
    return float(grid[int(np.argmin(costs))])
