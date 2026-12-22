import numpy as np
import pandas as pd

from predmaint import evaluate, rules
from predmaint.features import FEATURES


def frame(asset_days: dict[str, int], fail: set[str]) -> pd.DataFrame:
    rows = []
    for asset, n in asset_days.items():
        for d in range(n):
            rows.append(
                {
                    "asset_id": asset,
                    "date": pd.Timestamp("2026-01-01") + pd.Timedelta(days=d),
                    "failed": int(asset in fail and d == n - 1),
                }
            )
    return pd.DataFrame(rows)


def test_caught_lead_and_false_inspections():
    f = frame({"A": 100, "B": 100}, fail={"A"})
    alert = np.zeros(len(f), bool)
    alert[(f.asset_id == "A") & (f.date == "2026-03-21")] = True  # A fails 2026-04-10, 20 days later
    alert[(f.asset_id == "B") & (f.date == "2026-02-01")] = True  # B never fails
    out = evaluate.asset_outcomes(f, alert)
    assert out["failures"] == 1 and out["caught"] == 1 and out["median_lead_days"] == 20
    assert out["inspections"] == 2 and out["inspection_precision"] == 0.5
    assert out["cost"] == 2 * evaluate.INSPECTION_COST


def test_missed_failure_and_early_alert():
    f = frame({"A": 100}, fail={"A"})
    alert = (f.date == "2026-01-10").to_numpy()  # 89 days early: outside the 30-day window
    out = evaluate.asset_outcomes(f, alert)
    assert out["caught"] == 0 and out["cost"] == evaluate.INSPECTION_COST + evaluate.FAILURE_COST


def test_repeated_alerts_count_once_per_block():
    f = frame({"B": 30}, fail=set())
    assert evaluate.asset_outcomes(f, np.ones(len(f), bool))["inspections"] == 1


def test_best_threshold_prefers_cheap_option():
    f = frame({"A": 60, "B": 60}, fail={"A"})
    score = np.where((f.asset_id == "A") & (f.date >= "2026-02-10"), 0.9, 0.1)
    assert evaluate.best_threshold(f, score) > 0.1


def test_limits():
    base = dict.fromkeys(FEATURES, 0.0)
    f = pd.DataFrame([{**base, "c2h2_log": 2.0}, {**base, "hot_spot_max_7d": 120.0}, base])
    out = rules.evaluate(f)
    assert out.loc[0, "acetylene"] and out.loc[1, "hot_spot"] and not out.loc[2, "alert"]
