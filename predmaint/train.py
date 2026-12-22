"""Train on 2025, pick the alert threshold on Jan-Mar 2026, test on Apr-Nov 2026.

The last 30 days are left out of the test period: an asset that is healthy in
the final month may still fail just after the data ends, so its label is unknown.
"""

from __future__ import annotations

import json
import platform
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance

from predmaint import __version__, evaluate, rules
from predmaint.features import FEATURES, HORIZON_DAYS, build_features, label
from predmaint.simulate import SimConfig, simulate


@dataclass
class Result:
    report: dict
    model: HistGradientBoostingClassifier
    threshold: float
    scored: pd.DataFrame = field(repr=False)


def periods(dates: pd.Series, val_start: str, test_start: str, horizon: int = HORIZON_DAYS) -> dict:
    end = dates.max() - pd.Timedelta(days=horizon)
    return {
        "train": dates < val_start,
        "validation": (dates >= val_start) & (dates < test_start),
        "test": (dates >= test_start) & (dates <= end),
    }


def run(cfg: SimConfig, val_start: str = "2026-01-01", test_start: str = "2026-04-01") -> Result:
    df = simulate(cfg)
    X = build_features(df)
    y = label(df)
    keep = df["failed"].eq(0)  # the failure day itself is the event, not a prediction row
    masks = {k: v & keep for k, v in periods(df["date"], val_start, test_start).items()}
    eval_frame = {
        k: df.loc[
            m
            | (
                df["failed"].eq(1)
                & (df["date"] >= df.loc[m, "date"].min())
                & (df["date"] <= df.loc[m, "date"].max() + pd.Timedelta(days=HORIZON_DAYS))
            ),
            ["asset_id", "date", "failed"],
        ]
        for k, m in masks.items()
    }

    model = HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=400,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        class_weight="balanced",
        early_stopping=True,
        validation_fraction=0.15,
        random_state=cfg.seed,
    )
    model.fit(X.loc[masks["train"], FEATURES], y[masks["train"]])

    def scores(mask: pd.Series) -> np.ndarray:
        return model.predict_proba(X.loc[mask, FEATURES])[:, 1]

    def frame_scores(name: str, s: np.ndarray) -> np.ndarray:
        # failure-day rows carry no prediction; give them a score of 0
        out = pd.Series(0.0, index=eval_frame[name].index)
        out.loc[X.loc[masks[name]].index] = s
        return out.to_numpy()

    val_s = frame_scores("validation", scores(masks["validation"]))
    threshold = evaluate.best_threshold(eval_frame["validation"], val_s)
    test_s = frame_scores("test", scores(masks["test"]))
    test_frame = eval_frame["test"]
    test_X = X.loc[test_frame.index]
    rule_alert = rules.evaluate(test_X)["alert"].to_numpy() & test_frame["failed"].eq(0).to_numpy()
    y_test = y[masks["test"]].to_numpy()

    report = {
        "version": __version__,
        "data": {
            "assets": int(df["asset_id"].nunique()),
            "asset_days": len(df),
            "failures": int(df["failed"].sum()),
            "failures_by_mode": df.loc[df["failed"] == 1, "fault_mode"].value_counts().to_dict(),
            **{k: {"rows": int(m.sum()), "positive_rows": int(y[m].sum())} for k, m in masks.items()},
        },
        "horizon_days": HORIZON_DAYS,
        "costs": {"inspection": evaluate.INSPECTION_COST, "missed_failure": evaluate.FAILURE_COST},
        "threshold": round(threshold, 4),
        "pr_auc": {
            "model": evaluate.pr_auc(y_test, scores(masks["test"])),
            "rules": evaluate.pr_auc(
                y_test, rules.evaluate(X.loc[masks["test"]])[list(rules.LIMITS)].sum(axis=1).to_numpy()
            ),
        },
        "test": {
            "model": evaluate.asset_outcomes(test_frame, test_s >= threshold),
            "rules": evaluate.asset_outcomes(test_frame, rule_alert),
        },
    }
    report["test"]["model"]["caught_by_mode"] = caught_by_mode(df, test_frame, test_s >= threshold)
    report["test"]["rules"]["caught_by_mode"] = caught_by_mode(df, test_frame, rule_alert)

    pi = permutation_importance(
        model,
        X.loc[masks["validation"], FEATURES],
        y[masks["validation"]],
        scoring="average_precision",
        n_repeats=3,
        random_state=0,
        n_jobs=1,
    )
    importance = pd.Series(pi.importances_mean, index=FEATURES).sort_values(ascending=False)
    report["feature_importance"] = [
        {"feature": k, "importance": round(float(v), 4)} for k, v in importance.head(10).items()
    ]

    scored = df.loc[masks["test"] | masks["validation"]].copy()
    scored["risk"] = scores(masks["test"] | masks["validation"])
    scored["label_fail_30d"] = y[masks["test"] | masks["validation"]]
    return Result(report, model, threshold, scored)


def caught_by_mode(df: pd.DataFrame, frame: pd.DataFrame, alert: np.ndarray) -> dict:
    modes = df.loc[df["failed"] == 1].set_index("asset_id")["fault_mode"]
    out = {}
    for mode in sorted(modes.unique()):
        assets = modes[modes == mode].index
        sub = frame["asset_id"].isin(assets).to_numpy()
        if frame.loc[sub, "failed"].sum() == 0:
            continue
        r = evaluate.asset_outcomes(frame[sub], alert[sub])
        out[mode] = f"{r['caught']}/{r['failures']}"
    return out


def save(result: Result, artifacts: Path, reports: Path) -> None:
    artifacts.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": result.model,
            "threshold": result.threshold,
            "features": FEATURES,
            "meta": {"version": __version__, "sklearn": sklearn.__version__, "python": platform.python_version()},
        },
        artifacts / "model.joblib",
    )
    result.scored.to_parquet(artifacts / "scored.parquet")
    (reports / "metrics.json").write_text(json.dumps(result.report, indent=2, default=str))
