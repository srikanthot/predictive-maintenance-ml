"""Command line.

python -m predmaint train [--assets 600] [--seed 5]     # -> artifacts/, reports/
python -m predmaint rank --date 2026-07-01 [--top 20]    # inspection list for a day
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="predmaint")
    sub = parser.add_subparsers(dest="command", required=True)
    p_train = sub.add_parser("train", help="simulate the fleet, train, evaluate and save")
    p_train.add_argument("--assets", type=int, default=600)
    p_train.add_argument("--seed", type=int, default=5)
    p_train.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    p_train.add_argument("--reports", type=Path, default=Path("reports"))
    p_rank = sub.add_parser("rank", help="assets above the alert threshold on a date, highest risk first")
    p_rank.add_argument("--date", required=True)
    p_rank.add_argument("--top", type=int, default=20)
    p_rank.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    args = parser.parse_args(argv)

    if args.command == "train":
        from predmaint import report
        from predmaint.simulate import SimConfig
        from predmaint.train import run, save

        result = run(SimConfig(n_assets=args.assets, seed=args.seed))
        save(result, args.artifacts, args.reports)
        report.write(result.report, result.scored, result.threshold, args.reports)
        print(json.dumps(result.report["test"], indent=2))
        return 0

    bundle = joblib.load(args.artifacts / "model.joblib")
    scored = pd.read_parquet(args.artifacts / "scored.parquet")
    day = scored[scored["date"] == pd.Timestamp(args.date)]
    if day.empty:
        parser.error(f"no scored data for {args.date}")
    flagged = day[day["risk"] >= bundle["threshold"]].sort_values("risk", ascending=False).head(args.top)
    print(flagged[["asset_id", "kva", "age_years", "risk", "hot_spot_c", "top_oil_c"]].to_string(index=False))
    print(f"{len(flagged)} of {len(day)} assets above the threshold {bundle['threshold']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
