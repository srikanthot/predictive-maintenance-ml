"""Model card and charts from a training run."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


def asset_chart(scored: pd.DataFrame, asset_id: str, threshold: float, path: Path) -> None:
    a = scored[scored["asset_id"] == asset_id].sort_values("date")
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 6.2), dpi=130, sharex=True)
    axes[0].plot(a["date"], a["risk"], color="#c0392b", linewidth=1.6, label="30-day failure risk")
    axes[0].axhline(threshold, color="grey", linestyle="--", linewidth=1, label="alert threshold")
    axes[0].set_ylabel("risk")
    axes[0].legend(loc="upper left", fontsize=8)
    axes[1].plot(a["date"], a["top_oil_c"], label="top oil", linewidth=1)
    axes[1].plot(a["date"], a["hot_spot_c"], label="hot spot", linewidth=1)
    axes[1].set_ylabel("deg C")
    axes[1].legend(loc="upper left", fontsize=8)
    gases = a.dropna(subset=["h2_ppm"])
    for g in ("h2", "ch4", "c2h4", "c2h2"):
        axes[2].plot(gases["date"], gases[f"{g}_ppm"], marker="o", markersize=3, linewidth=1, label=g.upper())
    axes[2].set_yscale("symlog")
    axes[2].set_ylabel("ppm")
    axes[2].legend(loc="lower left", fontsize=8, ncol=4)
    if a["will_fail"].iloc[0] and len(a):
        fail_day = a["date"].max() + pd.Timedelta(days=1)
        for ax in axes:
            ax.axvline(fail_day, color="black", linewidth=1)
        axes[2].annotate("failure", (fail_day, 0.02), xycoords=("data", "axes fraction"), fontsize=8, ha="right")
    mode = a["fault_mode"].iloc[0] or "none"
    axes[0].set_title(f"{asset_id}: fault mode {mode}")
    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def model_card(report: dict) -> str:
    m, r = report["test"]["model"], report["test"]["rules"]

    def row(name, x, auc):
        return (
            f"| {name} | {auc:.3f} | {x['caught']}/{x['failures']} | {x['median_lead_days']:.0f} | "
            f"{x['inspections']} | {x['inspection_precision']:.0%} | "
            f"{x['false_inspections_per_100_assets_month']} | ${x['cost']:,} |"
        )

    modes = sorted(m["caught_by_mode"])
    d = report["data"]
    return (
        "\n".join(
            [
                "# Model card: 30-day transformer failure risk",
                "",
                "**Use**: rank transformers for inspection; a crew visit is scheduled when the risk crosses "
                "the threshold.",
                "**Not for**: deciding to leave a unit in service without inspection, or for units unlike "
                "the training fleet.",
                "",
                "## Data",
                f"- {d['assets']} simulated transformers, {d['asset_days']:,} asset-days, {d['failures']} failures "
                f"({', '.join(f'{k} {v}' for k, v in d['failures_by_mode'].items())})",
                "- Train 2025, threshold chosen on Jan-Mar 2026, test Apr-Nov 2026 (December left out: labels unknown)",
                "",
                "## Results on the test period",
                f"Costs: ${report['costs']['inspection']:,.0f} per inspection, "
                f"${report['costs']['missed_failure']:,.0f} per failure without warning. "
                "Repeated alerts on one unit count as one inspection per 30 days.",
                "",
                "| Approach | PR-AUC | Failures warned | Median lead (days) | Inspections | Useful | "
                "False per 100 units/month | Cost |",
                "|---|---|---|---|---|---|---|---|",
                row("Condition limits", r, report["pr_auc"]["rules"]),
                row("Gradient boosting", m, report["pr_auc"]["model"]),
                "",
                "Failures warned by fault mode: "
                + "; ".join(f"{k} {m['caught_by_mode'][k]} (limits {r['caught_by_mode'].get(k, '-')})" for k in modes),
                "",
                "Most important features: "
                + ", ".join(f"`{f['feature']}`" for f in report["feature_importance"][:6])
                + ".",
                "",
                "## Limits",
                "- Simulated fleet: fault signatures are cleaner and more consistent than real ones.",
                "- Gas samples are monthly; a fault that develops between samples is seen late.",
                "- An inspection is counted as useful only if the unit fails within 30 days; "
                "earlier warnings that lead to a repair would look like false alarms here.",
            ]
        )
        + "\n"
    )


def write(report: dict, scored: pd.DataFrame, threshold: float, reports: Path) -> None:
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "model_card.md").write_text(model_card(report))
    for mode in ("cooling", "arcing"):
        failing = scored[(scored["fault_mode"] == mode) & (scored["will_fail"] == 1)]
        if failing.empty:
            continue
        span = failing.groupby("asset_id")["date"].agg(["min", "max"])
        span = span[span["max"] >= "2026-05-15"]  # fails in the test period with history before it
        if len(span):
            asset = (span["max"] - span["min"]).idxmax()
            asset_chart(scored, asset, threshold, reports / f"asset_{mode}.png")
