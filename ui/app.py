"""Streamlit: daily inspection list, asset drill-down, and model vs condition limits.

streamlit run ui/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from predmaint import report as report_mod  # noqa: E402
from predmaint.features import build_features  # noqa: E402
from predmaint.rules import LIMITS, evaluate  # noqa: E402

ARTIFACTS, REPORTS = ROOT / "artifacts", ROOT / "reports"
st.set_page_config(page_title="Transformer fleet health", layout="wide")
st.title("Transformer fleet health")

if not (ARTIFACTS / "model.joblib").exists():
    st.info("No trained model yet.")
    if st.button("Train now"):
        from predmaint.simulate import SimConfig
        from predmaint.train import run, save

        with st.spinner("Simulating two years for 600 transformers and training (about a minute)"):
            result = run(SimConfig())
            save(result, ARTIFACTS, REPORTS)
            report_mod.write(result.report, result.scored, result.threshold, REPORTS)
        st.rerun()
    st.stop()


@st.cache_data
def load() -> tuple[pd.DataFrame, float, dict]:
    scored = pd.read_parquet(ARTIFACTS / "scored.parquet")
    threshold = joblib.load(ARTIFACTS / "model.joblib")["threshold"]
    feats = build_features(scored)
    fired = evaluate(feats)
    scored["limits_hit"] = fired[list(LIMITS)].apply(lambda r: ", ".join(LIMITS[k][2] for k in r.index[r]), axis=1)
    return scored, threshold, json.loads((REPORTS / "metrics.json").read_text())


scored, threshold, metrics = load()
dates = sorted(scored["date"].dt.date.unique())
inspect_tab, asset_tab, compare_tab = st.tabs(["Inspection list", "Asset", "Model vs limits"])

with inspect_tab:
    day = st.select_slider("Day", options=dates, value=dates[len(dates) // 2])
    today = scored[scored["date"].dt.date == day].sort_values("risk", ascending=False)
    flagged = today[today["risk"] >= threshold]
    c1, c2, c3 = st.columns(3)
    c1.metric("Assets in service", len(today))
    c2.metric("Above threshold", len(flagged))
    c3.metric("Of those, fail within 30 days", int(flagged["label_fail_30d"].sum()))
    st.dataframe(
        today.head(25)[
            [
                "asset_id",
                "kva",
                "age_years",
                "risk",
                "load_pu",
                "top_oil_c",
                "hot_spot_c",
                "limits_hit",
                "label_fail_30d",
            ]
        ].rename(columns={"label_fail_30d": "fails within 30d (truth)"}),
        hide_index=True,
        use_container_width=True,
        column_config={"risk": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.3f")},
    )

with asset_tab:
    failing = sorted(scored.loc[scored["will_fail"] == 1, "asset_id"].unique())
    others = sorted(set(scored["asset_id"]) - set(failing))
    asset = st.selectbox("Asset (failing units first)", failing + others)
    a = scored[scored["asset_id"] == asset].set_index("date").sort_index()
    st.caption(
        f"{a['kva'].iloc[0]} kVA, {a['age_years'].iloc[-1]:.0f} years old, "
        f"fault mode: {a['fault_mode'].iloc[0] or 'none'}, fails: {'yes' if a['will_fail'].iloc[0] else 'no'}"
    )
    st.line_chart(a[["risk"]].assign(threshold=threshold), height=220)
    st.line_chart(a[["top_oil_c", "hot_spot_c", "ambient_c"]], height=220)
    st.line_chart(a[["h2_ppm", "ch4_ppm", "c2h4_ppm", "c2h2_ppm"]].dropna(), height=220)

with compare_tab:
    st.markdown(report_mod.model_card(metrics).split("## Results on the test period")[1].split("## Limits")[0])
    for img in sorted(REPORTS.glob("asset_*.png")):
        st.image(str(img))
