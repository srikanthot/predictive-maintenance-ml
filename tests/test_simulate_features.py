import numpy as np
import pandas as pd

from predmaint.features import FEATURES, build_features, label
from predmaint.simulate import FAULTS, GASES, SimConfig, faa, simulate


def test_faa_is_one_at_110c_and_doubles_about_every_6c():
    assert faa(np.array([110.0]))[0] == 1.0
    assert 1.8 < faa(np.array([116.0]))[0] < 2.2


def test_deterministic():
    cfg = SimConfig(n_assets=10, days=100, seed=1)
    pd.testing.assert_frame_equal(simulate(cfg), simulate(cfg))


def test_fleet_shape(fleet):
    assert fleet.groupby("asset_id")["date"].is_monotonic_increasing.all()
    per_asset = fleet.groupby("asset_id")
    assert (per_asset["failed"].sum() <= 1).all()
    failed_assets = per_asset["failed"].max()
    assert (per_asset["will_fail"].first() == failed_assets).all()
    # data stops on the failure day
    last = fleet.groupby("asset_id").tail(1)
    assert (fleet[fleet.failed == 1].index.isin(last.index)).all()
    assert set(fleet.loc[fleet.failed == 1, "fault_mode"]) <= set(FAULTS)
    sampled = fleet["h2_ppm"].notna().mean()
    assert 0.02 < sampled < 0.06  # about monthly


def test_features_have_no_gaps_and_no_lookahead(fleet):
    sub = fleet[fleet.asset_id.isin(fleet.asset_id.unique()[:8])]
    f = build_features(sub)
    assert list(f.columns) == FEATURES and not f.isna().any().any()
    cut = sub.groupby("asset_id")["date"].transform(lambda d: d.iloc[len(d) // 2])
    early = sub[sub["date"] <= cut]
    pd.testing.assert_frame_equal(build_features(early), f.loc[early.index])


def test_gas_results_carry_forward_until_next_sample(fleet):
    one = fleet[fleet.asset_id == fleet.asset_id.iloc[0]]
    f = build_features(one)
    samples = one.index[one["h2_ppm"].notna()]
    first, second = samples[0], samples[1]
    between = one.loc[first:second].index[:-1]
    assert np.allclose(f.loc[between, "h2_log"], np.log1p(one.loc[first, "h2_ppm"]))
    assert f.loc[first, "days_since_sample"] == 0
    assert all(g + "_change" in f for g in GASES)


def test_label_marks_the_30_days_before_failure(fleet):
    y = label(fleet)
    asset = fleet.loc[fleet.failed == 1, "asset_id"].iloc[0]
    rows = fleet[fleet.asset_id == asset]
    assert y[rows.index].sum() == 30
    assert y[rows.index[-1]] == 0  # the failure day itself
    assert y[fleet.will_fail == 0].sum() == 0
