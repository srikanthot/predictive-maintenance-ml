"""Synthetic daily condition data for a fleet of oil-filled distribution transformers.

Per asset and day: load, ambient temperature, top-oil and hot-spot temperature,
and a dissolved-gas sample about once a month. Temperatures follow the usual
shape of transformer thermal models (oil rise grows with the square of load,
hot-spot gradient with load to the power 1.6); insulation ageing uses the
ageing-acceleration factor exp(15000/383 - 15000/(hot_spot + 273)).

Some assets develop a fault and fail. Each fault mode leaves its own trace in
the weeks before failure:

* thermal  - hot-spot creeps up, methane and ethylene rise
* arcing   - acetylene appears and grows, a few short temperature spikes
* cooling  - top oil runs hotter than the load explains (fan or radiator problem)
* moisture - water in oil and carbon oxides climb

Other assets show the same early signs and recover (maintenance, or a fault
that stops developing). Every number is generated; no utility data is used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

START = pd.Timestamp("2025-01-01")
FAULTS = ("thermal", "arcing", "cooling", "moisture")
GASES = ("h2", "ch4", "c2h4", "c2h2", "co", "co2")


@dataclass(frozen=True)
class SimConfig:
    n_assets: int = 600
    days: int = 730
    seed: int = 5
    failure_share: float = 0.18  # assets that fail during the period
    false_start_share: float = 0.12  # assets that show early signs and recover


def faa(hot_spot_c: np.ndarray) -> np.ndarray:
    """Ageing acceleration factor relative to a 110 C hot spot."""
    return np.exp(15000 / 383 - 15000 / (hot_spot_c + 273))


def _asset(i: int, cfg: SimConfig, rng: np.random.Generator) -> pd.DataFrame:
    days = np.arange(cfg.days)
    doy = (START + pd.to_timedelta(days, "D")).day_of_year.to_numpy()
    kva = rng.choice([300, 500, 750, 1000])
    age = rng.uniform(1, 40)
    climate = rng.normal(0, 3)
    ambient = 18 + climate + 12 * np.sin(2 * np.pi * (doy - 110) / 365) + rng.normal(0, 3, cfg.days)
    base_load = rng.uniform(0.45, 0.85)
    summer = 0.15 * np.sin(2 * np.pi * (doy - 110) / 365).clip(0)
    load = (base_load + summer + rng.normal(0, 0.06, cfg.days)).clip(0.1, 1.5)
    peak = load * rng.uniform(1.15, 1.4, cfg.days)

    oil_rise_rated = rng.uniform(50, 58)
    gradient_rated = rng.uniform(18, 24)
    top_oil = ambient + oil_rise_rated * load**2 * 0.85 + rng.normal(0, 1.5, cfg.days)
    hot_spot = top_oil + gradient_rated * load**1.6 + rng.normal(0, 1.0, cfg.days)
    moisture = rng.uniform(8, 18) + 0.15 * age + rng.normal(0, 1, cfg.days)

    gas_base = {
        "h2": rng.lognormal(3.0, 0.4),
        "ch4": rng.lognormal(2.6, 0.4),
        "c2h4": rng.lognormal(2.0, 0.5),
        "c2h2": rng.uniform(0, 0.5),
        "co": rng.lognormal(5.2, 0.3) * (1 + age / 40),
        "co2": rng.lognormal(7.4, 0.3) * (1 + age / 40),
    }
    gases = {g: np.full(cfg.days, v) * (1 + 0.002 * days * rng.uniform(0, 1)) for g, v in gas_base.items()}

    fault, fail_day = "", None
    u = rng.random()
    developing = u < cfg.failure_share + cfg.false_start_share
    if developing:
        fault = str(rng.choice(FAULTS, p=[0.35, 0.2, 0.25, 0.2]))
        lead = int(rng.integers(25, 120))
        end = int(rng.integers(lead + 30, cfg.days + 60))
        onset = end - lead
        fails = u < cfg.failure_share
        if not fails:  # early signs that stop part-way and recover
            end = onset + int(lead * rng.uniform(0.3, 0.7))
        ramp = np.clip((days - onset) / lead, 0, None)
        if not fails:
            ramp = np.where(days <= end, ramp, np.clip(ramp[min(end, cfg.days - 1)] - (days - end) / 20, 0, None))
        ramp = ramp**1.5
        if fault == "thermal":
            hot_spot = hot_spot + 25 * ramp
            top_oil = top_oil + 8 * ramp
            gases["ch4"] = gases["ch4"] * (1 + 12 * ramp)
            gases["c2h4"] = gases["c2h4"] * (1 + 25 * ramp)
            gases["h2"] = gases["h2"] * (1 + 3 * ramp)
        elif fault == "arcing":
            gases["c2h2"] = gases["c2h2"] + 40 * ramp
            gases["h2"] = gases["h2"] * (1 + 10 * ramp)
            spikes = (rng.random(cfg.days) < 0.08 * (ramp > 0)) * rng.uniform(5, 15, cfg.days)
            hot_spot = hot_spot + spikes
        elif fault == "cooling":
            top_oil = top_oil + 18 * ramp * (0.5 + load)
            hot_spot = hot_spot + 20 * ramp * (0.5 + load)
            gases["c2h4"] = gases["c2h4"] * (1 + 4 * ramp)
        else:  # moisture / paper degradation
            moisture = moisture + 25 * ramp
            gases["co"] = gases["co"] * (1 + 3 * ramp)
            gases["co2"] = gases["co2"] * (1 + 2.5 * ramp)
        if fails and end < cfg.days:
            fail_day = end

    # a dissolved-gas sample every 20-40 days, with lab noise
    sampled = np.zeros(cfg.days, bool)
    d = int(rng.integers(0, 30))
    while d < cfg.days:
        sampled[d] = True
        d += int(rng.integers(20, 41))
    frame = pd.DataFrame(
        {
            "asset_id": f"TX{i:04d}",
            "date": START + pd.to_timedelta(days, "D"),
            "kva": kva,
            "age_years": np.round(age + days / 365, 2),
            "load_pu": load.round(3),
            "peak_load_pu": peak.round(3),
            "ambient_c": ambient.round(1),
            "top_oil_c": top_oil.round(1),
            "hot_spot_c": hot_spot.round(1),
            "moisture_ppm": np.where(sampled, (moisture * rng.normal(1, 0.05, cfg.days)).round(1), np.nan),
        }
    )
    for g in GASES:
        noisy = gases[g] * rng.lognormal(0, 0.1, cfg.days)
        frame[f"{g}_ppm"] = np.where(sampled, noisy.round(1), np.nan)
    frame["fault_mode"] = fault
    frame["failed"] = 0
    if fail_day is not None:
        frame = frame.iloc[: fail_day + 1].copy()  # the unit is replaced after failing
        frame.iloc[-1, frame.columns.get_loc("failed")] = 1
    frame["will_fail"] = int(fail_day is not None)
    return frame


def simulate(cfg: SimConfig | None = None) -> pd.DataFrame:
    """One row per asset per day, ending on the failure day for assets that fail."""
    cfg = cfg or SimConfig()
    rng = np.random.default_rng(cfg.seed)
    return pd.concat([_asset(i, cfg, rng) for i in range(cfg.n_assets)], ignore_index=True)
