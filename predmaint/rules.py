"""Fixed condition limits, the way many maintenance teams flag units today.
The limits are illustrative values chosen on the training and validation periods of this
simulated fleet (each one on its own, for the lowest cost); they are not taken from a standard."""

from __future__ import annotations

import numpy as np
import pandas as pd

LIMITS = {
    "acetylene": ("c2h2_log", np.log1p(1.0), "acetylene above 1 ppm"),
    "tdcg": ("tdcg_ppm", 900.0, "total combustible gas above 900 ppm"),
    "hot_spot": ("hot_spot_max_7d", 105.0, "hot spot above 105 C in the last week"),
    "moisture": ("moisture_ppm", 25.0, "water in oil above 25 ppm"),
}


def evaluate(f: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({name: f[col] > limit for name, (col, limit, _) in LIMITS.items()}, index=f.index)
    out["alert"] = out.any(axis=1)
    return out
