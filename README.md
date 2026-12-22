# Predictive maintenance for distribution transformers

This project predicts which transformers in a fleet are likely to fail within the next 30 days. The inputs are daily load and temperature data and monthly dissolved-gas samples. The model is compared with fixed condition limits (acetylene, total combustible gas, hot spot, water in oil), which is how many maintenance teams flag units today. Both approaches are judged the way a maintenance planner would judge them: failures warned in time, days of warning, and crew visits spent on units that were fine.

[![ci](https://github.com/srikanthot/predictive-maintenance-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/srikanthot/predictive-maintenance-ml/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue) ![sklearn](https://img.shields.io/badge/scikit--learn-HistGradientBoosting-F7931E)

![Inspection list](docs/inspection_list.png)

## Results (test period April-November 2026)

| Approach | Failures warned | Median warning (days) | Crew visits | Visits that found a failing unit | False visits per 100 units/month | Visit + missed-failure cost |
|---|---|---|---|---|---|---|
| Condition limits | 33 of 43 | 38 | 635 | 6% | 12.2 | $1,108,000 |
| **Gradient boosting** | **40 of 43** | **45** | **161** | **28%** | **2.4** | **$308,800** |

The model warns of more failures than the limits do, with a quarter of the crew visits. By fault mode:

| Fault mode | Model | Limits | Why |
|---|---|---|---|
| Cooling | 11/11 | 5/11 | A failed fan only shows up as top oil running hot *for the load*. A fixed temperature limit can't tell that apart from a hot summer day, but the model's load-normalised oil-rise trend can. |
| Moisture | 9/9 | 8/9 | |
| Thermal | 11/12 | 9/12 | |
| Arcing | 9/11 | 11/11 | Acetylene above 1 ppm is a very specific signal, and the limit catches every case. The model misses two. In practice you would keep that limit alongside the model. |

Costs are illustrative: $800 per inspection and $60,000 per failure without warning. Repeated alerts on one unit count as one visit per 30 days. The data is simulated, so the numbers compare methods on the same fleet; they are not a forecast for a real fleet. Full details are in the [model card](reports/model_card.md) and [`reports/metrics.json`](reports/metrics.json).

![An arcing fault caught weeks ahead](docs/asset.png)

## How it works

**Fleet** (`predmaint/simulate.py`): 600 transformers (300-1000 kVA, 1-40 years old) over two years, with daily load, ambient, top-oil and hot-spot temperature, and a gas and moisture sample every 20-40 days. The temperatures follow the usual shape of transformer thermal models: oil rise grows with the square of load, and the hot-spot gradient with load to the power 1.6. Insulation ageing uses the ageing-acceleration factor `exp(15000/383 − 15000/(θ_hot-spot + 273))`. 101 units fail, each from one of four fault modes, and each mode leaves its own trace in the 25-120 days before failure:

| Mode | Trace |
|---|---|
| Thermal | hot spot creeps up; methane and ethylene rise |
| Arcing | acetylene appears and grows, with short temperature spikes |
| Cooling | top oil runs hotter than the load explains |
| Moisture | water in oil, CO and CO2 climb |

Another 12% of units show the same early signs and then recover. Without them the problem would be too easy.

**Features** (`predmaint/features.py`): 28 per asset and day, computed only from data up to that day. Gas results are carried forward from the last sample, along with how much they changed since the sample before it. The two most useful features compare the asset with its own history: top-oil rise and hot-spot gradient, each divided by the expected load effect, over the last 7 days against the median of 30-120 days earlier. A test checks there is no look-ahead: it recomputes features on a truncated history and compares the results. That test found and fixed a leak, where missing moisture values were filled with a fleet-wide median that included future samples.

**Label and split**: the label is "fails within 30 days". The model is trained on 2025, the alert threshold is chosen on January-March 2026 for the lowest visit + missed-failure cost, and testing runs April-November 2026. December is left out, because a unit that looks healthy in the last month might fail just after the data ends.

**Model**: histogram gradient boosting with class weights. Feature importance is measured by permutation on the validation period.

![Cooling fault](reports/asset_cooling.png)

## Run it

```bash
pip install -e ".[ui,dev]"
python -m predmaint train                       # ~1 min -> artifacts/, reports/
python -m predmaint rank --date 2026-07-01      # inspection list for a day
streamlit run ui/app.py                         # daily list, asset drill-down, model vs limits
pytest --cov                                    # 99% coverage
```

CI runs lint and tests on Python 3.11 and 3.12. It then trains on the full-size fleet and fails if the model stops beating the condition limits on cost, on recall (at least 80% of failures warned), and on PR-AUC.

## Limits

- Simulated fault signatures are cleaner and more regular than real ones.
- Gas is sampled monthly, so a fault that develops between samples is seen late. Online DGA monitors would change that.
- A visit counts as useful only if the unit fails within 30 days. An earlier warning that leads to a repair, and so prevents the failure, shows up here as a false alarm.
