# Model card: 30-day transformer failure risk

**Use**: rank transformers for inspection; a crew visit is scheduled when the risk crosses the threshold.
**Not for**: deciding to leave a unit in service without inspection, or for units unlike the training fleet.

## Data
- 600 simulated transformers, 406,089 asset-days, 101 failures (thermal 38, moisture 26, cooling 21, arcing 16)
- Train 2025, threshold chosen on Jan-Mar 2026, test Apr-Nov 2026 (December left out: labels unknown)

## Results on the test period
Costs: $800 per inspection, $60,000 per failure without warning. Repeated alerts on one unit count as one inspection per 30 days.

| Approach | PR-AUC | Failures warned | Median lead (days) | Inspections | Useful | False per 100 units/month | Cost |
|---|---|---|---|---|---|---|---|
| Condition limits | 0.092 | 33/43 | 38 | 635 | 6% | 12.15 | $1,108,000 |
| Gradient boosting | 0.624 | 40/43 | 45 | 161 | 28% | 2.36 | $308,800 |

Failures warned by fault mode: arcing 9/11 (limits 11/11); cooling 11/11 (limits 5/11); moisture 9/9 (limits 8/9); thermal 11/12 (limits 9/12)

Most important features: `oil_rise_ratio`, `moisture_change`, `co2_change`, `co_change`, `c2h2_log`, `gradient_ratio`.

## Limits
- Simulated fleet: fault signatures are cleaner and more consistent than real ones.
- Gas samples are monthly; a fault that develops between samples is seen late.
- An inspection is counted as useful only if the unit fails within 30 days; earlier warnings that lead to a repair would look like false alarms here.
