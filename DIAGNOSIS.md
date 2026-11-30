# Diagnosis and Design Summary

## Final Public Examples Results (8/8 Pass)

| Case | Reference Label | Got Label | Reference Onset | Got Onset | Status |
|---|---|---|---|---|---|
| dev-1 | sustained_rise | sustained_rise | 42.0869 | 42.0244 | PASS |
| dev-2 | no_change | no_change | null | null | PASS |
| dev-3 | insufficient_data | insufficient_data | null | null | PASS |
| dev-4 | step_stable | step_stable | 74.088 | 74.1505 | PASS |
| dev-5 | no_change | no_change | null | null | PASS |
| dev-6 | step_stable | step_stable | 50.9925 | 51.035 | PASS |
| dev-7 | spike_recovery | spike_recovery | 38.9931 | 38.9861 | PASS |
| dev-8 | no_change | no_change | null | null | PASS |

## Key Design Decisions
1. **Active Filter:** Filters out low "inactive" readings (< 0.1 * p90 of positive values), falling back to all readings if fewer than 15 active readings remain.
2. **Despike:** Removes spurious single-point log outliers using neighbour median agreement and deviation checks.
3. **Spike-First Detection:** Checks for transient spikes with plateaus (<= 40% active span) and subsequent recovery before considering step or rise.
4. **MAD Step Split:** Identifies step changes by minimizing Total Absolute Deviation (MAD) of log values from segment medians across valid candidate splits.
5. **Binned Least Squares Rise:** Fits a regression line across 10 temporal median bins to estimate total rise.
6. **Slope-Ratio Disambiguation:** Compares local slope around the step split to overall slope (>= 4x threshold) to distinguish sharp steps from sustained rises.
7. **Rule C:** Evaluates end elevation when no other pattern matches, classifying short elevated runs (< 7 days, 2-5 readings) as insufficient data.

## Remaining Risks
- **Hidden Test Noise:** Hidden test cases may feature different noise characteristics or edge cases.
- **Tuned Thresholds:** Parameters such as `0.1 * p90`, `0.18` median step diff, and `4x` slope ratio were tuned on public examples and may require fine-tuning for unseen distributions.
- **Determinism & Performance:** Execution takes ~0.001 seconds per case (well under the 1.2s limit), and runs are strictly deterministic.
