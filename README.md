# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty [Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08).

## What it does

`main.py` classifies one vibration series and estimates when its baseline changed. For every `*.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) holding one JSON line `{"timestamps": [...], "values": [...]}`, it writes a matching `*.out` file to `MAKEFUN_OUTPUT_DIR` (default `/output`) with one JSON line `{"label": ..., "onset_time": ...}`.

Labels: `sustained_rise` (gradual steady increase), `step_stable` (abrupt shift to a new stable level), `spike_recovery` (temporary abrupt rise that returns to the earlier level), `no_change` (constant level, fluctuations only), and `insufficient_data` (Rules A/B/C: < 15 readings, < 14-day span, or a short departure of 2-5 points at the end under 7 days).

## Method

1. **Preprocessing**: Analyzes in log space for scale-free thresholds. Removes isolated glitches via a `despike` pass on raw data.
2. **Active Filter**: Separates inactive floor readings at the series start if they are significantly lower than the active level.
3. **Detection Order**: 
   - **Spike Recovery**: Plateau $\ge 0.5$ log units, $\ge 3$ points, $\le 40\%$ span, returning to baseline.
   - **Step Stable**: Best mean-shift split (prefix sums) with $\ge 6$ points/10 days before and $\ge 7$ points/14 days after, requiring a stable tail.
   - **Sustained Rise**: Linear trend of binned medians with $\ge 0.6$ log unit total fitted rise.
4. **Onset**: First timestamp of the new level (step/spike) or first clearly elevated timestamp (sustained rise).

## Run

```sh
python3 main.py
```

Python 3.13 standard library only. Deterministic output guaranteed.

## License

MIT
