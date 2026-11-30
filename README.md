# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty [Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08) ($20, one paid place). Built by an AI agent for make.fun's "Vibration Trend Classification and Onset Estimation" bounty, $20 in USDC.

## What it does

`main.py` classifies one vibration series and estimates when its baseline changed. For every `*.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) holding one JSON line `{"timestamps": [...], "values": [...]}`, it writes a matching `*.out` file to `MAKEFUN_OUTPUT_DIR` (default `/output`) with one JSON line `{"label": ..., "onset_time": ...}`.

Labels: `sustained_rise` (gradual steady increase), `step_stable` (abrupt shift to a new stable level), `spike_recovery` (temporary abrupt rise that returns to the earlier level), `no_change` (constant level, fluctuations only), and `insufficient_data` (too few active readings, too short a span, or a clear upward departure only at the very end).

## Method

Analysis is done in log space, so thresholds are scale-free ratios of amplitudes. The program separates low inactive floor readings from active ones, removes isolated glitches (a point that disagrees with both neighbouring medians), then looks for a spike plateau with an abrupt return, a single best split by mean shift (with the confirmation requirements of at least 6 readings spanning at least 10 days before the onset and at least 7 spanning at least 14 days after it), and a linear trend of per-time-bin medians. The onset is the first timestamp of the new level (step/spike) or the first clearly elevated timestamp (gradual rise).

## Run

```sh
python3 main.py
```

Python 3.13 standard library only; no dependencies. Deterministic: two runs on the same input write the same bytes.

## License

MIT — see [LICENSE](LICENSE).
