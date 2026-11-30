"""Vibration trend classification and onset estimation.

Entry for the make.fun bounty "Vibration Trend Classification and
Onset Estimation" (slug u-quick-pika-95-7579-vibration-trend-
classification-8b5c2a08).

For every ``*.in`` file in MAKEFUN_INPUT_DIR (default ``/input``) the
file holds one UTF-8 JSON line ``{"timestamps": [...], "values":
[...]}`` and a matching ``*.out`` file with one JSON line
``{"label": ..., "onset_time": ...}`` is written to
MAKEFUN_OUTPUT_DIR (default ``/output``).

Labels: "sustained_rise", "step_stable", "spike_recovery",
"no_change", "insufficient_data".  Python 3.13 standard library
only; deterministic (no randomness, no clock, no dict-order
dependence).  Analysis is done in log space so thresholds are
scale-free ratios of amplitudes.
"""

import json
import math
import os
import sys

STEP_MIN = 0.40   # log units, about a 49% level change
SPIKE_MIN = 0.50  # log units above baseline for a spike
RISE_MIN = 0.60   # fitted log increase over the whole span


def _median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _active(y):
    """Indices of active readings.

    Inactive readings sit on a low floor: a repeated near-minimum
    value far below the rest of the series.  Only split such a floor
    off when it is clearly separated (the median of the rest is over
    5x the floor value); otherwise every reading is active.
    """
    n = len(y)
    if n == 0:
        return []
    lo = min(y)
    near = [i for i, v in enumerate(y) if v <= lo * 1.02 + 1e-12]
    if len(near) >= 3:
        near_set = set(near)
        rest = [v for i, v in enumerate(y) if i not in near_set]
        if rest and _median(rest) > 5.0 * max(lo, 1e-12):
            floor = lo * 1.5
            return [i for i, v in enumerate(y) if v > floor]
    return list(range(n))


def _despike(ly):
    """Replace isolated glitches by the median of their neighbours.

    A point is a glitch only when the medians of its left and right
    neighbours agree with each other (within 0.3 log units) and the
    point deviates from both by more than 0.9 log units.  A genuine
    step is therefore never smoothed away.
    """
    n = len(ly)
    out = list(ly)
    for i in range(n):
        left = [ly[j] for j in range(max(0, i - 3), i)]
        right = [ly[j] for j in range(i + 1, min(n, i + 4))]
        if len(left) < 2 or len(right) < 2:
            continue
        ml = _median(left)
        mr = _median(right)
        if abs(ml - mr) <= 0.3 and abs(ly[i] - ml) > 0.9 and abs(ly[i] - mr) > 0.9:
            out[i] = 0.5 * (ml + mr)
    return out


def _best_step(t, ly):
    """Best single split by mean shift, with prefix sums (O(n)).

    Candidates need >= 6 points spanning >= 10 days before the split
    and >= 7 points spanning >= 14 days after it (the confirmation
    requirements).  Returns (score, k, diff) or None.
    """
    n = len(ly)
    if n < 13:
        return None
    pref = [0.0]
    for v in ly:
        pref.append(pref[-1] + v)
    best = None
    for k in range(6, n - 6):
        if t[k - 1] - t[0] < 10.0:
            continue
        if t[-1] - t[k] < 14.0:
            continue
        nb = k
        na = n - k
        diff = (pref[n] - pref[k]) / na - pref[k] / nb
        score = abs(diff) * math.sqrt(nb * na / n)
        if best is None or score > best[0]:
            best = (score, k, diff)
    return best


def _binned_trend(t, ly, bins=10):
    """Linear trend of per-time-bin medians.

    Returns (slope, total_change, max_adjacent_bin_jump).  Binning
    averages out daily/weekly cycles and uneven sampling.
    """
    t0, t1 = t[0], t[-1]
    span = t1 - t0
    if span <= 0:
        return 0.0, 0.0, 0.0
    width = span / bins
    centers, meds = [], []
    for b in range(bins):
        lo = t0 + b * width
        hi = t0 + (b + 1) * width if b < bins - 1 else t1 + 1e-9
        vals = [v for tt, v in zip(t, ly) if lo <= tt < hi]
        if vals:
            centers.append(0.5 * (lo + min(hi, t1)))
            meds.append(_median(vals))
    if len(meds) < 3:
        return 0.0, 0.0, 0.0
    mx = _mean(centers)
    my = _mean(meds)
    sxx = sum((c - mx) ** 2 for c in centers)
    slope = (sum((c - mx) * (m - my) for c, m in zip(centers, meds)) / sxx
             if sxx else 0.0)
    total = slope * span
    jumps = [abs(meds[i + 1] - meds[i]) for i in range(len(meds) - 1)]
    return slope, total, max(jumps) if jumps else 0.0


def _find_spike(t, ly, base):
    """Onset timestamp of a temporary rise that returns, or None.

    A spike is a plateau at least SPIKE_MIN above baseline, at
    least 3 readings long, spanning at most 40% of the series, with
    an abrupt return to baseline.  A decaying restart transient
    (last third of the run clearly below the first third) is not a
    spike.
    """
    n = len(ly)
    thr = base + SPIKE_MIN
    span = t[-1] - t[0]
    i = 0
    while i < n:
        if ly[i] <= thr:
            i += 1
            continue
        j = i
        while j < n and ly[j] > thr:
            j += 1
        run = j - i
        if run >= 3 and j < n and (t[j - 1] - t[i]) <= 0.4 * span:
            third = max(1, run // 3)
            first_third = _median(ly[i:i + third])
            last_third = _median(ly[j - third:j])
            rest = ly[j:j + 5]
            if (last_third >= first_third - 0.3 and len(rest) >= 5
                    and abs(_median(rest) - base) <= 0.35
                    and (abs(ly[j] - base) <= 0.4
                         or (j + 1 < n and abs(ly[j + 1] - base) <= 0.4))):
                return t[i]
        i = j if j > i else i + 1
    return None


def _tail_departure(t, ly, base):
    """Rule C: an upward departure only at the very end.

    Returns the first elevated index when the last elevated run has
    2-5 readings and the last active reading is under 7 days after
    the midpoint between the last pre-departure reading and the
    first elevated one; otherwise None.  A lone glitch (run of 1)
    never triggers this.
    """
    n = len(ly)
    thr = base + 0.5
    if ly[-1] <= thr:
        return None
    j = n - 1
    while j >= 0 and ly[j] > thr:
        j -= 1
    run = n - 1 - j
    if 2 <= run <= 5 and j >= 0:
        first = j + 1
        mid = 0.5 * (t[j] + t[first])
        if t[-1] - mid < 7.0:
            return first
    return None


def _rise_onset(t, ly, base):
    """First timestamp where the (3-point median) level is clearly up."""
    thr = base + 0.35
    for i in range(len(ly)):
        if _median(ly[i:i + 3]) >= thr:
            return t[i]
    return None


def classify(timestamps, values):
    """Return (label, onset_time) for one case."""
    t = [float(x) for x in timestamps]
    y = [float(v) for v in values]
    if len(t) != len(y) or not t:
        return "insufficient_data", None
    idx = _active(y)
    at = [t[i] for i in idx]
    ay = [y[i] for i in idx]
    n = len(at)
    # Rule A: fewer than 15 active readings.
    if n < 15:
        return "insufficient_data", None
    # Rule B: active readings span under 14 days.
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None
    ly = [math.log(v) if v > 0 else math.log(1e-12) for v in ay]
    clean = _despike(ly)
    m0 = max(5, n // 5)
    base = _median(clean[:m0])

    spike = _find_spike(at, clean, base)
    if spike is not None:
        return "spike_recovery", spike

    step = _best_step(at, clean)
    slope, total, max_jump = _binned_trend(at, clean)
    step_ok = False
    step_k = None
    step_diff = 0.0
    if step is not None:
        _score, k, diff = step
        step_diff = diff
        step_k = k
        before = _median(clean[:k])
        after = _median(clean[k:])
        tail = _median(clean[k + (len(clean) - k) * 2 // 3:])
        if abs(after - before) >= 0.35 and abs(tail - after) <= 0.30:
            step_ok = True

    if not step_ok and total < RISE_MIN:
        if _tail_departure(at, clean, base) is not None:
            return "insufficient_data", None

    if step_ok:
        # A gradual rise, not a step, when no single time bin jumps.
        if slope > 0 and total >= RISE_MIN and max_jump < 0.5 * max(abs(step_diff), total):
            return "sustained_rise", _rise_onset(at, clean, base)
        return "step_stable", at[step_k]
    if slope > 0 and total >= RISE_MIN:
        return "sustained_rise", _rise_onset(at, clean, base)
    return "no_change", None


def _process_file(path_in, path_out):
    with open(path_in, "r", encoding="utf-8") as fh:
        data = json.loads(fh.readline())
    try:
        label, onset = classify(data["timestamps"], data["values"])
    except Exception:
        label, onset = "insufficient_data", None
    with open(path_out, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"label": label, "onset_time": onset}) + "\n")


def main(argv=None):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    if os.path.isdir(in_dir):
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    else:
        names = []
    for name in names:
        _process_file(os.path.join(in_dir, name),
                      os.path.join(out_dir, name[:-3] + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
