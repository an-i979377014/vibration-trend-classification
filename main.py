"""Vibration Trend Classification and Onset Estimation.

Algorithm steps:
1. Active filter (p90 threshold > 0.1 * p90).
2. Despike (neighbour median agreement & deviation checks).
3. Rules A/B (insufficient data checks on active series).
4. Spike-first detection (plateau analysis & recovery).
5. Step detection (MAD minimization across valid splits).
6. Sustained rise regression (binned least squares slope).
7. Step vs rise disambiguation (local vs overall slope ratio).
8. Rule C (end elevation check for insufficient data).
"""
import sys
import os
import json
import math
import glob

def parse_input(filepath):
    try:
        with open(filepath, 'r') as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return None, None
        timestamps = data.get("timestamps")
        values = data.get("values")
        if not isinstance(timestamps, list) or not isinstance(values, list):
            return None, None
        if len(timestamps) != len(values) or len(timestamps) == 0:
            return None, None
        
        cleaned_ts = []
        cleaned_vals = []
        for t, v in zip(timestamps, values):
            if isinstance(t, (int, float)) and isinstance(v, (int, float)):
                if not (math.isnan(t) or math.isnan(v) or math.isinf(t) or math.isinf(v)):
                    cleaned_ts.append(float(t))
                    cleaned_vals.append(float(v))
        if not cleaned_ts:
            return None, None
        
        # Sort by timestamp
        pairs = sorted(zip(cleaned_ts, cleaned_vals), key=lambda x: x[0])
        ts = [p[0] for p in pairs]
        vals = [p[1] for p in pairs]
        return ts, vals
    except Exception:
        return None, None

def median(lst):
    if not lst:
        return 0.0
    s = sorted(lst)
    n = len(s)
    if n % 2 == 1:
        return s[n // 2]
    else:
        return (s[n // 2 - 1] + s[n // 2]) / 2.0

def moving_median(arr, window=3):
    n = len(arr)
    res = []
    half = window // 2
    for i in range(n):
        start = max(0, i - half)
        end = min(n, i + half + 1)
        res.append(median(arr[start:end]))
    return res

def process_series(ts, vals):
    # Check positive values for p90
    pos_vals = [v for v in vals if v > 0]
    if pos_vals:
        pos_sorted = sorted(pos_vals)
        idx = int(0.9 * (len(pos_sorted) - 1))
        p90 = pos_sorted[idx]
        thresh = 0.1 * p90
        active_indices = [i for i, v in enumerate(vals) if v > thresh]
        if len(active_indices) < 15:
            active_indices = list(range(len(vals)))
    else:
        active_indices = list(range(len(vals)))

    a_ts = [ts[i] for i in active_indices]
    a_vals = [vals[i] for i in active_indices]

    # Convert to log values (using max(v, 1e-9) to avoid log(0))
    a_log = [math.log(max(v, 1e-9)) for v in a_vals]

    # 2. DESPIKE
    # Replace a log value that differs by >0.9 from the medians of both its 3 neighbours on each side,
    # when those two neighbour medians agree within 0.3, by their average.
    despiked_log = list(a_log)
    n_a = len(a_log)
    for i in range(n_a):
        # 3 neighbours on each side: left [i-3, i-1], right [i+1, i+3]
        left_sub = a_log[max(0, i-3):i]
        right_sub = a_log[i+1:min(n_a, i+4)]
        if len(left_sub) >= 2 and len(right_sub) >= 2:
            m_left = median(left_sub)
            m_right = median(right_sub)
            if abs(m_left - m_right) <= 0.3:
                if abs(a_log[i] - m_left) > 0.9 and abs(a_log[i] - m_right) > 0.9:
                    despiked_log[i] = (m_left + m_right) / 2.0

    a_log = despiked_log

    # 3. RULES A/B on active series
    span = a_ts[-1] - a_ts[0] if n_a > 1 else 0.0
    if n_a < 15 or span < 14.0:
        return {"label": "insufficient_data", "onset_time": None}

    baseline = median(a_log)

    # 4. SPIKE FIRST (before step)
    smoothed3 = moving_median(a_log, window=3)
    # A spike is 3+ consecutive smoothed readings >= baseline + 0.5, plateau span <= 40% of total active span,
    # with at least 3 readings after the plateau whose median is within 0.35 of baseline.
    # Onset = timestamp of the first plateau reading. A level that stays high to the end is NOT a spike.
    i = 0
    spike_found = False
    spike_onset = None
    while i < n_a:
        if smoothed3[i] >= baseline + 0.5:
            start_i = i
            while i < n_a and smoothed3[i] >= baseline + 0.5:
                i += 1
            plateau_len = i - start_i
            if plateau_len >= 3:
                plateau_span = a_ts[i-1] - a_ts[start_i]
                if plateau_span <= 0.4 * span:
                    # check at least 3 readings after plateau
                    remaining = n_a - i
                    if remaining >= 3:
                        post_vals = a_log[i:i+min(10, remaining)] # or all remaining? Prompt says "at least 3 readings after the plateau whose median is within 0.35 of baseline"
                        post_median = median(a_log[i:])
                        if abs(post_median - baseline) <= 0.35:
                            spike_found = True
                            spike_onset = a_ts[start_i]
                            break
        else:
            i += 1

    if spike_found:
        return {"label": "spike_recovery", "onset_time": round(spike_onset, 4)}

    # 5. STEP
    # consider splits with >=6 readings before and >=7 after, >=10 days before, >=14 days after,
    # median-after minus median-before >= 0.18, and the median of the last third after the split within 0.3 of the after median.
    # Choose split that MINIMISES total absolute deviation of log values from their segment medians.
    best_split_idx = None
    min_tad = float('inf')

    for s_idx in range(6, n_a - 7):
        n_before = s_idx
        n_after = n_a - s_idx
        if n_before < 6 or n_after < 7:
            continue
        days_before = a_ts[s_idx - 1] - a_ts[0]
        days_after = a_ts[-1] - a_ts[s_idx]
        if days_before < 10.0 or days_after < 14.0:
            continue

        seg_b = a_log[:s_idx]
        seg_a = a_log[s_idx:]
        med_b = median(seg_b)
        med_a = median(seg_a)

        if (med_a - med_b) < 0.18:
            continue

        # median of the last third after the split within 0.3 of the after median
        third_len = max(1, len(seg_a) // 3)
        last_third = seg_a[-third_len:]
        if abs(median(last_third) - med_a) > 0.3:
            continue

        # Calculate Total Absolute Deviation (TAD)
        tad = sum(abs(v - med_b) for v in seg_b) + sum(abs(v - med_a) for v in seg_a)
        if tad < min_tad:
            min_tad = tad
            best_split_idx = s_idx

    step_found = best_split_idx is not None
    step_onset = a_ts[best_split_idx] if step_found else None

    # 6. SUSTAINED RISE
    # split active span into 10 bins, take median log value per bin, fit line by least squares; total rise = slope * span.
    # If total rise >= 0.6, onset = timestamp of first reading where median of next 3 log values exceeds EARLY baseline + 0.3.
    # EARLY baseline = median of first max(5, n//5) log values.
    n_bins = 10
    t_min = a_ts[0]
    t_max = a_ts[-1]
    bin_width = (t_max - t_min) / n_bins if t_max > t_min else 1.0

    bin_times = []
    bin_vals = []
    for b in range(n_bins):
        b_start = t_min + b * bin_width
        b_end = t_min + (b + 1) * bin_width if b < n_bins - 1 else t_max + 1e-9
        b_vals_list = [a_log[j] for j, t in enumerate(a_ts) if b_start <= t < b_end]
        if b_vals_list:
            bin_times.append(b_start + bin_width / 2.0)
            bin_vals.append(median(b_vals_list))

    total_rise = 0.0
    if len(bin_vals) >= 3:
        # Least squares fit: y = m * t + c
        mean_t = sum(bin_times) / len(bin_times)
        mean_v = sum(bin_vals) / len(bin_vals)
        num = sum((bin_times[k] - mean_t) * (bin_vals[k] - mean_v) for k in range(len(bin_times)))
        den = sum((bin_times[k] - mean_t) ** 2 for k in range(len(bin_times)))
        slope = num / den if den > 0 else 0.0
        total_rise = slope * span

    rise_found = total_rise >= 0.6
    rise_onset = None
    if rise_found:
        early_n = max(5, n_a // 5)
        early_base = median(a_log[:early_n])
        for k in range(n_a - 2):
            m3 = median(a_log[k:k+3])
            if m3 > early_base + 0.3:
                rise_onset = a_ts[k]
                break
        if rise_onset is None:
            rise_onset = a_ts[0]

    # 7. STEP vs RISE
    # if a step was found and total rise >= 0.6, compare local slope around split (smoothed values 3 readings before to 2 readings after, divided by their time span) with overall slope (total rise / span).
    # If local slope >= 4x overall slope, step wins; otherwise sustained rise wins. If total rise < 0.6, step wins.
    final_label = None
    final_onset = None

    if step_found and rise_found:
        # local slope around split
        s_idx = best_split_idx
        loc_start_idx = max(0, s_idx - 3)
        loc_end_idx = min(n_a - 1, s_idx + 2)
        loc_span = a_ts[loc_end_idx] - a_ts[loc_start_idx]
        if loc_span > 0:
            loc_change = smoothed3[loc_end_idx] - smoothed3[loc_start_idx]
            local_slope = loc_change / loc_span
        else:
            local_slope = 0.0
        overall_slope = total_rise / span if span > 0 else 0.0

        if local_slope >= 4.0 * overall_slope:
            final_label = "step_stable"
            final_onset = step_onset
        else:
            final_label = "sustained_rise"
            final_onset = rise_onset
    elif step_found:
        final_label = "step_stable"
        final_onset = step_onset
    elif rise_found:
        final_label = "sustained_rise"
        final_onset = rise_onset
    else:
        # 8. RULE C (check last, only when no spike, step or rise was found):
        # if the last reading exceeds baseline + 0.4, count consecutive elevated readings at the end;
        # if that count is 2-5 and they span < 7 days, return insufficient_data. Otherwise return no_change.
        if a_log[-1] > baseline + 0.4:
            count = 0
            for k in range(n_a - 1, -1, -1):
                if a_log[k] > baseline + 0.4:
                    count += 1
                else:
                    break
            if 2 <= count <= 5:
                # check span of these count readings
                sub_span = a_ts[-1] - a_ts[-count]
                if sub_span < 7.0:
                    return {"label": "insufficient_data", "onset_time": None}
            return {"label": "no_change", "onset_time": None}
        else:
            return {"label": "no_change", "onset_time": None}

    return {"label": final_label, "onset_time": round(final_onset, 4) if final_onset is not None else None}

def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", ".")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", ".")
    os.makedirs(output_dir, exist_ok=True)

    in_files = glob.glob(os.path.join(input_dir, "*.in"))
    for inf in in_files:
        basename = os.path.basename(inf)
        outname = basename[:-3] + ".out"
        outpath = os.path.join(output_dir, outname)

        ts, vals = parse_input(inf)
        if ts is None or vals is None:
            res = {"label": "insufficient_data", "onset_time": None}
        else:
            res = process_series(ts, vals)

        with open(outpath, 'w') as f:
            json.dump(res, f)

if __name__ == "__main__":
    main()
