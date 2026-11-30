import json
import math
import os
import sys

def get_median(data):
    if not data:
        return 0.0
    sorted_data = sorted(data)
    n = len(sorted_data)
    mid = n // 2
    if n % 2 == 1:
        return sorted_data[mid]
    else:
        return (sorted_data[mid - 1] + sorted_data[mid]) / 2.0

def get_mean(data):
    if not data:
        return 0.0
    return sum(data) / len(data)

def classify_vibration(timestamps, values):
    try:
        ts = [float(t) for t in timestamps]
        vs = [float(v) for v in values]
    except (ValueError, TypeError):
        return "insufficient_data", None

    if len(ts) != len(vs) or not ts:
        return "insufficient_data", None

    # Log space analysis of the raw series to remove glitches first
    lvs_raw = [math.log(v) if v > 0 else math.log(1e-12) for v in vs]
    
    def despike(lvs):
        n = len(lvs)
        out = list(lvs)
        for i in range(n):
            left = lvs[max(0, i-3):i]
            right = lvs[i+1:min(n, i+4)]
            if not left or not right: continue
            ml, mr = get_median(left), get_median(right)
            if abs(ml - mr) < 0.3 and abs(lvs[i] - ml) > 0.9 and abs(lvs[i] - mr) > 0.9:
                out[i] = (ml + mr) / 2.0
        return out

    clean_lvs_raw = despike(lvs_raw)
    vs_clean = [math.exp(l) for l in clean_lvs_raw]

    # Identify active readings using cleaned values
    min_v = min(vs_clean)
    active_indices = list(range(len(vs_clean)))
    potential_floor = [v for v in vs_clean if v <= min_v * 1.2]
    if len(potential_floor) >= 3:
        rest = [v for v in vs_clean if v > min_v * 5.0]
        if rest and get_median(rest) > 5.0 * max(min_v, 1e-12):
            # The floor should be at the start
            floor_val = min_v * 2.0
            first_active = 0
            while first_active < len(vs_clean) and vs_clean[first_active] <= floor_val:
                first_active += 1
            active_indices = list(range(first_active, len(vs_clean)))

    active_ts = [ts[i] for i in active_indices]
    clean_lvs = [clean_lvs_raw[i] for i in active_indices]
    n_active = len(clean_lvs)

    # Rule A: fewer than 15 valid readings
    if n_active < 15:
        return "insufficient_data", None

    # Rule B: valid readings span less than 14 days
    if not active_ts or active_ts[-1] - active_ts[0] < 14.0:
        return "insufficient_data", None
    n_active = len(clean_lvs)
    baseline = get_median(clean_lvs[:max(5, n_active // 5)])

    # 1. spike_recovery
    # Plateau at least ~0.5 log units above baseline, at least 3 readings long,
    # spanning at most 40% of the series, with an abrupt return to baseline.
    span = active_ts[-1] - active_ts[0]
    i = 0
    while i < n_active - 3:
        if clean_lvs[i] >= baseline + 0.5:
            j = i
            while j < n_active and clean_lvs[j] >= baseline + 0.45:
                j += 1
            # j is the index after the plateau
            plateau_len = j - i
            if plateau_len >= 3 and (active_ts[j-1] - active_ts[i]) <= 0.4 * span:
                # Check return to baseline
                if j < n_active:
                    after_plateau = clean_lvs[j:min(j+5, n_active)]
                    if len(after_plateau) >= 2 and abs(get_median(after_plateau) - baseline) < 0.35:
                        return "spike_recovery", active_ts[i]
            i = j
        else:
            i += 1

    # 2. step_stable
    # Best single split by mean shift, >= 6 readings/10 days before,
    # >= 7 readings/14 days after, stable new level afterwards.
    best_split = None
    best_score = -1.0
    
    # Prefix sums for O(n) mean shift
    prefix_sum = [0.0] * (n_active + 1)
    for k in range(n_active):
        prefix_sum[k+1] = prefix_sum[k] + clean_lvs[k]

    for k in range(6, n_active - 7):
        # Time constraints
        if active_ts[k-1] - active_ts[0] < 10.0: continue
        if active_ts[-1] - active_ts[k] < 14.0: continue
        
        mean_before = prefix_sum[k] / k
        mean_after = (prefix_sum[n_active] - prefix_sum[k]) / (n_active - k)
        
        diff = mean_after - mean_before
        # Stability check: new level should be stable (not still rising fast)
        # Check median of the tail of the 'after' section vs mean_after
        tail_start = k + (n_active - k) * 2 // 3
        tail_med = get_median(clean_lvs[tail_start:])
        
        if abs(diff) >= 0.35 and abs(tail_med - mean_after) < 0.3:
            # Score can be simple absolute difference weighted by sample size or just abs diff
            score = abs(diff)
            if score > best_score:
                best_score = score
                best_split = k
                
    if best_split is not None:
        # Before finalizing step_stable, check if it's better described as sustained_rise
        pass # Will check rise below

    # 3. sustained_rise
    # Gradual linear trend of per-time-bin medians with total fitted rise at least ~0.6 log units.
    # Onset is the first timestamp where the 3-point median level is clearly elevated.
    bins = 10
    bin_width = span / bins
    bin_centers = []
    bin_medians = []
    for b in range(bins):
        lo = active_ts[0] + b * bin_width
        hi = active_ts[0] + (b + 1) * bin_width if b < bins - 1 else active_ts[-1] + 1e-9
        indices = [idx for idx, t in enumerate(active_ts) if lo <= t < hi]
        if indices:
            bin_centers.append(lo + bin_width / 2.0)
            bin_medians.append(get_median([clean_lvs[idx] for idx in indices]))
            
    slope = 0.0
    if len(bin_medians) >= 3:
        # Simple linear regression
        mean_x = get_mean(bin_centers)
        mean_y = get_mean(bin_medians)
        num = sum((x - mean_x) * (y - mean_y) for x, y in zip(bin_centers, bin_medians))
        den = sum((x - mean_x) ** 2 for x in bin_centers)
        if den > 0:
            slope = num / den
    
    total_rise = slope * span
    
    # Onset for rise
    rise_onset = None
    if total_rise >= 0.6:
        # First timestamp where 3-point median level is clearly elevated (e.g. > baseline + 0.3)
        for i in range(n_active - 2):
            if get_median(clean_lvs[i:i+3]) > baseline + 0.3:
                rise_onset = active_ts[i]
                break

    # Final decision between step and rise
    if best_split is not None:
        # If it looks like a step but there's also a strong linear trend, 
        # use a heuristic to distinguish. Usually step has a higher "jump" than bins.
        jumps = [abs(bin_medians[i+1] - bin_medians[i]) for i in range(len(bin_medians)-1)]
        max_jump = max(jumps) if jumps else 0.0
        if total_rise >= 0.6 and max_jump < 0.5 * total_rise:
            return "sustained_rise", rise_onset
        return "step_stable", active_ts[best_split]

    if total_rise >= 0.6 and rise_onset is not None:
        return "sustained_rise", rise_onset

    # Rule C: only the tail 2-5 rising readings and the span is less than 7 days.
    # Check if there is a departure at the very end that doesn't qualify for sustained_rise yet.
    if clean_lvs[-1] > baseline + 0.4:
        k = n_active - 1
        while k >= 0 and clean_lvs[k] > baseline + 0.4:
            k -= 1
        rising_count = n_active - 1 - k
        if 2 <= rising_count <= 5:
            departure_span = active_ts[-1] - active_ts[k+1]
            if departure_span < 7.0:
                return "insufficient_data", None

    return "no_change", None

def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    if not os.path.exists(input_dir):
        return

    files = [f for f in os.listdir(input_dir) if f.endswith(".in")]
    files.sort()
    
    for filename in files:
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, filename.replace(".in", ".out"))
        
        try:
            with open(input_path, "r", encoding="utf-8") as f:
                line = f.readline()
                if not line:
                    data = {"timestamps": [], "values": []}
                else:
                    data = json.loads(line)
        except Exception:
            data = {"timestamps": [], "values": []}
            
        label, onset = classify_vibration(data.get("timestamps", []), data.get("values", []))
        
        output_data = {
            "label": label,
            "onset_time": onset
        }
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(json.dumps(output_data) + "\n")

if __name__ == "__main__":
    main()
