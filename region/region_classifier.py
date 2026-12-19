#!/usr/bin/env python3
"""
region_classifier.py — XY chromosome region annotator using k-mer based metrics.

Classifies sex chromosome regions into PAR, ancestral, transposed, and ampliconic
using query_prop and target_mult1_prop signals from smoothed bedGraph files.
"""

import numpy as np
import argparse
import sys
import time
import ruptures as rpt


# ============================================================
# Step 0: Load data
# ============================================================
def load_data(qprop_path, tmult1_path):
    """Load qprop, tmult1, chr names, and start positions from bedGraph files."""
    print("Loading qprop...")
    qprop = []
    with open(qprop_path) as f:
        for line in f:
            cols = line.strip().split("\t")
            qprop.append(float(cols[3]))
    qprop = np.array(qprop)

    print("Loading tmult1...")
    tmult1 = []
    with open(tmult1_path) as f:
        for line in f:
            cols = line.strip().split("\t")
            tmult1.append(float(cols[3]))
    tmult1 = np.array(tmult1)

    chrs = []
    starts = []
    with open(qprop_path) as f:
        for line in f:
            cols = line.strip().split("\t")
            chrs.append(cols[0])
            starts.append(int(cols[1]))

    print(f"Loaded {len(qprop)} positions")
    return qprop, tmult1, chrs, starts


# ============================================================
# Steps 1-2: Classification with state machine
# ============================================================
def classify_and_segment(qprop, tmult1, chrs, starts,
                         qprop_thresh, tmult1_thresh,
                         win_ter, len_ter_cut, eps_up):
    """Per-position classification with tolerance buffer state machine."""
    print("Running state machine with tolerance buffer...")
    n = len(qprop)

    def classify_position(qp, tm):
        if qp >= qprop_thresh:
            return "homologous"
        elif tm < tmult1_thresh:
            return "ampliconic"
        else:
            return "ancestral"

    def get_signal_for_state(state):
        if state == "homologous":
            return qprop
        elif state == "ampliconic":
            return tmult1
        else:
            return None

    classes = np.empty(n, dtype='U15')
    i = 0
    while i < n:
        cur_chr = chrs[i]
        cur_state = classify_position(qprop[i], tmult1[i])
        classes[i] = cur_state
        i += 1

        while i < n and chrs[i] == cur_chr:
            raw_cls = classify_position(qprop[i], tmult1[i])

            if raw_cls == cur_state:
                classes[i] = cur_state
                i += 1
            else:
                buf_start = i
                violation_len = 0
                prev_val = None
                confirmed = False

                signal = get_signal_for_state(cur_state)

                for j in range(buf_start, min(buf_start + win_ter, n)):
                    if chrs[j] != cur_chr:
                        break

                    raw_j = classify_position(qprop[j], tmult1[j])

                    if raw_j == cur_state:
                        break
                    else:
                        if signal is not None:
                            val = signal[j]
                            if prev_val is not None:
                                if cur_state == "homologous":
                                    if val - prev_val > eps_up:
                                        violation_len = 0
                                        buf_start = j
                                    else:
                                        violation_len += 1
                                elif cur_state == "ampliconic":
                                    if prev_val - val > eps_up:
                                        violation_len = 0
                                        buf_start = j
                                    else:
                                        violation_len += 1
                                else:
                                    violation_len += 1
                            else:
                                violation_len = 1
                            prev_val = val
                        else:
                            violation_len += 1

                        if violation_len >= len_ter_cut:
                            confirmed = True
                            break
                else:
                    if violation_len > 0:
                        confirmed = True

                if confirmed:
                    new_state = classify_position(qprop[buf_start], tmult1[buf_start])
                    cur_state = new_state
                    for k in range(buf_start, i if i > buf_start else buf_start):
                        classes[k] = cur_state
                    i = buf_start
                else:
                    buf_end = min(j + 1 if 'j' in dir() else buf_start + 1, n)
                    for k in range(buf_start, buf_end):
                        if k < n:
                            classes[k] = cur_state
                    i = buf_end

    print(f"  Classification done")
    return classes


# ============================================================
# Step 3: Merge into regions
# ============================================================
def merge_regions(classes, chrs, starts, tmult1):
    """Merge consecutive same-class positions into regions."""
    print("Merging regions...")
    n = len(classes)
    regions = []
    st = starts[0]
    prev_cls = classes[0]
    prev_chr = chrs[0]
    tmult1_sum = tmult1[0]
    cnt = 1

    for i in range(1, n):
        if classes[i] != prev_cls or chrs[i] != prev_chr:
            regions.append([prev_chr, st, starts[i-1] + 1, prev_cls, tmult1_sum / cnt])
            prev_chr = chrs[i]
            st = starts[i]
            prev_cls = classes[i]
            tmult1_sum = tmult1[i]
            cnt = 1
        else:
            tmult1_sum += tmult1[i]
            cnt += 1
    regions.append([prev_chr, st, starts[n-1] + 1, prev_cls, tmult1_sum / cnt])

    print(f"  {len(regions)} raw regions")
    return regions


# ============================================================
# Step 4: Short homologous reclassify
# ============================================================
def reclassify_short_hom(regions, short_cutoff, tmult1_thresh, window_offset):
    """Reclassify short homologous regions to ampliconic or ancestral."""
    last_idx = len(regions) - 1
    for i, r in enumerate(regions):
        if r[3] == "homologous":
            length = r[2] - r[1]
            if i == last_idx:
                length += window_offset
            if length < short_cutoff:
                if r[4] < tmult1_thresh:
                    r[3] = "ampliconic"
                else:
                    r[3] = "ancestral"
    return regions

# ============================================================
# Step 5: homologous -> PAR or transposed
# ============================================================
def assign_par_transposed(regions):
    """Assign PAR to terminal homologous regions, transposed to internal ones."""
    chr_first = {}
    chr_last = {}
    for i, r in enumerate(regions):
        c = r[0]
        if c not in chr_first:
            chr_first[c] = i
        chr_last[c] = i

    for i, r in enumerate(regions):
        if r[3] == "homologous":
            c = r[0]
            if i == chr_first[c] or i == chr_last[c]:
                r[3] = "PAR"
            else:
                r[3] = "transposed"
    return regions


# ============================================================
# Step 6: Re-merge after reclassification
# ============================================================
def remerge(regions):
    """Merge adjacent regions with same class."""
    merged = [[regions[0][0], regions[0][1], regions[0][2], regions[0][3]]]
    for i in range(1, len(regions)):
        if regions[i][3] == merged[-1][3] and regions[i][0] == merged[-1][0]:
            merged[-1][2] = regions[i][2]
        else:
            merged.append([regions[i][0], regions[i][1], regions[i][2], regions[i][3]])

    print(f"  {len(merged)} merged regions")
    return merged


# ============================================================
# Step 7: Boundary refinement using Dynp + neighbor clipping + shrink-and-compare
# ============================================================
def compute_slope_delta(signal, search_start, search_end, win):
    """
    Compute delta = left_slope - right_slope for each position in [search_start, search_end).
    Uses cumsum-based O(n) linear regression slope.
    Left window: [i-win, i), Right window: [i, i+win) — no overlap, i included in right.
    """
    W = win
    sum_x = W * (W - 1) / 2.0
    sum_x2 = W * (W - 1) * (2 * W - 1) / 6.0
    denom = W * sum_x2 - sum_x * sum_x

    lo = search_start - W
    hi = search_end + W

    seg = signal[lo:hi].astype(np.float64)
    L = len(seg)

    cs = np.zeros(L + 1, dtype=np.float64)
    cs[1:] = np.cumsum(seg)

    idx = np.arange(L, dtype=np.float64)
    ci = np.zeros(L + 1, dtype=np.float64)
    ci[1:] = np.cumsum(idx * seg)

    npos = search_end - search_start
    deltas = np.empty(npos, dtype=np.float64)

    for p in range(npos):
        i = search_start + p
        li = i - lo

        left_sum_y = cs[li] - cs[li - W]
        left_sum_xy = (ci[li] - ci[li - W]) - (li - W) * left_sum_y
        left_slope = (W * left_sum_xy - sum_x * left_sum_y) / denom

        r_start = li
        right_sum_y = cs[r_start + W] - cs[r_start]
        right_sum_xy = (ci[r_start + W] - ci[r_start]) - r_start * right_sum_y
        right_slope = (W * right_sum_xy - sum_x * right_sum_y) / denom

        deltas[p] = left_slope - right_slope

    return deltas


def refine_cp_local(signal, cp, refine_win, expected_left_higher, search_start, search_end):
    """Refine PELT/Dynp coarse cp by picking signal extremum within +/- refine_win.

    For jump > 1, PELT/Dynp returns cp on jump grid (e.g. jump=25 -> +/-12bp accuracy).
    This function recovers 1bp precision by picking signal max/min within +/- jump.
    Manual refine already operates at 1bp precision so does not need this.
    """
    sa = max(search_start, cp - refine_win)
    se = min(search_end, cp + refine_win)
    if sa >= se:
        return cp
    if expected_left_higher:
        return sa + int(np.argmin(signal[sa:se]))
    else:
        return sa + int(np.argmax(signal[sa:se]))


def manual_refine(signal, b_idx, search_start, search_end, expected_left_higher, slope_win):
    """Manual method (v0.1 logic): top 10% delta candidates + signal extremum tiebreak.
    Search range is externally clipped (search_start, search_end) to respect neighbor boundaries.
    """
    direction = "decrease" if expected_left_higher else "increase"

    # slope_win margin within the clipped range (slope window needs slope_win on each side)
    sa = max(slope_win, search_start)
    se = min(len(signal) - slope_win, search_end)
    if sa >= se:
        return None

    deltas = compute_slope_delta(signal, sa, se, slope_win)

    if direction == "decrease":
        order = np.argsort(deltas)
    else:
        order = np.argsort(deltas)[::-1]

    top_n = max(1, int(len(deltas) * 0.1))
    candidates = [sa + int(o) for o in order[:top_n]]

    if direction == "decrease":
        return min(candidates, key=lambda c: signal[c])
    else:
        return max(candidates, key=lambda c: signal[c])


def pelt_k2_changepoint(signal, search_start, search_end, min_size, jump, cost_model,
                        max_iter=10, pen_lo=0.001, pen_hi=1000.0):
    """PELT binary search for K=2. Return (cp_or_None, diagnostic_dict)."""
    info = {"iter_count": 0, "last_k": None, "last_pen": None, "found": False, "fit_time": 0.0, "predict_time": 0.0, "cost_model": cost_model}
    slice_len = search_end - search_start
    if slice_len < 3 * min_size:
        return None, info
    slice_sig = signal[search_start:search_end].reshape(-1, 1)

    t_fit = time.time()
    if cost_model == "clinear":
        from ruptures.costs import CostCLinear
        algo = rpt.Pelt(custom_cost=CostCLinear(), min_size=min_size, jump=jump).fit(slice_sig)
    else:
        algo = rpt.Pelt(model=cost_model, min_size=min_size, jump=jump).fit(slice_sig)
    info["fit_time"] = time.time() - t_fit

    t_predict = time.time()
    for it in range(max_iter):
        pen_mid = (pen_lo + pen_hi) / 2
        bkps = algo.predict(pen=pen_mid)
        k = len(bkps) - 1
        info["iter_count"] = it + 1
        info["last_k"] = k
        info["last_pen"] = pen_mid
        if k == 2:
            info["found"] = True
            info["predict_time"] = time.time() - t_predict
            cp_in_slice = max(bkps[:-1])
            return search_start + cp_in_slice, info
        elif k > 2:
            pen_lo = pen_mid
        else:
            pen_hi = pen_mid

    info["predict_time"] = time.time() - t_predict
    return None, info


def dynp_k2_changepoint(signal, search_start, search_end, min_size, jump, cost_model):
    """Dynp K=2 direct (n_bkps=2). Return (cp_or_None, diagnostic_dict).
    No penalty optimization needed — K=2 is enforced directly.
    """
    info = {"cost_model": cost_model, "fit_time": 0.0, "predict_time": 0.0, "n_bkps_target": 2, "n_bkps_found": 0}
    slice_len = search_end - search_start
    if slice_len < 3 * min_size:
        return None, info
    slice_sig = signal[search_start:search_end].reshape(-1, 1)

    t_fit = time.time()
    if cost_model == "clinear":
        from ruptures.costs import CostCLinear
        algo = rpt.Dynp(custom_cost=CostCLinear(), min_size=min_size, jump=jump).fit(slice_sig)
    else:
        algo = rpt.Dynp(model=cost_model, min_size=min_size, jump=jump).fit(slice_sig)
    info["fit_time"] = time.time() - t_fit

    t_predict = time.time()
    bkps = algo.predict(n_bkps=2)
    info["predict_time"] = time.time() - t_predict
    info["n_bkps_found"] = len(bkps) - 1

    cp_in_slice = max(bkps[:-1])
    return search_start + cp_in_slice, info


def right_segment_var(signal, candidate_idx, window_end):
    """Variance of [candidate_idx, window_end). Returns inf if empty (candidate_idx >= window_end)."""
    if candidate_idx >= window_end:
        return float('inf')
    return float(signal[candidate_idx:window_end].var())


def refine_boundaries(merged, qprop, tmult1, chrs, starts,
                      qprop_thresh, tmult1_thresh,
                      win_boundary, slope_win, min_size, jump,
                      cost_model, refine_method="auto"):
    """Refine boundary positions.
    refine_method:
      "pelt"   - PELT(K=2 via penalty binary search) only
      "dynp"   - Dynp(n_bkps=2 direct) only - no penalty optimization (default)
      "manual" - Manual(v0.1) only (skip changepoint algo)
      "auto"   - Run Dynp and manual, pick the candidate with smaller right-segment variance
    cost_model: cost ("l1", "l2", "rbf", "normal", "clinear"). Managed by argparse.

    qprop_thresh, tmult1_thresh are kept for backward-compatible signature but not used.
    """
    print(f"Refining boundaries (v0.2: refine_method={refine_method}, cost_model={cost_model}, full diagnostics)...")
    t_step_start = time.time()
    n = len(qprop)

    t_dict = time.time()
    pos_to_idx = {}
    for i in range(n):
        pos_to_idx[(chrs[i], starts[i])] = i
    print(f"  pos_to_idx built in {time.time()-t_dict:.2f}s ({n} entries)")

    t_loop = time.time()

    for i in range(1, len(merged)):
        boundary_pos = merged[i][1]
        chr_name = merged[i][0]
        left_cls = merged[i-1][3]
        right_cls = merged[i][3]

        key = (chr_name, boundary_pos)
        if key not in pos_to_idx:
            continue
        b_idx = pos_to_idx[key]

        # Select signal AND expected direction by class label
        # ampliconic-related transitions: tmult1 signal
        # PAR/transposed-related transitions: qprop signal
        # expected_left_higher = True  -> signal should DECREASE across boundary (left > right)
        # expected_left_higher = False -> signal should INCREASE across boundary (left < right)
        if "ampliconic" in [left_cls, right_cls]:
            signal = tmult1
            if right_cls == "ampliconic":
                expected_left_higher = True   # Entering ampliconic: tmult1 left > right
            else:
                expected_left_higher = False  # Leaving ampliconic: tmult1 left < right
        elif "PAR" in [left_cls, right_cls] or "transposed" in [left_cls, right_cls]:
            signal = qprop
            if right_cls in ("PAR", "transposed"):
                expected_left_higher = False  # Entering PAR/transposed: qprop left < right
            else:
                expected_left_higher = True   # Leaving PAR/transposed: qprop left > right
        else:
            raise ValueError(f"Unexpected class pair at boundary {i}: {left_cls} -> {right_cls}")

        # Neighbor boundary positions in signal index
        prev_pos = merged[i-1][1]   # left neighbor boundary pos (already-refined for i>=2)
        next_pos = merged[i][2]     # right neighbor boundary pos (still 1st boundary)
        prev_idx = pos_to_idx.get((chr_name, prev_pos), 0)
        next_idx = pos_to_idx.get((chr_name, next_pos), n)

        # Search range: clip by win_boundary AND by neighbor boundaries
        search_start = max(0, b_idx - win_boundary, prev_idx)
        search_end = min(n, b_idx + win_boundary, next_idx)

        t_b = time.time()

        # Slice statistics
        slice_arr = signal[search_start:search_end]
        slice_len = int(search_end - search_start)
        slice_mean = float(slice_arr.mean()) if slice_len > 0 else float('nan')
        slice_std = float(slice_arr.std()) if slice_len > 0 else float('nan')

        # Run candidate(s) per refine_method
        candidate_pelt = None
        candidate_dynp = None
        candidate_manual = None
        candidate_pelt_raw = None
        candidate_dynp_raw = None
        pelt_info = {"iter_count": 0, "last_k": None, "last_pen": None, "found": False, "fit_time": 0.0, "predict_time": 0.0, "cost_model": cost_model}
        dynp_info = {"cost_model": cost_model, "fit_time": 0.0, "predict_time": 0.0, "n_bkps_target": 2, "n_bkps_found": 0}
        t_pelt_total = 0.0
        t_dynp_total = 0.0
        t_manual_total = 0.0

        if refine_method == "pelt":
            t_pelt = time.time()
            candidate_pelt_raw, pelt_info = pelt_k2_changepoint(signal, search_start, search_end, min_size, jump, cost_model=cost_model)
            if candidate_pelt_raw is not None:
                candidate_pelt = refine_cp_local(signal, candidate_pelt_raw, jump, expected_left_higher, search_start, search_end)
            else:
                candidate_pelt = None
            t_pelt_total = time.time() - t_pelt

        if refine_method in ("dynp", "auto"):
            t_dynp = time.time()
            candidate_dynp_raw, dynp_info = dynp_k2_changepoint(signal, search_start, search_end, min_size, jump, cost_model=cost_model)
            if candidate_dynp_raw is not None:
                candidate_dynp = refine_cp_local(signal, candidate_dynp_raw, jump, expected_left_higher, search_start, search_end)
            else:
                candidate_dynp = None
            t_dynp_total = time.time() - t_dynp

        if refine_method in ("manual", "auto"):
            t_manual = time.time()
            candidate_manual = manual_refine(signal, b_idx, search_start, search_end, expected_left_higher, slope_win)
            t_manual_total = time.time() - t_manual

        if refine_method == "pelt":
            if candidate_pelt is None:
                best_idx = b_idx
                decision = "pelt_fail_fallback"
                var_dynp = None
                var_manual = None
            else:
                best_idx = candidate_pelt
                decision = "pelt"
                var_dynp = None
                var_manual = None
        elif refine_method == "dynp":
            if candidate_dynp is None:
                best_idx = b_idx
                decision = "dynp_fail_fallback"
                var_dynp = None
                var_manual = None
            else:
                best_idx = candidate_dynp
                decision = "dynp"
                var_dynp = None
                var_manual = None
        elif refine_method == "manual":
            if candidate_manual is None:
                best_idx = b_idx
                decision = "manual_fail_fallback"
                var_dynp = None
                var_manual = None
            else:
                best_idx = candidate_manual
                decision = "manual"
                var_dynp = None
                var_manual = None
        else:  # auto
            if candidate_dynp is None and candidate_manual is None:
                print(f"  Boundary {i}: {boundary_pos} -> {boundary_pos} "
                      f"({left_cls} -> {right_cls}, both_failed) "
                      f"[search={search_start}-{search_end} (len={slice_len}), b_idx={b_idx}]")
                continue
            elif candidate_dynp is None:
                best_idx = candidate_manual
                decision = "manual_only"
                var_dynp = None
                var_manual = None
            elif candidate_manual is None:
                best_idx = candidate_dynp
                decision = "dynp_only"
                var_dynp = None
                var_manual = None
            else:
                var_dynp = right_segment_var(signal, candidate_dynp, search_end)
                var_manual = right_segment_var(signal, candidate_manual, search_end)
                if var_dynp < var_manual:
                    best_idx = candidate_dynp
                    decision = "dynp"
                else:
                    best_idx = candidate_manual
                    decision = "manual"

        # Edge case: best_idx at the boundary of the search range -> empty side -> NaN avg
        if best_idx <= search_start or best_idx >= search_end:
            best_idx = b_idx
            decision = decision + "_edge_fail"
        else:
            # Direction sanity check
            left_avg = signal[search_start:best_idx].mean()
            right_avg = signal[best_idx:search_end].mean()
            actual_left_higher = left_avg > right_avg
            if actual_left_higher != expected_left_higher:
                best_idx = b_idx
                decision = decision + "_dir_fail"

        refined_pos = starts[best_idx]
        cand_pelt_raw_str = str(candidate_pelt_raw) if candidate_pelt_raw is not None else "N/A"
        cand_pelt_str = str(candidate_pelt) if candidate_pelt is not None else "N/A"
        cand_dynp_raw_str = str(candidate_dynp_raw) if candidate_dynp_raw is not None else "N/A"
        cand_dynp_str = str(candidate_dynp) if candidate_dynp is not None else "N/A"
        cand_manual_str = str(candidate_manual) if candidate_manual is not None else "N/A"
        var_str = (f"var_dynp={var_dynp:.6e}, var_manual={var_manual:.6e}"
                   if var_dynp is not None else "var_dynp=N/A, var_manual=N/A")
        pelt_pen_str = f"{pelt_info['last_pen']:.4g}" if pelt_info['last_pen'] is not None else "N/A"
        elapsed_b = time.time() - t_b
        total_loop = time.time() - t_loop

        print(f"  Boundary {i}: {boundary_pos} -> {refined_pos} ({left_cls} -> {right_cls}, {decision})")
        print(f"    [search={search_start}-{search_end} (len={slice_len}), b_idx={b_idx}, "
              f"slice_mean={slice_mean:.4f}, slice_std={slice_std:.4f}]")
        print(f"    [PELT({pelt_info['cost_model']}): found={pelt_info['found']}, iter={pelt_info['iter_count']}/10, "
              f"last_K={pelt_info['last_k']}, last_pen={pelt_pen_str}, cp_raw={cand_pelt_raw_str}, cp={cand_pelt_str}, "
              f"fit_time={pelt_info['fit_time']:.3f}s, predict_time={pelt_info['predict_time']:.3f}s]")
        print(f"    [Dynp({dynp_info['cost_model']}): n_bkps_target={dynp_info['n_bkps_target']}, "
              f"n_bkps_found={dynp_info['n_bkps_found']}, cp_raw={cand_dynp_raw_str}, cp={cand_dynp_str}, "
              f"fit_time={dynp_info['fit_time']:.3f}s, predict_time={dynp_info['predict_time']:.3f}s]")
        print(f"    [Manual: cp={cand_manual_str}, manual_time={t_manual_total:.3f}s]")
        print(f"    [Compare: {var_str}]")
        print(f"    [elapsed={elapsed_b:.2f}s, pelt_total={t_pelt_total:.3f}s, dynp_total={t_dynp_total:.3f}s, total_loop={total_loop:.1f}s]")

        merged[i-1][2] = refined_pos
        merged[i][1] = refined_pos

    return merged


# ============================================================
# Step 8: Offset correction
# ============================================================
def offset_correction(merged, fai_path, window_offset):
    """Correct first/last region boundaries for smoothing window offset."""
    chr_len = {}
    with open(fai_path) as f:
        for line in f:
            cols = line.strip().split("\t")
            chr_len[cols[0]] = int(cols[1])

    merged[-1][2] = min(merged[-1][2] + window_offset,
                        chr_len.get(merged[-1][0], merged[-1][2] + window_offset))
    merged[0][1] = 0
    return merged


# ============================================================
# Step 9: Output
# ============================================================
CLASS_RGB = {
    "PAR":        "59,110,168",
    "ANCESTRAL":  "199,199,199",
    "AMPLICONIC": "213,94,0",
    "TRANSPOSED": "0,158,115",
}

def write_output(merged, output_path):
    """Write final annotation to BED9 file with RGB colors."""
    with open(output_path, "w") as out:
        for r in merged:
            label = r[3].upper()
            rgb = CLASS_RGB.get(label, "0,0,0")
            out.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{label}\t0\t.\t{r[1]}\t{r[2]}\t{rgb}\n")

    print(f"Done. Output: {output_path}")
    print(f"Total regions: {len(merged)}")
    for cls in ["PAR", "ANCESTRAL", "TRANSPOSED", "AMPLICONIC"]:
        total = sum(r[2] - r[1] for r in merged if r[3].upper() == cls)
        count = sum(1 for r in merged if r[3] == cls)
        print(f"  {cls}: {count} regions, {total:,} bp")


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(description="Sex chromosome region annotator")

    # Input/output
    parser.add_argument("--qprop", required=True, help="Query proportion bedGraph file")
    parser.add_argument("--tmult1", required=True, help="Target mult1 proportion bedGraph file")
    parser.add_argument("--tmult-mean", required=False, default=None,
                        help="Target mean multiplicity bedGraph (received for shell compatibility, currently unused in classification)")
    parser.add_argument("--fai", required=True, help="Target .fasta.fai file")
    parser.add_argument("--output", required=True, help="Output BED file")

    # Segmentation parameters
    parser.add_argument("--qprop-thresh", type=float, default=0.60,
                        help="Homologous threshold (default: 0.60)")
    parser.add_argument("--tmult1-thresh", type=float, default=0.25,
                        help="Ampliconic threshold, below this (default: 0.25)")
    parser.add_argument("--tmult-mean-thresh", type=float, default=1000,
                        help="Satellite threshold (received for shell compatibility, currently unused in classification)")
    parser.add_argument("--win-ter", type=int, default=10000,
                        help="Tolerance buffer size in bp (default: 10000)")
    parser.add_argument("--len-ter-cut", type=int, default=2000,
                        help="Continuous violation length to confirm transition (default: 2000)")
    parser.add_argument("--eps-up", type=float, default=0.02,
                        help="Epsilon for recovery detection (default: 0.02)")

    # Reclassification
    parser.add_argument("--short-cutoff", type=int, default=100000,
                        help="Short homologous region cutoff in bp (default: 100000)")

    # Boundary refinement
    parser.add_argument("--win-boundary", type=int, default=10000,
                        help="Boundary search range in bp (default: 10000)")
    parser.add_argument("--slope-win", type=int, default=2000,
                        help="Manual slope window: half-width of left/right windows for slope-delta computation in bp (default: 2000)")
    parser.add_argument("--min-size", type=int, default=1,
                        help="PELT/Dynp min segment size in bp (default: 1)")
    parser.add_argument("--jump", type=int, default=25,
                        help="PELT/Dynp jump - candidate spacing (default: 25)")
    parser.add_argument("--refine-method", choices=["pelt", "dynp", "manual", "auto"], default="dynp",
                        help="Boundary refinement method: pelt (PELT K=2 via penalty), dynp (Dynp n_bkps=2 direct, default), manual (slope-delta only), auto (Dynp+manual, pick smaller right-segment variance)")
    parser.add_argument("--cost-model", choices=["l1", "l2", "rbf", "normal", "clinear"], default="clinear",
                        help="PELT cost model: l1 (median), l2 (mean change), rbf (distribution change, slow), normal (mean+variance, may fall back to l2), clinear (continuous piecewise linear, detects slope changes, default)")

    # Offset correction
    parser.add_argument("--window-offset", type=int, default=10000,
                        help="Smoothing window offset for end correction (default: 10000)")

    args = parser.parse_args()

    # Step 0
    qprop, tmult1, chrs, starts = load_data(args.qprop, args.tmult1)

    # Steps 1-2
    classes = classify_and_segment(qprop, tmult1, chrs, starts,
                                   args.qprop_thresh, args.tmult1_thresh,
                                   args.win_ter, args.len_ter_cut, args.eps_up)

    # Step 3
    regions = merge_regions(classes, chrs, starts, tmult1)

    # Step 4
    regions = reclassify_short_hom(regions, args.short_cutoff, args.tmult1_thresh, args.window_offset)

    # Step 5
    regions = assign_par_transposed(regions)

    # Step 6
    merged = remerge(regions)

    # Step 7
    merged = refine_boundaries(merged, qprop, tmult1, chrs, starts,
                               args.qprop_thresh, args.tmult1_thresh,
                               args.win_boundary, args.slope_win,
                               args.min_size, args.jump,
                               refine_method=args.refine_method,
                               cost_model=args.cost_model)

    # Step 8
    merged = offset_correction(merged, args.fai, args.window_offset)

    # Step 9
    write_output(merged, args.output)


if __name__ == "__main__":
    main()
