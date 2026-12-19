#!/usr/bin/env python3
"""
region_classifier.py — XY chromosome region annotator using k-mer based metrics.

Classifies sex chromosome regions into PAR, ancestral, transposed, and ampliconic
using query_prop and target_mult1_prop signals from smoothed bedGraph files.
The signal files hold a row only for a window whose k-mer starts are all valid. Each
contiguous run of rows is segmented on its own, and sequence that no complete valid
window covers is written as GAP.
"""

import numpy as np
import argparse
import bisect
import sys
import time
import ruptures as rpt
from ruptures.exceptions import BadSegmentationParameters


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
# Contiguous runs of signal rows
# ============================================================
def signal_runs(chrs, starts):
    """Index ranges [run_start, run_end) of the contiguous runs of signal rows.

    amplicover-region step 4 writes a row only for a window whose k-mer starts are all valid,
    so rows are missing wherever a window held an invalid k-mer start. A run ends where the
    chromosome changes or where the next row does not start one position after the previous
    row. Segmentation, merging and boundary refinement work on one run at a time.
    """
    run_bounds = []
    run_start = 0
    for i in range(1, len(starts)):
        if chrs[i] != chrs[i-1] or starts[i] != starts[i-1] + 1:
            run_bounds.append((run_start, i))
            run_start = i
    run_bounds.append((run_start, len(starts)))
    print(f"Contiguous signal runs: {len(run_bounds)}")
    return run_bounds


# ============================================================
# GMM class rule (-e): model written by estimate_gmm.py
# ============================================================
GMM_CLASS_NAMES = ("homologous", "ampliconic", "ancestral")
GMM_CHUNK = 5000000


def load_gmm_model(model_path):
    """Read the key/value model table written by estimate_gmm.py."""
    model = {}
    with open(model_path) as f:
        for line in f:
            key, value = line.rstrip("\n").split("\t")
            model[key] = value
    return model


def gmm_classify_positions(qprop, tmult1, model):
    """Per-position class codes (index into GMM_CLASS_NAMES) for the whole input.

    Rule (estimate_gmm.py), x = qprop, y = sqrt(tmult1):
    homologous when homologous_line_a*x + homologous_line_b*y >= homologous_line_c;
    otherwise ampliconic when y < slope*x + boundary_intercept; otherwise ancestral.
    """
    print("Applying GMM class rule...")
    line_a = float(model["homologous_line_a"])
    line_b = float(model["homologous_line_b"])
    line_c = float(model["homologous_line_c"])
    slope = float(model["slope"])
    boundary_intercept = float(model["boundary_intercept"])

    n = len(qprop)
    gmm_class = np.empty(n, dtype=np.int8)
    for chunk_start in range(0, n, GMM_CHUNK):
        chunk_end = min(chunk_start + GMM_CHUNK, n)
        qp = qprop[chunk_start:chunk_end]
        sqrt_tm = np.sqrt(tmult1[chunk_start:chunk_end])
        is_homologous = line_a * qp + line_b * sqrt_tm >= line_c
        is_ampliconic = sqrt_tm < slope * qp + boundary_intercept
        gmm_class[chunk_start:chunk_end] = np.where(is_homologous, 0, np.where(is_ampliconic, 1, 2))
    for code, name in enumerate(GMM_CLASS_NAMES):
        print(f"  {name}: {int((gmm_class == code).sum())} positions")
    return gmm_class


# ============================================================
# Steps 1-2: Classification with state machine
# ============================================================
def classify_and_segment(qprop, tmult1, chrs, starts, run_bounds,
                         qprop_thresh, tmult1_thresh,
                         win_ter, len_ter_cut, eps_up, gmm_class=None):
    """Per-position classification with tolerance buffer state machine.

    Every contiguous run of signal rows (signal_runs) is segmented on its own: the state is
    set again at the first row of a run, and the lookahead and the tolerance buffer stop at
    the end of the run, which is treated as the end of the input.
    """
    print("Running state machine with tolerance buffer...")
    n = len(qprop)

    def classify_position(idx):
        if gmm_class is not None:
            return GMM_CLASS_NAMES[gmm_class[idx]]
        qp = qprop[idx]
        tm = tmult1[idx]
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
    for run_start, run_end in run_bounds:
        i = run_start
        cur_state = classify_position(i)
        classes[i] = cur_state
        i += 1

        while i < run_end:
            raw_cls = classify_position(i)

            if raw_cls == cur_state:
                classes[i] = cur_state
                i += 1
            else:
                buf_start = i
                violation_len = 0
                prev_val = None
                confirmed = False

                signal = get_signal_for_state(cur_state)

                for j in range(buf_start, min(buf_start + win_ter, run_end)):
                    raw_j = classify_position(j)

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
                    new_state = classify_position(buf_start)
                    cur_state = new_state
                    for k in range(buf_start, i if i > buf_start else buf_start):
                        classes[k] = cur_state
                    i = buf_start
                else:
                    buf_end = min(j + 1 if 'j' in dir() else buf_start + 1, run_end)
                    for k in range(buf_start, buf_end):
                        if k < run_end:
                            classes[k] = cur_state
                    i = buf_end

    print(f"  Classification done")
    return classes


# ============================================================
# Step 3: Merge into regions
# ============================================================
def merge_regions(classes, chrs, starts, tmult1, run_bounds, window_size, kmer_size):
    """Merge consecutive same-class positions into regions, one contiguous signal run at a time.

    Regions of different runs are never merged. The last region of a run ends at the sequence
    endpoint covered by the last valid window of the run: a window starting at s holds the
    k-mer starts s .. s + window_size - 1, and the last of those k-mers ends at
    s + window_size + kmer_size - 1 (BED-exclusive). This is the only place where a run end is
    extended, so the span is neither extended nor counted a second time later.
    """
    print("Merging regions...")
    regions = []
    for run_start, run_end in run_bounds:
        st = starts[run_start]
        prev_cls = classes[run_start]
        prev_chr = chrs[run_start]
        tmult1_sum = tmult1[run_start]
        cnt = 1

        for i in range(run_start + 1, run_end):
            if classes[i] != prev_cls:
                regions.append([prev_chr, st, starts[i-1] + 1, prev_cls, tmult1_sum / cnt])
                st = starts[i]
                prev_cls = classes[i]
                tmult1_sum = tmult1[i]
                cnt = 1
            else:
                tmult1_sum += tmult1[i]
                cnt += 1
        regions.append([prev_chr, st, starts[run_end-1] + window_size + kmer_size - 1, prev_cls, tmult1_sum / cnt])

    print(f"  {len(regions)} raw regions")
    return regions


# ============================================================
# Step 4: Short homologous reclassify
# ============================================================
def reclassify_short_hom(regions, short_cutoff, tmult1_thresh):
    """Reclassify short homologous regions to ampliconic or ancestral.

    The region length already holds the run-end extension of merge_regions, so no offset is added here.
    """
    for i, r in enumerate(regions):
        if r[3] == "homologous":
            length = r[2] - r[1]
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
    """Merge adjacent regions with same class, only when their intervals touch.

    Regions separated by missing signal (different signal runs) do not touch and stay apart.
    """
    merged = [[regions[0][0], regions[0][1], regions[0][2], regions[0][3]]]
    for i in range(1, len(regions)):
        if regions[i][3] == merged[-1][3] and regions[i][0] == merged[-1][0] and regions[i][1] == merged[-1][2]:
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


def manual_refine(signal, b_idx, search_start, search_end, expected_left_higher, slope_win,
                  run_start_idx, run_end_idx):
    """Manual method (v0.1 logic): top 10% delta candidates + signal extremum tiebreak.
    Search range is externally clipped (search_start, search_end) to respect neighbor boundaries.
    The slope windows stay inside the signal run [run_start_idx, run_end_idx) of the boundary.
    """
    direction = "decrease" if expected_left_higher else "increase"

    # slope_win margin within the clipped range (slope window needs slope_win on each side)
    sa = max(run_start_idx + slope_win, search_start)
    se = min(run_end_idx - slope_win, search_end)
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
    When ruptures rejects the search range as too short for two breakpoints at this jump
    (BadSegmentationParameters), there is no candidate: None is returned and the caller keeps
    the boundary of the segmentation (dynp_fail_fallback). Every other error is raised.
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
    try:
        bkps = algo.predict(n_bkps=2)
    except BadSegmentationParameters:
        info["predict_time"] = time.time() - t_predict
        return None, info
    info["predict_time"] = time.time() - t_predict
    info["n_bkps_found"] = len(bkps) - 1

    cp_in_slice = max(bkps[:-1])
    return search_start + cp_in_slice, info


def right_segment_var(signal, candidate_idx, window_end):
    """Variance of [candidate_idx, window_end). Returns inf if empty (candidate_idx >= window_end)."""
    if candidate_idx >= window_end:
        return float('inf')
    return float(signal[candidate_idx:window_end].var())


def refine_boundaries(merged, qprop, tmult1, chrs, starts, run_bounds,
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

    Only a class transition inside one contiguous signal run is refined, and its search range is
    clipped to that run. The end of a run is not a class transition and is left where it is.
    A transition inside a run is not skipped because it lies close to the end of the run. When the
    clipped range is too short for the search, the boundary of the segmentation is kept.
    """
    print(f"Refining boundaries (v0.2: refine_method={refine_method}, cost_model={cost_model}, full diagnostics)...")
    t_step_start = time.time()
    n = len(qprop)

    t_dict = time.time()
    pos_to_idx = {}
    for i in range(n):
        pos_to_idx[(chrs[i], starts[i])] = i
    print(f"  pos_to_idx built in {time.time()-t_dict:.2f}s ({n} entries)")
    run_first_indices = [run_start_idx for run_start_idx, _ in run_bounds]

    t_loop = time.time()

    for i in range(1, len(merged)):
        boundary_pos = merged[i][1]
        chr_name = merged[i][0]
        left_cls = merged[i-1][3]
        right_cls = merged[i][3]

        # Two regions that do not touch lie in different signal runs: this is the end of a run,
        # not a class transition, and it is not refined.
        if merged[i-1][0] != chr_name or merged[i-1][2] != boundary_pos:
            print(f"  Boundary {i}: {merged[i-1][2]} / {boundary_pos} ({left_cls} | {right_cls}, end of a signal run, not refined)")
            continue

        key = (chr_name, boundary_pos)
        if key not in pos_to_idx:
            continue
        b_idx = pos_to_idx[key]
        run_start_idx, run_end_idx = run_bounds[bisect.bisect_right(run_first_indices, b_idx) - 1]

        # Select signal AND expected direction by class label
        # ampliconic-related transitions: tmult1 signal
        # PAR/transposed-related transitions: qprop signal
        # expected_left_higher = True  -> signal should DECREASE across boundary (left > right)
        # expected_left_higher = False -> signal should INCREASE across boundary (left < right)
        if "ampliconic" in [left_cls, right_cls]:
            signal = tmult1
            if right_cls == "ampliconic":
                expected_left_higher = True   # entering ampliconic: tmult1 left > right
            else:
                expected_left_higher = False  # leaving ampliconic: tmult1 left < right
        elif "PAR" in [left_cls, right_cls] or "transposed" in [left_cls, right_cls]:
            signal = qprop
            if right_cls in ("PAR", "transposed"):
                expected_left_higher = False  # entering PAR/transposed: qprop left < right
            else:
                expected_left_higher = True   # leaving PAR/transposed: qprop left > right
        else:
            raise ValueError(f"Unexpected class pair at boundary {i}: {left_cls} -> {right_cls}")

        # Neighbor boundary positions in signal index
        prev_pos = merged[i-1][1]   # left neighbor boundary pos (already-refined for i>=2)
        next_pos = merged[i][2]     # right neighbor boundary pos (still 1st boundary)
        prev_idx = pos_to_idx.get((chr_name, prev_pos), 0)
        next_idx = pos_to_idx.get((chr_name, next_pos), n)

        # Search range: clip by win_boundary AND by neighbor boundaries AND by the signal run
        search_start = max(run_start_idx, b_idx - win_boundary, prev_idx)
        search_end = min(run_end_idx, b_idx + win_boundary, next_idx)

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
            candidate_manual = manual_refine(signal, b_idx, search_start, search_end, expected_left_higher, slope_win,
                                             run_start_idx, run_end_idx)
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
# Step 8: Final class GAP
# ============================================================
def add_gap_regions(merged, fai_path):
    """Add the class GAP: every part of a chromosome that no region covers.

    The regions cover the sequence spans of the complete valid windows, run ends included
    (merge_regions), so nothing is extended here. Their complement within the chromosome
    length is GAP. It holds assembly gaps and other ambiguous sequence, and A/C/G/T stretches
    too short to hold one complete valid window.
    This replaces the former offset correction, which extended the last region by the window
    offset and set the first start to 0.
    """
    chr_len = {}
    with open(fai_path) as f:
        for line in f:
            cols = line.strip().split("\t")
            chr_len[cols[0]] = int(cols[1])

    rows = []
    prev_chr = None
    prev_end = None
    for region in merged:
        if region[0] != prev_chr:
            if prev_chr is not None and prev_end < chr_len[prev_chr]:
                rows.append([prev_chr, prev_end, chr_len[prev_chr], "GAP"])
            if region[1] > 0:
                rows.append([region[0], 0, region[1], "GAP"])
        elif region[1] > prev_end:
            rows.append([region[0], prev_end, region[1], "GAP"])
        elif region[1] < prev_end:
            raise RuntimeError(f"Regions overlap at {region[0]}:{region[1]} (previous end {prev_end})")
        if region[2] > chr_len[region[0]]:
            raise RuntimeError(f"Region {region[0]}:{region[1]}-{region[2]} ends beyond the chromosome length {chr_len[region[0]]}")
        rows.append(region)
        prev_chr = region[0]
        prev_end = region[2]
    if prev_end < chr_len[prev_chr]:
        rows.append([prev_chr, prev_end, chr_len[prev_chr], "GAP"])
    print(f"  GAP regions added: {sum(1 for row in rows if row[3] == 'GAP')}")
    return rows


# ============================================================
# Step 9: Output
# ============================================================
CLASS_RGB = {
    "PAR":        "59,110,168",
    "ANCESTRAL":  "199,199,199",
    "AMPLICONIC": "213,94,0",
    "TRANSPOSED": "0,158,115",
    # Final label of a Homologous chain that is not PAR (homologs.py). It takes the colour
    # of TRANSPOSED, which remains only as a provisional label of the k-mer segmentation BED.
    "HOMOLOGOUS": "0,158,115",
    # Sequence without a complete valid window (add_gap_regions).
    "GAP":        "0,0,0",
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
    for cls in ["PAR", "HOMOLOGOUS", "ANCESTRAL", "TRANSPOSED", "AMPLICONIC", "GAP"]:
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
    parser.add_argument("--gmm-model", required=False, default=None,
                        help="GMM model TSV from estimate_gmm.py. When given, per-position classes follow the GMM rule instead of --qprop-thresh/--tmult1-thresh")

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

    # Run-end extension (the former offset correction is no longer applied)
    parser.add_argument("--window-offset", type=int, default=10000,
                        help="Received for shell compatibility, not used. Run ends are extended by --window-size and --kmer")
    parser.add_argument("--window-size", type=int, required=True,
                        help="Sliding window size of the signal tracks, in k-mer start positions")
    parser.add_argument("--kmer", type=int, required=True,
                        help="K-mer size of the signal tracks")

    args = parser.parse_args()

    # Step 0
    qprop, tmult1, chrs, starts = load_data(args.qprop, args.tmult1)

    # GMM class rule (only with --gmm-model)
    gmm_class = None
    if args.gmm_model is not None:
        gmm_class = gmm_classify_positions(qprop, tmult1, load_gmm_model(args.gmm_model))

    # Contiguous runs of signal rows
    run_bounds = signal_runs(chrs, starts)

    # Steps 1-2
    classes = classify_and_segment(qprop, tmult1, chrs, starts, run_bounds,
                                   args.qprop_thresh, args.tmult1_thresh,
                                   args.win_ter, args.len_ter_cut, args.eps_up,
                                   gmm_class=gmm_class)

    # Step 3
    regions = merge_regions(classes, chrs, starts, tmult1, run_bounds, args.window_size, args.kmer)

    # Step 4
    regions = reclassify_short_hom(regions, args.short_cutoff, args.tmult1_thresh)

    # Step 5
    regions = assign_par_transposed(regions)

    # Step 6
    merged = remerge(regions)

    # Step 7
    merged = refine_boundaries(merged, qprop, tmult1, chrs, starts, run_bounds,
                               args.qprop_thresh, args.tmult1_thresh,
                               args.win_boundary, args.slope_win,
                               args.min_size, args.jump,
                               refine_method=args.refine_method,
                               cost_model=args.cost_model)

    # Step 8
    merged = add_gap_regions(merged, args.fai)

    # Step 9
    write_output(merged, args.output)


if __name__ == "__main__":
    main()
