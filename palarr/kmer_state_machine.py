#!/usr/bin/env python3
"""
kmer_state_machine.py — Dict-lifecycle state machine for k-mer distance signal classification.

Identifies palindromes, amplicons, and erosion from k-mer distance bedGraph signals.

Algorithm:
  1. Scan 1bp positions sequentially.
  2. For each position, check if k-mer dist matches any active dict (slope-based).
  3. If matched → update dict. If not → create new dict (state=free).
  4. Free dicts get fixed to pal/amp after sufficient consecutive slope matches.
  5. Fixed dicts get finalized (registered) when last_pos distance exceeds threshold.
  6. Free dicts get pruned (dropped) when last_pos distance exceeds prune threshold.
  7. Erosion = overlap of 2+ pal dicts in same genomic region.

Input:  bedGraph (chr start end kmer_dist)
Output: BED (chr start end class)

Usage:
  python kmer_state_machine.py \\
    --signal signal.bedGraph \\
    --output result.bed \\
    [--pal_slope 2.0] [--pal_tol 0.1] \\
    [--amp_dist_tol 1000] \\
    [--pal_finalize_dist 100000] \\
    [--amp_finalize_dist 10000] \\
    [--amp_min_span 5000] [--pal_min_span 5000] \\
    [--pal_merge_gap 100] \\
    [--pending_gap_threshold 100] [--pending_confirm_len 100]
"""

import argparse
import os
import sys
import numpy as np


# ============================================================
# Data loading
# ============================================================
def load_bedgraph(path, region_chrom=None, region_start=None, region_end=None):
    """Load bedGraph signal. Optionally filter by region during load.
    Assumes file is sorted by position. Returns (chrom, starts, dists) as numpy arrays."""
    chroms = []
    starts = []
    dists = []
    past_region = False
    with open(path) as f:
        for line in f:
            if line.startswith("#") or line.startswith("track"):
                continue
            fields = line.strip().split("\t")
            if len(fields) < 4:
                continue
            c = fields[0]
            s = int(fields[1])
            if region_chrom is not None:
                if c != region_chrom:
                    if past_region:
                        break
                    continue
                if s < region_start:
                    continue
                if s >= region_end:
                    break
                past_region = True
            chroms.append(c)
            starts.append(s)
            dists.append(int(float(fields[3])))
    chroms = np.array(chroms)
    starts = np.array(starts, dtype=np.int64)
    dists = np.array(dists, dtype=np.int64)
    if len(starts) == 0:
        return chroms, starts, dists
    order = np.argsort(starts)
    return chroms[order], starts[order], dists[order]


# ============================================================
# Track as dict + helper functions
# ============================================================
def new_track(pos, dist, state):
    return {
        "start_pos": pos,
        "start_dist": dist,
        "last_pos": pos,
        "last_dist": dist,
        "regions": [[pos, pos]],
        "match_count": 1,
        "run_count": 0,
        "state": state,
        # Pending chain after gap
        "pending_start": None,
        "pending_count": 0,
        "pending_consecutive": 0,
        "last_pending_pos": 0,
        "last_pending_dist": 0,
    }


def track_span(t):
    return t["last_pos"] - t["start_pos"]


def primary_match(t, pos, dist, pal_slope, pal_tol, amp_dist_tol):
    """Check if (pos, dist) matches this track's trendline.
    Pal: slope-based (last_pos). Amp: absolute dist diff (start_dist).
    Returns 'pal', 'amp', or None."""
    dp = pos - t["last_pos"]
    if dp == 0:
        return None

    state = t["state"]
    if state == "pal":
        observed_slope = (dist - t["last_dist"]) / dp
        if abs(observed_slope - pal_slope) <= pal_tol:
            return "pal"
        return None
    elif state == "amp":
        if abs(dist - t["start_dist"]) <= amp_dist_tol:
            return "amp"
        return None
    return None


def track_all_update(t, pos, dist, match_type):
    """Update track with matched position."""
    if pos - t["last_pos"] <= 1:
        t["regions"][-1][1] = pos
    else:
        t["regions"].append([pos, pos])

    # Run count: any dist change -> +1
    if dist != t["last_dist"]:
        t["run_count"] += 1

    t["last_pos"] = pos
    t["last_dist"] = dist
    t["match_count"] += 1


# ============================================================
# Pal merge helper
# ============================================================
def _try_merge_pal(active_tracks, new_pal, pal_merge_gap, pal_slope, amp_min_span, merge_dist_slope, merge_tol, log):
    """When a new pal track is fixed, search backwards for previous pal within reachback.
    Reachback = start_dist / merge_dist_slope. Try merge with each pal within reachback.
    Merge condition: 2nd slope (start-based) within merge_tol.
    new_pal: {"start_pos": int, "start_dist": int, "last_pos": int, "last_dist": int, ...}
    Returns list of indices to remove from active_tracks."""
    new_idx = None
    for i, t in enumerate(active_tracks):
        if t is new_pal:
            new_idx = i
            break
    if new_idx is None:
        return []

    # Reachback: how far back to look
    reachback = int(new_pal["start_dist"] / merge_dist_slope) if merge_dist_slope > 0 else 0
    reachback_pos = new_pal["start_pos"] - reachback
    log(1, f"[MERGE_SEARCH] new_pal start={new_pal['start_pos']} start_dist={new_pal['start_dist']} "
           f"reachback={reachback} reachback_pos={reachback_pos}")

    # Search backwards, try merge with each pal within reachback
    for i in range(new_idx - 1, -1, -1):
        if active_tracks[i]["state"] != "pal":
            continue
        prev_pal = active_tracks[i]
        if prev_pal["last_pos"] < reachback_pos:
            log(1, f"[MERGE_SEARCH] prev_pal start={prev_pal['start_pos']} last_pos={prev_pal['last_pos']} "
                   f"< reachback_pos={reachback_pos} -> stop searching")
            break

        # Slope check
        gap = new_pal["start_pos"] - prev_pal["last_pos"]
        dp = new_pal["last_pos"] - prev_pal["start_pos"]
        if dp <= 0:
            continue
        slope_2nd = (new_pal["last_dist"] - prev_pal["start_dist"]) / dp
        if abs(slope_2nd - pal_slope) > merge_tol:
            log(1, f"[NO_MERGE] 2nd slope={slope_2nd:.4f} out of tolerance(merge_tol={merge_tol}), gap={gap} "
                   f"new_start={new_pal['start_pos']} prev_start={prev_pal['start_pos']}")
            continue

        # Merge
        log(1, f"[MERGE] 2nd slope={slope_2nd:.4f} within tolerance(merge_tol={merge_tol}), gap={gap} "
               f"new_start={new_pal['start_pos']} prev_start={prev_pal['start_pos']}")
        log(1, f"[MERGE] pal track(start={new_pal['start_pos']}) merged into "
               f"pal track(start={prev_pal['start_pos']})")

        prev_pal["last_pos"] = new_pal["last_pos"]
        prev_pal["last_dist"] = new_pal["last_dist"]
        prev_pal["match_count"] += new_pal["match_count"]
        prev_pal["regions"].extend(new_pal["regions"])

        # Collapse disabled — only remove new_pal (merged into prev_pal)
        return [new_idx]

    return []


# ============================================================
# State machine
# ============================================================
def run_state_machine(starts, dists, params, log_level=0, log_file=None, log_append=False, max_pos=None):
    """Run dict-lifecycle state machine.

    log_level:
        0: progress only
        1: finalize/prune/fix events
        2: per-pos matching detail (slow, debug only)

    Returns:
        finalized: list of Track objects that passed finalization
    """
    pal_slope = params["pal_slope"]
    pal_tol = params["pal_tol"]
    amp_dist_tol = params["amp_dist_tol"]
    pal_finalize_dist = params["pal_finalize_dist"]
    amp_finalize_dist = params["amp_finalize_dist"]
    amp_min_span = params["amp_min_span"]
    pal_min_span = params["pal_min_span"]
    pal_merge_gap = params["pal_merge_gap"]
    pending_gap_threshold = params["pending_gap_threshold"]
    pending_confirm_len = params["pending_confirm_len"]
    lookahead_len = params["lookahead_len"]
    tertiary_dist = params["tertiary_dist"]
    tertiary_tol = params["tertiary_tol"]
    coverage_min = params["coverage_min"]
    run_ratio_max = params["run_ratio_max"]
    amp_pal_reject_ratio = params["amp_pal_reject_ratio"]
    merge_dist_slope = params["merge_dist_slope"]
    merge_tol = params["merge_tol"]

    active_tracks = []
    finalized = []
    n = len(starts)

    report_interval = max(1, n // 20)

    # Log output destination
    import sys as _sys
    logf = open(log_file, "a" if log_append else "w") if log_file else _sys.stderr

    def log(level, msg):
        if log_level >= level:
            if max_pos is not None:
                real = max_pos - pos
                print(f"[real={real}] {msg}", file=logf)
            else:
                print(msg, file=logf)

    for i in range(n):
        pos = int(starts[i])
        dist = int(dists[i])

        # Skip dist=0 (unique k-mer)
        if dist == 0:
            log(2, f"[SKIP] pos={pos} dist=0 (unique k-mer)")
            # Amp run_count: dist=0 breaks amp continuity
            for track in active_tracks:
                if track["state"] == "amp":
                    track["run_count"] += 1

            # Finalize check on dist=0
            to_remove = []
            for idx, track in enumerate(active_tracks):
                gap = pos - track["last_pos"]
                if track["state"] == "pal" and gap > pal_finalize_dist:
                    if track_span(track) >= pal_min_span:
                        finalized.append(track)
                        log(1, f"[FINALIZE] pos={pos} pal track(start={track['start_pos']} end={track['last_pos']} "
                               f"span={track_span(track)} count={track['match_count']} gap={gap}) -> registered")
                    else:
                        log(1, f"[DROP] pos={pos} pal track(start={track['start_pos']} end={track['last_pos']} "
                               f"span={track_span(track)} < min_span={pal_min_span}) -> dropped")
                    to_remove.append(idx)
                elif track["state"] == "amp" and gap > amp_finalize_dist:
                    if track_span(track) >= amp_min_span:
                        finalized.append(track)
                        log(1, f"[FINALIZE] pos={pos} amp track(start={track['start_pos']} end={track['last_pos']} "
                               f"span={track_span(track)} count={track['match_count']} gap={gap}) -> registered")
                    else:
                        log(1, f"[DROP] pos={pos} amp track(start={track['start_pos']} end={track['last_pos']} "
                               f"span={track_span(track)} < min_span={amp_min_span}) -> dropped")
                    to_remove.append(idx)
            for idx in sorted(set(to_remove), reverse=True):
                active_tracks.pop(idx)

            # Terminate check on dist=0
            to_remove = []
            for idx, track in enumerate(active_tracks):
                if track["state"] in ("pal", "amp"):
                    elapsed = pos - track["start_pos"]
                    if elapsed > 0 and track["match_count"] / elapsed < coverage_min:
                        min_span = pal_min_span if track["state"] == "pal" else amp_min_span
                        if track_span(track) < min_span:
                            log(1, f"[COV_DROP] pos={pos} {track['state']} track(start={track['start_pos']}) coverage {track['match_count']/elapsed:.2f} < {coverage_min} "
                                   f"span={track_span(track)} < min_span={min_span} -> drop")
                        else:
                            log(1, f"[COV_TERM] pos={pos} {track['state']} track(start={track['start_pos']}) coverage {track['match_count']/elapsed:.2f} < {coverage_min} "
                                   f"(match={track['match_count']} elapsed={elapsed}) -> finalize")
                            finalized.append(track)
                        to_remove.append(idx)
                    elif track["state"] == "amp" and elapsed > 0 and track["run_count"] / elapsed > run_ratio_max:
                        if track_span(track) < amp_min_span:
                            log(1, f"[RUN_DROP] pos={pos} amp track(start={track['start_pos']}) run_ratio {track['run_count']/elapsed:.2f} > {run_ratio_max} "
                                   f"span={track_span(track)} < min_span -> drop")
                        else:
                            log(1, f"[RUN_TERM] pos={pos} amp track(start={track['start_pos']}) run_ratio {track['run_count']/elapsed:.2f} > {run_ratio_max} "
                                   f"(run={track['run_count']} elapsed={elapsed}) -> finalize")
                            finalized.append(track)
                        to_remove.append(idx)
            for idx in sorted(set(to_remove), reverse=True):
                active_tracks.pop(idx)

            if i % report_interval == 0:
                log(0, f"[PROGRESS] [{i}/{n}] pos={pos} active={len(active_tracks)} finalized={len(finalized)}")
            continue

        # === Pass 1: Prune and finalize dead tracks ===
        to_remove = []
        for idx, track in enumerate(active_tracks):
            gap = pos - track["last_pos"]

            if track["state"] == "pal" and gap > pal_finalize_dist:
                if track_span(track) >= pal_min_span:
                    finalized.append(track)
                    log(1, f"[FINALIZE] pos={pos} pal track(start={track['start_pos']} end={track['last_pos']} "
                           f"span={track_span(track)} count={track['match_count']} gap={gap}) -> registered")
                else:
                    log(1, f"[DROP] pos={pos} pal track(start={track['start_pos']} end={track['last_pos']} "
                           f"span={track_span(track)} < min_span={pal_min_span}) -> dropped")
                to_remove.append(idx)
            elif track["state"] == "amp" and gap > amp_finalize_dist:
                if track_span(track) >= amp_min_span:
                    finalized.append(track)
                    log(1, f"[FINALIZE] pos={pos} amp track(start={track['start_pos']} end={track['last_pos']} "
                           f"span={track_span(track)} count={track['match_count']} gap={gap}) -> registered")
                else:
                    log(1, f"[DROP] pos={pos} amp track(start={track['start_pos']} end={track['last_pos']} "
                           f"span={track_span(track)} < min_span={amp_min_span}) -> dropped")
                to_remove.append(idx)

        for idx in sorted(set(to_remove), reverse=True):
            active_tracks.pop(idx)

        # === Pass 2: Priority matching ===
        best = None  # (idx, track, match_type, dp, observed_slope, is_pending, priority, score, method)
        for idx, track in enumerate(active_tracks):
            dp = pos - track["last_pos"]
            if dp > pending_gap_threshold and track["state"] == "pal":
                match_type = None
                method = None
            else:
                match_type = primary_match(track, pos, dist, pal_slope, pal_tol, amp_dist_tol)
                method = "primary"
                # Amp eating pal signal: reject amp if local slope is pal
                if match_type == "amp" and i > 0:
                    local_slope = dist - int(dists[i-1])
                    if abs(local_slope - pal_slope) <= pal_tol:
                        match_type = None

            # Pal secondary+tertiary: if primary failed, try secondary slope + tertiary slope
            if match_type is None and track["state"] == "pal":
                sp = pos - track["start_pos"]
                secondary = (dist - track["start_dist"]) / sp
                if abs(secondary - pal_slope) <= pal_tol:
                    # Tertiary: forward window median diff
                    if i + tertiary_dist <= n:
                        t_window = dists[i:i+tertiary_dist]
                        t_median = np.median(np.diff(t_window))
                        if abs(t_median - pal_slope) <= tertiary_tol:
                            match_type = "pal"
                            method = "sec+ter"

            if match_type is None:
                continue
            if dp == 0:
                raise RuntimeError(f"dp==0 at pos={pos}, track start={track['start_pos']}")
            observed_slope = (dist - track["last_dist"]) / dp
            is_pending = (dp > pending_gap_threshold)

            # Priority: normal pal=1, pending pal=2, normal amp=3, pending amp=4
            if match_type == "pal":
                priority = 2 if is_pending else 1
                score = abs(observed_slope - pal_slope)
            else:
                priority = 4 if is_pending else 3
                score = abs(dist - track["start_dist"])

            if best is None or priority < best[6] or (priority == best[6] and score < best[7]):
                best = (idx, track, match_type, dp, observed_slope, is_pending, priority, score, method)

        # Apply best match
        to_remove = []
        if best is not None:
            idx, track, match_type, dp, observed_slope, is_pending, priority, score, method = best

            # Compute all slopes for logging
            sp = pos - track["start_pos"]
            secondary_slope = (dist - track["start_dist"]) / sp if sp > 0 else 0
            if i + tertiary_dist <= n:
                t_median = np.median(np.diff(dists[i:i+tertiary_dist]))
            else:
                t_median = float('nan')

            if is_pending:
                # Amp pending: reject if forward window has pal signal
                if track["state"] == "amp" and i + pending_confirm_len <= n:
                    fwd_diffs = np.diff(dists[i:i+pending_confirm_len])
                    pal_ratio = np.sum(fwd_diffs == pal_slope) / len(fwd_diffs)
                    if pal_ratio >= amp_pal_reject_ratio:
                        log(2, f"[AMP_PAL_REJECT] pos={pos} pal_ratio={pal_ratio:.2f} >= {amp_pal_reject_ratio} -> amp pending rejected")
                        best = None

            if is_pending and best is not None:
                if track["pending_start"] is None:
                    track["pending_start"] = pos
                    track["pending_count"] = 1
                    track["pending_consecutive"] = 1
                    track["last_pending_pos"] = pos
                    track["last_pending_dist"] = dist
                    log(2, f"[PENDING] pos={pos} dist={dist} gap={dp} state={track['state']} method={method} "
                           f"primary={observed_slope:.4f} secondary={secondary_slope:.4f} tertiary={t_median:.4f} "
                           f"-> pending started for track(start={track['start_pos']} match_count={track['match_count']})")
                else:
                    track["pending_count"] += 1
                    # Run count: dist change during pending
                    if track["state"] == "amp" and dist != track["last_pending_dist"]:
                        track["run_count"] += 1
                    track["last_pending_dist"] = dist
                    if pos - track["last_pending_pos"] == 1:
                        track["pending_consecutive"] += 1
                    else:
                        track["pending_consecutive"] = 1
                    track["last_pending_pos"] = pos
                    log(2, f"[PENDING_MATCH] pos={pos} dist={dist} state={track['state']} method={method} "
                           f"primary={observed_slope:.4f} secondary={secondary_slope:.4f} tertiary={t_median:.4f} "
                           f"count={track['pending_count']} consecutive={track['pending_consecutive']} "
                           f"track(start={track['start_pos']})")
                    if track["pending_consecutive"] >= pending_confirm_len:
                        track["match_count"] += track["pending_count"] - 1
                        track_all_update(track, pos, dist, match_type)
                        log(1, f"[PENDING_OK] track(start={track['start_pos']}) pending_start={track['pending_start']} "
                               f"pending_count={track['pending_count']} consecutive={track['pending_consecutive']} -> confirmed")
                        track["pending_start"] = None
                        track["pending_count"] = 0
                        track["pending_consecutive"] = 0
                        track["last_pending_pos"] = 0
                        track["last_pending_dist"] = 0
            elif not is_pending and best is not None:
                # Normal match
                min_span = pal_min_span if track["state"] == "pal" else amp_min_span
                if track_span(track) < min_span:
                    new_span = pos - track["start_pos"]
                    new_match = track["match_count"] + 1
                    if new_span > 0 and new_match / new_span < coverage_min:
                        log(2, f"[REJECT] pos={pos} -> track(start={track['start_pos']}) "
                               f"would drop coverage to {new_match/new_span:.2f}, skipping")
                        best = None  # reject
                    else:
                        track_all_update(track, pos, dist, match_type)
                        log(2, f"[MATCH] pos={pos} dist={dist} -> track(start={track['start_pos']} state={track['state']}) "
                               f"method={method} primary={observed_slope:.4f} secondary={secondary_slope:.4f} "
                               f"tertiary={t_median:.4f} match_count={track['match_count']}")
                else:
                    track_all_update(track, pos, dist, match_type)
                    log(2, f"[MATCH] pos={pos} dist={dist} -> track(start={track['start_pos']} state={track['state']}) "
                           f"method={method} primary={observed_slope:.4f} secondary={secondary_slope:.4f} "
                           f"tertiary={t_median:.4f} match_count={track['match_count']}")

        # Non-best amp tracks: run_count update
        best_track = best[1] if best is not None else None
        for track in active_tracks:
            if track is best_track:
                continue
            if track["state"] == "amp":
                if abs(dist - track["start_dist"]) > amp_dist_tol or dist != track["last_dist"]:
                    track["run_count"] += 1

        # Coverage/run terminate: all fixed tracks
        for idx, track in enumerate(active_tracks):
            if track["state"] in ("pal", "amp"):
                elapsed = pos - track["start_pos"]
                if elapsed > 0 and track["match_count"] / elapsed < coverage_min:
                    min_span = pal_min_span if track["state"] == "pal" else amp_min_span
                    if track_span(track) < min_span:
                        log(1, f"[COV_DROP] pos={pos} {track['state']} track(start={track['start_pos']}) coverage {track['match_count']/elapsed:.2f} < {coverage_min} "
                               f"span={track_span(track)} < min_span={min_span} -> drop")
                    else:
                        log(1, f"[COV_TERM] pos={pos} {track['state']} track(start={track['start_pos']}) coverage {track['match_count']/elapsed:.2f} < {coverage_min} "
                               f"(match={track['match_count']} elapsed={elapsed}) -> finalize")
                        finalized.append(track)
                    to_remove.append(idx)
                elif track["state"] == "amp" and elapsed > 0 and track["run_count"] / elapsed > run_ratio_max:
                    if track_span(track) < amp_min_span:
                        log(1, f"[RUN_DROP] pos={pos} amp track(start={track['start_pos']}) run_ratio {track['run_count']/elapsed:.2f} > {run_ratio_max} "
                               f"span={track_span(track)} < min_span -> drop")
                    else:
                        log(1, f"[RUN_TERM] pos={pos} amp track(start={track['start_pos']}) run_ratio {track['run_count']/elapsed:.2f} > {run_ratio_max} "
                               f"(run={track['run_count']} elapsed={elapsed}) -> finalize")
                        finalized.append(track)
                    to_remove.append(idx)

        for idx in sorted(set(to_remove), reverse=True):
            active_tracks.pop(idx)

        # No match → new track if lookahead_len consecutive confirms pal/amp signal
        if best is None:
            log(2, f"[NO_MATCH] pos={pos} dist={dist} active={len(active_tracks)}")
            if i + lookahead_len <= n and dist != 0:
                window = dists[i:i+lookahead_len]
                diffs = np.diff(window)
                if np.all(diffs == pal_slope):
                    t_new = new_track(pos, dist, "pal")
                    active_tracks.append(t_new)
                    merge_drops = _try_merge_pal(active_tracks, t_new, pal_merge_gap, pal_slope, amp_min_span, merge_dist_slope, merge_tol, log)
                    for idx in sorted(set(merge_drops), reverse=True):
                        active_tracks.pop(idx)
                    log(2, f"[NEW] pos={pos} dist={dist} pal -> new track created (active={len(active_tracks)})")
                elif np.all(diffs == 0):
                    t_new = new_track(pos, dist, "amp")
                    active_tracks.append(t_new)
                    log(2, f"[NEW] pos={pos} dist={dist} amp -> new track created (active={len(active_tracks)})")

        if i % report_interval == 0:
            log(0, f"[PROGRESS] [{i}/{n}] pos={pos} active={len(active_tracks)} finalized={len(finalized)}")

    # Final sweep: finalize all remaining fixed tracks
    for track in active_tracks:
        if track["state"] == "pal" and track_span(track) >= pal_min_span:
            finalized.append(track)
            log(1, f"[FINAL_SWEEP] pal track(start={track['start_pos']} end={track['last_pos']} "
                   f"span={track_span(track)} count={track['match_count']}) -> finalized")
        elif track["state"] == "amp" and track_span(track) >= amp_min_span:
            finalized.append(track)
            log(1, f"[FINAL_SWEEP] amp track(start={track['start_pos']} end={track['last_pos']} "
                   f"span={track_span(track)} count={track['match_count']}) -> finalized")
    active_tracks.clear()

    if log_file and logf is not _sys.stderr:
        logf.close()

    return finalized


# ============================================================
# Erosion detection
# ============================================================
def detect_erosion(finalized_tracks):
    """Detect erosion: overlapping pal tracks in the same genomic region.

    Returns list of (start, end) erosion intervals.
    """
    pal_tracks = [t for t in finalized_tracks if t["state"] == "pal"]
    if len(pal_tracks) < 2:
        return []

    # Sort by start_pos
    pal_tracks.sort(key=lambda t: t["start_pos"])

    erosion_regions = []
    for i in range(len(pal_tracks) - 1):
        ti = pal_tracks[i]
        tj = pal_tracks[i + 1]

        # Overlap check using position ranges (BED convention: end exclusive)
        i_start = ti["start_pos"]
        i_end = ti["last_pos"] + 1
        j_start = tj["start_pos"]
        j_end = tj["last_pos"] + 1

        overlap_start = max(i_start, j_start)
        overlap_end = min(i_end, j_end)

        if overlap_start < overlap_end:
            erosion_regions.append((overlap_start, overlap_end))

    # Merge overlapping erosion regions
    if not erosion_regions:
        return []
    erosion_regions.sort()
    merged = [erosion_regions[0]]
    for s, e in erosion_regions[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    return merged


# ============================================================
# Output
# ============================================================
def write_output(output_path, chrom, finalized, erosion_regions):
    """Write results as BED file."""
    records = []

    for track in finalized:
        records.append((track["start_pos"], track["last_pos"] + 1, track["state"]))

    for (s, e) in erosion_regions:
        records.append((s, e, "erosion"))

    # Sort by start position
    records.sort(key=lambda x: (x[0], x[1]))

    with open(output_path, "w") as f:
        for start, end, state in records:
            f.write(f"{chrom}\t{start}\t{end}\t{state}\n")


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser(
        description="K-mer distance state machine: palindrome/amplicon/erosion detection")

    parser.add_argument("--signal_f", required=True, help="Input bedGraph (F direction)")
    parser.add_argument("--signal_r", required=True, help="Input bedGraph (R direction)")
    parser.add_argument("--output", required=True, help="Output BED")
    parser.add_argument("--region", type=str, default=None,
                        help="Region filter chr:start-end (e.g. chrY:1000000-2000000)")

    # Slope parameters
    parser.add_argument("--pal_slope", type=float, default=2.0,
                        help="Expected palindrome slope [%(default)s]")
    parser.add_argument("--pal_tol", type=float, default=0.1,
                        help="Palindrome slope tolerance [%(default)s]")
    parser.add_argument("--amp_dist_tol", type=int, default=5000,
                        help="Amplicon absolute dist diff tolerance [%(default)s]")

    # Finalize
    parser.add_argument("--pal_finalize_dist", type=int, default=100000,
                        help="Distance from last_pos to finalize pal [%(default)s]")
    parser.add_argument("--amp_finalize_dist", type=int, default=10000,
                        help="Distance from last_pos to finalize amp [%(default)s]")
    parser.add_argument("--amp_min_span", type=int, default=5000,
                        help="Minimum span for amp to be registered [%(default)s]")
    parser.add_argument("--pal_min_span", type=int, default=5000,
                        help="Minimum span for pal to be registered [%(default)s]")
    parser.add_argument("--pal_merge_gap", type=int, default=100,
                        help="Max gap between adjacent pal tracks to merge [%(default)s]")
    parser.add_argument("--merge_dist_slope", type=float, default=1.5,
                        help="Slope for calculating merge reachback distance [%(default)s]")
    parser.add_argument("--merge_tol", type=float, default=0.2,
                        help="2nd slope tolerance for pal merge [%(default)s]")
    parser.add_argument("--pending_gap_threshold", type=int, default=1000,
                        help="Gap size to trigger pending mode [%(default)s]")
    parser.add_argument("--pending_confirm_len", type=int, default=100,
                        help="Consecutive match length to confirm pending [%(default)s]")
    parser.add_argument("--lookahead_len", type=int, default=100,
                        help="Consecutive bp to confirm new track creation [%(default)s]")
    parser.add_argument("--tertiary_dist", type=int, default=100,
                        help="Forward window size for tertiary slope check [%(default)s]")
    parser.add_argument("--tertiary_tol", type=float, default=0.2,
                        help="Tertiary slope tolerance [%(default)s]")
    parser.add_argument("--coverage_min", type=float, default=0.3,
                        help="Minimum coverage to keep track [%(default)s]")
    parser.add_argument("--run_ratio_max", type=float, default=0.5,
                        help="Maximum run_count/span ratio for amp [%(default)s]")
    parser.add_argument("--amp_pal_reject_ratio", type=float, default=0.3,
                        help="Forward pal signal ratio to reject amp pending [%(default)s]")

    # Logging
    parser.add_argument("--log_level", type=int, default=0, choices=[0, 1, 2],
                        help="Log detail: 0=progress, 1=events, 2=per-pos [%(default)s]")
    parser.add_argument("--log_file", type=str, default=None,
                        help="Log output file (default: stderr)")

    args = parser.parse_args()

    # File check
    if not os.path.isfile(args.signal_f):
        sys.exit(f"[FATAL] Signal file not found: {args.signal_f}")
    if not os.path.isfile(args.signal_r):
        sys.exit(f"[FATAL] Signal file not found: {args.signal_r}")

    print("[INFO] Loading signals...", flush=True)
    region_chrom, region_start, region_end = None, None, None
    if args.region:
        #rc, rse = args.region.split(":")
        #rs, re = rse.replace(",", "").split("-") 20260517
        rc, rse = args.region.rsplit(":", 1)
        rs, re = rse.replace(",", "").split("-")
        region_chrom, region_start, region_end = rc, int(rs), int(re)
        print(f"[INFO] Region filter: {args.region}", flush=True)

    params = {
        "pal_slope": args.pal_slope,
        "pal_tol": args.pal_tol,
        "amp_dist_tol": args.amp_dist_tol,
        "pal_finalize_dist": args.pal_finalize_dist,
        "amp_finalize_dist": args.amp_finalize_dist,
        "amp_min_span": args.amp_min_span,
        "pal_min_span": args.pal_min_span,
        "pal_merge_gap": args.pal_merge_gap,
        "pending_gap_threshold": args.pending_gap_threshold,
        "pending_confirm_len": args.pending_confirm_len,
        "lookahead_len": args.lookahead_len,
        "tertiary_dist": args.tertiary_dist,
        "tertiary_tol": args.tertiary_tol,
        "coverage_min": args.coverage_min,
        "run_ratio_max": args.run_ratio_max,
        "amp_pal_reject_ratio": args.amp_pal_reject_ratio,
        "merge_dist_slope": args.merge_dist_slope,
        "merge_tol": args.merge_tol,
    }

    # Forward
    chroms, starts, dists = load_bedgraph(args.signal_f, region_chrom, region_start, region_end)
    if len(starts) == 0:
        sys.exit(f"[FATAL] No data loaded from F signal")
    chrom = chroms[0]
    print(f"[INFO] F: chrom={chrom} positions={len(starts)}", flush=True)

    print("[INFO] Running state machine (F)...", flush=True)
    finalized_f = run_state_machine(starts, dists, params,
                                     log_level=args.log_level,
                                     log_file=args.log_file)
    for t in finalized_f:
        t["state"] = t["state"] + "_F"
    print(f"[INFO] F tracks: {len(finalized_f)}", flush=True)
    print(f"[INFO]   pal_F={sum(1 for t in finalized_f if 'pal' in t['state'])} amp_F={sum(1 for t in finalized_f if 'amp' in t['state'])}", flush=True)

    # Reverse (flip arrays, run as forward, restore coordinates)
    chroms_r, starts_r, dists_r = load_bedgraph(args.signal_r, region_chrom, region_start, region_end)
    if len(starts_r) == 0:
        sys.exit(f"[FATAL] No data loaded from R signal")
    print(f"[INFO] R: chrom={chrom} positions={len(starts_r)}", flush=True)

    max_pos = int(starts_r[-1])
    starts_r = starts_r[::-1]
    dists_r = dists_r[::-1]
    starts_r = max_pos - starts_r

    print("[INFO] Running state machine (R)...", flush=True)
    finalized_r = run_state_machine(starts_r, dists_r, params,
                                     log_level=args.log_level,
                                     log_file=args.log_file,
                                     log_append=True,
                                     max_pos=max_pos)
    for t in finalized_r:
        real_start = max_pos - t["last_pos"]
        real_end = max_pos - t["start_pos"]
        t["start_pos"] = real_start
        t["last_pos"] = real_end
        t["state"] = t["state"] + "_R"
    print(f"[INFO] R tracks: {len(finalized_r)}", flush=True)
    print(f"[INFO]   pal_R={sum(1 for t in finalized_r if 'pal' in t['state'])} amp_R={sum(1 for t in finalized_r if 'amp' in t['state'])}", flush=True)

    # Merge and write
    all_finalized = list(finalized_f) + list(finalized_r)
    print(f"[INFO] Total tracks: {len(all_finalized)}", flush=True)

    print(f"[INFO] Writing {args.output}", flush=True)
    write_output(args.output, chrom, all_finalized, [])

    print("[INFO] Done.", flush=True)


if __name__ == "__main__":
    main()
