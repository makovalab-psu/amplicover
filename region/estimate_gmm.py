#!/usr/bin/env python3
"""
estimate_gmm.py — GMM-based class rule for amplicover-region (-e).

Inputs: windowed plot table and the minimap2 PAF of the target against the comparison sequence.
Features x = qprop, y = sqrt(tmult1). Every window is used once, as it is.
Rule agreed in codex_ws/amplicover_methods (HANDOFF_GMM_PAR.md,
par_boundary_comparison/threshold_review/linear_valley/README.md and
PAR_PATCH_DECISIONS_20261202.md):

  1. Ten-component 2D Gaussian mixture. Components are numbered 1..10 by ascending qprop mean.
  2. Homologous components, at most two, never chosen by size or weight. Two observations
     decide the branch: a qualifying alignment exists (an alignment of the PAF passing the
     filter of homologs.read_filtered_paf),
     and the highest component qprop mean is >= 0.7.
       Branch 1, alignment and mean >= 0.7: the highest component, plus the second-highest
         when its mean is >= 0.7.
       Branch 2, alignment and no mean >= 0.7: the highest component, plus the second-highest
         when its mean is within 0.05 of the highest (absolute difference).
       Branch 3, no alignment and mean >= 0.7: same selection as branch 1.
       Branch 4, no alignment and no mean >= 0.7: PAR absent. No component is selected and
         the homologous line is fixed to a = 1, b = 0, c = 1.1 (qprop >= 1.1, never true).
  3. Ancestral / ampliconic line. Among the components not selected in step 2, the one with
     the highest sqrt(tmult1) mean is the ancestral core and the one with the lowest is
     the ampliconic core.
     Ancestral core windows (hard-assigned): OLS y = slope*x + b_A.
     Ampliconic core windows (hard-assigned): slope fixed, b_M = mean(y - slope*x).
     Boundary: y = slope*x + (b_A + b_M)/2. Both intercepts have equal weight.
  4. Homologous line (minimum projected density), branches 1 to 3. Among lines
     a*x + b*y = c with a = cos(theta), b = sin(theta), take the one with the lowest Gaussian
     kernel density of the projected windows at c. Constraints on c for each theta:
     above the projection of every component mean not selected in step 2, below the projection
     of every selected component mean, and below min(a, a + b) so that the whole
     x = 1 edge is on the homologous side.
     Bandwidth h = sqrt(trace(cov(X))/2) * n^(-1/6), the same for every theta.
     Search: theta from -89.5 to 89.5 degrees in 0.5-degree steps on a 0.001 grid of c,
     then exact-KDE refinement of c at fixed theta and joint SLSQP refinement.

Window class: homologous when a*x + b*y >= c; otherwise ampliconic when
y < slope*x + boundary intercept; otherwise ancestral.

Fitting failure and PAR absent are different outcomes. If the mixture does not converge or
no interior density valley satisfies the constraints, a warning goes to stderr, nothing is
written and the exit code is 3. amplicover-region then continues with the constant
thresholds. In branch 4 the model is written as usual, with homologous_boundary = par_absent,
and the exit code is 0.

Outputs:
  model TSV    key/value table read by region_classifier.py and homologs.py (--gmm-model)
               and by plot_threshold.R. The two lines are always present.
  windows TSV  per-window component and class, read by plot_threshold.R
"""

import argparse
import math
import sys
from decimal import Decimal

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize, minimize_scalar
from sklearn.mixture import GaussianMixture

from homologs import read_filtered_paf

# Fixed model definition and numerical settings. Not user options.
GMM_SETTINGS = dict(n_components=10, covariance_type="full", n_init=20,
                    random_state=42, max_iter=500, tol=1e-4, reg_covar=1e-6)
# Homologous component selection.
HIGH_SHARED_MEAN = 0.7           # component qprop mean that counts as high shared
CLOSE_MEAN_DIFFERENCE = 0.05     # branch 2: absolute qprop-mean difference to the highest component
# Branch 4 (PAR absent): fixed homologous line a*x + b*y = c that no window can reach.
PAR_ABSENT_LINE = (1.0, 0.0, 1.1)
# Exit code when the rule cannot be estimated (amplicover-region falls back to constant thresholds).
RULE_FAILED_EXIT = 3

# Homologous-line search settings.
ANGLE_GRID_DEG = np.arange(-89.5, 90, .5)
C_GRID_STEP = .001
C_GRID_EDGES = np.arange(-1.6, 1.6001, C_GRID_STEP)
MIN_C_INTERVAL = .004
N_FIXED_ANGLE_REFINE = 12
N_JOINT_STARTS = 8
JOINT_START_SEPARATION = np.deg2rad(2)


def rule_failed(message):
    """Warn on stderr and stop with the exit code amplicover-region treats as a fallback."""
    print(f"WARNING: {message} No GMM model written.", file=sys.stderr)
    sys.exit(RULE_FAILED_EXIT)


def load_windows(input_tsv):
    """Read chr, start, end, qprop, tmult1 from the windowed plot table (no header)."""
    window_chrs = []
    window_starts = []
    window_ends = []
    qprop_values = []
    tmult1_values = []
    with open(input_tsv) as f:
        for line in f:
            cols = line.rstrip("\n").split("\t")
            window_chrs.append(cols[0])
            window_starts.append(int(cols[1]))
            window_ends.append(int(cols[2]))
            qprop_values.append(float(cols[3]))
            tmult1_values.append(float(cols[4]))
    return (window_chrs, window_starts, window_ends,
            np.array(qprop_values), np.array(tmult1_values))


def fit_gmm(features):
    """Fit the mixture. Return means, covariances, weights and posteriors in fitted order."""
    fitted = GaussianMixture(**GMM_SETTINGS).fit(features)
    if not fitted.converged_:
        rule_failed("GaussianMixture did not converge.")
    return fitted.means_, fitted.covariances_, fitted.weights_, fitted.predict_proba(features)


def rank_components(means):
    """Map fitted component index -> display number 1..K by ascending qprop mean."""
    order_by_qprop = np.argsort(means[:, 0])
    display_number = np.empty(len(order_by_qprop), dtype=int)
    display_number[order_by_qprop] = np.arange(1, len(order_by_qprop) + 1)
    return order_by_qprop, display_number


def select_homologous_components(means, order_by_qprop, has_alignment):
    """Branch number and fitted indices of the homologous components (highest qprop mean first).

    Agreed rule (PAR_PATCH_DECISIONS_20261202.md). has_high_shared: the highest component qprop
    mean is >= HIGH_SHARED_MEAN.
      Branch 1 (alignment, high shared):       highest, plus second-highest when its mean >= HIGH_SHARED_MEAN.
      Branch 2 (alignment, no high shared):    highest, plus second-highest when highest mean - second mean
                                               <= CLOSE_MEAN_DIFFERENCE (absolute difference).
      Branch 3 (no alignment, high shared):    same selection as branch 1.
      Branch 4 (no alignment, no high shared): PAR absent, nothing selected.
    At most two components. Component size and weight are not used.
    """
    highest_fitted = int(order_by_qprop[-1])
    second_fitted = int(order_by_qprop[-2])
    highest_mean = means[highest_fitted, 0]
    second_mean = means[second_fitted, 0]
    has_high_shared = highest_mean >= HIGH_SHARED_MEAN

    if has_high_shared:
        selection_branch = 1 if has_alignment else 3
        add_second = second_mean >= HIGH_SHARED_MEAN
    elif has_alignment:
        selection_branch = 2
        add_second = highest_mean - second_mean <= CLOSE_MEAN_DIFFERENCE
    else:
        return 4, []

    if add_second:
        return selection_branch, [highest_fitted, second_fitted]
    return selection_branch, [highest_fitted]


def select_cores(means, selected_fitted, display_number):
    """Display numbers of the ancestral-core and ampliconic-core components.

    The homologous components (selected_fitted) are excluded. In branch 4 nothing is selected,
    so every component is a candidate.
    """
    other_fitted = [j for j in range(len(means)) if j not in selected_fitted]
    ancestral_fitted = max(other_fitted, key=lambda j: means[j, 1])
    ampliconic_fitted = min(other_fitted, key=lambda j: means[j, 1])
    return int(display_number[ancestral_fitted]), int(display_number[ampliconic_fitted])


def fit_boundary(qprop_values, sqrt_tmult1, window_component, ancestral_number, ampliconic_number):
    """Ancestral OLS, fixed-slope ampliconic intercept, mean of the two intercepts."""
    anc_x = [float(v) for v in qprop_values[window_component == ancestral_number]]
    anc_y = [float(v) for v in sqrt_tmult1[window_component == ancestral_number]]
    anc_mean_x = math.fsum(anc_x) / len(anc_x)
    anc_mean_y = math.fsum(anc_y) / len(anc_y)
    slope = (math.fsum((x - anc_mean_x) * (y - anc_mean_y) for x, y in zip(anc_x, anc_y))
             / math.fsum((x - anc_mean_x) ** 2 for x in anc_x))
    ancestral_intercept = anc_mean_y - slope * anc_mean_x

    amp_x = [float(v) for v in qprop_values[window_component == ampliconic_number]]
    amp_y = [float(v) for v in sqrt_tmult1[window_component == ampliconic_number]]
    ampliconic_intercept = math.fsum(y - slope * x for x, y in zip(amp_x, amp_y)) / len(amp_x)

    boundary_intercept = (ancestral_intercept + ampliconic_intercept) / 2
    return slope, ancestral_intercept, ampliconic_intercept, boundary_intercept, len(anc_x), len(amp_x)


def fit_homologous_line(features, means, selected_fitted):
    """Minimum projected-density line a*x + b*y = c separating the homologous components.

    selected_fitted: fitted indices of the one or two homologous components. The line lies
    above the projected mean of every other component and below the projected mean of every
    selected component.
    Returns a, b, c, the bandwidth and the kernel density at the line.
    """
    bandwidth = np.sqrt(np.trace(np.cov(features.T)) / 2) * len(features) ** (-1 / 6)
    selected_means = means[selected_fitted]
    other_means = np.delete(means, selected_fitted, 0)
    c_grid = (C_GRID_EDGES[:-1] + C_GRID_EDGES[1:]) / 2

    def c_bounds(theta):
        normal = np.array([np.cos(theta), np.sin(theta)])
        lower = np.max(other_means @ normal)
        upper = min(np.min(selected_means @ normal), normal[0], normal.sum())
        return lower, upper

    def line_density(z):
        theta, c = z
        normal = np.array([np.cos(theta), np.sin(theta)])
        u = (features @ normal - c) / bandwidth
        return np.exp(-u * u / 2).mean() / (bandwidth * np.sqrt(2 * np.pi))

    # Angle scan: lowest interior valley of the smoothed projection histogram per angle.
    candidates = []
    for deg in ANGLE_GRID_DEG:
        theta = np.deg2rad(deg)
        lower, upper = c_bounds(theta)
        if upper - lower < MIN_C_INTERVAL:
            continue
        projection = features @ np.array([np.cos(theta), np.sin(theta)])
        histogram = np.histogram(projection, bins=C_GRID_EDGES)[0] / (len(features) * C_GRID_STEP)
        density = gaussian_filter1d(histogram, bandwidth / C_GRID_STEP, mode="constant", truncate=5)
        minima = np.flatnonzero((density[1:-1] < density[:-2]) & (density[1:-1] <= density[2:])) + 1
        minima = minima[(c_grid[minima] > lower + C_GRID_STEP) & (c_grid[minima] < upper - C_GRID_STEP)]
        if not len(minima):
            continue
        lowest = minima[np.argmin(density[minima])]
        candidates.append((density[lowest], theta, c_grid[lowest]))
    if not candidates:
        rule_failed("No interior density valley satisfies the homologous-line constraints.")
    candidates.sort()

    refined = []
    # Exact-KDE refinement of c at fixed angle. Keeps an interior valley when the joint
    # optimisation below runs onto a constraint instead.
    for _, theta, c in candidates[:N_FIXED_ANGLE_REFINE]:
        lower, upper = c_bounds(theta)
        left = max(lower + 1e-6, c - .004)
        right = min(upper - 1e-6, c + .004)
        fixed = minimize_scalar(lambda cc: line_density([theta, cc]), bounds=(left, right),
                                method="bounded", options=dict(xatol=1e-12))
        if left + 1e-5 < fixed.x < right - 1e-5:
            refined.append((fixed.fun, theta, fixed.x))

    # Joint refinement of angle and c from angle-separated starts.
    joint_starts = []
    for _, theta, c in candidates:
        if all(abs(theta - s[0]) > JOINT_START_SEPARATION for s in joint_starts):
            joint_starts.append((theta, c))
        if len(joint_starts) == N_JOINT_STARTS:
            break

    def c_constraints(z):
        lower, upper = c_bounds(z[0])
        return np.array([z[1] - lower - 1e-6, upper - z[1] - 1e-6])

    for start in joint_starts:
        joint = minimize(line_density, start, method="SLSQP",
                         bounds=[(-np.pi / 2 + .001, np.pi / 2 - .001), (-1.5, 1.5)],
                         constraints=[dict(type="ineq", fun=c_constraints)],
                         options=dict(ftol=1e-12, maxiter=150))
        if not joint.success or np.min(c_constraints(joint.x)) < -1e-8:
            continue
        theta, c = joint.x
        joint_value = line_density(joint.x)
        if joint_value > line_density([theta, c - .0001]) or joint_value > line_density([theta, c + .0001]):
            continue
        refined.append((joint_value, theta, c))
    if not refined:
        rule_failed("No interior minimum of the exact kernel density after refinement.")

    line_value, line_theta, line_c = min(refined)
    line_a, line_b = np.cos(line_theta), np.sin(line_theta)
    line_normal = np.array([line_a, line_b])
    assert line_c < min(line_a, line_a + line_b)
    assert np.max(other_means @ line_normal) < line_c < np.min(selected_means @ line_normal)
    return float(line_a), float(line_b), float(line_c), float(bandwidth), float(line_value)


def classify_windows(qprop_values, sqrt_tmult1, line_a, line_b, line_c, slope, boundary_intercept):
    """Final three-class label per window."""
    is_homologous = line_a * qprop_values + line_b * sqrt_tmult1 >= line_c
    is_ampliconic = sqrt_tmult1 < slope * qprop_values + boundary_intercept
    return np.where(is_homologous, "homologous",
                    np.where(is_ampliconic, "ampliconic", "ancestral"))


def write_model(model_tsv, means, covariances, weights, order_by_qprop,
                n_qualifying_alignments, selection_branch, homologous_numbers, homologous_boundary,
                ancestral_number, ampliconic_number,
                slope, ancestral_intercept, ampliconic_intercept, boundary_intercept,
                n_ancestral_core, n_ampliconic_core, n_windows,
                line_a, line_b, line_c, bandwidth, line_value):
    """Key/value table. Floats are written with repr() so they round-trip exactly.

    homologous_components: display numbers joined by commas, or "none" in branch 4.
    homologous_boundary: "fitted" or "par_absent". In branch 4 the bandwidth and the density
    of the homologous line are "NA", because that line is fixed and not fitted.
    """
    rows = [("n_windows", n_windows),
            ("n_components", len(order_by_qprop)),
            ("qualifying_alignments", n_qualifying_alignments),
            ("selection_branch", selection_branch),
            ("homologous_components", ",".join(str(number) for number in homologous_numbers) if homologous_numbers else "none"),
            ("homologous_boundary", homologous_boundary),
            ("ancestral_core_component", ancestral_number),
            ("ampliconic_core_component", ampliconic_number),
            ("ancestral_core_windows", n_ancestral_core),
            ("ampliconic_core_windows", n_ampliconic_core),
            ("slope", repr(float(slope))),
            ("ancestral_intercept", repr(float(ancestral_intercept))),
            ("ampliconic_intercept", repr(float(ampliconic_intercept))),
            ("boundary_intercept", repr(float(boundary_intercept))),
            ("homologous_line_a", repr(line_a)),
            ("homologous_line_b", repr(line_b)),
            ("homologous_line_c", repr(line_c)),
            ("homologous_line_bandwidth", "NA" if bandwidth is None else repr(bandwidth)),
            ("homologous_line_density", "NA" if line_value is None else repr(line_value))]
    for number, fitted_index in enumerate(order_by_qprop, start=1):
        rows.append((f"weight_{number}", repr(float(weights[fitted_index]))))
        rows.append((f"mean_qprop_{number}", repr(float(means[fitted_index, 0]))))
        rows.append((f"mean_sqrt_tmult1_{number}", repr(float(means[fitted_index, 1]))))
        rows.append((f"cov_qprop_qprop_{number}", repr(float(covariances[fitted_index, 0, 0]))))
        rows.append((f"cov_qprop_sqrt_tmult1_{number}", repr(float(covariances[fitted_index, 0, 1]))))
        rows.append((f"cov_sqrt_tmult1_sqrt_tmult1_{number}", repr(float(covariances[fitted_index, 1, 1]))))
    with open(model_tsv, "w") as f:
        for key, value in rows:
            f.write(f"{key}\t{value}\n")


def write_windows(windows_tsv, window_chrs, window_starts, window_ends,
                  qprop_values, tmult1_values, window_component, max_posterior, window_class):
    with open(windows_tsv, "w") as f:
        f.write("chr\tstart\tend\tqprop\ttmult1\tcomponent\tmax_posterior\tclass\n")
        for row in zip(window_chrs, window_starts, window_ends, qprop_values, tmult1_values,
                       window_component, max_posterior, window_class):
            f.write(f"{row[0]}\t{row[1]}\t{row[2]}\t{repr(float(row[3]))}\t{repr(float(row[4]))}"
                    f"\t{int(row[5])}\t{repr(float(row[6]))}\t{row[7]}\n")


def main():
    parser = argparse.ArgumentParser(description="GMM class rule for amplicover-region")
    parser.add_argument("--input", required=True, help="Windowed plot table (chr, start, end, qprop, tmult1, tmean)")
    parser.add_argument("--paf", required=True, help="minimap2 PAF from: minimap2 <amplicover query.fasta> <amplicover target.fasta>")
    parser.add_argument("--min-aln-identity", type=Decimal, required=True,
                        help="Minimum gap-compressed identity of a qualifying alignment, percent (the -I value of amplicover-region)")
    parser.add_argument("--model-out", required=True, help="Output model TSV")
    parser.add_argument("--windows-out", required=True, help="Output per-window component/class TSV")
    args = parser.parse_args()

    window_chrs, window_starts, window_ends, qprop_values, tmult1_values = load_windows(args.input)
    sqrt_tmult1 = np.sqrt(tmult1_values)
    features = np.column_stack([qprop_values, sqrt_tmult1])
    print(f"Loaded {len(features)} windows")

    # Step 1: qualifying alignments, with the filter of homologs.read_filtered_paf
    qualifying_alignments, _ = read_filtered_paf(args.paf, args.min_aln_identity)
    n_qualifying_alignments = len(qualifying_alignments)
    has_alignment = n_qualifying_alignments > 0

    # Step 2: mixture and homologous components
    means, covariances, weights, posteriors = fit_gmm(features)
    order_by_qprop, display_number = rank_components(means)
    window_component = display_number[posteriors.argmax(axis=1)]
    max_posterior = posteriors.max(axis=1)
    selection_branch, selected_fitted = select_homologous_components(means, order_by_qprop, has_alignment)
    homologous_numbers = sorted(int(display_number[j]) for j in selected_fitted)
    ancestral_number, ampliconic_number = select_cores(means, selected_fitted, display_number)
    # Printed before the lines are fitted, so the log shows the selection when a fit fails.
    for number, fitted_index in enumerate(order_by_qprop, start=1):
        print(f"  Component {number}: qprop mean={means[fitted_index, 0]:.4f}, "
              f"sqrt(tmult1) mean={means[fitted_index, 1]:.4f}, weight={weights[fitted_index]:.4f}, "
              f"n={int((window_component == number).sum())}")
    print(f"  qualifying alignments: {n_qualifying_alignments}, "
          f"highest component qprop mean: {means[order_by_qprop[-1], 0]:.6f}, "
          f"second-highest: {means[order_by_qprop[-2], 0]:.6f}")
    print(f"  selection branch {selection_branch}: homologous="
          f"{'+'.join(f'C{number}' for number in homologous_numbers) if homologous_numbers else 'none (PAR absent)'}, "
          f"ancestral core=C{ancestral_number}, ampliconic core=C{ampliconic_number}", flush=True)

    # Step 3: ancestral / ampliconic line
    (slope, ancestral_intercept, ampliconic_intercept, boundary_intercept,
     n_ancestral_core, n_ampliconic_core) = fit_boundary(
        qprop_values, sqrt_tmult1, window_component, ancestral_number, ampliconic_number)

    # Step 4: homologous line. Fitted in branches 1 to 3, fixed in branch 4 (PAR absent).
    if selection_branch == 4:
        line_a, line_b, line_c = PAR_ABSENT_LINE
        bandwidth = None
        line_value = None
        homologous_boundary = "par_absent"
    else:
        line_a, line_b, line_c, bandwidth, line_value = fit_homologous_line(features, means, selected_fitted)
        homologous_boundary = "fitted"

    window_class = classify_windows(qprop_values, sqrt_tmult1, line_a, line_b, line_c,
                                    slope, boundary_intercept)

    print(f"  ancestral/ampliconic line: sqrt(tmult1) = {slope:.6f} * qprop + {boundary_intercept:.6f} "
          f"(b_A={ancestral_intercept:.6f}, b_M={ampliconic_intercept:.6f})")
    if selection_branch == 4:
        print(f"  homologous line (fixed, PAR absent): {line_a:.6f} * qprop + {line_b:.6f} * sqrt(tmult1) >= {line_c:.6f}")
    else:
        print(f"  homologous line: {line_a:.6f} * qprop + {line_b:.6f} * sqrt(tmult1) >= {line_c:.6f} "
              f"(qprop >= {line_c / line_a:.6f} - {line_b / line_a:.6f} * sqrt(tmult1), "
              f"bandwidth={bandwidth:.6f}, density={line_value:.6f})")
    for label in ("homologous", "ancestral", "ampliconic"):
        print(f"  {label}: {int((window_class == label).sum())} windows")

    write_model(args.model_out, means, covariances, weights, order_by_qprop,
                n_qualifying_alignments, selection_branch, homologous_numbers, homologous_boundary,
                ancestral_number, ampliconic_number,
                slope, ancestral_intercept, ampliconic_intercept, boundary_intercept,
                n_ancestral_core, n_ampliconic_core, len(features),
                line_a, line_b, line_c, bandwidth, line_value)
    write_windows(args.windows_out, window_chrs, window_starts, window_ends,
                  qprop_values, tmult1_values, window_component, max_posterior, window_class)
    print(f"Model written to {args.model_out}")
    print(f"Windows written to {args.windows_out}")


if __name__ == "__main__":
    main()
