#!/usr/bin/env Rscript
# plot_threshold.R — 2D class scatter plots (three class colours) + multiplicity histogram
#
# Usage:
#   Constant rule:  Rscript plot_threshold.R <input.tsv> <threshold.txt> <plot.pdf> <plot_sqrt.pdf> <mult_hist.pdf> <qprop_thresh> <tmult1_thresh> <tmult_mean_thresh>
#   GMM rule (-e):  Rscript plot_threshold.R <input.tsv> <threshold.txt> <plot.pdf> <plot_sqrt.pdf> <mult_hist.pdf> <qprop_thresh> <tmult1_thresh> <tmult_mean_thresh> <gmm_model.tsv> <gmm_windows.tsv>
#
# Terms used on the plots. Target sequence: the sequence being annotated. Comparison sequence:
# the sequence it is compared with. Both definitions hold for any sequence pair.
#   Shared k-mer fraction (qprop): fraction of target-sequence k-mers also present in the
#     comparison sequence.
#   Single-copy k-mer fraction (tmult1): fraction of target-sequence k-mers occurring exactly
#     once in the target sequence.
#
# Windows are classified first (constant rule: here, from the two thresholds; GMM rule:
# read from the windows table written by estimate_gmm.py). Every window is drawn as one
# point in the colour of its class.
#   <plot.pdf>:       Shared k-mer fraction against Single-copy k-mer fraction. The fitted
#                     lines of the GMM rule are transformed back from sqrt(tmult1) and appear as curves.
#   <plot_sqrt.pdf>:  Shared k-mer fraction against sqrt(Single-copy k-mer fraction), the scale
#                     on which the GMM rule is fitted. The fitted lines are straight.
# Base R graphics only. The device default font is used.

args <- commandArgs(trailingOnly = TRUE)
if (!(length(args) %in% c(8, 10))) {
    cat("Usage:\n")
    cat("  Constant rule:  Rscript plot_threshold.R <input.tsv> <threshold.txt> <plot.pdf> <plot_sqrt.pdf> <mult_hist.pdf> <qprop_thresh> <tmult1_thresh> <tmult_mean_thresh>\n")
    cat("  GMM rule (-e):  Rscript plot_threshold.R <input.tsv> <threshold.txt> <plot.pdf> <plot_sqrt.pdf> <mult_hist.pdf> <qprop_thresh> <tmult1_thresh> <tmult_mean_thresh> <gmm_model.tsv> <gmm_windows.tsv>\n")
    quit(status = 1)
}

input_tsv         <- args[1]
thresh_txt        <- args[2]
plot_pdf          <- args[3]
plot_pdf_sqrt     <- args[4]
plot_pdf_hist     <- args[5]
qprop_thresh      <- as.numeric(args[6])
tmult1_thresh     <- as.numeric(args[7])
tmult_mean_thresh <- as.numeric(args[8])
gmm_mode          <- length(args) == 10

# ============================================================
# Load data
# ============================================================
dat <- read.table(input_tsv, header = FALSE, sep = "\t",
                  col.names = c("chr", "start", "end", "qprop", "tmult1", "tmult_mean"))
cat(sprintf("Loaded %d data points\n", nrow(dat)))

# ============================================================
# Write threshold
# ============================================================
writeLines(c(
    sprintf("qprop_thresh\t%.6f", qprop_thresh),
    sprintf("tmult1_thresh\t%.6f", tmult1_thresh),
    sprintf("tmult_mean_thresh\t%.6f", tmult_mean_thresh),
    sprintf("class_rule\t%s", ifelse(gmm_mode, "gmm", "constant"))
), thresh_txt)
cat(sprintf("Thresholds written to %s\n", thresh_txt))

# ============================================================
# Window classes
# ============================================================
class_levels <- c("homologous", "ampliconic", "ancestral")
class_colors <- c(homologous = "#3B6EA8", ampliconic = "#888888", ancestral = "#009E73")
class_labels <- c(homologous = "Homologous", ampliconic = "Ampliconic", ancestral = "Ancestral")

if (gmm_mode) {
    gmm_model_tsv   <- args[9]
    gmm_windows_tsv <- args[10]
    gmm_model <- read.table(gmm_model_tsv, header = FALSE, sep = "\t",
                            col.names = c("key", "value"), stringsAsFactors = FALSE)
    gmm_slope     <- as.numeric(gmm_model$value[gmm_model$key == "slope"])
    gmm_intercept <- as.numeric(gmm_model$value[gmm_model$key == "boundary_intercept"])
    hom_a <- as.numeric(gmm_model$value[gmm_model$key == "homologous_line_a"])
    hom_b <- as.numeric(gmm_model$value[gmm_model$key == "homologous_line_b"])
    hom_c <- as.numeric(gmm_model$value[gmm_model$key == "homologous_line_c"])
    gmm_windows <- read.table(gmm_windows_tsv, header = TRUE, sep = "\t", stringsAsFactors = FALSE)
    stopifnot(nrow(gmm_windows) == nrow(dat),
              all(gmm_windows$chr == dat$chr),
              all(gmm_windows$start == dat$start))
    dat$class <- gmm_windows$class
    cat(sprintf("GMM rule, homologous: %.6f * qprop + %.6f * sqrt(tmult1) >= %.6f\n", hom_a, hom_b, hom_c))
    cat(sprintf("GMM rule, ampliconic: sqrt(tmult1) < %.6f * qprop + %.6f\n", gmm_slope, gmm_intercept))

    # Boundary coordinates in (qprop, sqrt(tmult1)). The homologous line is drawn over the
    # whole y range. The ancestral/ampliconic line is drawn only on the non-homologous side,
    # up to its intersection with the homologous line.
    hom_line_sqrt <- seq(0, 1, length.out = 501)
    hom_line_df <- data.frame(qprop = (hom_c - hom_b * hom_line_sqrt) / hom_a, sqrt_tmult1 = hom_line_sqrt)
    cross_qprop <- (hom_c - hom_b * gmm_intercept) / (hom_a + hom_b * gmm_slope)
    amp_line_q <- seq(0, min(cross_qprop, 1), length.out = 501)
    amp_line_df <- data.frame(qprop = amp_line_q, sqrt_tmult1 = gmm_slope * amp_line_q + gmm_intercept)
    amp_line_df <- amp_line_df[amp_line_df$sqrt_tmult1 >= 0, ]
    rule_line_solid  <- sprintf("Solid line: Shared k-mer fraction = %.3f - %.3f * sqrt(Single-copy k-mer fraction)",
                                hom_c / hom_a, hom_b / hom_a)
    rule_line_dashed <- sprintf("Dashed line: sqrt(Single-copy k-mer fraction) = %.3f * Shared k-mer fraction + %.3f",
                                gmm_slope, gmm_intercept)
} else {
    dat$class <- ifelse(dat$qprop >= qprop_thresh, "homologous",
                        ifelse(dat$tmult1 < tmult1_thresh, "ampliconic", "ancestral"))
    rule_line_solid  <- sprintf("Solid line: Shared k-mer fraction = %.3f", qprop_thresh)
    rule_line_dashed <- sprintf("Dashed line: Single-copy k-mer fraction = %.3f (sqrt = %.3f)",
                                tmult1_thresh, sqrt(tmult1_thresh))
}
stopifnot(all(dat$class %in% class_levels))
for (cl in class_levels) cat(sprintf("  %s: %d windows\n", cl, sum(dat$class == cl)))

# ============================================================
# 2D class scatter plots
# ============================================================
POINT_CEX   <- 0.4
POINT_ALPHA <- 0.45
PLOT_WIDTH  <- 9
PLOT_HEIGHT <- 7

# One page: square panel with one point per window, class legend on the right.
# sqrt_axis = FALSE: y is tmult1, and the fitted lines are transformed back from sqrt(tmult1)
#   (only where 0 <= sqrt(tmult1) <= 1), so they appear as curves.
# sqrt_axis = TRUE:  y is sqrt(tmult1), and the fitted lines are straight.
draw_class_scatter <- function(pdf_path, sqrt_axis, y_label, plot_title) {
    pdf(pdf_path, width = PLOT_WIDTH, height = PLOT_HEIGHT)
    layout(matrix(c(1, 2), nrow = 1), widths = c(2.4, 1))

    par(pty = "s", mar = c(4.5, 4.5, 5, 1))
    window_y <- if (sqrt_axis) sqrt(dat$tmult1) else dat$tmult1
    plot(dat$qprop, window_y, type = "n", xlim = c(0, 1), ylim = c(0, 1),
         xlab = "Shared k-mer fraction", ylab = y_label, axes = FALSE)
    axis(1, at = seq(0, 1, 0.25))
    axis(2, at = seq(0, 1, 0.25), las = 1)
    box()
    points(dat$qprop, window_y, pch = 16, cex = POINT_CEX,
           col = adjustcolor(class_colors[dat$class], alpha.f = POINT_ALPHA))

    if (gmm_mode) {
        hom_in_range <- hom_line_df$sqrt_tmult1 >= 0 & hom_line_df$sqrt_tmult1 <= 1
        amp_in_range <- amp_line_df$sqrt_tmult1 >= 0 & amp_line_df$sqrt_tmult1 <= 1
        if (sqrt_axis) {
            lines(hom_line_df$qprop, hom_line_df$sqrt_tmult1, lwd = 1.5)
            lines(amp_line_df$qprop, amp_line_df$sqrt_tmult1, lwd = 1.5, lty = 2)
        } else {
            lines(hom_line_df$qprop[hom_in_range], hom_line_df$sqrt_tmult1[hom_in_range]^2, lwd = 1.5)
            lines(amp_line_df$qprop[amp_in_range], amp_line_df$sqrt_tmult1[amp_in_range]^2, lwd = 1.5, lty = 2)
        }
    } else {
        y_thresh <- if (sqrt_axis) sqrt(tmult1_thresh) else tmult1_thresh
        abline(v = qprop_thresh, lwd = 1.5)
        segments(par("usr")[1], y_thresh, qprop_thresh, y_thresh, lwd = 1.5, lty = 2)
    }
    title(main = plot_title, line = 3.4)
    mtext(rule_line_solid, side = 3, line = 1.7, cex = 0.75)
    mtext(rule_line_dashed, side = 3, line = 0.6, cex = 0.75)

    par(pty = "m", mar = c(0, 0, 0, 0))
    plot.new()
    legend("left", legend = class_labels[class_levels], pch = 16, pt.cex = 1.6,
           col = adjustcolor(class_colors[class_levels], alpha.f = POINT_ALPHA), bty = "n", cex = 0.8)
    invisible(dev.off())
    cat(sprintf("Plot saved to %s\n", pdf_path))
}

cat("Generating class scatter plots...\n")
draw_class_scatter(plot_pdf, sqrt_axis = FALSE,
                   y_label = "Single-copy k-mer fraction",
                   plot_title = "Shared k-mer fraction vs Single-copy k-mer fraction")
draw_class_scatter(plot_pdf_sqrt, sqrt_axis = TRUE,
                   y_label = "sqrt(Single-copy k-mer fraction)",
                   plot_title = "Shared k-mer fraction vs sqrt(Single-copy k-mer fraction)")

# ============================================================
# Multiplicity histogram (3 scales)
# ============================================================
cat("Generating multiplicity histograms...\n")

dat_hist <- dat
dat_hist$tmult_mean <- pmin(dat_hist$tmult_mean, 5000)
dat_hist_log <- dat_hist[dat_hist$tmult_mean > 0, ]

HIST_BINS <- 100

# One histogram panel. axis_values and axis_thresh are already on the scale of the x axis
# (linear, sqrt or log10). x_ticks are tick positions on that scale, x_tick_labels their labels.
draw_mult_hist <- function(axis_values, axis_thresh, x_ticks, x_tick_labels, sqrt_counts,
                           x_label, y_label, panel_title) {
    bin_breaks <- seq(min(axis_values), max(axis_values), length.out = HIST_BINS + 1)
    bin_counts <- hist(axis_values, breaks = bin_breaks, plot = FALSE)$counts
    count_ticks <- pretty(c(0, max(bin_counts)))
    bar_heights <- if (sqrt_counts) sqrt(bin_counts) else bin_counts
    count_tick_at <- if (sqrt_counts) sqrt(count_ticks) else count_ticks
    plot(NA, xlim = range(c(bin_breaks, axis_thresh)), ylim = c(0, max(bar_heights) * 1.15), yaxs = "i",
         xlab = x_label, ylab = y_label, main = panel_title, axes = FALSE)
    rect(bin_breaks[-length(bin_breaks)], 0, bin_breaks[-1], bar_heights,
         col = "steelblue", border = "black", lwd = 0.1)
    axis(1, at = x_ticks, labels = x_tick_labels)
    axis(2, at = count_tick_at, labels = count_ticks, las = 1)
    box()
    abline(v = axis_thresh, col = "red", lwd = 2, lty = 2)
    # The label goes to the side of the line that has more room, so it is never cut at the panel border.
    label_side <- if (axis_thresh > mean(par("usr")[1:2])) 2 else 4
    text(axis_thresh, max(bar_heights) * 1.08, sprintf("thresh=%g", tmult_mean_thresh),
         col = "red", pos = label_side)
}

# Tick positions cover the data and the threshold, so the threshold line is always inside the panel.
sqrt_tick_values  <- pretty(c(0, max(dat_hist$tmult_mean, tmult_mean_thresh)))
log10_tick_powers <- seq(floor(log10(min(dat_hist_log$tmult_mean, tmult_mean_thresh))),
                         ceiling(log10(max(dat_hist_log$tmult_mean, tmult_mean_thresh))))

pdf(plot_pdf_hist, width = 9, height = 12)
layout(matrix(1:3, nrow = 3))
par(mar = c(4.5, 5, 3, 1.5), cex = 0.9)
# Panel 1: x linear, y sqrt
draw_mult_hist(dat_hist$tmult_mean, tmult_mean_thresh, NULL, TRUE, TRUE,
               "Mean multiplicity", "Count (sqrt scale)", "Linear x, sqrt y")
# Panel 2: x sqrt, y linear
draw_mult_hist(sqrt(dat_hist$tmult_mean), sqrt(tmult_mean_thresh), sqrt(sqrt_tick_values), sqrt_tick_values, FALSE,
               "Mean multiplicity (sqrt scale)", "Count", "Sqrt x, linear y")
# Panel 3: x log10, y linear
draw_mult_hist(log10(dat_hist_log$tmult_mean), log10(tmult_mean_thresh), log10_tick_powers, 10^log10_tick_powers, FALSE,
               "Mean multiplicity (log10 scale)", "Count", "Log10 x, linear y")
invisible(dev.off())
cat(sprintf("Plot saved to %s\n", plot_pdf_hist))
