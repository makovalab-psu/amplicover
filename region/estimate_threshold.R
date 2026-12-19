#!/usr/bin/env Rscript
# estimate_threshold.R — Threshold estimation + 2D hexbin plot + multiplicity histogram
#
# Usage:
#   Estimation + plot:  Rscript estimate_threshold.R <input.tsv> <threshold.txt> <plot.pdf>
#   Plot only:          Rscript estimate_threshold.R <input.tsv> <threshold.txt> <plot.pdf> <qprop_thresh> <tmult1_thresh> <tmult_mean_thresh>
#
# Threshold: K-means (k=3) on qprop + sqrt(tmult1), centroid midpoint
# plot:      ggplot2 hexbin + multiplicity histogram (3 scales)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) {
    cat("Usage:\n")
    cat("  Estimation + plot:  Rscript estimate_threshold.R <input.tsv> <threshold.txt> <plot.pdf>\n")
    cat("  Plot only:          Rscript estimate_threshold.R <input.tsv> <threshold.txt> <plot.pdf> <qprop_thresh> <tmult1_thresh> <tmult_mean_thresh>\n")
    quit(status = 1)
}

input_tsv    <- args[1]
thresh_txt   <- args[2]
plot_pdf     <- args[3]

if (length(args) >= 6) {
    qprop_thresh      <- as.numeric(args[4])
    tmult1_thresh     <- as.numeric(args[5])
    tmult_mean_thresh <- as.numeric(args[6])
    skip_est	  <- TRUE
} else {
    qprop_thresh      <- 0.60  # fallback if estimation fails
    tmult1_thresh     <- 0.25
    tmult_mean_thresh <- 1000
    skip_est          <- FALSE
}

# ============================================================
# Load data
# ============================================================
dat <- read.table(input_tsv, header = FALSE, sep = "\t",
                  col.names = c("chr", "start", "end", "qprop", "tmult1", "tmult_mean"))
cat(sprintf("Loaded %d data points\n", nrow(dat)))

# ============================================================
# Threshold estimation
# ============================================================
if (!skip_est) {

    # --- K-means (k=3) on qprop + sqrt(tmult1) ---
    cat("Running K-means (k=3) on qprop vs sqrt(tmult1)...\n")

    dat_2d <- data.frame(qprop = dat$qprop, tmult1_sqrt = sqrt(dat$tmult1))
    set.seed(42)
    km <- kmeans(dat_2d, centers = 3, nstart = 20, iter.max = 100)

    # Report centroids in original scale
    centers <- as.data.frame(km$centers)
    centers$tmult1_orig <- centers$tmult1_sqrt^2
    for (k in 1:3) {
        cat(sprintf("  Centroid %d: qprop=%.4f, tmult1=%.4f (sqrt=%.4f), n=%d\n",
                    k, centers$qprop[k], centers$tmult1_orig[k],
                    centers$tmult1_sqrt[k], km$size[k]))
    }

    # Identify clusters:
    #   ampliconic  = lowest tmult1 (in sqrt space)
    #   homologous  = highest qprop (among non-ampliconic)
    #   ancestral   = the remaining one
    amp_idx <- which.min(centers$tmult1_sqrt)
    remaining <- setdiff(1:3, amp_idx)
    hom_idx <- remaining[which.max(centers$qprop[remaining])]
    anc_idx <- setdiff(remaining, hom_idx)

    cat(sprintf("  Identified: ampliconic=C%d, ancestral=C%d, homologous=C%d\n",
                amp_idx, anc_idx, hom_idx))

    # qprop threshold: midpoint in original space
    qprop_thresh <- (centers$qprop[anc_idx] + centers$qprop[hom_idx]) / 2

    # tmult1 threshold: midpoint in sqrt space, then square back
    tmult1_mid_sqrt <- (centers$tmult1_sqrt[amp_idx] + centers$tmult1_sqrt[anc_idx]) / 2
    tmult1_thresh <- tmult1_mid_sqrt^2

    cat(sprintf("  qprop threshold (midpoint anc-hom): %.4f\n", qprop_thresh))
    cat(sprintf("  tmult1 threshold (sqrt midpoint -> squared): %.4f\n", tmult1_thresh))

    # --- K-means (k=2) on log10(tmult_mean) for satellite threshold ---
    cat("Running K-means (k=2) on log10(tmult_mean)...\n")
    dat_pos <- dat$tmult_mean[dat$tmult_mean > 0]
    dat_log <- log10(dat_pos)
    set.seed(42)
    km2 <- kmeans(dat_log, centers = 2, nstart = 20, iter.max = 100)

    c1 <- km2$centers[1, 1]
    c2 <- km2$centers[2, 1]
    cat(sprintf("  Centroid 1: log10=%.4f (orig=%.1f), n=%d\n", c1, 10^c1, km2$size[1]))
    cat(sprintf("  Centroid 2: log10=%.4f (orig=%.1f), n=%d\n", c2, 10^c2, km2$size[2]))

    tmult_mean_mid_log <- (c1 + c2) / 2
    tmult_mean_thresh <- 10^tmult_mean_mid_log

    cat(sprintf("  tmult_mean threshold (log10 midpoint -> 10^): %.1f\n", tmult_mean_thresh))
}

# ============================================================
# Write threshold
# ============================================================
writeLines(c(
    sprintf("qprop_thresh\t%.6f", qprop_thresh),
    sprintf("tmult1_thresh\t%.6f", tmult1_thresh),
    sprintf("tmult_mean_thresh\t%.6f", tmult_mean_thresh)
), thresh_txt)
cat(sprintf("Thresholds written to %s\n", thresh_txt))

# ============================================================
# 2D hexbin plot
# ============================================================
cat("Generating hexbin plot...\n")
library(ggplot2)

# Plot 1: original scale
p1 <- ggplot(dat, aes(x = qprop, y = tmult1)) +
    geom_hex(bins = 100) +
    scale_fill_viridis_c(trans = "log10") +
    geom_vline(xintercept = qprop_thresh, color = "red", linewidth = 1, linetype = "dashed") +
    geom_hline(yintercept = tmult1_thresh, color = "blue", linewidth = 1, linetype = "dashed") +
    annotate("text", x = qprop_thresh + 0.01, y = 0.02,
             label = sprintf("qprop=%.3f", qprop_thresh), color = "red", hjust = 0, size = 3.5) +
    annotate("text", x = 0.02, y = tmult1_thresh + 0.02,
             label = sprintf("tmult1=%.3f", tmult1_thresh), color = "blue", hjust = 0, size = 3.5) +
    annotate("text", x = 0.9, y = 0.95, label = "homologous\n(PAR/transposed)",
             color = "darkgreen", size = 3.5, fontface = "bold") +
    annotate("text", x = 0.3, y = 0.08, label = "ampliconic",
             color = "darkorange", size = 3.5, fontface = "bold") +
    annotate("text", x = 0.3, y = 0.7, label = "ancestral",
             color = "purple", size = 3.5, fontface = "bold") +
    labs(x = "qprop (query k-mer proportion)",
         y = "tmult1 (target multiplicity==1 proportion)",
         title = "XY Annotation: qprop vs tmult1") +
    theme_minimal()

ggsave(plot_pdf, p1, width = 9, height = 7)
cat(sprintf("Plot saved to %s\n", plot_pdf))

# Plot 2: sqrt-transformed y axis
plot_pdf_sqrt <- sub("\\.pdf$", "_sqrt.pdf", plot_pdf)

p2 <- ggplot(dat, aes(x = qprop, y = sqrt(tmult1))) +
    geom_hex(bins = 100) +
    scale_fill_viridis_c(trans = "log10") +
    geom_vline(xintercept = qprop_thresh, color = "red", linewidth = 1, linetype = "dashed") +
    geom_hline(yintercept = sqrt(tmult1_thresh), color = "blue", linewidth = 1, linetype = "dashed") +
    annotate("text", x = qprop_thresh + 0.01, y = 0.02,
             label = sprintf("qprop=%.3f", qprop_thresh), color = "red", hjust = 0, size = 3.5) +
    annotate("text", x = 0.02, y = sqrt(tmult1_thresh) + 0.05,
             label = sprintf("sqrt(tmult1)=%.3f\n(tmult1=%.3f)", sqrt(tmult1_thresh), tmult1_thresh),
             color = "blue", hjust = 0, vjust = 0, size = 3.5) +
    annotate("text", x = 0.9, y = 0.95, label = "homologous\n(PAR/transposed)",
             color = "darkgreen", size = 3.5, fontface = "bold") +
    annotate("text", x = 0.3, y = 0.1, label = "ampliconic",
             color = "darkorange", size = 3.5, fontface = "bold") +
    annotate("text", x = 0.3, y = 0.75, label = "ancestral",
             color = "purple", size = 3.5, fontface = "bold") +
    labs(x = "qprop (query k-mer proportion)",
         y = "sqrt(tmult1)",
         title = "XY Annotation: qprop vs sqrt(tmult1)") +
    theme_minimal()

ggsave(plot_pdf_sqrt, p2, width = 9, height = 7)
cat(sprintf("Plot saved to %s\n", plot_pdf_sqrt))

# ============================================================
# Multiplicity histogram (3 scales)
# ============================================================
cat("Generating multiplicity histograms...\n")

dat_hist <- dat
dat_hist$tmult_mean <- pmin(dat_hist$tmult_mean, 5000)

plot_pdf_hist <- sub("\\.pdf$", "_mult_hist.pdf", plot_pdf)

# Panel 1: x linear, y sqrt
h1 <- ggplot(dat_hist, aes(x = tmult_mean)) +
    geom_histogram(bins = 100, fill = "steelblue", color = "black", linewidth = 0.1) +
    scale_y_sqrt() +
    geom_vline(xintercept = tmult_mean_thresh, color = "red", linewidth = 1, linetype = "dashed") +
    annotate("text", x = tmult_mean_thresh, y = Inf,
             label = sprintf("thresh=%g", tmult_mean_thresh),
             color = "red", hjust = -0.1, vjust = 2, size = 3.5) +
    labs(x = "Mean multiplicity", y = "Count (sqrt scale)",
         title = "Linear x, sqrt y") +
    theme_minimal()

# Panel 2: x sqrt, y linear
h2 <- ggplot(dat_hist, aes(x = tmult_mean)) +
    geom_histogram(bins = 100, fill = "steelblue", color = "black", linewidth = 0.1) +
    scale_x_sqrt() +
    geom_vline(xintercept = tmult_mean_thresh, color = "red", linewidth = 1, linetype = "dashed") +
    annotate("text", x = tmult_mean_thresh, y = Inf,
             label = sprintf("thresh=%g", tmult_mean_thresh),
             color = "red", hjust = -0.1, vjust = 2, size = 3.5) +
    labs(x = "Mean multiplicity (sqrt scale)", y = "Count",
         title = "Sqrt x, linear y") +
    theme_minimal()

# Panel 3: x log10, y linear
dat_hist_log <- dat_hist[dat_hist$tmult_mean > 0, ]
h3 <- ggplot(dat_hist_log, aes(x = tmult_mean)) +
    geom_histogram(bins = 100, fill = "steelblue", color = "black", linewidth = 0.1) +
    scale_x_log10() +
    geom_vline(xintercept = tmult_mean_thresh, color = "red", linewidth = 1, linetype = "dashed") +
    annotate("text", x = tmult_mean_thresh, y = Inf,
             label = sprintf("thresh=%g", tmult_mean_thresh),
             color = "red", hjust = -0.1, vjust = 2, size = 3.5) +
    labs(x = "Mean multiplicity (log10 scale)", y = "Count",
         title = "Log10 x, linear y") +
    theme_minimal()

library(patchwork)
h_combined <- h1 / h2 / h3
ggsave(plot_pdf_hist, h_combined, width = 9, height = 12)
cat(sprintf("Plot saved to %s\n", plot_pdf_hist))
