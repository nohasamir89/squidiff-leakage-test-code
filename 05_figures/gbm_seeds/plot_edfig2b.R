# plot_edfig2b.R - Extended Data Fig. 2b: reproduction of the published glioblastoma analysis at 200 genes and its
#                  failure at 2,000 genes, TEN sampler draws per model.
#
# Purpose: same panel as plot_fig1e_v2.R, but every point is the mean over sampler seeds 0 to 9, with a vertical
#          bar from the lowest to the highest draw (200 genes: job 19632365; 2,000 genes: job 19632744; 2 Dec
#          2026). plot_fig1e_v2.R drew one unseeded draw per model, parsed from the two evaluation logs.
# Logic:   reads edfig2b_values.csv, written by make_edfig2_values.py from the md5-checked records (columns:
#          panel, n_genes, cell_type, compound, mean, min, max). Published values are the two numbers reported in
#          He et al. (Squidiff, Nat. Methods 2026) for this analysis: 0.912 (tumour cells) and 0.915
#          (oligodendrocytes); they are the only typed-in numbers, as in plot_fig1e_v2.R.
#          Check before drawing: every value (also the lowest and highest draw) lies in [0, 1], because the y axis
#          is fixed to [0, 1].
#          Style, colours, shapes, positions and axes are those of plot_fig1e_v2.R; added: the range bars.
# Output:  figures/edfig2b_reproduction.png (600 dpi) and .pdf, relative to the folder the script is run from.

suppressPackageStartupMessages(library(ggplot2))

PUBLISHED <- c("Tumour cells" = 0.912, "Oligodendrocytes" = 0.915)   # He et al. 2026, glioblastoma analysis
INK <- "#0b0b0b"; INK2 <- "#52514e"; MUTED <- "#898781"; GRID <- "#e1e0d9"; AXIS <- "#c3c2b7"; SURFACE <- "#fcfcfb"
type_col <- c("Tumour cells" = INK, "Oligodendrocytes" = MUTED)

d <- read.csv("edfig2b_values.csv", stringsAsFactors = FALSE)
stopifnot(nrow(d) == 24, all(d$min <= d$mean & d$mean <= d$max))
if (any(d$min < 0 | d$max > 1)) stop("a value lies outside [0, 1]; the fixed y axis would drop it")

d$cell_type <- factor(d$cell_type, levels = names(type_col))
d$size_lab  <- factor(ifelse(d$n_genes == 200, "200 genes", "2,000 genes"), levels = c("200 genes", "2,000 genes"))
d$panel     <- factor(d$panel, levels = c("Prediction of held-out compounds", "Vehicle reconstruction"))

# ---- positions (as plot_fig1e_v2.R): cell type on the x axis, panel size as an offset, compounds spread within it
d$x0 <- as.numeric(d$cell_type) + ifelse(d$n_genes == 200, -0.2, 0.2)
pred <- d[d$panel == "Prediction of held-out compounds", ]
pred$x <- pred$x0 + ave(seq_len(nrow(pred)), pred$cell_type, pred$n_genes,
                        FUN = function(i) seq(-0.12, 0.12, length.out = length(i)))
rec  <- d[d$panel == "Vehicle reconstruction", ]; rec$x <- rec$x0
means <- aggregate(mean ~ panel + cell_type + n_genes + x0 + size_lab, data = pred, FUN = mean)
pub   <- data.frame(panel = factor("Prediction of held-out compounds", levels = levels(d$panel)),
                    cell_type = factor(names(PUBLISHED), levels = names(type_col)),
                    x = as.numeric(factor(names(PUBLISHED), levels = names(type_col))), r = unname(PUBLISHED))
cols  <- c("panel", "cell_type", "size_lab", "x", "mean", "min", "max")
pts   <- rbind(pred[, cols], rec[, cols])
pts$fill <- ifelse(pts$size_lab == "200 genes", type_col[as.character(pts$cell_type)], SURFACE)

p <- ggplot() +
  geom_segment(data = pub, aes(x = x - 0.38, xend = x + 0.38, y = r, yend = r),
               linetype = "22", colour = INK2, linewidth = 0.45) +
  geom_segment(data = means, aes(x = x0 - 0.2, xend = x0 + 0.2, y = mean, yend = mean, colour = cell_type),
               linewidth = 1.0) +
  # lowest to highest of the ten sampler draws
  geom_linerange(data = pts, aes(x = x, ymin = min, ymax = max, colour = cell_type), linewidth = 0.55) +
  geom_point(data = pts, aes(x = x, y = mean, colour = cell_type, shape = cell_type, fill = fill),
             size = 2.3, stroke = 0.6) +
  facet_wrap(~ panel, nrow = 1) +
  scale_colour_manual(values = type_col, guide = "none") +
  scale_shape_manual(values = c("Tumour cells" = 21, "Oligodendrocytes" = 24), guide = "none") +
  scale_fill_identity() +
  scale_x_continuous(breaks = 1:2, labels = names(type_col), limits = c(0.45, 2.55), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0, 1), breaks = seq(0, 1, 0.25), expand = expansion(mult = c(0, 0.03))) +
  labs(x = NULL, y = "Pearson r",
       caption = sprintf("Filled points: 200-gene panel; hollow points: 2,000-gene panel. Points: mean over ten sampler draws;\nvertical bars: lowest to highest draw. Left: one point per held-out compound (five), solid bar = their\nmean, dashed bar = published value (%.2f tumour cells, %.2f oligodendrocytes). Right: correlation\nbetween the mean expression of reconstructed and of measured vehicle cells.",
                         PUBLISHED["Tumour cells"], PUBLISHED["Oligodendrocytes"])) +
  theme_minimal(base_size = 9) +
  theme(
    plot.background    = element_rect(fill = SURFACE, colour = NA),
    panel.background   = element_rect(fill = SURFACE, colour = NA),
    panel.grid.minor   = element_blank(),
    panel.grid.major.x = element_blank(),
    panel.grid.major.y = element_line(colour = GRID, linewidth = 0.3),
    axis.line.x        = element_line(colour = AXIS, linewidth = 0.4),
    axis.text.x        = element_text(colour = INK, size = 7.5),
    axis.text.y        = element_text(colour = INK2, size = 7),
    axis.title.y       = element_text(colour = INK2, size = 8),
    strip.text         = element_text(hjust = 0, colour = INK, size = 8.5, margin = margin(b = 3)),
    plot.caption       = element_text(hjust = 0, size = 6.5, colour = INK2, lineheight = 1.05, margin = margin(t = 6)),
    panel.spacing.x    = unit(16, "pt"),
    plot.margin        = margin(6, 10, 4, 6)
  )

dir.create("figures", showWarnings = FALSE)
ggsave("figures/edfig2b_reproduction.png", p, width = 5.2, height = 3.1, units = "in", dpi = 600, bg = SURFACE)
ggsave("figures/edfig2b_reproduction.pdf", p, width = 5.2, height = 3.1, units = "in", bg = SURFACE)

print(means[order(means$cell_type, means$n_genes), c("cell_type", "n_genes", "mean")], row.names = FALSE)
print(rec[order(rec$cell_type, rec$n_genes), c("cell_type", "n_genes", "mean", "min", "max")], row.names = FALSE)
cat("written: figures/edfig2b_reproduction.png and .pdf\n")
