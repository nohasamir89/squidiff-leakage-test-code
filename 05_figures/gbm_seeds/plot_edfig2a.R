# plot_edfig2a.R - Extended Data Fig. 2a: gene-panel sweep on the glioblastoma screen, TEN sampler draws per size.
#
# Purpose: same panel as plot_fig1d_v2.R (vehicle reconstruction and margin over the vehicle mean at ten panel
#          sizes), but each point is now the mean over sampler seeds 0 to 9, with a vertical bar from the lowest
#          to the highest draw (job 19632744, 2 Dec 2026). plot_fig1d_v2.R drew the single draw with seed 42.
# Logic:   reads edfig2a_values.csv, written by make_edfig2_values.py from the md5-checked records (columns:
#          n_genes, cell_type, quantity = reconstruction | margin, mean, min, max, check). Nothing is typed in.
#          The reconstruction check of a size has three outcomes (rule approved before the run): "pass" = both
#          cell types at or above the floor of 0.70 on all ten draws (filled points), "fail" = on none (hollow
#          points), "mixed" = on some draws only (hollow points with a centre dot).
#          Style, colours, shapes and axes are those of plot_fig1d_v2.R; added: the range bars and the centre dot.
# Output:  figures/edfig2a_sweep.png (600 dpi) and .pdf, relative to the folder the script is run from.

suppressPackageStartupMessages(library(ggplot2))

d <- read.csv("edfig2a_values.csv", stringsAsFactors = FALSE)
stopifnot(nrow(d) == 40, !any(duplicated(d[, c("n_genes", "cell_type", "quantity")])),
          all(d$check %in% c("pass", "fail", "mixed")), all(d$min <= d$mean & d$mean <= d$max))

INK <- "#0b0b0b"; INK2 <- "#52514e"; MUTED <- "#898781"; GRID <- "#e1e0d9"; AXIS <- "#c3c2b7"; SURFACE <- "#fcfcfb"
FLOOR <- 0.70                                            # the reconstruction floor used in the study

d$cell_type <- factor(d$cell_type, levels = c("Tumour cells", "Oligodendrocytes"))
type_col    <- c("Tumour cells" = INK, "Oligodendrocytes" = MUTED)
d$fill      <- ifelse(d$check == "pass", type_col[as.character(d$cell_type)], SURFACE)

P1 <- "Vehicle reconstruction (Pearson r)"
P2 <- "Margin over the vehicle mean,\nresponsive genes (Pearson r)"
d$panel <- factor(ifelse(d$quantity == "reconstruction", P1, P2), levels = c(P1, P2))
hlines  <- data.frame(panel = factor(c(P1, P2), levels = c(P1, P2)), y = c(FLOOR, 0))
mixed   <- d[d$check == "mixed", ]

p <- ggplot(d, aes(x = n_genes, y = mean, colour = cell_type, shape = cell_type)) +
  geom_hline(data = hlines, aes(yintercept = y), linetype = "22", colour = INK2, linewidth = 0.4) +
  geom_line(linewidth = 0.45, alpha = 0.9) +
  # lowest to highest of the ten sampler draws
  geom_linerange(aes(ymin = min, ymax = max), linewidth = 0.55, show.legend = FALSE) +
  geom_point(aes(fill = fill), size = 2.4, stroke = 0.6) +
  # centre dot: the size passed the reconstruction check on some draws only
  geom_point(data = mixed, shape = 16, size = 0.7, show.legend = FALSE) +
  facet_wrap(~ panel, ncol = 1, scales = "free_y") +
  scale_colour_manual(values = type_col, name = NULL) +
  scale_shape_manual(values = c("Tumour cells" = 21, "Oligodendrocytes" = 24), name = NULL) +
  scale_fill_identity() +
  scale_x_continuous(breaks = seq(100, 1000, 100),
                     labels = function(x) ifelse(x %% 200 == 0 | x == 100, format(x, big.mark = ","), ""),
                     expand = expansion(mult = 0.04)) +
  scale_y_continuous(expand = expansion(mult = 0.12)) +
  labs(x = "Genes in the panel", y = NULL,
       caption = sprintf("Points: mean over ten sampler draws; bars: lowest to highest draw. Dashed lines: the reconstruction\nfloor (%.2f) and zero margin. Filled: floor reached in both cell types on every draw; hollow: on none;\nhollow with a dot: on some draws only.", FLOOR)) +
  theme_minimal(base_size = 9) +
  theme(
    plot.background    = element_rect(fill = SURFACE, colour = NA),
    panel.background   = element_rect(fill = SURFACE, colour = NA),
    panel.grid.minor   = element_blank(),
    panel.grid.major   = element_line(colour = GRID, linewidth = 0.3),
    axis.line.x        = element_line(colour = AXIS, linewidth = 0.4),
    axis.ticks.x       = element_line(colour = AXIS, linewidth = 0.3),
    axis.text          = element_text(colour = INK2, size = 7),
    axis.title.x       = element_text(colour = INK2, size = 8, margin = margin(t = 4)),
    strip.text         = element_text(hjust = 0, colour = INK, size = 8.5, lineheight = 0.95, margin = margin(b = 3)),
    legend.position    = "top",
    legend.justification = "left",
    legend.text        = element_text(size = 7.5, colour = INK),
    legend.key.size    = unit(9, "pt"),
    legend.margin      = margin(0, 0, 2, 0),
    plot.caption       = element_text(hjust = 0, size = 6.5, colour = INK2, lineheight = 1.05, margin = margin(t = 6)),
    panel.spacing.y    = unit(12, "pt"),
    plot.margin        = margin(6, 10, 4, 6)
  ) +
  guides(colour = guide_legend(override.aes = list(fill = unname(type_col))))

dir.create("figures", showWarnings = FALSE)
ggsave("figures/edfig2a_sweep.png", p, width = 4.2, height = 4.6, units = "in", dpi = 600, bg = SURFACE)
ggsave("figures/edfig2a_sweep.pdf", p, width = 4.2, height = 4.6, units = "in", bg = SURFACE)

# ---- table for checking against the text and Supplementary Table S5 ----
print(d[order(d$quantity, d$n_genes, d$cell_type), c("quantity", "n_genes", "cell_type", "mean", "min", "max", "check")],
      row.names = FALSE, digits = 4)
cat("written: figures/edfig2a_sweep.png and .pdf\n")
