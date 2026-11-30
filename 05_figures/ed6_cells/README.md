# Extended Data Fig. 1: the cells of five held-out conditions

This is Extended Data Fig. 1 of the manuscript. It was called Extended Data Fig. 6 while it was made; the file names
(`ed6_...`) and the headers of the scripts keep that working number, because the job record holds the checksum of the
script as it was run.

Fig. 1e of the manuscript shows the cells of one held-out condition, the median one for the rewired model. This folder
holds the same picture data for five conditions of compound split 1, at the 5th, 25th, 50th, 75th and 95th percentile
of the rewired model's population distance, picked by position only (the rule, fixed before the run, is in the header
of the script). The 50th percentile is the condition of Fig. 1e; the job stops unless its cell coordinates equal those
of the Fig. 1e job.

## Files

| File | What it is |
|---|---|
| `make_ed6_cells.py` | Picks the five conditions by the rule and, for each, reproduces the four groups of cells (input vehicle cells, measured cells, cells of the original and of the rewired model) from the saved runs, checks them against the stored files, and computes the two plot axes, the spread and the share of zero entries. No model is run. |
| `run_ed6_cells.sh` | The Slurm job that ran it (CPU only; job 19620636). |
| `ed6_cells_coordinates.csv` | Output: percentile, group, cell and the two coordinates (4,000 rows: 5 conditions x 4 groups x 200 cells). |
| `ed6_cells_summary.json` | Output: the five conditions with their ranks, the check against Fig. 1e, the numbers per group and the checksums of every input. |
