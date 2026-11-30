# Extended Data Fig. 3: all 42 contexts of Fig. 5a, and the interactive page

This is Extended Data Fig. 3 of the manuscript. It was called Extended Data Fig. 5 while it was made; the file
names (`ed5_...`) and the headers of the scripts keep that working number, because the job records hold the
checksums of the scripts as they were run.

Fig. 5a of the manuscript shows, for one cell line at one dose (HCT15, 50 nM), what the published discrimination
score compares. This folder holds the same analysis for every cell line and dose of compound split 1 (42 contexts),
and an interactive page to look at each of them.

## Open the page

Download `ed5_plate_rank_explorer.html` and open it in a web browser (double click). It is one file, holds its own
data and loads nothing from the internet. Pick a cell line and a dose; the four matrices (second draw of the measured
cells, rewired model, original model, line vehicle mean) and the three mean ranks of each appear; pointing at a
square shows the two compounds, their plates and the rank.

## Files

| File | What it is |
|---|---|
| `make_ed5_contexts.py` | Computes the matrices and the three mean ranks for all 42 contexts from the saved runs (no model is run). The rule, fixed before the run, is in its header. It stops unless the recomputed per-condition scores equal the committed Step 26 record. |
| `run_ed5_contexts.sh` | The Slurm job that ran it (CPU only). |
| `ed5_heatmaps.npz` | Output: the seed-0 rank matrices of the four arms for each context, with the condition order, plates and compounds. |
| `ed5_context_numbers.csv` | Output: per context, arm and seed, the mean rank of the own condition, of the other compounds on its plate and of compounds on other plates. |
| `ed5_summary.json` | Output: contexts, checks and the checksums of every input. |
| `make_ed5_page.py` | Builds the page from the two output files above and the template; checks their checksums and that every stored rank equals the job's value. |
| `ed5_page_template.html` | The page without its data. |
| `ed5_plate_rank_explorer.html` | The page. |

## Rebuild the page

    python make_ed5_page.py --in . --out ed5_plate_rank_explorer.html

The result is identical, byte for byte, to the file in this folder.
