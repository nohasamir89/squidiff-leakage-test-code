# Glioblastoma models: cell-type embedding, retraining and sampler seeds

This folder holds the code and the records behind the glioblastoma results of the manuscript as they stand since
2 December 2026: Results 1 (glioblastoma paragraph), Methods ("Sampler seed and repeated training"), Extended Data
Fig. 2, Supplementary Table S5 and Supplementary Note 7.

## Why these runs were made

1. The glioblastoma models were trained with a copy of the released Squidiff code in which the encoder also
   receives a learned embedding of the cell type. `Squidiff_gbm_changes.patch` is the complete difference between
   that copy and the released code (github.com/siyuh/Squidiff, commit abdfc27d84947dcccd745d1067c0840a41d32eb8).
   Applying the patch to that commit gives the six changed source files exactly.
2. Check of the embedding (job 19628311): the 200-gene model of the reproduction was retrained six times, three
   times with the embedding and three times without (training seeds 0, 1, 2).
3. Sampler seeds, 200 genes (job 19632365): the model of the reproduction and the six retrained models were decoded
   with sampler seeds 0 to 9.
4. Sampler seeds, sweep and 2,000 genes (job 19632744): the ten models of the gene-panel sweep and the 2,000-gene
   model were decoded with sampler seeds 0 to 9; the sweep models also once with seed 42 as a control, which
   reproduced the earlier record `gene_sensitivity_SEEDED_v2.csv` to within 0.0001.

The rule for reading each run was written and approved before the run (see the header of each collect script).

## Files

| File | What it is |
| --- | --- |
| `Squidiff_gbm_changes.patch` | code differences of the glioblastoma code copy against the released code |
| `check_gbm_code.py` | read-only look at the code copy and the run folders (standard library) |
| `gbm_check_train.py`, `gbm_check_eval.py`, `gbm_check_collect.py`, `run_gbm_check.sh` | job 19628311: retraining with and without the embedding |
| `gbm_check_table.csv`, `gbm_check_summary.json` | its results (sampler seed 42) |
| `gbm_seeds_eval.py`, `gbm_seeds_collect.py`, `run_gbm_seeds.sh` | job 19632365: seven 200-gene models, sampler seeds 0 to 9 |
| `gbm_seeds_table.csv`, `gbm_seeds_summary.csv`, `gbm_seeds_summary.json` | its results |
| `gbm_seeds_records.tar.gz` | its 70 per-seed records, with the values per compound (`seeds/eval_<model>_s<seed>.json`) |
| `gbm_sweep_seeds_eval.py`, `gbm_sweep_seeds_collect.py`, `run_gbm_sweep_seeds.sh` | job 19632744: sweep models and 2,000-gene model, sampler seeds 0 to 9 |
| `gbm_sweep_seeds_table.csv`, `gbm_sweep_seeds_summary.csv`, `gbm_sweep_seeds_summary.json`, `gbm_sweep_seeds_control.csv`, `gbm_sweep_seeds_per_compound.csv` | its results |
| `make_edfig2_values.py` | gathers the values drawn in Extended Data Fig. 2 from the records above |
| `edfig2a_values.csv`, `edfig2b_values.csv` | those values |
| `plot_edfig2a.R`, `plot_edfig2b.R` | draw the two panels of Extended Data Fig. 2 from the two value files |
| `make_s5_note7.py` | writes the tables of Supplementary Table S5 and Supplementary Note 7 from the records |

## To rebuild the tables and the figure values from the records

```
tar xzf gbm_seeds_records.tar.gz                       # gives seeds/
python3 make_edfig2_values.py . seeds .                 # edfig2a_values.csv, edfig2b_values.csv
python3 make_s5_note7.py . ../../08_external_pipelines/gbm_squidiff_robustness_test/gene_sensitivity_SEEDED_v2.csv .
Rscript plot_edfig2a.R ; Rscript plot_edfig2b.R        # figures/edfig2a_sweep.png, figures/edfig2b_reproduction.png
```

The figure in the manuscript is these two panels redrawn at print size and put side by side by the figure
assembly scripts.

## Notes

- The evaluation jobs do not edit the existing evaluation scripts (`eval_gbm_deltaz_200_v2.py`,
  `eval_gbm_sensitivity_v2.py`, `eval_gbm_deltaz_v2.py`, in `08_external_pipelines`). They read the script text,
  change the sampler seed and the output place in memory, and execute it.
- The 120 per-seed records of job 19632744 are not stored here; every per-seed value is in
  `gbm_sweep_seeds_table.csv` and `gbm_sweep_seeds_per_compound.csv`.
- The model of the reproduction gave one low draw of ten in tumour cells (sampler seed 1). The cause was not
  identified.
