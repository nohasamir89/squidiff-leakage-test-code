#!/bin/bash
#SBATCH --job-name=ed6
#SBATCH --partition=compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms/logger_files/ed6_%A.out
#SBATCH --error=/scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms/logger_files/ed6_%A.err
# -----------------------------------------------------------------------------
# Purpose: make the data of Extended Data Fig. 6 (the cells panel of Fig. 1e for five held-out conditions, at the 5th,
#          25th, 50th, 75th and 95th percentile of the rewired model's population distance; rule approved on
#          30 Nov 2026) with make_ed6_cells.py, on a compute node (it imports anndata and scipy, which the login node
#          does not allow).
# Logic:   CPU only, no GPU, no training. Same set-up as the Fig. 1e job (run_fig1e_cells.sh). The script checks the
#          two saved runs of split 1, seed 0, against their provenance sha256, applies the rule to the scored
#          per-condition record, reproduces the cells of the five conditions with the harness's own steps (each
#          checked against the stored files) and stops unless the 50th percentile gives the condition of Fig. 1e with
#          the coordinates of the Fig. 1e job. It writes ed6_cells_coordinates.csv and ed6_cells_summary.json into
#          figures/ed6_cells of the manuscript worktree (figures/ is not tracked by git) and never overwrites an
#          output. 4 threads and 32 GB as the Fig. 1e job.
# -----------------------------------------------------------------------------
set -eo pipefail
source /share/apps/NYUAD5/miniconda/3-4.11.0/etc/profile.d/conda.sh
conda activate /scratch/ni2071/conda_envs/squidiff
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
OUT=/scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms/figures/ed6_cells
echo "[node] $(hostname)  [start] $(date)  [script md5] $(md5sum < $HOME/make_ed6_cells.py | cut -d' ' -f1)"
python -u $HOME/make_ed6_cells.py --out "$OUT"
echo "[end] $(date)"
md5sum "$OUT"/*
