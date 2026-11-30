#!/bin/bash
#SBATCH --job-name=fig1e
#SBATCH --partition=compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms/logger_files/fig1e_%A.out
#SBATCH --error=/scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms/logger_files/fig1e_%A.err
# -----------------------------------------------------------------------------
# Purpose: make the data of the new panel Fig. 1e (cells of one held-out condition, chosen by the rule approved on
#          28 Nov 2026) with make_fig1e_cells.py, on a compute node (it imports anndata and scipy, which the login
#          node does not allow).
# Logic:   CPU only, no GPU, no training: the script reads the saved Step 15 results of split 1, seed 0 (checked
#          against their provenance sha256), the scored per-condition record and the two Step 15 data files, applies
#          the rule, reproduces the four groups of cells with the harness's own steps, and writes the coordinates and
#          a summary into figures/fig1e_cells of the manuscript worktree (figures/ is not tracked by git). It never
#          overwrites an output: a second run into the same folder stops at once.
# -----------------------------------------------------------------------------
set -eo pipefail
source /share/apps/NYUAD5/miniconda/3-4.11.0/etc/profile.d/conda.sh
conda activate /scratch/ni2071/conda_envs/squidiff
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
OUT=/scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms/figures/fig1e_cells
echo "[node] $(hostname)  [start] $(date)  [script md5] $(md5sum < $HOME/make_fig1e_cells.py | cut -d' ' -f1)"
python -u $HOME/make_fig1e_cells.py --out "$OUT"
echo "[end] $(date)"
md5sum "$OUT"/*
