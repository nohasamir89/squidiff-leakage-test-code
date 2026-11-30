#!/bin/bash
#SBATCH --job-name=fig5a
#SBATCH --partition=compute
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms/logger_files/fig5a_%A.out
#SBATCH --error=/scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms/logger_files/fig5a_%A.err
# -----------------------------------------------------------------------------
# Purpose: make the data of the new panel Fig. 5a (heatmaps of what the published discrimination score compares, for
#          one cell line at one dose chosen by the rule approved on 28 Nov 2026) with make_fig5a_heatmap.py, on a
#          compute node (it imports anndata and scipy, which the login node does not allow).
# Logic:   CPU only, no GPU, no training. The working directory is the manuscript worktree, where Step 26 was scored,
#          so the script uses the same committed scorer library and records. It loads the six saved runs of split 1
#          (checked against their provenance sha256), recomputes the published per-condition scores of the four arms
#          and stops unless they equal the committed Step 26 record to 1e-9; then it applies the rule and writes the
#          heatmap values and a summary into figures/fig5a_heatmap (figures/ is not tracked by git). It never
#          overwrites an output. 8 threads as in the Step 26 job; 32 GB covers the densified vehicle file of split 1
#          (200 genes) and the six runs, which are reduced to their mean vectors as they are loaded.
# -----------------------------------------------------------------------------
set -eo pipefail
source /share/apps/NYUAD5/miniconda/3-4.11.0/etc/profile.d/conda.sh
conda activate /scratch/ni2071/conda_envs/squidiff
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
cd /scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms
OUT=/scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms/figures/fig5a_heatmap
echo "[node] $(hostname)  [start] $(date)  [commit] $(git rev-parse --short HEAD)  [script md5] $(md5sum < $HOME/make_fig5a_heatmap.py | cut -d' ' -f1)"
python -u $HOME/make_fig5a_heatmap.py --out "$OUT"
echo "[end] $(date)"
md5sum "$OUT"/*
