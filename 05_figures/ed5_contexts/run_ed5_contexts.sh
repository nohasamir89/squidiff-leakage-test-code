#!/bin/bash
#SBATCH --job-name=ed5
#SBATCH --partition=compute
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms/logger_files/ed5_%A.out
#SBATCH --error=/scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms/logger_files/ed5_%A.err
# -----------------------------------------------------------------------------
# Purpose: make the data of Extended Data Fig. 5 and of the interactive page (the heatmaps and the three numbers of
#          Fig. 5a for all 42 cell line x dose contexts of split 1; rule approved on 30 Nov 2026) with
#          make_ed5_contexts.py, on a compute node (it imports anndata and scipy, which the login node does not allow).
# Logic:   CPU only, no GPU, no training. Same set-up as the Fig. 5a job (run_fig5a_heatmap.sh): the working directory
#          is the manuscript worktree, where Step 26 was scored, so the script uses the same committed scorer library
#          and records. It loads the six saved runs of split 1 (checked against their provenance sha256), recomputes
#          the published per-condition scores of the four arms and stops unless they equal the committed Step 26 record
#          to 1e-9; then it computes every context (diagonal of every matrix checked against the library score) and
#          writes ed5_heatmaps.npz, ed5_context_numbers.csv and ed5_summary.json into figures/ed5_contexts (figures/
#          is not tracked by git). It never overwrites an output. 8 threads and 32 GB as the Fig. 5a job.
# -----------------------------------------------------------------------------
set -eo pipefail
source /share/apps/NYUAD5/miniconda/3-4.11.0/etc/profile.d/conda.sh
conda activate /scratch/ni2071/conda_envs/squidiff
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
cd /scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms
OUT=/scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms/figures/ed5_contexts
echo "[node] $(hostname)  [start] $(date)  [commit] $(git rev-parse --short HEAD)  [script md5] $(md5sum < $HOME/make_ed5_contexts.py | cut -d' ' -f1)"
python -u $HOME/make_ed5_contexts.py --out "$OUT"
echo "[end] $(date)"
md5sum "$OUT"/*
