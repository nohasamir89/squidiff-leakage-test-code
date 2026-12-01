#!/bin/bash
#SBATCH --job-name=video
#SBATCH --partition=condo
#SBATCH -q a2s2
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=01:00:00
#SBATCH --output=/scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms/logger_files/video_%A.out
#SBATCH --error=/scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms/logger_files/video_%A.err
# -----------------------------------------------------------------------------
# Purpose: make the data of the Supplementary Video (item 7; rule approved on 30 Nov 2026): the cells of the Fig. 1e
#          condition at every step of their generation, for the original and the rewired model (split 1, seed 0), with
#          make_video_steps.py. One GPU, a few minutes; no training; no result file of the paper is touched.
# Logic:   GPU request, modules and environment as the scored evaluation job (eval_step15_tahoe.sh). Two code files
#          have changed since the scored runs (sample_squidiff.py, Squidiff/scrna_datasets.py), so the job first
#          unpacks the code of the evaluation commit 030695c from git into a new folder under figures/video_steps
#          (figures/ is not tracked by git); the Python script checks those files against the sha256 of each run's
#          provenance record before it runs anything. It then generates the one condition again for each model while
#          recording every step, and writes its outputs only if the last step gives back the stored cells of the
#          scored run. It stops if the output folder already exists, so nothing is ever overwritten.
# -----------------------------------------------------------------------------
set -eo pipefail
module load cuda/12.2.0
source /share/apps/NYUAD5/miniconda/3-4.11.0/etc/profile.d/conda.sh
conda activate /scratch/ni2071/conda_envs/squidiff
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
WT=/scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms
OUT=$WT/figures/video_steps
COMMIT=030695cdba9e3c8294be5ef93ca4d76809ddc754
CODE=$OUT/code_030695c
if [ -e "$OUT" ]; then echo "FATAL: $OUT exists; move it away first (nothing is overwritten)"; exit 1; fi
mkdir -p "$CODE"
git -C "$WT" archive "$COMMIT" Squidiff sample_squidiff.py leakage_test_base_tahoe.py leakage_test_fm_tahoe.py | tar -x -C "$CODE"
echo "[node] $(hostname)  [start] $(date)  [script md5] $(md5sum < $HOME/make_video_steps.py | cut -d' ' -f1)  [gpu] $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
python -u $HOME/make_video_steps.py --arm base   --code "$CODE" --out "$OUT"
python -u $HOME/make_video_steps.py --arm recipe --code "$CODE" --out "$OUT"
cp $HOME/make_video_steps.py "$OUT/make_video_steps.py.copy"
echo "[end] $(date)"
md5sum "$OUT"/video_steps_* "$OUT"/make_video_steps.py.copy
