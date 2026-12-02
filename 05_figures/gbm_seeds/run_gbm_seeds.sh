#!/bin/bash
#SBATCH --job-name=gbmseeds
#SBATCH --partition=condo
#SBATCH -q a2s2
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --array=0-6%2
#SBATCH --output=/scratch/ni2071/Diffusion/gbm_check_embedding/logs/gbmseeds_%A_%a.out
#SBATCH --error=/scratch/ni2071/Diffusion/gbm_check_embedding/logs/gbmseeds_%A_%a.err
# -----------------------------------------------------------------------------
# Purpose: follow-up to the glioblastoma check run 19628311 (rule approved by Noha on 2 Dec 2026): how much do the
#          four reported numbers change with the sampler's random draw? Each of the seven models of the check
#          (three with the cell-type embedding, three without, and the June model of the manuscript) is evaluated
#          with sampler seeds 0 to 9 by gbm_seeds_eval.py. Evaluation only: no training.
# Logic:   Seven array tasks, one model each, at most two at a time (the condo partition has two GPUs). Modules and
#          environment as the check run; CPUs and memory as the evaluation job of the manuscript (run_eval_200_v2.sh).
#          Records go to the new folder gbm_check_embedding/seeds; an existing record is never overwritten (a seed
#          whose record exists is skipped, so an interrupted task can simply be submitted again).
# -----------------------------------------------------------------------------
set -eo pipefail
module load cuda/12.2.0
source /share/apps/NYUAD5/miniconda/3-4.11.0/etc/profile.d/conda.sh
conda activate /scratch/ni2071/conda_envs/squidiff
CHK=/scratch/ni2071/Diffusion/gbm_check_embedding
LABELS=(emb_seed0 emb_seed1 emb_seed2 noemb_seed0 noemb_seed1 noemb_seed2 june_model)
LABEL=${LABELS[$SLURM_ARRAY_TASK_ID]}
echo "[task] $SLURM_ARRAY_TASK_ID  [model] $LABEL  [node] $(hostname)  [start] $(date)  [gpu] $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "[script md5] $(md5sum < $HOME/gbm_seeds_eval.py | cut -d' ' -f1)"
python -u $HOME/gbm_seeds_eval.py --label $LABEL --out $CHK/seeds
echo "[end] $(date)"
