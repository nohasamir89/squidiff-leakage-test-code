#!/bin/bash
#SBATCH --job-name=gbmsweep
#SBATCH --partition=condo
#SBATCH -q a2s2
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --array=0-10%2
#SBATCH --output=/scratch/ni2071/Diffusion/gbm_sweep_seeds/logs/gbmsweep_%A_%a.out
#SBATCH --error=/scratch/ni2071/Diffusion/gbm_sweep_seeds/logs/gbmsweep_%A_%a.err
# -----------------------------------------------------------------------------
# Purpose: rule approved by Noha on 2 Dec 2026 (choice "B"): the ten models of the glioblastoma gene-panel sweep
#          and the 2,000-gene model are decoded again with sampler seeds 0 to 9, because the sweep used one sampler
#          seed (42) and the 2,000-gene evaluation none. Evaluation only: no training, no model is changed.
# Logic:   Eleven array tasks, one model each (tasks 0-9: 100 ... 1,000 genes; task 10: 2,000 genes), at most two
#          at a time (the condo partition has two GPUs). Each task runs gbm_sweep_seeds_eval.py, which executes the
#          existing evaluation script once per seed (sweep models: seed 42 once as a control, then seeds 0-9).
#          Modules and environment as the earlier glioblastoma jobs; CPUs and memory as the sweep's own evaluation
#          job (run_gbm_seeded_reeval_v2.sh). Records go to the NEW folder gbm_sweep_seeds; an existing record is
#          never overwritten (its seed is skipped), so an interrupted task can simply be submitted again.
# -----------------------------------------------------------------------------
set -eo pipefail
module load cuda/12.2.0
source /share/apps/NYUAD5/miniconda/3-4.11.0/etc/profile.d/conda.sh
conda activate /scratch/ni2071/conda_envs/squidiff
OUT=/scratch/ni2071/Diffusion/gbm_sweep_seeds
LABELS=(n100 n200 n300 n400 n500 n600 n700 n800 n900 n1000 g2000)
LABEL=${LABELS[$SLURM_ARRAY_TASK_ID]}
echo "[task] $SLURM_ARRAY_TASK_ID  [model] $LABEL  [node] $(hostname)  [start] $(date)  [gpu] $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "[script md5] $(md5sum < $HOME/gbm_sweep_seeds_eval.py | cut -d' ' -f1)"
cd /scratch/ni2071/Diffusion/Squidiff_gbm        # as the sweep's own evaluation job did
python -u $HOME/gbm_sweep_seeds_eval.py --label $LABEL --out $OUT
echo "[end] $(date)"
