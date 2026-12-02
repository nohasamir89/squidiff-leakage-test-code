#!/bin/bash
#SBATCH --job-name=gbmchk
#SBATCH --partition=condo
#SBATCH -q a2s2
#SBATCH --gres=gpu:h100:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --array=0-6%2
#SBATCH --output=/scratch/ni2071/Diffusion/gbm_check_embedding/logs/gbmchk_%A_%a.out
#SBATCH --error=/scratch/ni2071/Diffusion/gbm_check_embedding/logs/gbmchk_%A_%a.err
# -----------------------------------------------------------------------------
# Purpose: the glioblastoma check run "C" (rule approved by Noha on 1 Dec 2026): does the 200-gene reproduction of the
#          published analysis depend on the cell-type embedding that the code copy Squidiff_gbm adds to the encoder?
#          Two arms (with the embedding, as in the manuscript / without it), three training seeds each, everything
#          else as the June job 16377807; each model is scored like the manuscript's model, with a fixed sampler seed.
# Logic:   Seven array tasks, at most two at a time (the condo partition has two GPUs).
#            task 0, 1, 2 : arm emb   (with the embedding),    seed 0, 1, 2 : train (about 35 min), then evaluate
#            task 3, 4, 5 : arm noemb (without the embedding), seed 0, 1, 2 : train, then evaluate
#            task 6       : reference: the June model of the manuscript, evaluated the same way (no training)
#          Modules and environment as the June training job; CPUs and memory as that job. Every task writes into
#          its own new folder under /scratch/ni2071/Diffusion/gbm_check_embedding and stops if that folder exists,
#          so nothing is overwritten. The optimiser states that the training code saves every 20,000 steps
#          (logs/opt*.pt, 418 MB each, used only to resume a run) are deleted when a task has finished, to save
#          space; the two model files are kept. No file of the manuscript or of the June run is changed.
# -----------------------------------------------------------------------------
set -eo pipefail
module load cuda/12.2.0
source /share/apps/NYUAD5/miniconda/3-4.11.0/etc/profile.d/conda.sh
conda activate /scratch/ni2071/conda_envs/squidiff
CHK=/scratch/ni2071/Diffusion/gbm_check_embedding
I=$SLURM_ARRAY_TASK_ID
echo "[task] $I  [node] $(hostname)  [start] $(date)  [gpu] $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
echo "[scripts md5] $(md5sum < $HOME/gbm_check_train.py | cut -d' ' -f1) train  $(md5sum < $HOME/gbm_check_eval.py | cut -d' ' -f1) eval"
if [ "$I" = 6 ]; then
  # reference row: the model of the manuscript (June job 16377807), same evaluation, same sampler seed
  python -u $HOME/gbm_check_eval.py --model /scratch/ni2071/Diffusion/gbm_run_200/results/model_0.9999.pt \
         --arm emb --label june_model --out $CHK/eval_june_model.json
else
  if [ "$I" -lt 3 ]; then ARM=emb; else ARM=noemb; fi
  SEED=$((I % 3))
  RUN=$CHK/run_${ARM}_seed${SEED}
  python -u $HOME/gbm_check_train.py --arm $ARM --seed $SEED --out $RUN
  python -u $HOME/gbm_check_eval.py --model $RUN/results/model_0.9999.pt --arm $ARM \
         --label ${ARM}_seed${SEED} --out $CHK/eval_${ARM}_seed${SEED}.json
  rm -f $RUN/logs/opt*.pt          # optimiser states of this run only (see Logic)
fi
echo "[end] $(date)"
