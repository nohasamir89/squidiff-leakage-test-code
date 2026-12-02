#!/usr/bin/env python
"""
gbm_check_train.py  -  trains ONE model of the glioblastoma check run "C" (rule approved by Noha on 1 Dec 2026).

PURPOSE
-------
The glioblastoma models of the manuscript were trained with a code copy (Squidiff_gbm) whose encoder also receives
a learned embedding of the cell type, which the released Squidiff code does not have. The check asks whether the
result of the 200-gene reproduction depends on that embedding. Because the training code sets no random seed, one
run cannot answer this; the rule is: two arms (with the embedding, as in the manuscript / without it), three
training seeds each (0, 1, 2), everything else identical. This script trains one (arm, seed).

LOGIC
-----
1. The code copy is NOT edited. Its six changed source files and the other package files are checked against the
   sha256 values printed by check_gbm_code.py on 1 Dec 2026; the training data file is checksummed and recorded.
2. The arguments are parsed by the code copy's own parse_args() from the same command line as the June job
   (job 16377807, train_squidiff_gbm_200.sh); the parsed arguments must equal the arguments printed in that job's
   log, apart from the two output folders. Only then, for the arm "noemb", n_cell_lines is set to None (the
   command line cannot express None; the code copy says "n_cell_lines=None reproduces the original model exactly").
3. Seeds of Python, NumPy and PyTorch are set to the seed of the run just before the code copy's run_training().
   Nothing else is changed (no deterministic-algorithm switch), so the training path is the June one. Two runs with
   the same seed can still differ in the last digits on a GPU.
4. After training, the saved model (results/model_0.9999.pt, the file the evaluation uses) is opened and checked:
   with the embedding the encoder must hold a 3 x 32 embedding table and take 232 inputs; without it, no table and
   200 inputs. Otherwise the script stops with an error.
5. A record (json) is written next to the model: arm, seed, arguments, checksums, node, library versions.
The output folder must not exist: nothing is ever overwritten.

Usage:  python gbm_check_train.py --arm emb|noemb --seed 0|1|2 --out <new run folder>
"""
import argparse
import hashlib
import json
import os
import platform
import random
import sys

GBM = '/scratch/ni2071/Diffusion/Squidiff_gbm'                                  # the code copy (read only)
DATA = '/scratch/ni2071/Diffusion/datasets_gbm_paper_200/gbm_train.h5ad'        # training cells of the June job
# sha256 (first 16 characters) of the code copy's files, from check_gbm_code.out of 1 Dec 2026
CODE = {'sample_squidiff.py': 'be167ee6fca6b497', 'train_squidiff.py': 'b5b93433668edb36',
        'Squidiff/MLPModel.py': '0e7ef10c840b0a27', 'Squidiff/__init__.py': 'e3b0c44298fc1c14',
        'Squidiff/diffusion.py': 'a692901d79797703', 'Squidiff/dist_util.py': 'a33a4f5e688a5485',
        'Squidiff/fp16_util.py': '31ce6b36be7a2a09', 'Squidiff/logger.py': '2974f48dd442dd12',
        'Squidiff/losses.py': '0b0f5a5532910fbc', 'Squidiff/nn.py': '09aac8395e414388',
        'Squidiff/resample.py': '13a06f67e655dc14', 'Squidiff/respace.py': 'cd618004756e0fb0',
        'Squidiff/script_util.py': '796b9c1f7c22f9c5', 'Squidiff/scrna_datasets.py': '3779e548274f2165',
        'Squidiff/train_util.py': '4941e9c12fdf95ff'}
# arguments printed by the June job 16377807 (line 5 of squidiff_200_16377807.out), without the two output folders
JUNE = {'output_dim': 200, 'num_layers': 3, 'gene_size': 200, 'num_channels': 128, 'dropout': 0.0,
        'class_cond': False, 'use_checkpoint': False, 'use_scale_shift_norm': True, 'use_fp16': False,
        'use_encoder': True, 'use_drug_structure': False, 'drug_dimension': 1024, 'comb_num': 1, 'n_cell_lines': 3,
        'cell_emb_dim': 32, 'learn_sigma': False, 'diffusion_steps': 1000, 'noise_schedule': 'linear',
        'timestep_respacing': '', 'use_kl': False, 'predict_xstart': False, 'rescale_timesteps': False,
        'rescale_learned_sigmas': False, 'data_path': DATA, 'control_data_path': '', 'schedule_sampler': 'uniform',
        'lr': 0.0001, 'weight_decay': 0.0, 'lr_anneal_steps': 100000.0, 'batch_size': 64, 'microbatch': -1,
        'ema_rate': '0.9999', 'log_interval': 5000.0, 'save_interval': 20000.0, 'fp16_scale_growth': 0.001,
        'use_ddim': True}
EXPECT = {'emb': (True, 232), 'noemb': (False, 200)}                            # embedding table?, encoder inputs


def sha256(path):
    m = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            m.update(chunk)
    return m.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, choices=['emb', 'noemb'])
    ap.add_argument('--seed', required=True, type=int, choices=[0, 1, 2])
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)                 # the script changes folder later: keep the path absolute
    if os.path.exists(a.out):
        sys.exit('FATAL: %s exists; nothing is overwritten' % a.out)

    # ---- 1. the code copy and the data are the ones that were inspected ----
    for rel, want in CODE.items():
        got = sha256(os.path.join(GBM, rel))[:16]
        if got != want:
            sys.exit('FATAL: %s changed since 1 Dec 2026 (sha256 %s, expected %s)' % (rel, got, want))
    print('[code] %d files of the code copy equal the inspected ones' % len(CODE))
    data_sha = sha256(DATA)
    print('[data] %s sha256 %s' % (DATA, data_sha))

    os.chdir(GBM)                                   # the June job ran from the code copy's folder
    sys.path.insert(0, GBM)
    import numpy as np
    import torch
    import train_squidiff as T                      # the code copy's own training script (not edited)

    # ---- 2. arguments: the June command line, parsed by the code copy itself ----
    sys.argv = ['train_squidiff.py', '--data_path', DATA, '--logger_path', os.path.join(a.out, 'logs'),
                '--resume_checkpoint', os.path.join(a.out, 'results'), '--gene_size', '200', '--output_dim', '200',
                '--batch_size', '64', '--lr', '0.0001', '--lr_anneal_steps', '100000', '--save_interval', '20000',
                '--log_interval', '5000', '--diffusion_steps', '1000']
    args = T.parse_args()
    same = {k: v for k, v in args.items() if k not in ('logger_path', 'resume_checkpoint')}
    if same != JUNE:
        diff = {k: (same.get(k), JUNE.get(k)) for k in set(same) | set(JUNE) if same.get(k) != JUNE.get(k)}
        sys.exit('FATAL: arguments differ from the June job: %s' % diff)
    print('[args] equal to the June job 16377807 (apart from the two output folders)')
    os.makedirs(os.path.join(a.out, 'logs'))        # folders are made only after every check has passed
    os.makedirs(os.path.join(a.out, 'results'))
    if a.arm == 'noemb':
        args['n_cell_lines'] = None                 # THE ONLY DIFFERENCE between the two arms
    print('[arm] %s: n_cell_lines = %s, cell_emb_dim = %s' % (a.arm, args['n_cell_lines'], args['cell_emb_dim']))

    # ---- 3. seeds, then the code copy's training ----
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    torch.cuda.manual_seed_all(a.seed)
    print('[seed] python, numpy and torch seeded with %d' % a.seed)
    print('**************training args*************')
    print(args)
    losses = T.run_training(args)
    T.plot_loss(losses, args)

    # ---- 4. the saved model has the architecture of its arm ----
    ckpt = os.path.join(a.out, 'results', 'model_0.9999.pt')
    sd = torch.load(ckpt, map_location='cpu')
    has_emb = 'encoder.cell_emb.weight' in sd
    n_in = int(sd['encoder.fc1.weight'].shape[1])
    emb_shape = list(sd['encoder.cell_emb.weight'].shape) if has_emb else None
    print('[model] embedding table: %s %s; encoder inputs: %d' % (has_emb, emb_shape or '', n_in))
    if (has_emb, n_in) != EXPECT[a.arm] or (has_emb and emb_shape != [3, 32]):
        sys.exit('FATAL: the saved model does not have the architecture of arm %s' % a.arm)

    # ---- 5. record ----
    rec = dict(arm=a.arm, seed=a.seed, n_cell_lines=args['n_cell_lines'], cell_emb_dim=args['cell_emb_dim'],
               args={k: v for k, v in args.items()}, code_sha256_16=CODE, data=DATA, data_sha256=data_sha,
               checkpoint=ckpt, checkpoint_sha256=sha256(ckpt), embedding_table=has_emb, encoder_inputs=n_in,
               node=platform.node(), torch=torch.__version__, numpy=np.__version__,
               gpu=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
               script_md5=hashlib.md5(open(os.path.abspath(__file__), 'rb').read()).hexdigest(),
               slurm_job=os.environ.get('SLURM_ARRAY_JOB_ID'), slurm_task=os.environ.get('SLURM_ARRAY_TASK_ID'))
    with open(os.path.join(a.out, 'train_record.json'), 'w') as f:
        json.dump(rec, f, indent=1)
    print('[done] %s trained; record written' % a.out)


if __name__ == '__main__':
    main()
