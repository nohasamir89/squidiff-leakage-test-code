#!/usr/bin/env python
"""
gbm_check_eval.py  -  evaluates ONE model of the glioblastoma check run "C" (rule approved by Noha on 1 Dec 2026).

PURPOSE
-------
Score a model exactly as the manuscript's 200-gene reproduction was scored (eval_gbm_deltaz_200_v2.py, job
18927698: vehicle reconstruction per cell type; correlation under the published protocol per cell type, mean over
the five held-out compounds), with one addition fixed by the rule: a fixed sampler seed, so that the six new models
and the June model are decoded with the same noise and differ only through their weights.

LOGIC
-----
1. The evaluation script is NOT edited and not copied by hand: its text is read (md5 checked against the copy that
   produced the manuscript's numbers) and executed with five in-memory changes, each of which must match exactly once:
   a. the path of the model;
   b. n_cell_lines (3 with the embedding, None without; the encoder then ignores the cell-type index);
   c. the sampler seed: torch is seeded before every decoding, as the gene-panel sweep does
      (eval_gbm_sensitivity_v2.py, decode_mean(z, seed=42));
   d. the reconstruction correlation of each cell type is also kept in a variable (the script only prints 3 digits);
   e. the correlation of each (cell type, compound) is also kept in a variable.
   The cell draws of the script (RandomState(0), at most 300 cells per group) are unchanged.
2. The record (json) holds the four reported numbers, the per-compound values, the model's checksum and the seeds.
The output file must not exist: nothing is overwritten.

Usage:  python gbm_check_eval.py --model <model_0.9999.pt> --arm emb|noemb --label <name> --out <new json file>
"""
import argparse
import hashlib
import json
import os
import platform
import sys

EVAL = '/scratch/ni2071/Diffusion/gbm_run_200/eval_gbm_deltaz_200_v2.py'
EVAL_MD5 = 'f2917bd43e29f88c3faa7b40e2fe9840'          # printed by job 18927698, which gave 0.844 / 0.930
SAMPLER_SEED = 42                                       # the seed of the gene-panel sweep


def md5(path):
    m = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            m.update(chunk)
    return m.hexdigest()


def patched_source(src, model, n_cell_lines):
    """The evaluation script's text with the five in-memory changes (see LOGIC). Each anchor must occur once."""
    changes = [
        ("MODEL_PATH = '/scratch/ni2071/Diffusion/gbm_run_200/results/model_0.9999.pt'\n",
         "MODEL_PATH = %r\n" % model),
        ("GENE_SIZE, N_CL, EMB = 200, 3, 32\n",
         "GENE_SIZE, N_CL, EMB = 200, %r, 32\n" % (n_cell_lines,)),
        ("        out = []\n        for s in range(0, z.shape[0], 256):\n",
         "        torch.manual_seed(%d); torch.cuda.manual_seed_all(%d)   # check run: fixed sampler seed\n"
         "        out = []\n        for s in range(0, z.shape[0], 256):\n" % (SAMPLER_SEED, SAMPLER_SEED)),
        ("        r,_ = pearsonr(pred_v, true_v)\n",
         "        r,_ = pearsonr(pred_v, true_v)\n"
         "        globals().setdefault('_CHECK_RECON', {})[ct] = float(r)        # check run: keep the value\n"),
        ("            results[ct].append(r)\n",
         "            results[ct].append(r)\n"
         "            globals().setdefault('_CHECK_PER', {}).setdefault(ct, {})[d] = float(r)   # check run\n"),
    ]
    for old, new in changes:
        if src.count(old) != 1:
            sys.exit('FATAL: an anchor of the evaluation script was found %d times: %r' % (src.count(old), old[:60]))
        src = src.replace(old, new)
    return src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--arm', required=True, choices=['emb', 'noemb'])
    ap.add_argument('--label', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)                 # the script changes folder later: keep the path absolute
    if os.path.exists(a.out):
        sys.exit('FATAL: %s exists; nothing is overwritten' % a.out)
    a.model = os.path.abspath(a.model)
    if md5(EVAL) != EVAL_MD5:
        sys.exit('FATAL: %s is not the script that produced the manuscript numbers' % EVAL)
    model_md5 = md5(a.model)
    print('[model] %s md5 %s  [arm] %s  [sampler seed] %d' % (a.model, model_md5, a.arm, SAMPLER_SEED))
    src = patched_source(open(EVAL).read(), a.model, 3 if a.arm == 'emb' else None)
    g = {'__name__': '__main__', '__file__': EVAL}
    exec(compile(src, EVAL + ' (with the five check-run changes)', 'exec'), g)   # runs the script's main()
    recon, per = g.get('_CHECK_RECON', {}), g.get('_CHECK_PER', {})
    cts = ['tumor', 'oligodendrocyte']
    if sorted(recon) != sorted(cts) or any(len(per.get(ct, {})) != 5 for ct in cts):
        sys.exit('FATAL: the evaluation did not return both cell types and five compounds each')
    mean = {ct: sum(per[ct].values()) / 5.0 for ct in cts}
    import torch
    rec = dict(label=a.label, arm=a.arm, model=a.model, model_md5=model_md5, sampler_seed=SAMPLER_SEED,
               eval_script=EVAL, eval_script_md5=EVAL_MD5, reconstruction=recon, published_protocol_mean=mean,
               published_protocol_per_compound=per, node=platform.node(), torch=torch.__version__,
               script_md5=md5(os.path.abspath(__file__)), slurm_job=os.environ.get('SLURM_ARRAY_JOB_ID'),
               slurm_task=os.environ.get('SLURM_ARRAY_TASK_ID'))
    with open(a.out, 'w') as f:
        json.dump(rec, f, indent=1)
    print('[check] %s: reconstruction tumour %.4f oligodendrocyte %.4f | published protocol tumour %.4f '
          'oligodendrocyte %.4f' % (a.label, recon['tumor'], recon['oligodendrocyte'], mean['tumor'],
                                    mean['oligodendrocyte']))


if __name__ == '__main__':
    main()
