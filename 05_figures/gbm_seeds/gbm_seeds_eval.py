#!/usr/bin/env python
"""
gbm_seeds_eval.py  -  follow-up to the glioblastoma check run: ONE model decoded with ten sampler seeds
                      (rule approved by Noha on 2 Dec 2026; she chose in advance to report the seeded values).

PURPOSE
-------
The check run (job 19628311) showed that the June model of the manuscript gives different tumour-cell values with a
fixed sampler seed (42) than in its unseeded evaluation. This script measures, for one model, how much the four
reported numbers change with the sampler's random draw: it repeats the evaluation of the check run with sampler
seeds 0 to 9. No training. Nothing of the manuscript or of the earlier runs is changed.

LOGIC
-----
1. The model file must have the md5 listed for its label in the table of the check run (gbm_check_table.csv).
2. For each sampler seed, the text of the evaluation script eval_gbm_deltaz_200_v2.py (md5 checked) is executed with
   the same five in-memory changes as in gbm_check_eval.py; the only difference between the ten runs is the seed
   number that is set before every decoding. The cell draws of the script (RandomState(0)) are the same in all runs.
3. One record (json) per seed is written to <out>/eval_<label>_s<seed>.json with the four numbers and the
   per-compound values. A record that already exists is left as it is and that seed is skipped, so a task that was
   interrupted can be started again without overwriting anything.

Usage:  python gbm_seeds_eval.py --label <name of the model in the check table> --out <folder>
"""
import argparse
import gc
import hashlib
import json
import os
import platform
import sys

CHK = '/scratch/ni2071/Diffusion/gbm_check_embedding'
EVAL = '/scratch/ni2071/Diffusion/gbm_run_200/eval_gbm_deltaz_200_v2.py'
EVAL_MD5 = 'f2917bd43e29f88c3faa7b40e2fe9840'          # the script that produced the manuscript's numbers
SEEDS = list(range(10))                                # fixed by the rule: sampler seeds 0..9
# label -> (model file, arm, md5 of the model file in gbm_check_table.csv of job 19628311)
MODELS = {
    'emb_seed0': (CHK + '/run_emb_seed0/results/model_0.9999.pt', 'emb', 'f75ba0e562f0cfea5dd3821dda9ed226'),
    'emb_seed1': (CHK + '/run_emb_seed1/results/model_0.9999.pt', 'emb', '97ab2136bd3f6365646f9ecb094475e1'),
    'emb_seed2': (CHK + '/run_emb_seed2/results/model_0.9999.pt', 'emb', '5a41b3a075d993a71cb0dc96ef45b8ba'),
    'noemb_seed0': (CHK + '/run_noemb_seed0/results/model_0.9999.pt', 'noemb', 'e19797d0541293f41adc10913851ca97'),
    'noemb_seed1': (CHK + '/run_noemb_seed1/results/model_0.9999.pt', 'noemb', '30ee6c95fb9633332986ec0d0738e286'),
    'noemb_seed2': (CHK + '/run_noemb_seed2/results/model_0.9999.pt', 'noemb', '662969cad2d0881ddece9e01a5f224f9'),
    'june_model': ('/scratch/ni2071/Diffusion/gbm_run_200/results/model_0.9999.pt', 'emb',
                   'f7695c845ddc3ea883980c00026f1102'),
}


def md5(path):
    m = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            m.update(chunk)
    return m.hexdigest()


def patched_source(src, model, n_cell_lines, seed):
    """The evaluation script's text with the five in-memory changes of the check run (each anchor must occur once);
    the sampler seed is the only thing that differs between the ten runs of a model."""
    changes = [
        ("MODEL_PATH = '/scratch/ni2071/Diffusion/gbm_run_200/results/model_0.9999.pt'\n",
         "MODEL_PATH = %r\n" % model),
        ("GENE_SIZE, N_CL, EMB = 200, 3, 32\n",
         "GENE_SIZE, N_CL, EMB = 200, %r, 32\n" % (n_cell_lines,)),
        ("        out = []\n        for s in range(0, z.shape[0], 256):\n",
         "        torch.manual_seed(%d); torch.cuda.manual_seed_all(%d)   # follow-up: fixed sampler seed\n"
         "        out = []\n        for s in range(0, z.shape[0], 256):\n" % (seed, seed)),
        ("        r,_ = pearsonr(pred_v, true_v)\n",
         "        r,_ = pearsonr(pred_v, true_v)\n"
         "        globals().setdefault('_CHECK_RECON', {})[ct] = float(r)        # keep the value\n"),
        ("            results[ct].append(r)\n",
         "            results[ct].append(r)\n"
         "            globals().setdefault('_CHECK_PER', {}).setdefault(ct, {})[d] = float(r)   # keep the value\n"),
    ]
    for old, new in changes:
        if src.count(old) != 1:
            sys.exit('FATAL: an anchor of the evaluation script was found %d times: %r' % (src.count(old), old[:60]))
        src = src.replace(old, new)
    return src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--label', required=True, choices=sorted(MODELS))
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    model, arm, want = MODELS[a.label]
    if md5(EVAL) != EVAL_MD5:
        sys.exit('FATAL: %s is not the script that produced the manuscript numbers' % EVAL)
    got = md5(model)
    if got != want:
        sys.exit('FATAL: %s has md5 %s, the check table lists %s' % (model, got, want))
    print('[model] %s (%s) md5 equal to the check table' % (a.label, model))
    os.makedirs(a.out, exist_ok=True)
    src0 = open(EVAL).read()
    cts = ['tumor', 'oligodendrocyte']
    import torch
    for seed in SEEDS:
        out = os.path.join(a.out, 'eval_%s_s%d.json' % (a.label, seed))
        if os.path.exists(out):
            print('[skip] %s exists; left as it is' % out)
            continue
        g = {'__name__': '__main__', '__file__': EVAL}
        exec(compile(patched_source(src0, model, 3 if arm == 'emb' else None, seed),
                     EVAL + ' (follow-up, sampler seed %d)' % seed, 'exec'), g)      # runs the script's main()
        recon, per = g.get('_CHECK_RECON', {}), g.get('_CHECK_PER', {})
        if sorted(recon) != sorted(cts) or any(len(per.get(ct, {})) != 5 for ct in cts):
            sys.exit('FATAL: the evaluation did not return both cell types and five compounds each')
        mean = {ct: sum(per[ct].values()) / 5.0 for ct in cts}
        rec = dict(label=a.label, arm=arm, model=model, model_md5=got, sampler_seed=seed, eval_script=EVAL,
                   eval_script_md5=EVAL_MD5, reconstruction=recon, published_protocol_mean=mean,
                   published_protocol_per_compound=per, node=platform.node(), torch=torch.__version__,
                   script_md5=md5(os.path.abspath(__file__)), slurm_job=os.environ.get('SLURM_ARRAY_JOB_ID'),
                   slurm_task=os.environ.get('SLURM_ARRAY_TASK_ID'))
        tmp = out + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(rec, f, indent=1)
        os.rename(tmp, out)                              # the record appears only when it is complete
        print('[seed %d] %s: reconstruction tumour %.4f oligodendrocyte %.4f | published protocol tumour %.4f '
              'oligodendrocyte %.4f' % (seed, a.label, recon['tumor'], recon['oligodendrocyte'], mean['tumor'],
                                        mean['oligodendrocyte']))
        del g
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()                     # free the model of this seed before the next one
    print('[done] %s' % a.label)


if __name__ == '__main__':
    main()
