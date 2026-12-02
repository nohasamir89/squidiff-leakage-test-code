#!/usr/bin/env python
"""
gbm_sweep_seeds_eval.py  -  ONE glioblastoma model decoded with sampler seeds 0 to 9
                            (rule approved by Noha on 2 Dec 2026, her choice "B"). Evaluation only: no training.

PURPOSE
-------
The ten-seed follow-up (job 19632365) showed that a single sampler draw can mislead: the June 200-gene model gave a
low tumour-cell value for one seed of ten. The gene-panel sweep of the manuscript (Extended Data Fig. 2a,
Supplementary Table S5a-b) was decoded with ONE sampler seed (42), and the 2,000-gene model (Extended Data Fig. 2b,
Table S5c) with NO seed. This script repeats those two evaluations with sampler seeds 0 to 9, so that the manuscript
can report the mean and the range over ten draws instead of one draw.

LOGIC
-----
1. --label picks one of eleven models: n100 ... n1000 (the ten sweep models) or g2000 (the 2,000-gene model).
2. The existing evaluation script is NOT edited. Its text is read (md5 checked), a few lines are changed in memory,
   and the text is executed once per sampler seed:
     sweep models  (eval_gbm_sensitivity_v2.py):  the seed number in decode_mean (was 42); the file the script
                    writes its own result row to (a new file per seed, so gene_sensitivity_SEEDED_v2.csv is not
                    touched); two added lines that keep the reconstruction values and the per-compound values.
     2,000 genes   (eval_gbm_deltaz_v2.py):       a seed is set before every decoding (the script sets none); two
                    added lines that keep the reconstruction and the per-compound values.
   The cells are the same for every seed, because each script draws them with its own RandomState(0), which is
   created again at every execution. So the sampler draw is the only thing that differs between the runs of a model.
3. Sweep models are also decoded ONCE with seed 42. This is a control, not one of the ten: it must give the values
   already recorded in gene_sensitivity_SEEDED_v2.csv (compared by gbm_sweep_seeds_collect.py).
4. For a sweep model, the means over the five compounds are recomputed here from the kept per-compound values and
   must equal the row the script itself wrote (to the 4 decimals of that row); otherwise the run stops.
5. One record (json) per model and seed: <out>/records/eval_<label>_s<seed>.json. A record that exists is never
   overwritten: that seed is skipped, so an interrupted task can simply be submitted again.

Usage:  python gbm_sweep_seeds_eval.py --label n200 --out /scratch/ni2071/Diffusion/gbm_sweep_seeds
"""
import argparse
import csv
import gc
import hashlib
import json
import os
import platform
import sys
import time

D = '/scratch/ni2071/Diffusion'
SWEEP = D + '/gbm_squidiff_robustness_test'
SWEEP_EVAL = SWEEP + '/eval_gbm_sensitivity_v2.py'
SWEEP_EVAL_MD5 = '24b577f267171ea20061ee01f86143a0'    # the script that wrote gene_sensitivity_SEEDED_v2.csv
G2000_EVAL = D + '/gbm_run/eval_gbm_deltaz_v2.py'
G2000_EVAL_MD5 = '160cad4ba37c19b72ad675d9ae7b95df'    # md5 printed in the log of job 18927697 (the manuscript's values)
G2000_MODEL = D + '/gbm_run/results/model_0.9999.pt'
G2000_MODEL_MD5 = 'cad1435eb31bfc1ed14cd4d7984439f5'   # md5 printed in the log of job 18927697
SIZES = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
LABELS = ['n%d' % n for n in SIZES] + ['g2000']
SEEDS = list(range(10))                                # fixed by the rule: sampler seeds 0..9
CONTROL_SEED = 42                                      # the seed of the existing sweep record (control only)
TYPES = ['tumor', 'oligodendrocyte']
KEYS = ['A_r2_all', 'A_r2_deg', 'A_R_all', 'A_R_deg', 'B_r2_all', 'B_r2_deg', 'B_R_all', 'B_R_deg',
        'C_r2_all', 'C_r2_deg', 'C_R_all', 'C_R_deg']   # the twelve mean columns of the sweep script's row


def md5(path):
    m = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            m.update(chunk)
    return m.hexdigest()


def apply_changes(src, changes):
    """Replace each (old, new) pair in the script text; every 'old' must occur exactly once, otherwise the script
    on disk is not the one this file was written for and the run stops before anything is computed."""
    for old, new in changes:
        if src.count(old) != 1:
            sys.exit('FATAL: an anchor of the evaluation script was found %d times: %r' % (src.count(old), old[:70]))
        src = src.replace(old, new)
    return src


def sweep_source(src, seed, row_csv):
    """Text of eval_gbm_sensitivity_v2.py for one sampler seed (see LOGIC 2)."""
    return apply_changes(src, [
        # (1) the sampler seed: the only difference between the runs of one model
        ("    def decode_mean(z, seed=42):\n",
         "    def decode_mean(z, seed=%d):\n" % seed),
        # (2) the script's own result row goes to a new file, not to the manuscript's record
        ("RESULTS_CSV = os.path.join(OUT_ROOT, 'gene_sensitivity_SEEDED_v2.csv')\n",
         "RESULTS_CSV = %r\n" % row_csv),
        # (3) keep the vehicle reconstruction values and the mean length of the drug directions (full precision)
        ("    recon_ok = all((not np.isnan(v)) and v >= RECON_FLOOR for v in recon_R.values())\n",
         "    recon_ok = all((not np.isnan(v)) and v >= RECON_FLOOR for v in recon_R.values())\n"
         "    globals()['_SW_RECON'] = {k: float(v) for k, v in recon_R.items()}        # keep the values\n"
         "    globals()['_SW_DZ'] = float(dz_norm)\n"),
        # (4) keep the four scores of every (cell type, compound, protocol A/B/C)
        ("                acc[ct][f'{tag}_R_deg'].append(float(rd))\n",
         "                acc[ct][f'{tag}_R_deg'].append(float(rd))\n"
         "                globals().setdefault('_SW_PER', {}).setdefault(ct, {}).setdefault(d, {})[tag] = dict(\n"
         "                    r2_all=float(r2(true_mean, pred)), r2_deg=float(r2(true_mean[degs], pred[degs])),\n"
         "                    R_all=float(ra), R_deg=float(rd))                          # keep the values\n"),
    ])


def g2000_source(src, seed):
    """Text of eval_gbm_deltaz_v2.py for one sampler seed (same three changes as in the ten-seed follow-up)."""
    return apply_changes(src, [
        ("        out = []\n        for s in range(0, z.shape[0], 256):\n",
         "        torch.manual_seed(%d); torch.cuda.manual_seed_all(%d)   # fixed sampler seed\n"
         "        out = []\n        for s in range(0, z.shape[0], 256):\n" % (seed, seed)),
        ("        r,_ = pearsonr(pred_v, true_v)\n",
         "        r,_ = pearsonr(pred_v, true_v)\n"
         "        globals().setdefault('_G_RECON', {})[ct] = float(r)            # keep the value\n"),
        ("            results[ct].append(r)\n",
         "            results[ct].append(r)\n"
         "            globals().setdefault('_G_PER', {}).setdefault(ct, {})[d] = float(r)   # keep the value\n"),
    ])


def run_sweep(src0, n, model, seed, row_csv):
    """Execute the sweep script for one seed; return the part of the record that holds its results."""
    if os.path.exists(row_csv):                          # a row without a record: left by an interrupted task
        k = 1
        while os.path.exists('%s.incomplete%d' % (row_csv, k)):
            k += 1
        os.rename(row_csv, '%s.incomplete%d' % (row_csv, k))   # kept under another name, never deleted
    g = {'__name__': '__main__', '__file__': SWEEP_EVAL}
    argv = sys.argv
    sys.argv = [SWEEP_EVAL, '--n_hvg', str(n), '--data_dir', '%s/n%d' % (SWEEP, n), '--model', model]
    try:
        exec(compile(sweep_source(src0, seed, row_csv), SWEEP_EVAL + ' (sampler seed %d)' % seed, 'exec'), g)
    finally:
        sys.argv = argv
    recon, per, dz = g.get('_SW_RECON', {}), g.get('_SW_PER', {}), g.get('_SW_DZ')
    if sorted(recon) != sorted(TYPES) or any(len(per.get(ct, {})) != 5 for ct in TYPES):
        sys.exit('FATAL: the evaluation did not return both cell types and five compounds each')
    rows = {r['cell_type']: r for r in csv.DictReader(open(row_csv)) if int(r['n_hvg']) == n}
    if sorted(rows) != sorted(TYPES):
        sys.exit('FATAL: %s does not hold one row per cell type' % row_csv)
    mean = {}
    for ct in TYPES:
        mean[ct] = {}
        for key in KEYS:
            tag, what = key.split('_', 1)
            mean[ct][key] = sum(per[ct][d][tag][what] for d in per[ct]) / 5.0
            # LOGIC 4: the recomputed mean must be the number the script wrote itself (4 decimals in its row)
            if abs(mean[ct][key] - float(rows[ct][key])) > 6e-5 * max(1.0, abs(mean[ct][key])):
                sys.exit('FATAL: %s %s recomputed %.6f, the script wrote %s' % (ct, key, mean[ct][key], rows[ct][key]))
        if abs(recon[ct] - float(rows[ct]['recon_R_vehicle'])) > 6e-5:
            sys.exit('FATAL: reconstruction of %s kept %.6f, the script wrote %s' % (ct, recon[ct],
                                                                                  rows[ct]['recon_R_vehicle']))
        mean[ct]['BminusC_r2_deg'] = mean[ct]['B_r2_deg'] - mean[ct]['C_r2_deg']   # the script's margin columns
        mean[ct]['BminusC_R_deg'] = mean[ct]['B_R_deg'] - mean[ct]['C_R_deg']
    del g
    return dict(kind='sweep', n_genes=n, reconstruction=recon, recon_ok=int(rows['tumor']['recon_ok']),
                dz_norm=dz, frac_zero=rows['tumor']['frac_zero'], mean=mean, per_compound=per, script_rows=rows,
                eval_script=SWEEP_EVAL, eval_script_md5=SWEEP_EVAL_MD5)


def run_g2000(src0, seed):
    """Execute the 2,000-gene script for one seed; return the part of the record that holds its results."""
    g = {'__name__': '__main__', '__file__': G2000_EVAL}
    exec(compile(g2000_source(src0, seed), G2000_EVAL + ' (sampler seed %d)' % seed, 'exec'), g)
    recon, per = g.get('_G_RECON', {}), g.get('_G_PER', {})
    if sorted(recon) != sorted(TYPES) or any(len(per.get(ct, {})) != 5 for ct in TYPES):
        sys.exit('FATAL: the evaluation did not return both cell types and five compounds each')
    del g
    return dict(kind='g2000', n_genes=2000, reconstruction=recon,
                published_protocol_mean={ct: sum(per[ct].values()) / 5.0 for ct in TYPES},
                published_protocol_per_compound=per, eval_script=G2000_EVAL, eval_script_md5=G2000_EVAL_MD5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--label', required=True, choices=LABELS)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    sweep = a.label != 'g2000'
    script, want = (SWEEP_EVAL, SWEEP_EVAL_MD5) if sweep else (G2000_EVAL, G2000_EVAL_MD5)
    if md5(script) != want:
        sys.exit('FATAL: %s has md5 %s, expected %s' % (script, md5(script), want))
    n = int(a.label[1:])
    model = '%s/n%d/run/results/model_0.9999.pt' % (SWEEP, n) if sweep else G2000_MODEL
    model_md5 = md5(model)
    if not sweep and model_md5 != G2000_MODEL_MD5:
        sys.exit('FATAL: %s has md5 %s, the log of job 18927697 lists %s' % (model, model_md5, G2000_MODEL_MD5))
    model_date = time.strftime('%Y-%m-%d %H:%M', time.localtime(os.path.getmtime(model)))
    print('[model] %s  %s  md5 %s  dated %s' % (a.label, model, model_md5, model_date))
    for sub in ('records', 'rows'):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    src0 = open(script).read()
    import torch
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'
    seeds = ([CONTROL_SEED] if sweep else []) + SEEDS    # the control first: a wrong set-up shows at once
    for seed in seeds:
        out = os.path.join(a.out, 'records', 'eval_%s_s%d.json' % (a.label, seed))
        if os.path.exists(out):
            print('[skip] %s exists; left as it is' % out)
            continue
        t0 = time.time()
        if sweep:
            res = run_sweep(src0, n, model, seed, os.path.join(a.out, 'rows', 'row_%s_s%d.csv' % (a.label, seed)))
        else:
            res = run_g2000(src0, seed)
        rec = dict(label=a.label, sampler_seed=seed, control=bool(sweep and seed == CONTROL_SEED), model=model,
                   model_md5=model_md5, model_date=model_date, node=platform.node(), gpu=gpu,
                   torch=torch.__version__, script_md5=md5(os.path.abspath(__file__)),
                   slurm_job=os.environ.get('SLURM_ARRAY_JOB_ID'), slurm_task=os.environ.get('SLURM_ARRAY_TASK_ID'),
                   seconds=round(time.time() - t0, 1))
        rec.update(res)
        tmp = out + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(rec, f, indent=1)
        os.rename(tmp, out)                              # the record appears only when it is complete
        r = rec['reconstruction']
        if sweep:
            m = rec['mean']
            print('[seed %d] %s: reconstruction tumour %.4f oligodendrocyte %.4f | prediction (B, R all genes) '
                  'tumour %.4f oligodendrocyte %.4f | %.0f s' % (seed, a.label, r['tumor'], r['oligodendrocyte'],
                                                                 m['tumor']['B_R_all'],
                                                                 m['oligodendrocyte']['B_R_all'], rec['seconds']))
        else:
            m = rec['published_protocol_mean']
            print('[seed %d] %s: reconstruction tumour %.4f oligodendrocyte %.4f | published protocol tumour %.4f '
                  'oligodendrocyte %.4f | %.0f s' % (seed, a.label, r['tumor'], r['oligodendrocyte'], m['tumor'],
                                                     m['oligodendrocyte'], rec['seconds']))
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()                     # free the model of this seed before the next one
    print('[done] %s' % a.label)


if __name__ == '__main__':
    main()
