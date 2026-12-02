#!/usr/bin/env python3
"""
make_edfig2_values.py  -  the values drawn in Extended Data Fig. 2 (glioblastoma), from the ten-seed records.

PURPOSE
-------
Extended Data Fig. 2 showed one sampler draw per model (panel a: seed 42; panel b: no seed). By Noha's decisions of
2 Dec 2026 it shows the mean over sampler seeds 0 to 9 with the lowest and highest draw. This script only gathers
those values from the record files into two small tables that the two R scripts draw. No number is typed in.

LOGIC
-----
1. Inputs, each checked by md5 before use:
     gbm_sweep_seeds_table.csv         job 19632744: sweep models n100..n1000 and the 2,000-gene model, per seed
     gbm_sweep_seeds_per_compound.csv  job 19632744: prediction per compound and seed
     gbm_sweep_seeds_summary.json      job 19632744: reconstruction check per size (pass / fail / mixed)
     seeds/eval_june_model_s<0..9>.json job 19632365: the 200-gene model of the reproduction, per seed
2. Panel a (edfig2a_values.csv): per panel size and cell type, vehicle reconstruction and the margin over the
   vehicle mean on the 50 most responsive genes: mean, min, max over seeds 0-9; and the check status of the size.
   Seed 42 (the control) is left out.
3. Panel b (edfig2b_values.csv): per model (200 genes = the reproduction model; 2,000 genes), cell type and compound,
   the published-protocol correlation: mean, min, max over seeds 0-9; and vehicle reconstruction the same way.
4. Prints the means over compounds, for checking against the text.
Usage: python3 make_edfig2_values.py <folder with the sweep files> <folder with the 70 seed records> <output folder>
"""
import csv, glob, hashlib, json, os, sys

SWEEP, SEEDS, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
MD5 = {'gbm_sweep_seeds_table.csv': 'd2fa2cb93bc063861dd3a747e153aa03',
       'gbm_sweep_seeds_per_compound.csv': '42438f2a7dc167433297474dfe90599b',
       'gbm_sweep_seeds_summary.json': 'a60b62712792b54c68ab559962895300'}
JUNE_MODEL_MD5 = 'f7695c845ddc3ea883980c00026f1102'       # the model file behind the reproduction (job 16377807)
NAME = {'tumor': 'Tumour cells', 'tumour': 'Tumour cells', 'oligodendrocyte': 'Oligodendrocytes'}
COMPOUNDS = ['panobinostat', 'RO4929097', 'tazemetostat', 'ispinesib', 'ANA-12']   # order of the evaluation scripts


def md5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()


def stats(x):
    assert len(x) == 10, 'ten sampler seeds expected, got %d' % len(x)
    return ['%.6f' % (sum(x) / 10.0), '%.6f' % min(x), '%.6f' % max(x)]


for f, want in MD5.items():
    if md5(os.path.join(SWEEP, f)) != want:
        sys.exit('FATAL: %s is not the file of job 19632744' % f)
table = [r for r in csv.DictReader(open(os.path.join(SWEEP, 'gbm_sweep_seeds_table.csv'))) if r['control'] == '0']
per = [r for r in csv.DictReader(open(os.path.join(SWEEP, 'gbm_sweep_seeds_per_compound.csv'))) if r['control'] == '0']
status = {m: v['reconstruction_check'] for m, v in json.load(open(os.path.join(SWEEP, 'gbm_sweep_seeds_summary.json')))['models'].items()}

# ---- panel a ----
rows_a = []
for n in range(100, 1100, 100):
    for ct in ('tumour', 'oligodendrocyte'):
        sel = [r for r in table if r['model'] == 'n%d' % n and r['cell_type'] == ct]
        for q, col in (('reconstruction', 'reconstruction'), ('margin', 'BminusC_R_deg')):
            rows_a.append([n, NAME[ct], q] + stats([float(r[col]) for r in sel]) + [status['n%d' % n]])
with open(os.path.join(OUT, 'edfig2a_values.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['n_genes', 'cell_type', 'quantity', 'mean', 'min', 'max', 'check']); w.writerows(rows_a)

# ---- panel b ----
june = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(SEEDS, 'eval_june_model_s*.json')))]
assert sorted(j['sampler_seed'] for j in june) == list(range(10)) and all(j['model_md5'] == JUNE_MODEL_MD5 for j in june)
rows_b = []
for ct in ('tumor', 'oligodendrocyte'):
    for d in COMPOUNDS:
        rows_b.append(['Prediction of held-out compounds', 200, NAME[ct], d]
                      + stats([j['published_protocol_per_compound'][ct][d] for j in june]))
    rows_b.append(['Vehicle reconstruction', 200, NAME[ct], 'vehicle reconstruction']
                  + stats([j['reconstruction'][ct] for j in june]))
for ct in ('tumour', 'oligodendrocyte'):
    for d in COMPOUNDS:
        rows_b.append(['Prediction of held-out compounds', 2000, NAME[ct], d] + stats(
            [float(r['prediction_R_all_genes']) for r in per
             if r['model'] == 'g2000' and r['cell_type'] == ct and r['compound'] == d]))
    rows_b.append(['Vehicle reconstruction', 2000, NAME[ct], 'vehicle reconstruction'] + stats(
        [float(r['reconstruction']) for r in table if r['model'] == 'g2000' and r['cell_type'] == ct]))
with open(os.path.join(OUT, 'edfig2b_values.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['panel', 'n_genes', 'cell_type', 'compound', 'mean', 'min', 'max']); w.writerows(rows_b)

# ---- for checking against the text ----
for n in (200, 2000):
    for ct in ('Tumour cells', 'Oligodendrocytes'):
        v = [float(r[4]) for r in rows_b if r[1] == n and r[2] == ct and r[0].startswith('Prediction')]
        rec = [r for r in rows_b if r[1] == n and r[2] == ct and r[0].startswith('Vehicle')][0]
        print('%5d genes  %-17s prediction, mean over compounds %.4f | reconstruction %s [%s, %s]'
              % (n, ct, sum(v) / 5.0, rec[4][:6], rec[5][:6], rec[6][:6]))
print('check status:', ', '.join('%s %s' % (k[1:], v) for k, v in status.items() if k != 'g2000'))
print('written: edfig2a_values.csv (%d rows), edfig2b_values.csv (%d rows)' % (len(rows_a), len(rows_b)))
