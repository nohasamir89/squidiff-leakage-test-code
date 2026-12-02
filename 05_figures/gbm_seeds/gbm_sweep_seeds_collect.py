#!/usr/bin/env python3
"""
gbm_sweep_seeds_collect.py  -  collects the records of the ten-seed decoding of the glioblastoma sweep models and
                               of the 2,000-gene model and applies the reading rule (approved by Noha, 2 Dec 2026).
                               Standard library only: a login node is fine. Nothing existing is overwritten.

PURPOSE
-------
Numbers for Extended Data Fig. 2a-b and Supplementary Table S5a-c: for each model, cell type and quantity, the
mean, lowest and highest value over the sampler seeds 0 to 9, in place of the single-seed (sweep) and unseeded
(2,000 genes) values.

LOGIC
-----
1. Read records/eval_<label>_s<seed>.json: seeds 0..9 for the eleven models, plus seed 42 for the ten sweep models.
   All 120 must be present; all records of one model must carry the same model checksum and evaluation script.
2. CONTROL (read first): the seed-42 record of each sweep model is compared with the row of the same size in
   gene_sensitivity_SEEDED_v2.csv (the record behind the manuscript). "reproduced" = every compared column within
   0.001. If a model is not reproduced, the summary says so on its first line and its numbers must not be used
   until the reason is known.
3. Reading rule, fixed before the run:
   a. per model, cell type and quantity: mean, minimum, maximum, range (maximum - minimum) over seeds 0..9;
   b. "sensitive to the sampler draw" if the range is above 0.02 (the threshold of the earlier follow-up);
   c. reconstruction check: a seed passes if both cell types reach the script's floor of 0.70 (this is the
      script's own recon_ok). A size is "pass" if all ten seeds pass, "fail" if none passes, otherwise "mixed".
4. Writes into the output folder: gbm_sweep_seeds_table.csv (one row per model, seed and cell type),
   gbm_sweep_seeds_summary.csv (one row per model, cell type and quantity), gbm_sweep_seeds_control.csv,
   gbm_sweep_seeds_per_compound.csv (prediction, per compound and seed) and gbm_sweep_seeds_summary.json; prints
   the summary.

Usage:  python3 gbm_sweep_seeds_collect.py [output folder] [sweep record csv]
"""
import csv
import json
import os
import sys

OUT = sys.argv[1] if len(sys.argv) > 1 else '/scratch/ni2071/Diffusion/gbm_sweep_seeds'
REF = sys.argv[2] if len(sys.argv) > 2 else \
    '/scratch/ni2071/Diffusion/gbm_squidiff_robustness_test/gene_sensitivity_SEEDED_v2.csv'
SIZES = [100, 200, 300, 400, 500, 600, 700, 800, 900, 1000]
SWEEP = ['n%d' % n for n in SIZES]
LABELS = SWEEP + ['g2000']
SEEDS = list(range(10))
TYPES = ['tumor', 'oligodendrocyte']
NAME = {'tumor': 'tumour', 'oligodendrocyte': 'oligodendrocyte'}
KEYS = ['A_r2_all', 'A_r2_deg', 'A_R_all', 'A_R_deg', 'B_r2_all', 'B_r2_deg', 'B_R_all', 'B_R_deg',
        'C_r2_all', 'C_r2_deg', 'C_R_all', 'C_R_deg', 'BminusC_r2_deg', 'BminusC_R_deg']
THRESHOLD = 0.02      # rule 3b
FLOOR = 0.70          # rule 3c: RECON_FLOOR of eval_gbm_sensitivity_v2.py
TOL = 0.001           # rule 2: control


def values(rec, ct):
    """All quantities of one record for one cell type, as {name: number}. For the 2,000-gene model the published
    protocol IS prediction B scored by R on all genes, so it is stored under the same name (B_R_all)."""
    v = {'reconstruction': rec['reconstruction'][ct]}
    if rec['kind'] == 'sweep':
        v.update(rec['mean'][ct])
    else:
        v['B_R_all'] = rec['published_protocol_mean'][ct]
    return v


def seed_ok(rec):
    """Rule 3c for one seed: both cell types at or above the floor."""
    return all(rec['reconstruction'][ct] >= FLOOR for ct in TYPES)


def main():
    names = ['gbm_sweep_seeds_table.csv', 'gbm_sweep_seeds_summary.csv', 'gbm_sweep_seeds_control.csv',
             'gbm_sweep_seeds_per_compound.csv', 'gbm_sweep_seeds_summary.json']
    outs = [os.path.join(OUT, f) for f in names]
    for p in outs:
        if os.path.exists(p):
            sys.exit('FATAL: %s exists; nothing is overwritten' % p)
    # ---- 1. read ---------------------------------------------------------------------------------------------
    rec = {}
    for lab in LABELS:
        for s in SEEDS + ([42] if lab != 'g2000' else []):
            p = os.path.join(OUT, 'records', 'eval_%s_s%d.json' % (lab, s))
            if not os.path.isfile(p):
                sys.exit('FATAL: missing %s (has every task finished?)' % p)
            r = json.load(open(p))
            if r['sampler_seed'] != s or r['label'] != lab or r['control'] != (s == 42):
                sys.exit('FATAL: %s does not fit its name' % p)
            rec[(lab, s)] = r
        one = [rec[k] for k in rec if k[0] == lab]
        if len({(r['model_md5'], r['eval_script_md5']) for r in one}) != 1:
            sys.exit('FATAL: the records of %s do not share one model and one evaluation script' % lab)
        if lab != 'g2000' and any(seed_ok(r) != bool(r['recon_ok']) for r in one):
            sys.exit('FATAL: %s: the reconstruction flag of the script and rule 3c disagree' % lab)
    print('records read: %d' % len(rec))
    # ---- 2. control: seed 42 against the manuscript's record ------------------------------------------------
    ref = {(int(r['n_hvg']), r['cell_type']): r for r in csv.DictReader(open(REF))}
    control, not_reproduced = [], []
    for lab, n in zip(SWEEP, SIZES):
        worst, worst_col = 0.0, ''
        for ct in TYPES:
            v = values(rec[(lab, 42)], ct)
            for col, key in [('recon_R_vehicle', 'reconstruction')] + [(k, k) for k in KEYS if k.endswith('_R_all')
                                                                      or k.endswith('_R_deg')]:
                d = abs(v[key] - float(ref[(n, ct)][col]))
                if d > worst:
                    worst, worst_col = d, '%s %s' % (NAME[ct], col)
        ok = worst <= TOL
        control.append([lab, '%.6f' % worst, worst_col, 'reproduced' if ok else 'NOT reproduced',
                        rec[(lab, 42)]['model_md5'], rec[(lab, 42)]['model_date'], rec[(lab, 42)]['node']])
        if not ok:
            not_reproduced.append(lab)
    # ---- 3. summary -------------------------------------------------------------------------------------------
    table, summary, js = [], [], {}
    for lab in LABELS:
        n_pass = sum(seed_ok(rec[(lab, s)]) for s in SEEDS)
        status = 'pass' if n_pass == 10 else 'fail' if n_pass == 0 else 'mixed'
        js[lab] = {'reconstruction_check': status, 'seeds_passing': n_pass,
                   'model_md5': rec[(lab, 0)]['model_md5'], 'model_date': rec[(lab, 0)]['model_date']}
        for ct in TYPES:
            for s in ([42] if lab != 'g2000' else []) + SEEDS:
                r = rec[(lab, s)]
                v = values(r, ct)
                table.append([lab, r['n_genes'], s, int(r['control']), NAME[ct], int(seed_ok(r))]
                             + ['%.6f' % v[k] if k in v else '' for k in ['reconstruction'] + KEYS]
                             + [r['model_md5'], r['node']])
            for q in ['reconstruction'] + KEYS:
                x = [values(rec[(lab, s)], ct).get(q) for s in SEEDS]
                if x[0] is None:
                    continue
                mean, lo, hi = sum(x) / 10.0, min(x), max(x)
                sens = (hi - lo) > THRESHOLD
                summary.append([lab, rec[(lab, 0)]['n_genes'], NAME[ct], q, '%.6f' % mean, '%.6f' % lo, '%.6f' % hi,
                                '%.6f' % (hi - lo), x.index(lo), x.index(hi), 'sensitive' if sens else 'not sensitive',
                                status])
                js[lab].setdefault(NAME[ct], {})[q] = dict(mean=mean, min=lo, max=hi, range=hi - lo,
                                                           seed_of_min=x.index(lo), seed_of_max=x.index(hi),
                                                           sensitive=sens)
    per = []
    for (lab, s), r in sorted(rec.items(), key=lambda kv: (LABELS.index(kv[0][0]), kv[0][1])):
        for ct in TYPES:
            if r['kind'] == 'sweep':
                for d, tags in r['per_compound'][ct].items():
                    per.append([lab, s, int(r['control']), NAME[ct], d, '%.6f' % tags['B']['R_all'],
                                '%.6f' % tags['C']['R_all']])
            else:
                for d, x in r['published_protocol_per_compound'][ct].items():
                    per.append([lab, s, 0, NAME[ct], d, '%.6f' % x, ''])
    # ---- 4. write ---------------------------------------------------------------------------------------------
    heads = [['model', 'n_genes', 'sampler_seed', 'control', 'cell_type', 'seed_passes_reconstruction_check',
              'reconstruction'] + KEYS + ['model_md5', 'node'],
             ['model', 'n_genes', 'cell_type', 'quantity', 'mean', 'min', 'max', 'range', 'seed_of_min',
              'seed_of_max', 'sampler_draw', 'reconstruction_check_of_size'],
             ['model', 'largest_difference_to_record', 'where', 'verdict', 'model_md5', 'model_date', 'node'],
             ['model', 'sampler_seed', 'control', 'cell_type', 'compound', 'prediction_R_all_genes',
              'vehicle_mean_R_all_genes']]
    for p, head, rows in zip(outs[:4], heads, [table, summary, control, per]):
        with open(p, 'w', newline='') as f:
            w = csv.writer(f)
            w.writerow(head)
            w.writerows(rows)
    with open(outs[4], 'w') as f:
        json.dump(dict(rule=dict(seeds=SEEDS, threshold=THRESHOLD, floor=FLOOR, control_tolerance=TOL),
                       control_not_reproduced=not_reproduced, models=js), f, indent=1)
    # ---- print ------------------------------------------------------------------------------------------------
    print('CONTROL (seed 42 against gene_sensitivity_SEEDED_v2.csv, tolerance %.3f): %s' % (
        TOL, 'all ten sweep models reproduced' if not not_reproduced else
        'NOT REPRODUCED: %s  -> do not use these numbers before the reason is known' % ', '.join(not_reproduced)))
    for c in control:
        print('  %-6s largest difference %s (%s)  %s  model dated %s' % (c[0], c[1], c[2], c[3], c[5]))
    print('')
    print('TEN SAMPLER SEEDS: mean [lowest, highest]; * = range above %.2f (sensitive to the sampler draw)' % THRESHOLD)
    print('%-6s %-6s | %-34s | %-34s | %-34s' % ('model', 'check', 'reconstruction', 'prediction B (R, all genes)',
                                                 'B minus vehicle mean (R, top 50)'))
    for lab in LABELS:
        for ct in TYPES:
            cells = []
            for q in ('reconstruction', 'B_R_all', 'BminusC_R_deg'):
                e = js[lab][NAME[ct]].get(q)
                cells.append('%-34s' % ('' if e is None else '%-4s %.3f [%.3f, %.3f]%s' % (
                    NAME[ct][:4], e['mean'], e['min'], e['max'], ' *' if e['sensitive'] else '')))
            print('%-6s %-6s | %s | %s | %s' % (lab, js[lab]['reconstruction_check'], cells[0], cells[1], cells[2]))
    print('')
    for p in outs:
        print('written: %s' % p)


if __name__ == '__main__':
    main()
