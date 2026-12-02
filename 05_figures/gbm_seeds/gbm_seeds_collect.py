#!/usr/bin/env python3
"""
gbm_seeds_collect.py  -  collects the 70 records of the sampler-seed follow-up and applies the reading rule
                         (approved by Noha on 2 Dec 2026). Standard library only: a login node is fine.

PURPOSE
-------
Tables for Supplementary Note 7 and the numbers that, by her choice made BEFORE the run, replace the unseeded
values of the manuscript: for each model and each of the four numbers, the mean, lowest and highest value over the
sampler seeds 0 to 9.

LOGIC
-----
1. Read seeds/eval_<label>_s<seed>.json for the seven models and seeds 0..9; all 70 must be present, be scored with
   the same evaluation script, and carry the model checksum of the check table.
2. Per model and quantity: mean, minimum, maximum, range (maximum - minimum) over the ten seeds.
3. Reading rule, fixed before the run:
   a. a quantity is "sensitive to the sampler draw" for a model if its range over the ten seeds exceeds 0.02
      (about twice the largest spread between training runs in the check run, 0.011);
   b. the embedding question is read again on the ten-seed means: "the embedding changes the result" only if the
      three means of one arm all lie above or all below the three means of the other arm.
4. The seed-42 values of the check run are printed beside the result for comparison; they are not part of the ten.
5. Writes gbm_seeds_table.csv (70 rows), gbm_seeds_summary.csv (one row per model and quantity) and
   gbm_seeds_summary.json into the check folder, and prints the summary. Existing output files are not overwritten.
"""
import csv
import json
import os
import sys

CHK = sys.argv[1] if len(sys.argv) > 1 else '/scratch/ni2071/Diffusion/gbm_check_embedding'
SEEDS = list(range(10))
LABELS = ['%s_seed%d' % (a, s) for a in ('emb', 'noemb') for s in (0, 1, 2)] + ['june_model']
Q = [('reconstruction', 'tumor', 'reconstruction_tumour'),
     ('reconstruction', 'oligodendrocyte', 'reconstruction_oligodendrocyte'),
     ('published_protocol_mean', 'tumor', 'published_protocol_tumour'),
     ('published_protocol_mean', 'oligodendrocyte', 'published_protocol_oligodendrocyte')]
THRESHOLD = 0.02


def main():
    outs = [os.path.join(CHK, f) for f in ('gbm_seeds_table.csv', 'gbm_seeds_summary.csv', 'gbm_seeds_summary.json')]
    for p in outs:
        if os.path.exists(p):
            sys.exit('FATAL: %s exists; nothing is overwritten' % p)
    check = {r['model']: r for r in csv.DictReader(open(os.path.join(CHK, 'gbm_check_table.csv')))}
    rec = {}
    for lab in LABELS:
        for s in SEEDS:
            p = os.path.join(CHK, 'seeds', 'eval_%s_s%d.json' % (lab, s))
            if not os.path.isfile(p):
                sys.exit('FATAL: missing %s (has every task finished?)' % p)
            r = json.load(open(p))
            if r['sampler_seed'] != s or r['label'] != lab or r['model_md5'] != check[lab]['model_md5']:
                sys.exit('FATAL: %s does not fit its name or the check table' % p)
            rec[(lab, s)] = r
    if len({r['eval_script_md5'] for r in rec.values()}) != 1:
        sys.exit('FATAL: the records were not scored with the same evaluation script')
    with open(outs[0], 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model', 'arm', 'sampler_seed'] + [q[2] for q in Q] + ['model_md5', 'node'])
        for lab in LABELS:
            for s in SEEDS:
                r = rec[(lab, s)]
                w.writerow([lab, r['arm'], s] + ['%.6f' % r[k][ct] for k, ct, _n in Q] + [r['model_md5'], r.get('node', '')])
    summary = {'rule': dict(sensitive_if_range_above=THRESHOLD,
                            embedding='changes the result only if the three ten-seed means of one arm all lie above '
                                      'or all below the three means of the other arm'),
               'models': {}, 'embedding': {}}
    rows = []
    for lab in LABELS:
        summary['models'][lab] = {}
        for k, ct, name in Q:
            v = [rec[(lab, s)][k][ct] for s in SEEDS]
            d = dict(values=v, mean=sum(v) / len(v), minimum=min(v), maximum=max(v), range=max(v) - min(v),
                     sensitive=bool(max(v) - min(v) > THRESHOLD), seed42_check_run=float(check[lab][name]))
            summary['models'][lab][name] = d
            rows.append([lab, name, '%.4f' % d['mean'], '%.4f' % d['minimum'], '%.4f' % d['maximum'],
                         '%.4f' % d['range'], 'yes' if d['sensitive'] else 'no', check[lab][name]])
    for _k, _ct, name in Q:
        e = [summary['models']['emb_seed%d' % s][name]['mean'] for s in (0, 1, 2)]
        n = [summary['models']['noemb_seed%d' % s][name]['mean'] for s in (0, 1, 2)]
        sep = min(e) > max(n) or min(n) > max(e)
        summary['embedding'][name] = dict(means_with=e, means_without=n, ranges_separated=bool(sep),
                                          verdict=('the embedding changes the result' if sep else
                                                   'no difference beyond the variation between training runs'))
    with open(outs[1], 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['model', 'quantity', 'mean_seeds_0_9', 'minimum', 'maximum', 'range', 'sensitive_range_above_0.02',
                    'seed_42_check_run'])
        w.writerows(rows)
    with open(outs[2], 'w') as f:
        json.dump(summary, f, indent=1)
    print('%-12s %-36s %8s %8s %8s %8s %-9s %s' % ('model', 'quantity', 'mean', 'min', 'max', 'range', 'sensitive', 'seed 42'))
    for r in rows:
        print('%-12s %-36s %8s %8s %8s %8s %-9s %s' % tuple(r))
    print()
    for name, d in summary['embedding'].items():
        print('%-36s means with %s | without %s | %s' % (name, ' '.join('%.4f' % x for x in d['means_with']),
                                                         ' '.join('%.4f' % x for x in d['means_without']), d['verdict']))
    print('written ' + ', '.join(outs))


if __name__ == '__main__':
    main()
