#!/usr/bin/env python3
"""
gbm_check_collect.py  -  collects the seven records of the glioblastoma check run "C" into one table and applies
                         the reading rule (approved by Noha on 1 Dec 2026). Standard library only: login node is fine.

PURPOSE
-------
One table for Supplementary Note 7, and the verdict of the rule, computed by code and not by eye.

LOGIC
-----
1. Read eval_<arm>_seed<k>.json (arm emb, noemb; seed 0, 1, 2) and eval_june_model.json from the check folder; all
   seven must be present, be scored with the same evaluation script and sampler seed, and each training record must
   show the architecture of its arm.
2. Four quantities: vehicle reconstruction and correlation under the published protocol, in tumour cells and in
   oligodendrocytes.
3. Reading rule, fixed before the run: for a quantity, "the embedding changes the result" only if the three values
   of one arm all lie above (or all below) the three values of the other arm; otherwise "no difference beyond the
   variation between training runs". With three runs per arm this shows a clear effect or its absence; it cannot
   detect a small effect.
4. Writes gbm_check_table.csv (one row per model) and gbm_check_summary.json (ranges, verdicts, checksums) into the
   check folder, and prints both. Existing output files are not overwritten.
"""
import csv
import json
import os
import sys

CHK = sys.argv[1] if len(sys.argv) > 1 else '/scratch/ni2071/Diffusion/gbm_check_embedding'
Q = [('reconstruction', 'tumor'), ('reconstruction', 'oligodendrocyte'),
     ('published_protocol_mean', 'tumor'), ('published_protocol_mean', 'oligodendrocyte')]


def main():
    out_csv, out_json = os.path.join(CHK, 'gbm_check_table.csv'), os.path.join(CHK, 'gbm_check_summary.json')
    for p in (out_csv, out_json):
        if os.path.exists(p):
            sys.exit('FATAL: %s exists; nothing is overwritten' % p)
    labels = ['%s_seed%d' % (a, s) for a in ('emb', 'noemb') for s in (0, 1, 2)] + ['june_model']
    rec = {}
    for lab in labels:
        p = os.path.join(CHK, 'eval_%s.json' % lab)
        if not os.path.isfile(p):
            sys.exit('FATAL: missing %s (has every task finished?)' % p)
        rec[lab] = json.load(open(p))
    if len({(r['eval_script_md5'], r['sampler_seed']) for r in rec.values()}) != 1:
        sys.exit('FATAL: the records were not scored with the same script and sampler seed')
    for lab in labels[:6]:                                  # the trained model has the architecture of its arm
        t = json.load(open(os.path.join(CHK, 'run_' + lab, 'train_record.json')))
        arm = lab.split('_')[0]
        ok = (t['arm'] == arm and t['embedding_table'] == (arm == 'emb')
              and t['encoder_inputs'] == (232 if arm == 'emb' else 200)
              and t['checkpoint_sha256'] and rec[lab]['arm'] == arm and t['seed'] == int(lab[-1]))
        if not ok:
            sys.exit('FATAL: training record of %s does not fit its arm' % lab)
    rows = []
    for lab in labels:
        r = rec[lab]
        rows.append([lab, r['arm'], lab[-1] if lab != 'june_model' else '', r['sampler_seed']]
                    + ['%.4f' % r[k][ct] for k, ct in Q] + [r['model_md5'], r.get('node', '')])
    head = ['model', 'arm', 'training_seed', 'sampler_seed', 'reconstruction_tumour', 'reconstruction_oligodendrocyte',
            'published_protocol_tumour', 'published_protocol_oligodendrocyte', 'model_md5', 'node']
    summary = {'rule': 'changes the result only if the three values of one arm all lie above or all below the three '
                       'values of the other arm', 'quantities': {}}
    for (k, ct), name in zip(Q, head[4:8]):
        e = [rec['emb_seed%d' % s][k][ct] for s in (0, 1, 2)]
        n = [rec['noemb_seed%d' % s][k][ct] for s in (0, 1, 2)]
        separated = min(e) > max(n) or min(n) > max(e)
        summary['quantities'][name] = dict(
            with_embedding=e, without_embedding=n, june_model=rec['june_model'][k][ct],
            range_with=[min(e), max(e)], range_without=[min(n), max(n)],
            mean_with=sum(e) / 3.0, mean_without=sum(n) / 3.0, ranges_separated=bool(separated),
            verdict=('the embedding changes the result' if separated
                     else 'no difference beyond the variation between training runs'))
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(head); w.writerows(rows)
    with open(out_json, 'w') as f:
        json.dump(summary, f, indent=1)
    print(','.join(head))
    for r in rows:
        print(','.join(str(x) for x in r))
    print()
    for name, s in summary['quantities'].items():
        print('%-36s with %.4f-%.4f | without %.4f-%.4f | June model %.4f | %s'
              % (name, s['range_with'][0], s['range_with'][1], s['range_without'][0], s['range_without'][1],
                 s['june_model'], s['verdict']))
    print('written %s and %s' % (out_csv, out_json))


if __name__ == '__main__':
    main()
