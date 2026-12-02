#!/usr/bin/env python3
"""
make_s5_note7.py - the tables of Supplementary Table S5 (parts a-c) and of Supplementary Note 7, from the ten-seed
                   records of the glioblastoma evaluations.

PURPOSE
-------
Supplementary Table S5 and Supplementary Note 7 report, for every glioblastoma model, the mean over sampler seeds
0 to 9 with the lowest and highest draw. This script writes those tables as text, so that no number is typed by
hand. (The published values 0.912 / 0.915 are the two numbers reported by He et al.; they are the only typed-in
numbers, as in plot_fig1e_v2.R.)

LOGIC
-----
Each entry is "mean (lowest to highest)" over the ten draws, four decimals.
  a, b   gbm_sweep_seeds_summary.csv and gbm_sweep_seeds_summary.json (job 19632744). The vehicle-mean columns do
         not depend on the sampler (their range must be 0, checked). The fraction of zero entries of each panel is
         read from the sweep record gene_sensitivity_SEEDED_v2.csv.
  c      200 genes: the per-seed records of job 19632365 for the model of the reproduction
         (seeds/eval_june_model_s<seed>.json, unpacked from gbm_seeds_records.tar.gz); 2,000 genes: job 19632744
         (gbm_sweep_seeds_per_compound.csv, gbm_sweep_seeds_table.csv).
  Note 7 gbm_seeds_summary.csv (the model of the reproduction and the six retrained models) and the 200-gene
         rows of gbm_sweep_seeds_summary.csv (the model of the sweep).
Outputs: table_s5_proposed.md and note7_table_proposed.md in the output folder; both are also printed.

Usage:  python3 make_s5_note7.py <folder with the result files of this package folder> <sweep record csv> <output folder>
        (the folder must hold the files named above, with seeds/ unpacked: tar xzf gbm_seeds_records.tar.gz)
"""
import csv, glob, json, os, sys
R, SWEEP_RECORD, OUT = sys.argv[1].rstrip('/') + '/', sys.argv[2], sys.argv[3]
S = {(r['model'], r['cell_type'], r['quantity']): r for r in csv.DictReader(open(R + 'gbm_sweep_seeds_summary.csv'))}
J = json.load(open(R + 'gbm_sweep_seeds_summary.json'))['models']
PER = [r for r in csv.DictReader(open(R + 'gbm_sweep_seeds_per_compound.csv')) if r['control'] == '0']
JUNE = [json.load(open(p)) for p in sorted(glob.glob(R + 'seeds/eval_june_model_s*.json'))]
assert sorted(j['sampler_seed'] for j in JUNE) == list(range(10)), 'ten records of the reproduction model expected'
SEEDS = {(r['model'], r['quantity']): r for r in csv.DictReader(open(R + 'gbm_seeds_summary.csv'))}
m = lambda x: ('%.4f' % x).replace('-', '−')
def mr(x):            # mean (lowest to highest) of ten values
    assert len(x) == 10
    return '%s (%s to %s)' % (m(sum(x) / 10), m(min(x)), m(max(x)))
def srow(model, ct, q):
    r = S[(model, ct, q)]
    return '%s (%s to %s)' % (m(float(r['mean'])), m(float(r['min'])), m(float(r['max'])))
frac = {format(int(r['n_hvg']), ','): r['frac_zero'] for r in csv.DictReader(open(SWEEP_RECORD)) if r['cell_type'] == 'tumor'}
out = []
out.append('**a | Gene-panel sweep: panel and vehicle reconstruction (Extended Data Fig. 2a, left).**\n')
out.append('| Genes in the panel | Fraction of zero entries | Vehicle reconstruction, tumour cells | Vehicle reconstruction, oligodendrocytes | Draws reaching the floor in both cell types (of 10) | Interpreted |')
out.append('| --- | --- | --- | --- | --- | --- |')
word = {'pass': 'yes', 'fail': 'no', 'mixed': 'on some draws'}
for n in range(100, 1100, 100):
    k = 'n%d' % n
    out.append('| %s | %s | %s | %s | %d | %s |' % (format(n, ','), frac[format(n, ',')], srow(k, 'tumour', 'reconstruction'),
               srow(k, 'oligodendrocyte', 'reconstruction'), J[k]['seeds_passing'], word[J[k]['reconstruction_check']]))
out.append('\n**b | Gene-panel sweep: prediction against the vehicle mean (Extended Data Fig. 2a, right; Results 1).**\n')
out.append('| Genes in the panel | Cell type | Prediction, all genes | Vehicle mean, all genes | Prediction, 50 most responsive genes | Vehicle mean, 50 most responsive genes | Margin |')
out.append('| --- | --- | --- | --- | --- | --- | --- |')
for n in range(100, 1100, 100):
    k = 'n%d' % n
    for ct, name in (('tumour', 'Tumour cells'), ('oligodendrocyte', 'Oligodendrocytes')):
        assert float(S[(k, ct, 'C_R_all')]['range']) == 0 and float(S[(k, ct, 'C_R_deg')]['range']) == 0
        out.append('| %s | %s | %s | %s | %s | %s | %s |' % (format(n, ','), name, srow(k, ct, 'B_R_all'), m(float(S[(k, ct, 'C_R_all')]['mean'])),
                   srow(k, ct, 'B_R_deg'), m(float(S[(k, ct, 'C_R_deg')]['mean'])), srow(k, ct, 'BminusC_R_deg')))
out.append('\n**c | Reproduction of the published analysis (Extended Data Fig. 2b).** Correlation between predicted and measured mean expression of the treated cells, over all genes of the panel, per held-out compound.\n')
out.append('|  | Tumour cells, 200 genes | Tumour cells, 2,000 genes | Oligodendrocytes, 200 genes | Oligodendrocytes, 2,000 genes |')
out.append('| --- | --- | --- | --- | --- |')
def j200(ct, d): return [j['published_protocol_per_compound'][ct][d] for j in JUNE]
def g2000(ct, d): return [float(r['prediction_R_all_genes']) for r in PER if r['model'] == 'g2000' and r['cell_type'] == ct and r['compound'] == d]
for d in ['panobinostat', 'RO4929097', 'tazemetostat', 'ispinesib', 'ANA-12']:
    out.append('| %s | %s | %s | %s | %s |' % (d, mr(j200('tumor', d)), mr(g2000('tumour', d)), mr(j200('oligodendrocyte', d)), mr(g2000('oligodendrocyte', d))))
out.append('| Mean over the five compounds | %s | %s | %s | %s |' % (
    mr([j['published_protocol_mean']['tumor'] for j in JUNE]), srow('g2000', 'tumour', 'B_R_all'),
    mr([j['published_protocol_mean']['oligodendrocyte'] for j in JUNE]), srow('g2000', 'oligodendrocyte', 'B_R_all')))
out.append('| Published value (He et al.) | 0.912 | — | 0.915 | — |')
out.append('| Vehicle reconstruction | %s | %s | %s | %s |' % (
    mr([j['reconstruction']['tumor'] for j in JUNE]), srow('g2000', 'tumour', 'reconstruction'),
    mr([j['reconstruction']['oligodendrocyte'] for j in JUNE]), srow('g2000', 'oligodendrocyte', 'reconstruction')))
open(os.path.join(OUT, 'table_s5_proposed.md'), 'w').write('\n'.join(out) + '\n')

n7 = ['| Model (200 genes) | Cell-type embedding | Vehicle reconstruction, tumour cells | Vehicle reconstruction, oligodendrocytes | Published analysis, tumour cells | Published analysis, oligodendrocytes |', '| --- | --- | --- | --- | --- | --- |']
def q(model, quantity):
    r = SEEDS[(model, quantity)]
    return '%s (%s to %s)' % (r['mean_seeds_0_9'], r['minimum'], r['maximum'])
rows = [('june_model', 'Model of the reproduction', 'yes')] + [('emb_seed%d' % k, 'Retrained, training seed %d' % k, 'yes') for k in range(3)] \
     + [('noemb_seed%d' % k, 'Retrained, training seed %d' % k, 'no') for k in range(3)]
for key, name, emb in rows:
    n7.append('| %s | %s | %s | %s | %s | %s |' % (name, emb, q(key, 'reconstruction_tumour'), q(key, 'reconstruction_oligodendrocyte'),
              q(key, 'published_protocol_tumour'), q(key, 'published_protocol_oligodendrocyte')))
n7.append('| Model of the sweep (its own gene panel) | yes | %s | %s | %s | %s |' % (srow('n200', 'tumour', 'reconstruction'),
          srow('n200', 'oligodendrocyte', 'reconstruction'), srow('n200', 'tumour', 'B_R_all'), srow('n200', 'oligodendrocyte', 'B_R_all')))
open(os.path.join(OUT, 'note7_table_proposed.md'), 'w').write('\n'.join(n7) + '\n')
print('\n'.join(out)); print(); print('\n'.join(n7))
