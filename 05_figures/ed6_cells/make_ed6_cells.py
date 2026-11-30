#!/usr/bin/env python3
"""
make_ed6_cells.py  -  data for Extended Data Fig. 6: the cells panel of Fig. 1e for FIVE held-out conditions, from good
                      to bad. Rule approved by Noha on 30 Nov 2026 ("approved"), before anything was computed.

PURPOSE
-------
Fig. 1e shows the cells of one held-out condition, the median one. A reader may ask whether better and worse
conditions look the same. This job makes the same picture data for five conditions picked by position only. It reads
saved files only: no model is run, nothing is trained, and no existing file is changed.

THE RULE (fixed before the run)
-------------------------------
1. Same pool as Fig. 1e: compound split 1, the cells of seed 0, the conditions with at least 200 measured cells
   (column n_cells of the scored per-condition record).
2. Same ranking as Fig. 1e: eligible conditions sorted by (recipe_energy, condition name); recipe_energy = population
   distance of the rewired model in the scored record (per condition, mean over the three seeds).
3. Five conditions by position only: percentiles 5, 25, 50, 75, 95; position (0-based) = floor(p * (m - 1) / 100),
   m = number of eligible conditions. For p = 50 this is floor((m - 1) / 2), the rule of Fig. 1e. No condition is
   picked by eye and none is replaced after looking.
4. Gate: the condition at p = 50 must be the condition of Fig. 1e (SW480_Artesunate_0.005_p4) and its cell
   coordinates must equal those written by the Fig. 1e job (job 19596137; figures/fig1e_cells/
   fig1e_cells_coordinates.csv of the manuscript worktree, itself checked by md5 c711724e5a55ff9f6817517da566107a):
   same groups and cells, every coordinate within 1e-8. The tolerance only allows for the last-digit differences
   that the linear-algebra library can give on another compute node; the largest difference is printed, with a note
   whether the table is also identical byte for byte. Otherwise the job stops and writes nothing.
5. Each condition exactly as Fig. 1e: the model's input vehicle cells, the measured cells, the cells of the original
   and of the rewired model (200 each), reproduced with the harness's own steps and checked against the stored
   files; PCA fitted on that condition's own real cells (vehicle + measured; centred, not scaled; sign: largest
   |loading| positive); per group the spread (mean Euclidean distance between two cells) and the share of zero entries.
6. For each condition the summary gives its name, its position in the rewired model's order and its rank and
   percentile in the original model's order (among the same eligible conditions).

LOGIC
-----
a.-b. Unchanged from make_fig1e_cells.py (functions copied as text): the two saved runs checked against their
   provenance sha256; the scored per-condition record (all copies must agree).
c. The two data files are read ONCE; for each of the five conditions the cells are reproduced and checked exactly as
   in make_fig1e_cells.py (measured cells == stored cells in both runs; vehicle pool mean == stored C; same counts).
d. PCA, spread, zero entries, and the seed-0 energy distances of this one condition (for the record only).
e. The gate of rule 4; then ed6_cells_coordinates.csv (percentile, group, cell, PC1, PC2), ed6_cells_summary.json and
   a copy of this script are written. Existing outputs are never overwritten; nothing is written if a check fails.

USAGE (compute node; needs anndata, numpy, pandas, scipy of the squidiff environment)
-----
  python make_ed6_cells.py --out /scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms/figures/ed6_cells
"""
import argparse
import hashlib
import io
import json
import os
import shutil
import sys

import anndata as ad
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist, pdist

# ----------------------------------------------------------------------------- fixed inputs (as make_fig1e_cells.py)
W = '/scratch/ni2071/Diffusion/Squidiff_git/Squidiff'          # working folder of the Step 15 evaluation
W_MS = '/scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms'    # manuscript worktree (may hold a copy of the record)
DATA = '/scratch/ni2071/Diffusion/tahoe/datasets_step15'       # data of Step 15
SPLIT, SEED, CAP = 'drug_split_1', 0, 200                       # run of Fig. 1d; harness cap of stored cells
ARMS = {'original': 'base', 'rewired': 'recipe'}                # name in the paper -> name in the run tags
RECORD_NAME = 'step15_model_per_condition.csv'                  # scored per-condition record (score_step15_tahoe.py)
PERCENTILES = (5, 25, 50, 75, 95)                               # rule 3
FIG1E_CONDITION = 'SW480_Artesunate_0.005_p4'                   # rule 4: the condition of Fig. 1e
FIG1E_COORD_MD5 = 'c711724e5a55ff9f6817517da566107a'            # rule 4: md5 of the Fig. 1e coordinates file
FIG1E_COORD_FILE = os.path.join(W_MS, 'figures', 'fig1e_cells', 'fig1e_cells_coordinates.csv')
GATE_TOL = 1e-8                                                 # rule 4: allowed difference per coordinate
GROUPS = ('vehicle', 'measured', 'original', 'rewired')


def sha256(path):
    m = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            m.update(chunk)
    return m.hexdigest()


def md5(path):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


def dense(X):
    """Sparse or dense matrix -> dense float32 array (the scorer's and the harness's dense())."""
    return np.asarray(X.todense() if hasattr(X, 'todense') else X, dtype=np.float32)


def fail(msg):
    sys.exit('FATAL: ' + msg)


def load_runs():
    """a. The two saved runs, checked against their provenance records."""
    runs, hashes = {}, {}
    for paper, arm in ARMS.items():
        tag = 's15_%s_%s_seed_%d' % (SPLIT, arm, SEED)
        f_vec = os.path.join(W, 'tahoe_results', 'vectors_%s.npz' % tag)
        f_pc = os.path.join(W, 'tahoe_results', 'vectors_%s_pc.npz' % tag)
        f_prov = os.path.join(W, 'provenance', 's15ev_%s.json' % tag)
        for p in (f_vec, f_pc, f_prov):
            if not os.path.isfile(p):
                fail('missing ' + p)
        prov = json.load(open(f_prov))
        h_vec, h_pc = sha256(f_vec), sha256(f_pc)
        if prov.get('vectors_sha256') != h_vec or prov.get('per_cell_sha256') != h_pc:
            fail('%s: files differ from their provenance sha256' % tag)
        v = np.load(f_vec, allow_pickle=True)
        pc = np.load(f_pc, allow_pickle=True)
        cond = np.array([str(x) for x in v['cond']])
        if not np.array_equal(cond, np.array([str(x) for x in pc['cond']])):
            fail('%s: condition order differs between the two files' % tag)
        runs[paper] = dict(tag=tag, cond=cond, C=np.asarray(v['C']), pred=pc['pred'], true=pc['true'])
        hashes[tag] = dict(vectors_sha256=h_vec, per_cell_sha256=h_pc, provenance_sha256=sha256(f_prov))
        print('[runs] %-8s %s: %d conditions, sha256 equal to the provenance record' % (paper, tag, len(cond)))
    if not np.array_equal(runs['original']['cond'], runs['rewired']['cond']):
        fail('the two runs list the conditions in different orders')
    return runs, hashes


def load_record(cond):
    """b. The scored per-condition record (one or more copies; all must agree on the columns used)."""
    found = [p for p in (os.path.join(W, 'tahoe_results', RECORD_NAME), os.path.join(W_MS, 'tahoe_results', RECORD_NAME))
             if os.path.isfile(p)]
    if not found:
        fail('no %s in %s/tahoe_results or %s/tahoe_results' % (RECORD_NAME, W, W_MS))
    cols = ['condition', 'n_cells', 'recipe_energy', 'base_energy']
    tables, info = [], []
    for p in found:
        d = pd.read_csv(p)
        miss = [c for c in cols + ['split'] if c not in d.columns]
        if miss:
            fail('%s lacks columns %s' % (p, miss))
        d = d[d['split'] == SPLIT][cols].sort_values('condition').reset_index(drop=True)
        tables.append(d)
        info.append(dict(path=p, sha256=sha256(p), rows_split=int(len(d))))
        print('[record] %s: %d rows for %s' % (p, len(d), SPLIT))
    for d in tables[1:]:
        same = (len(d) == len(tables[0]) and (d['condition'].values == tables[0]['condition'].values).all()
                and np.allclose(d[cols[1:]].values.astype(float), tables[0][cols[1:]].values.astype(float), equal_nan=True))
        if not same:
            fail('the copies of the per-condition record disagree on the columns used')
    rec = tables[0]
    if set(rec['condition']) != set(cond) or len(rec) != len(cond):
        fail('the record does not cover exactly the %d conditions of the saved runs' % len(cond))
    return rec, info


def choose_percentiles(rec):
    """Rules 1-3 and 6: eligible = n_cells >= CAP; sorted by (recipe_energy, name); positions floor(p (m-1) / 100)."""
    elig = rec[rec['n_cells'] >= CAP].sort_values(['recipe_energy', 'condition']).reset_index(drop=True)
    m = len(elig)
    if m == 0:
        fail('no condition has at least %d measured cells' % CAP)
    print('[rule] %d of %d conditions have at least %d measured cells' % (m, len(rec), CAP))
    base_vals = elig['base_energy'].values.astype(float)
    choices = []
    for p in PERCENTILES:
        k = (p * (m - 1)) // 100                                  # whole-number arithmetic: no rounding question
        row = elig.iloc[k]
        base_rank = int((base_vals < float(row['base_energy'])).sum()) + 1          # 1 = smallest distance
        base_pct = float((base_vals <= float(row['base_energy'])).mean() * 100.0)
        choices.append(dict(percentile=p, condition=str(row['condition']), n_cells=int(row['n_cells']),
                            recipe_energy_record=float(row['recipe_energy']), base_energy_record=float(row['base_energy']),
                            eligible=int(m), position_in_rewired_order=int(k + 1), rank_in_original_order=base_rank,
                            original_percentile=round(base_pct, 1)))
        print('[rule] percentile %2d: %s (position %d of %d by the rewired model, distance %.4f; rank %d of %d by the '
              'original model, percentile %.1f)' % (p, row['condition'], k + 1, m, float(row['recipe_energy']),
                                                    base_rank, m, base_pct))
    if len({c['condition'] for c in choices}) != len(choices):
        fail('two percentiles fall on the same condition')
    return choices


def load_data():
    """c. The two data files, read once (make_fig1e_cells.reproduce read them for its single condition)."""
    te = ad.read_h5ad(os.path.join(DATA, 'tahoe_test_%s.h5ad' % SPLIT))
    tc = ad.read_h5ad(os.path.join(DATA, 'tahoe_test_%s_control.h5ad' % SPLIT))
    t_group = te.obs['Group'].astype(str).values
    return dict(te=te, tc=tc, t_group=t_group, t_line=te.obs['cell_name'].astype(str).values,
                c_line=tc.obs['cell_name'].astype(str).values,
                c_plate=np.array([g.rsplit('_p', 1)[1] for g in tc.obs['Group'].astype(str).values]),
                uniq=np.unique(t_group))                         # the harness enumerates np.unique(keys)


def reproduce(c, runs, dat):
    """c. The four groups of cells of condition c, with the steps and checks of make_fig1e_cells.reproduce."""
    te, tc, t_group, t_line, c_line, c_plate, uniq = (dat[k] for k in ('te', 'tc', 't_group', 't_line', 'c_line',
                                                                        'c_plate', 'uniq'))
    hits = np.where(uniq == c)[0]
    if len(hits) != 1:
        fail('condition %s not found once in the test file' % c)
    i_cond = int(hits[0])
    m = t_group == c
    line, plate = t_line[m][0], c.rsplit('_p', 1)[1]
    real = dense(te.X[np.where(m)[0]])                           # rows of the condition, in file order
    idx = np.arange(real.shape[0])
    if len(idx) > CAP:
        idx = np.random.RandomState(0).choice(idx, CAP, replace=False)   # the harness's draw
    measured = real[idx]
    n = measured.shape[0]
    j = int(np.where(runs['original']['cond'] == c)[0][0])     # position in the saved files
    for paper in ARMS:
        if not np.array_equal(np.asarray(runs[paper]['true'][j], dtype=np.float32), measured):
            fail('%s: reproduced measured cells differ from the stored cells (%s run)' % (c, paper))
        if len(runs[paper]['pred'][j]) != n:
            fail('%s, %s run: %d generated cells, expected %d' % (c, paper, len(runs[paper]['pred'][j]), n))
    pool_rows = np.where((c_line == line) & (c_plate == plate))[0]
    pool = dense(tc.X[pool_rows])                               # vehicle cells of the same line and plate, file order
    for paper in ARMS:
        if np.abs(pool.mean(0) - np.asarray(runs[paper]['C'][j])).max() > 1e-5:
            fail('%s: vehicle pool mean differs from the stored C vector (%s run)' % (c, paper))
    cidx = np.random.RandomState(i_cond).choice(len(pool), n, replace=(len(pool) < n))   # the harness's input draw
    vehicle = pool[cidx]
    print('[cells] %s: line %s, plate %s, %d measured cells (stored draw reproduced exactly), vehicle pool %d cells, '
          '%d input vehicle cells (draw index %d), generated %d + %d'
          % (c, line, plate, n, len(pool), len(vehicle), i_cond, len(runs['original']['pred'][j]), len(runs['rewired']['pred'][j])))
    groups = dict(vehicle=vehicle, measured=measured,
                  original=np.asarray(runs['original']['pred'][j], dtype=np.float32),
                  rewired=np.asarray(runs['rewired']['pred'][j], dtype=np.float32))
    meta = dict(line=line, plate=plate, i_cond=i_cond, vehicle_pool_size=int(len(pool)), cells_per_group=int(n),
                compound=c.rsplit('_p', 1)[0].rsplit('_', 2)[1], dose_field=c.rsplit('_p', 1)[0].rsplit('_', 2)[2])
    return groups, meta


def pca_real(groups):
    """d. PCA on the real cells only (vehicle + measured), centred, not scaled; sign: largest |loading| positive."""
    R = np.vstack([groups['vehicle'], groups['measured']]).astype(np.float64)
    mu = R.mean(0)
    U, S, Vt = np.linalg.svd(R - mu, full_matrices=False)
    comps = Vt[:2].copy()
    for k in range(2):
        if comps[k][np.argmax(np.abs(comps[k]))] < 0:
            comps[k] = -comps[k]
    var = S ** 2 / (R.shape[0] - 1)
    ratio = (var[:2] / var.sum()).tolist()
    coords = {g: (np.asarray(X, np.float64) - mu) @ comps.T for g, X in groups.items()}
    return coords, ratio


def energy(X, Y):
    """Energy distance as in the scorer (score_step15_tahoe.py): 2 E|X-Y| - E|X-X'| - E|Y-Y'|."""
    X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
    return float(2 * cdist(X, Y).mean() - pdist(X).mean() - pdist(Y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True, help='output folder (created; existing outputs are never overwritten)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    out_csv = os.path.join(a.out, 'ed6_cells_coordinates.csv')
    out_json = os.path.join(a.out, 'ed6_cells_summary.json')
    for p in (out_csv, out_json):
        if os.path.exists(p):
            fail('%s exists; this script never overwrites an output' % p)
    me = os.path.abspath(__file__)

    runs, run_hashes = load_runs()
    rec, rec_info = load_record(runs['original']['cond'])
    choices = choose_percentiles(rec)
    dat = load_data()

    rows, per, gate_md5, gate_dev = [], [], None, None
    for ch in choices:
        groups, meta = reproduce(ch['condition'], runs, dat)
        coords, ratio = pca_real(groups)
        stats = {}
        for g in GROUPS:
            X = np.asarray(groups[g], np.float64)
            stats[g] = dict(cells=int(X.shape[0]), spread=float(pdist(X).mean()),
                            zero_entries_percent=float((X == 0).mean() * 100.0))
        e0 = {g: energy(groups[g], groups['measured']) for g in ('original', 'rewired', 'vehicle')}
        one = [dict(group=g, cell=i, PC1=float(x), PC2=float(y)) for g in GROUPS for i, (x, y) in enumerate(coords[g])]
        if ch['percentile'] == 50:                               # rule 4: the Fig. 1e table, written the same way
            if ch['condition'] != FIG1E_CONDITION:
                fail('gate: percentile 50 gives %s; Fig. 1e is %s' % (ch['condition'], FIG1E_CONDITION))
            if not os.path.isfile(FIG1E_COORD_FILE) or md5(FIG1E_COORD_FILE) != FIG1E_COORD_MD5:
                fail('gate: %s is missing or is not the file of the Fig. 1e job (md5)' % FIG1E_COORD_FILE)
            ref = pd.read_csv(FIG1E_COORD_FILE, float_precision='round_trip')
            mine = pd.DataFrame(one)
            if len(ref) != len(mine) or not (ref['group'].values == mine['group'].values).all() \
                    or not (ref['cell'].values == mine['cell'].values).all():
                fail('gate: groups or cells of percentile 50 differ from the Fig. 1e file')
            gate_dev = float(np.abs(ref[['PC1', 'PC2']].values - mine[['PC1', 'PC2']].values).max())
            buf = io.StringIO()
            mine.to_csv(buf, index=False)
            gate_md5 = hashlib.md5(buf.getvalue().encode()).hexdigest()
            if gate_dev > GATE_TOL:
                fail('gate: coordinates of percentile 50 differ from the Fig. 1e file by %.2e' % gate_dev)
            print('[gate] percentile 50 = the condition of Fig. 1e; coordinates equal the Fig. 1e file (largest '
                  'difference %.1e; byte for byte identical: %s)' % (gate_dev, gate_md5 == FIG1E_COORD_MD5))
        rows += [dict(percentile=ch['percentile'], **r) for r in one]
        per.append(dict(choice=ch, condition=meta, pca_variance_explained=ratio, groups=stats,
                        energy_seed0_this_condition=e0))
        print('[stats] p%-2d %s' % (ch['percentile'], '; '.join('%s spread %.2f zeros %.1f %%' % (
            g, stats[g]['spread'], stats[g]['zero_entries_percent']) for g in GROUPS)))
        print('[pca]   p%-2d variance explained PC1 %.1f %%, PC2 %.1f %%; energy (seed 0, this condition): original %.3f, '
              'rewired %.3f, vehicle %.3f' % (ch['percentile'], 100 * ratio[0], 100 * ratio[1], e0['original'],
                                              e0['rewired'], e0['vehicle']))
    if gate_md5 is None:
        fail('gate: percentile 50 was not computed')

    pd.DataFrame(rows).to_csv(out_csv, index=False)
    inputs = dict(runs=run_hashes, per_condition_record=rec_info,
                  data={n: sha256(os.path.join(DATA, n)) for n in ('tahoe_test_%s.h5ad' % SPLIT, 'tahoe_test_%s_control.h5ad' % SPLIT)})
    summary = dict(rule='see the header of make_ed6_cells.py (approved 30 Nov 2026)', split=SPLIT, seed=SEED,
                   percentiles=list(PERCENTILES), gate=dict(fig1e_condition=FIG1E_CONDITION, reference_file=FIG1E_COORD_FILE, reference_md5=FIG1E_COORD_MD5,
                             largest_difference=gate_dev, identical_byte_for_byte=(gate_md5 == FIG1E_COORD_MD5)),
                   pca=dict(fitted_on='vehicle + measured cells of each condition', centred=True, scaled=False),
                   conditions=per, inputs=inputs, script_md5=md5(me))
    json.dump(summary, open(out_json, 'w'), indent=1)
    shutil.copyfile(me, os.path.join(a.out, os.path.basename(me) + '.copy'))   # written last: a stopped run leaves none
    print('[out] %s (md5 %s)' % (out_csv, md5(out_csv)))
    print('[out] %s (md5 %s)' % (out_json, md5(out_json)))
    print('DONE')


if __name__ == '__main__':
    main()
