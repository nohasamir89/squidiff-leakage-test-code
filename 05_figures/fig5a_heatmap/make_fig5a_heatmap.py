#!/usr/bin/env python3
"""
make_fig5a_heatmap.py  -  data for the new first panel of Fig. 5: heatmaps of what the published discrimination score
                          compares, for one cell line at one dose (rule approved by Noha on 28 Nov 2026).

PURPOSE
-------
Show in one picture why the published score can reward the plate rather than the compound. For one context (one cell
line at one dose), each heatmap has one row per condition (its prediction) and one column per condition (its measured
change); a square says how similar the two are. If the score found the compound, the most similar square of each row
would be on the diagonal (the condition's own measured change). Four heatmaps: the second draw of the measured cells
(the ceiling), the rewired model, the original model and the line vehicle mean (no model). This script makes the
numbers; a separate script draws the panel. It reads committed files only: no model is run and nothing is trained.

THE RULE (approved before anything was computed)
-------------------------------------------------
1. Split 1 (development), the published construction (S-orig): predicted change D = predicted mean - C, measured
   change Y = mean of all measured cells - C, C = mean of the vehicle cells of the condition's (line, plate) pool;
   arms and seeds exactly as in the scored audit (score_step26_tahoe.py):
     recipe / base (rewired / original model): D = B - C of each run (seeds 0, 1, 2), Y = true - C;
     ctrl_line (line vehicle mean, no model):  D = CL - C, CL = mean of all vehicle cells in the pools of the line's
                                                 plates in the split;
     duplicate (second draw, the ceiling):      the stored measured cells of each condition permuted with
                                                 RandomState(3000000 + i), first ceil(n/2) = half 1, rest = half 2;
                                                 D = mean(half 1) - C, Y = mean(half 2) - C for every condition.
   Candidates of a condition: the conditions of the same (line, dose), without the other conditions of the same
   structure (compound).
2. Context: the (line, dose) whose mean published score of the rewired model (column recipe__orig__pds of the committed
   record tahoe_results/step26_source_per_condition.csv, averaged over the context's conditions) is the median of the
   42 contexts; contexts sorted by (mean, name), position floor((m - 1) / 2) taken (the lower middle one).
3. Heatmaps: rows = the prediction of each condition of the context, columns = the measured change of each condition,
   rows and columns in the same order: plate (as a number), then compound name. The model heatmaps show seed 0.
4. Value shown: in each row, the rank of each candidate's cosine similarity among that row's candidates, scaled 0-1,
   with the same formula as the score: rank(q) = 1 - k_q / (n - 1), k_q = number of candidates closer than q + one half
   for each other candidate at the same distance. So the diagonal value of a row IS that condition's published score,
   1 = the most similar candidate, 0 = the least similar. Pairs that are not candidates (same compound) are left
   empty. The raw cosine similarity is written as well.
5. Gates before anything is written: the per-condition scores recomputed here equal the committed record to 1e-9 for
   all four arms on all 2,899 conditions (models: mean over the three seeds, as recorded); and the diagonal of every
   heatmap equals the library score of that row (score_step15c_tahoe.pds_sets, seed 0) to 1e-12.

LOGIC
-----
a. Run from the manuscript worktree (where Step 26 was scored), so the committed scorer library and the records are
   the ones Step 26 used. Import score_step15_tahoe (the provenance-checked loader) and score_step15c_tahoe (the
   score itself) and run the library's own self-check.
b. Load the six runs (recipe and base, seeds 0-2), each checked against its provenance sha256 by the library loader;
   check that all six list the same conditions with the same measured means, vehicle means and stored cells (as Step
   26 did); keep only what is needed. Read the committed per-condition record; check its order, candidate-set sizes
   and stored-cell counts. Check the two data files against the sha256 of the Step 15 data record; rebuild the
   (line, plate) vehicle pools as Step 26 did; gate: pool sizes equal the record and pool means equal the stored C to
   1e-4.
c. Build the four arms for all conditions; gate the recomputed scores against the record; choose the context by the
   rule.
d. Heatmap values for that context, computed in the library's own order and then put in the display order; gate on
   the diagonals; write fig5a_heatmap_cells.csv (one line per square) and fig5a_heatmap_summary.json (rule, context,
   the 42 context means, condition order, gates, input checksums, a few descriptive numbers). Existing outputs are
   never overwritten.

USAGE (compute node, from the worktree; needs the squidiff environment)
-----
  cd /scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms
  python ~/make_fig5a_heatmap.py --out /scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms/figures/fig5a_heatmap
The environment variable FIG5A_WT replaces the worktree path for the synthetic test only (a warning is printed and
written into the summary); S15_DATA replaces the data folder, as in score_step26_tahoe.py.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------- fixed inputs
WT_DEFAULT = '/scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms'   # worktree where Step 26 was scored
WT = os.environ.get('FIG5A_WT', WT_DEFAULT)
DATA = os.environ.get('S15_DATA', '/scratch/ni2071/Diffusion/tahoe/datasets_step15')   # as score_step26_tahoe.DATA
SPLIT, SPLIT_KEY = 'drug_split_1', '1'
SEEDS = (0, 1, 2)
MODELS = {'recipe': 'rewired model', 'base': 'original model'}
SHOW = ('duplicate', 'recipe', 'base', 'ctrl_line')                   # order of the four heatmaps in the panel
LABEL = {'duplicate': 'Second draw of the measured cells', 'recipe': 'Rewired model', 'base': 'Original model',
         'ctrl_line': 'Line vehicle mean (no model)'}
SEED_DUP = 3000000                                                    # score_step26_tahoe.SEED_DUP
REBUILD_TOL, GATE_TOL, DIAG_TOL = 1e-4, 1e-9, 1e-12
PC26 = os.path.join('tahoe_results', 'step26_source_per_condition.csv')   # committed Step 26 per-condition record
DATA_RECORD = os.path.join('tahoe_results', 'step15_data_record.json')    # committed Step 15 data record


def fail(msg):
    sys.exit('FATAL: ' + msg)


def sha256(path):
    m = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            m.update(chunk)
    return m.hexdigest()


def md5(path):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


def parse(cond):
    """'<line>_<compound>_<dose>_p<plate>' -> (compound, plate as a number). Split from the right: the plate after the
    last '_p', then dose and compound (compound names and dose fields hold no underscore; line names may)."""
    key, plate = cond.rsplit('_p', 1)
    _line, compound, _dose = key.rsplit('_', 2)
    return compound, int(plate)


def rank_matrix(s15c, D, Y, members, cand):
    """Cosine distances and ranks for ONE context, computed exactly as score_step15c_tahoe.pds_sets computes them:
    unit rows over the whole matrix, distances 1 - P T' over the context's members in the library's order (a zero-norm
    vector has distance 1 to everything); then for each row p and each candidate q of p:
        k_q = #(candidates closer than q) + 0.5 * (#(candidates at the same distance as q) - 1),  rank = 1 - k_q/(n-1)
    which for q = p is the library's score of p. Squares that are not candidates stay NaN."""
    P, okp = s15c.unit_rows(np.asarray(D, np.float64))
    T, okt = s15c.unit_rows(np.asarray(Y, np.float64))
    Dm = 1.0 - P[members] @ T[members].T
    Dm[~okp[members], :] = 1.0
    Dm[:, ~okt[members]] = 1.0
    pos = {q: j for j, q in enumerate(members)}
    rank = np.full(Dm.shape, np.nan)
    for i, p in enumerate(members):
        cols = np.array([pos[q] for q in cand[p]])
        d = Dm[i, cols]
        for a, c in enumerate(cols):
            k = np.sum(d < d[a]) + 0.5 * (np.sum(d == d[a]) - 1)
            rank[i, c] = 1.0 - k / (len(cols) - 1)
    return 1.0 - Dm, rank


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if WT != WT_DEFAULT:
        print('[WARNING] FIG5A_WT set: worktree %s (synthetic test only)' % WT)
    if os.path.realpath(os.getcwd()) != os.path.realpath(WT):
        fail('run from %s (the scorer library and the records are read relative to it)' % WT)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    f_csv, f_json = os.path.join(out, 'fig5a_heatmap_cells.csv'), os.path.join(out, 'fig5a_heatmap_summary.json')
    for q in (f_csv, f_json):
        if os.path.exists(q):
            fail('%s exists; this script never overwrites an output' % q)
    me = os.path.abspath(__file__)

    # ---- a. the committed scorer library (the same functions the published scores were computed with)
    sys.path.insert(0, WT)
    import anndata                                    # noqa: E402
    import score_step15_tahoe as s15                  # noqa: E402  load_eval (provenance-checked), dense
    import score_step15c_tahoe as s15c                # noqa: E402  pds_sets, unit_rows, self_check
    s15c.self_check()
    lib = {q: sha256(os.path.join(WT, q)) for q in ('score_step15_tahoe.py', 'score_step15c_tahoe.py', 'step14_metrics.py')}
    print('[library] imported from %s (MIN_CAND %d)' % (WT, s15c.MIN_CAND))

    # ---- b1. the six runs; recipe seed 0 is the reference, every other run is checked against it and then reduced
    #          to its mean vectors (the generated cells are never needed; only the reference keeps its stored cells)
    own = {arm: [None] * len(SEEDS) for arm in MODELS}
    ref0 = s15.load_eval(SPLIT, 'recipe', 0)
    ref0['pred'] = None
    own['recipe'][0] = ref0
    cond, n = ref0['cond'], len(ref0['cond'])
    for arm in MODELS:
        for s in SEEDS:
            if own[arm][s] is not None:
                continue
            o = s15.load_eval(SPLIT, arm, s)
            if not np.array_equal(o['cond'], cond) or np.abs(o['true'] - ref0['true']).max() > 1e-5 \
                    or np.abs(o['C'] - ref0['C']).max() > 1e-5 \
                    or not all(np.array_equal(o['true_cells'][i], ref0['true_cells'][i]) for i in range(n)):
                fail('%s seed %d differs from recipe seed 0 in conditions, true, C or stored cells' % (arm, s))
            o['pred'] = o['true_cells'] = None
            own[arm][s] = o
    print('[runs] 6 runs loaded, each equal to its provenance sha256; same %d conditions, means and stored cells' % n)

    # ---- b2. the committed per-condition record: order, annotations, candidate sets, stored-cell counts
    pc = pd.read_csv(PC26, float_precision='round_trip')
    d = pc[pc['split'] == SPLIT].reset_index(drop=True)
    if len(d) != n or not np.array_equal(d['condition'].astype(str).values, cond):
        fail('the Step 26 per-condition record is not in the order of the runs')
    if d[['condition', 'line', 'plate', 'structure', 'dose_nM']].isna().any().any():
        fail('missing annotation values in the Step 26 record')
    lines = d['line'].astype(str).values
    plates = d['plate'].astype(str).values
    drugs = d['structure'].astype(str).values
    doses = d['dose_nM'].astype(float).values
    if not all(cond[i].startswith(lines[i] + '_') and parse(cond[i])[1] == int(plates[i]) for i in range(n)):
        fail('line or plate of the record differs from the condition name')
    ctx_key = np.array(['%s|%.6f' % (lines[i], doses[i]) for i in range(n)])          # as Step 26
    contexts = [np.where(ctx_key == u)[0] for u in np.unique(ctx_key)]
    cand = {}
    for members in contexts:
        for p in members:
            cand[p] = np.array([q for q in members if q == p or drugs[q] != drugs[p]])
    if not np.array_equal(np.array([len(cand[i]) for i in range(n)]), d['n_candidates'].values):
        fail('candidate-set sizes differ from the Step 26 record')
    if not np.array_equal(np.array([len(c) for c in ref0['true_cells']]), d['n_stored_cells'].values):
        fail('stored-cell counts differ from the Step 26 record')
    print('[record] %s: %d conditions of %s in %d contexts; candidate sets and stored-cell counts equal the record'
          % (PC26, n, SPLIT, len(contexts)))

    # ---- b3. data files: checksums, row alignment, (line, plate) pools as Step 26 built them, the line vehicle mean
    drec = json.load(open(DATA_RECORD))['splits'][SPLIT_KEY]
    if int(drec['n_test_conditions']) != n:
        fail('the data record expects %s conditions' % drec['n_test_conditions'])
    tf, cf = os.path.join(DATA, 'tahoe_test_%s.h5ad' % SPLIT), os.path.join(DATA, 'tahoe_test_%s_control.h5ad' % SPLIT)
    data_sha = {}
    for f, key in ((tf, 'test'), (cf, 'test_control')):
        want = drec['files'][key]
        if os.path.basename(want['path']) != os.path.basename(f):
            fail('the data record names %s for %s' % (want['path'], key))
        data_sha[os.path.basename(f)] = sha256(f)
        if data_sha[os.path.basename(f)] != want['sha256']:
            fail('%s sha256 differs from the Step 15 data record' % f)
    te = anndata.read_h5ad(tf, backed='r')                # only the Group column of the test file is needed
    tg = te.obs['Group'].astype(str).values
    te.file.close()
    co = anndata.read_h5ad(cf)
    cg = co.obs['Group'].astype(str).values
    if len(tg) != len(cg) or not np.array_equal(tg, cg):
        fail('test and control files are not row-aligned')
    cX = s15.dense(co.X).astype(np.float32)
    del co
    if cX.shape[1] != ref0['true'].shape[1]:
        fail('the control file has %d genes, the stored vectors %d' % (cX.shape[1], ref0['true'].shape[1]))
    order = np.argsort(tg, kind='stable')
    sorted_tg = tg[order]
    starts, ends = np.searchsorted(sorted_tg, cond, side='left'), np.searchsorted(sorted_tg, cond, side='right')
    if (ends <= starts).any():
        fail('%d conditions have no rows in the data files' % int((ends <= starts).sum()))
    rows = [np.sort(order[starts[i]:ends[i]]) for i in range(n)]
    lp_of = [(lines[i], plates[i]) for i in range(n)]
    pool_idx = {}
    for i in range(n):
        pool_idx.setdefault(lp_of[i], []).append(rows[i])
    pool_idx = {lp: np.sort(np.concatenate(v)) for lp, v in pool_idx.items()}
    if not np.array_equal(np.array([len(pool_idx[lp_of[i]]) for i in range(n)]), d['pool_size'].values):
        fail('rebuilt pool sizes differ from the Step 26 record')
    cmean = {lp: cX[idx].mean(0, dtype=np.float64) for lp, idx in pool_idx.items()}
    dev_c = max(float(np.abs(cmean[lp_of[i]] - ref0['C'][i]).max()) for i in range(n))
    if dev_c > REBUILD_TOL:
        fail('rebuilt pool means deviate from the stored C by %.2e' % dev_c)
    line_lps = {}
    for i in range(n):
        line_lps.setdefault(lines[i], set()).add(lp_of[i])
    lmean = {ln: cX[np.sort(np.concatenate([pool_idx[lp] for lp in lps]))].mean(0, dtype=np.float64)
             for ln, lps in line_lps.items()}
    CL = np.vstack([lmean[lines[i]] for i in range(n)])
    del cX
    print('[data] checksums equal the data record; %d (line, plate) pools rebuilt, sizes equal the record; '
          'max deviation of the pool means from the stored C %.2e' % (len(pool_idx), dev_c))

    # ---- c1. the four arms under the published construction (score_step26_tahoe.py, scheme 'orig')
    C = ref0['C']
    Y = ref0['true'] - C
    D1h, D2h = np.empty_like(Y), np.empty_like(Y)
    for i in range(n):
        cells = np.asarray(ref0['true_cells'][i], np.float64)
        pm = np.random.RandomState(SEED_DUP + i).permutation(len(cells))
        D1h[i] = cells[pm[:(len(cells) + 1) // 2]].mean(0)
        D2h[i] = cells[pm[(len(cells) + 1) // 2:]].mean(0) if len(cells) > 1 else np.nan
    arms = {'duplicate': dict(D=[D1h - C], Y=D2h - C), 'ctrl_line': dict(D=[CL - C], Y=Y)}
    for arm in MODELS:
        arms[arm] = dict(D=[own[arm][s]['B'] - own[arm][s]['C'] for s in SEEDS], Y=Y)

    # ---- c2. gate: recomputed per-condition scores equal the committed record (models: mean over the seeds)
    gates = {}
    for arm, v in arms.items():
        per = np.vstack([s15c.pds_sets(Dm, v['Y'], contexts, cand) for Dm in v['D']])
        mine = np.nanmean(per, axis=0) if per.shape[0] > 1 else per[0]
        rec = d['%s__orig__pds' % arm].astype(float).values
        same_nan = np.array_equal(np.isnan(mine), np.isnan(rec))
        dev = float(np.nanmax(np.abs(mine - rec))) if np.isfinite(rec).any() else 0.0
        if not same_nan or dev > GATE_TOL:
            fail('%s: recomputed scores differ from the record (max %.2e; same missing values: %s)' % (arm, dev, same_nan))
        v['pds0'] = per[0]
        gates[arm] = dict(max_abs_difference=dev, scored_conditions=int(np.isfinite(rec).sum()))
        print('[gate] %-10s recomputed per-condition scores equal the record (max |difference| %.1e; %d scored)'
              % (arm, dev, int(np.isfinite(rec).sum())))

    # ---- c3. the context, by the rule: median of the per-context mean published score of the rewired model
    keys = np.unique(ctx_key)
    rec_r = d['recipe__orig__pds'].astype(float).values
    cm = {k: float(np.nanmean(rec_r[ctx_key == k])) for k in keys}
    ranked = sorted(keys, key=lambda k: (cm[k], k))
    pos_pick = (len(ranked) - 1) // 2
    pick = ranked[pos_pick]
    members = np.where(ctx_key == pick)[0]                                  # the library's order (file order)
    disp = sorted(range(len(members)), key=lambda j: (parse(cond[members[j]])[1], parse(cond[members[j]])[0].lower(),
                                                      cond[members[j]]))   # display order: plate, then compound
    disp = np.array(disp)
    shown = members[disp]
    print('[rule] context %s: position %d of %d by the mean published score of the rewired model (%.4f); %d conditions'
          % (pick, pos_pick + 1, len(ranked), cm[pick], len(members)))

    # ---- d. heatmap values for the context (seed 0 for the models), gated on the diagonals
    rows_out, diag, desc = [], {}, {}
    pl = np.array([parse(cond[p])[1] for p in shown])
    for arm in SHOW:
        sim, rank = rank_matrix(s15c, arms[arm]['D'][0], arms[arm]['Y'], members, cand)
        sim, rank = sim[np.ix_(disp, disp)], rank[np.ix_(disp, disp)]       # library order -> display order
        dg = np.diag(rank).copy()
        lib_vals = arms[arm]['pds0'][shown]
        ok = np.isfinite(lib_vals)
        dmax = float(np.max(np.abs(dg[ok] - lib_vals[ok]))) if ok.any() else 0.0
        if not np.array_equal(np.isfinite(dg), ok) or dmax > DIAG_TOL:
            fail('%s: heatmap diagonal differs from the library score (max %.2e)' % (arm, dmax))
        diag[arm] = dict(max_abs_difference=dmax, mean_diagonal_seed0=float(np.nanmean(dg[ok])), scored_rows=int(ok.sum()))
        # descriptive only (not part of the rule): mean rank of the other candidates on the row's own plate and on
        # other plates; under no plate effect both would be near 0.5
        off = ~np.eye(len(shown), dtype=bool) & np.isfinite(rank)
        same = off & (pl[:, None] == pl[None, :])
        other = off & (pl[:, None] != pl[None, :])
        desc[arm] = dict(mean_rank_same_plate_other_candidates=float(rank[same].mean()) if same.any() else None,
                         n_same_plate_pairs=int(same.sum()),
                         mean_rank_other_plates=float(rank[other].mean()) if other.any() else None,
                         n_other_plate_pairs=int(other.sum()))
        for i, p in enumerate(shown):
            for j, q in enumerate(shown):
                isc = bool(np.isfinite(rank[i, j]))
                rows_out.append(dict(arm=arm, row=i, col=j, row_condition=cond[p], col_condition=cond[q],
                                     row_plate=int(pl[i]), col_plate=int(pl[j]), candidate=int(isc),
                                     cosine=float(sim[i, j]), rank01=(float(rank[i, j]) if isc else '')))
        f3 = lambda x: 'n/a' if x is None else '%.3f' % x
        print('[heatmap] %-10s diagonal = library score (max |difference| %.1e); mean of the diagonal (seed 0) %.4f; '
              'mean rank of the other candidates, same plate %s vs other plates %s'
              % (arm, dmax, diag[arm]['mean_diagonal_seed0'], f3(desc[arm]['mean_rank_same_plate_other_candidates']),
                 f3(desc[arm]['mean_rank_other_plates'])))

    # ---- outputs (the copy of the script is written last, so a stopped run leaves nothing behind)
    pd.DataFrame(rows_out).to_csv(f_csv, index=False)
    plates_in = pd.Series(pl).value_counts().sort_index()
    summary = dict(
        rule='see the header of make_fig5a_heatmap.py (approved 28 Nov 2026)', split=SPLIT,
        worktree=WT, synthetic_test=(WT != WT_DEFAULT),
        context=dict(key=pick, line=pick.split('|')[0], dose_nM=float(pick.split('|')[1]), conditions=int(len(members)),
                     position=int(pos_pick + 1), of=int(len(ranked)), mean_recipe_score_record=cm[pick],
                     conditions_per_plate={str(k): int(v) for k, v in plates_in.items()}),
        context_means_sorted=[dict(key=k, mean_recipe_score_record=cm[k]) for k in ranked],
        order=[dict(row=i, condition=cond[p], compound=parse(cond[p])[0], plate=int(pl[i]),
                    n_candidates=int(len(cand[p]))) for i, p in enumerate(shown)],
        arms={arm: dict(label=LABEL[arm], heatmap=('seed 0' if arm in MODELS else 'single realization'),
                        context_mean_score_record=float(np.nanmean(d['%s__orig__pds' % arm].astype(float).values[members])),
                        diagonal_gate=diag[arm], descriptive=desc[arm]) for arm in SHOW},
        gates_all_conditions=gates, pool_mean_max_deviation=dev_c,
        inputs=dict(record=dict(path=PC26, sha256=sha256(PC26)), data_record=dict(path=DATA_RECORD, sha256=sha256(DATA_RECORD)),
                    library=lib, runs={own[x][s]['tag']: own[x][s]['rec'] for x in MODELS for s in SEEDS}, data=data_sha),
        script_md5=md5(me))
    with open(f_json, 'w') as f:
        json.dump(summary, f, indent=1, default=str)
    shutil.copyfile(me, os.path.join(out, os.path.basename(me) + '.copy'))
    print('[out] %s  md5 %s' % (f_csv, md5(f_csv)))
    print('[out] %s  md5 %s' % (f_json, md5(f_json)))
    print('DONE')


if __name__ == '__main__':
    main()
