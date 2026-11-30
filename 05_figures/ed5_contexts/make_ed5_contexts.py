#!/usr/bin/env python3
"""
make_ed5_contexts.py  -  data for Extended Data Fig. 5 and the interactive page: the heatmaps of Fig. 5a for ALL 42
                         contexts (cell line x dose) of split 1. Rule approved by Noha on 30 Nov 2026 ("yes").

PURPOSE
-------
Fig. 5a shows one context (HCT15, 50 nM), chosen by a rule fixed before plotting. A reader may ask whether that context
is typical. This job computes the same four heatmaps and the same three numbers for EVERY context of split 1, none
chosen and none dropped. It reads committed files only: no model is run and nothing is trained.

THE RULE (approved before anything was computed)
-------------------------------------------------
1. Construction, arms and values exactly as make_fig5a_heatmap.py (rule approved on 28 Nov 2026): split 1, the
   published construction (S-orig); four arms: duplicate (second draw of the measured cells, the ceiling), recipe
   (rewired model), base (original model), ctrl_line (line vehicle mean, no model); candidates of a condition = the
   conditions of the same (line, dose) without the other conditions of the same compound; value of a square = the rank
   of the candidate's cosine similarity among the row's candidates, scaled 0-1 with the score's own formula, so the
   diagonal is the condition's published score; pairs that are not candidates (same compound) are left empty.
2. All 42 contexts, none chosen or dropped, ordered by cell line name, then dose. Inside a context, rows and columns
   are ordered by plate (as a number), then compound name (as Fig. 5a).
3. The model heatmaps show seed 0 (as Fig. 5a). For every context and arm, three numbers (as under Fig. 5a):
     own          = mean of the diagonal over the scored rows (= the mean published score of the context);
     same plate   = mean rank of the OTHER candidates on the row's own plate, pooled over squares;
     other plates = mean rank of the candidates on other plates, pooled over squares.
   For the two models the three numbers are also computed for seeds 1 and 2.
4. Gates before anything is written (as Fig. 5a): the per-condition scores recomputed here equal the committed Step 26
   record to 1e-9 for all four arms on all 2,899 conditions (models: mean over the three seeds, as recorded); and the
   diagonal of EVERY matrix computed (every context, arm and seed) equals the library score of that row and seed
   (score_step15c_tahoe.pds_sets) to 1e-12.

LOGIC
-----
a.-c2. Identical to make_fig5a_heatmap.py (code copied unchanged): import the committed scorer library from the
   manuscript worktree and run its self-check; load the six runs (provenance-checked) and check that they agree in
   conditions, means and stored cells; check the per-condition record (order, annotations, candidate sets,
   stored-cell counts); check the data files against the Step 15 data record, rebuild the (line, plate) vehicle pools
   and the line vehicle means; build the four arms; gate the recomputed scores against the record.
d. For each context, in the rule's order: rank matrices computed in the library's order and then put in the display
   order, the diagonal gate, the three numbers; the seed-0 matrices are kept for the outputs.
e. Outputs into --out (never overwritten; the copy of the script is written last, so a stopped run leaves no copy):
     ed5_heatmaps.npz          compressed; context_keys (the 42 keys in order); for context k (00-41):
                               rank_<k>_<arm> (float32, n x n, rows = predictions, columns = measured changes,
                               NaN = not a candidate), cond_<k>, plate_<k>, compound_<k> (display order)
     ed5_context_numbers.csv   one line per context, arm and seed: the three numbers with their counts, and the
                               record's mean score of the context for that arm (models: mean over the three seeds)
     ed5_summary.json          rule, contexts (order, plates, empty squares), gates, input checksums, script md5

USAGE (compute node, from the worktree; needs the squidiff environment)
-----
  cd /scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms
  python ~/make_ed5_contexts.py --out /scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms/figures/ed5_contexts
The environment variable ED5_WT replaces the worktree path for the synthetic test only (a warning is printed and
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

# ----------------------------------------------------------------------------- fixed inputs (as make_fig5a_heatmap.py)
WT_DEFAULT = '/scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms'   # worktree where Step 26 was scored
WT = os.environ.get('ED5_WT', WT_DEFAULT)
DATA = os.environ.get('S15_DATA', '/scratch/ni2071/Diffusion/tahoe/datasets_step15')   # as score_step26_tahoe.DATA
SPLIT, SPLIT_KEY = 'drug_split_1', '1'
SEEDS = (0, 1, 2)
MODELS = {'recipe': 'rewired model', 'base': 'original model'}
SHOW = ('duplicate', 'recipe', 'base', 'ctrl_line')                   # order of the four heatmaps (as Fig. 5a)
LABEL = {'duplicate': 'Second draw of the measured cells', 'recipe': 'Rewired model', 'base': 'Original model',
         'ctrl_line': 'Line vehicle mean (no model)'}
SEED_DUP = 3000000                                                    # score_step26_tahoe.SEED_DUP
REBUILD_TOL, GATE_TOL, DIAG_TOL = 1e-4, 1e-9, 1e-12
PC26 = os.path.join('tahoe_results', 'step26_source_per_condition.csv')   # committed Step 26 per-condition record
DATA_RECORD = os.path.join('tahoe_results', 'step15_data_record.json')    # committed Step 15 data record
FIG5A_CONTEXT = 'HCT15|50.000000'                                     # printed in the log, to compare with Fig. 5a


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
    """Unchanged from make_fig5a_heatmap.py. Cosine distances and ranks for ONE context, computed exactly as
    score_step15c_tahoe.pds_sets computes them: unit rows over the whole matrix, distances 1 - P T' over the context's
    members in the library's order (a zero-norm vector has distance 1 to everything); then for each row p and each
    candidate q of p:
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


def three_numbers(rank, pl, scored):
    """The three numbers of rule 3 for one matrix in display order (rows = predictions, columns = measured changes).
    rank: n x n (NaN = not a candidate); pl: plate of each row/column; scored: rows with a library score."""
    n = len(pl)
    off = ~np.eye(n, dtype=bool) & np.isfinite(rank)                 # other candidates of each row
    same = off & (pl[:, None] == pl[None, :])                         # ... on the row's own plate
    other = off & (pl[:, None] != pl[None, :])                        # ... on other plates
    dg = np.diag(rank)
    return dict(own_mean=float(dg[scored].mean()) if scored.any() else float('nan'), n_scored_rows=int(scored.sum()),
                same_plate_mean=float(rank[same].mean()) if same.any() else float('nan'),
                n_same_plate_pairs=int(same.sum()),
                other_plates_mean=float(rank[other].mean()) if other.any() else float('nan'),
                n_other_plate_pairs=int(other.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    if WT != WT_DEFAULT:
        print('[WARNING] ED5_WT set: worktree %s (synthetic test only)' % WT)
    if os.path.realpath(os.getcwd()) != os.path.realpath(WT):
        fail('run from %s (the scorer library and the records are read relative to it)' % WT)
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    f_npz, f_csv, f_json = (os.path.join(out, q) for q in ('ed5_heatmaps.npz', 'ed5_context_numbers.csv',
                                                           'ed5_summary.json'))
    for q in (f_npz, f_csv, f_json):
        if os.path.exists(q):
            fail('%s exists; this script never overwrites an output' % q)
    me = os.path.abspath(__file__)

    # ================================================================ a.-c2. unchanged from make_fig5a_heatmap.py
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
        v['pds'] = per                                                    # library score per seed (rows) and condition
        gates[arm] = dict(max_abs_difference=dev, scored_conditions=int(np.isfinite(rec).sum()))
        print('[gate] %-10s recomputed per-condition scores equal the record (max |difference| %.1e; %d scored)'
              % (arm, dev, int(np.isfinite(rec).sum())))
    # ================================================================ end of the part copied unchanged

    # ---- d. all contexts in the rule's order: cell line name, then dose
    keys = sorted(np.unique(ctx_key), key=lambda k: (k.split('|')[0].lower(), k.split('|')[0], float(k.split('|')[1])))
    rec_arm = {arm: d['%s__orig__pds' % arm].astype(float).values for arm in SHOW}
    arrays = {'context_keys': np.array(keys)}
    num_rows, ctx_info, diag_max = [], [], {}
    for k_i, key in enumerate(keys):
        members = np.where(ctx_key == key)[0]                            # the library's order (file order)
        disp = np.array(sorted(range(len(members)), key=lambda j: (parse(cond[members[j]])[1],
                                                                   parse(cond[members[j]])[0].lower(), cond[members[j]])))
        shown = members[disp]                                            # display order: plate, then compound
        pl = np.array([parse(cond[p])[1] for p in shown])
        tag_k = '%02d' % k_i
        arrays['cond_' + tag_k] = np.array([str(cond[p]) for p in shown])
        arrays['plate_' + tag_k] = pl.astype(np.int16)
        arrays['compound_' + tag_k] = np.array([parse(cond[p])[0] for p in shown])
        empty = None
        for arm in SHOW:
            seeds = SEEDS if arm in MODELS else (None,)
            for si, s in enumerate(seeds):
                _sim, rank = rank_matrix(s15c, arms[arm]['D'][si], arms[arm]['Y'], members, cand)
                rank = rank[np.ix_(disp, disp)]                          # library order -> display order
                dg = np.diag(rank).copy()
                lib_vals = arms[arm]['pds'][si][shown]
                ok = np.isfinite(lib_vals)
                dmax = float(np.max(np.abs(dg[ok] - lib_vals[ok]))) if ok.any() else 0.0
                if not np.array_equal(np.isfinite(dg), ok) or dmax > DIAG_TOL:
                    fail('%s seed %s, context %s: diagonal differs from the library score (max %.2e)' % (arm, s, key, dmax))
                gate_tag = arm if s is None else '%s_seed%d' % (arm, s)
                diag_max[gate_tag] = max(diag_max.get(gate_tag, 0.0), dmax)
                nums = three_numbers(rank, pl, ok)
                num_rows.append(dict(context_index=k_i + 1, context=key, line=key.split('|')[0],
                                     dose_nM=float(key.split('|')[1]), n_conditions=int(len(members)),
                                     n_plates=int(len(set(pl.tolist()))), arm=arm, label=LABEL[arm],
                                     seed=('single' if s is None else str(s)), **nums,
                                     context_mean_score_record=float(np.nanmean(rec_arm[arm][members]))))
                if s in (None, 0):
                    arrays['rank_%s_%s' % (tag_k, arm)] = rank.astype(np.float32)
                    if empty is None:
                        empty = int(np.isnan(rank).sum())                # same-compound pairs (same for every arm)
        plates_in = pd.Series(pl).value_counts().sort_index()
        ctx_info.append(dict(index=k_i + 1, key=key, line=key.split('|')[0], dose_nM=float(key.split('|')[1]),
                             conditions=int(len(members)), conditions_per_plate={str(q): int(v) for q, v in plates_in.items()},
                             empty_squares_same_compound=empty))
    print('[contexts] %d contexts computed; every diagonal equals the library score (max |difference| %s)'
          % (len(keys), ', '.join('%s %.1e' % (t, v) for t, v in sorted(diag_max.items()))))

    # ---- descriptive lines for the log (the numbers themselves are in the csv)
    num = pd.DataFrame(num_rows)
    for arm in SHOW:
        for s in (('single',) if arm not in MODELS else ('0', '1', '2')):
            q = num[(num.arm == arm) & (num.seed == s)]
            print('[numbers] %-10s seed %-6s contexts %d; own median %.3f (%.3f-%.3f); same plate median %.3f; other plates '
                  'median %.3f; same plate > other plates in %d of %d contexts'
                  % (arm, s, len(q), q.own_mean.median(), q.own_mean.min(), q.own_mean.max(), q.same_plate_mean.median(),
                     q.other_plates_mean.median(), int((q.same_plate_mean > q.other_plates_mean).sum()), len(q)))
    q = num[(num.context == FIG5A_CONTEXT) & (num.seed.isin(['single', '0']))]
    for r in q.itertuples():
        print('[fig5a context %s] %-10s own %.4f, same plate %.4f, other plates %.4f'
              % (FIG5A_CONTEXT, r.arm, r.own_mean, r.same_plate_mean, r.other_plates_mean))

    # ---- e. outputs (the copy of the script is written last, so a stopped run leaves no copy behind)
    np.savez_compressed(f_npz, **arrays)
    num.to_csv(f_csv, index=False)
    summary = dict(
        rule='see the header of make_ed5_contexts.py (approved 30 Nov 2026)', split=SPLIT,
        worktree=WT, synthetic_test=(WT != WT_DEFAULT),
        contexts=ctx_info, arms={arm: LABEL[arm] for arm in SHOW}, heatmaps='seed 0 for the models (as Fig. 5a)',
        gates_all_conditions=gates, diagonal_gates_max_abs_difference=diag_max, pool_mean_max_deviation=dev_c,
        inputs=dict(record=dict(path=PC26, sha256=sha256(PC26)), data_record=dict(path=DATA_RECORD, sha256=sha256(DATA_RECORD)),
                    library=lib, runs={own[x][s]['tag']: own[x][s]['rec'] for x in MODELS for s in SEEDS}, data=data_sha),
        script_md5=md5(me))
    with open(f_json, 'w') as f:
        json.dump(summary, f, indent=1, default=str)
    shutil.copyfile(me, os.path.join(out, os.path.basename(me) + '.copy'))
    for q in (f_npz, f_csv, f_json):
        print('[out] %s  md5 %s  (%.1f MB)' % (q, md5(q), os.path.getsize(q) / 1e6))
    print('DONE')


if __name__ == '__main__':
    main()
