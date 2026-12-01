#!/usr/bin/env python3
"""
make_video_steps.py  -  data for the Supplementary Video (item 7): the cells of the Fig. 1e condition at every step of
                        their generation, for the original and for the rewired model. Rule approved by Noha on
                        30 Nov 2026, with the correction that BOTH models start from random noise.

PURPOSE
-------
Fig. 1e shows the finished generated cells of one held-out condition. The video shows how each model gets there:
the original model removes noise with its diffusion sampler (DDIM path, 1,000 steps); the rewired model moves noise
along its learned path in 50 steps (flow matching, Euler). This script regenerates those cells with the SAME code,
model files, input cells and random seed as the scored run, records the cells at every step, and refuses to write
anything unless the last step gives back the stored cells of the scored run. It adds no result to the paper.

THE RULE (fixed before the run)
-------------------------------
1. Condition, models, input cells and axes of Fig. 1e: SW480_Artesunate_0.005_p4, compound split 1, seed 0;
   the 200 measured cells and the 200 input vehicle cells are drawn by the harness exactly as in the scored run.
2. The sampling code is not changed. The harness file of the scored run is executed as it is, from a copy of the
   code at the evaluation commit; four additions are made to its text in memory only: (a) every other condition is
   skipped; (b) a flag is raised around the one generation call of the scored protocol; (c) a hook on the model
   records the cells it receives at each step while the flag is up; (d) the last part of the harness, which writes
   result files, is cut off, so no result file can be written or overwritten.
3. Gates (if one fails, nothing is written): the code files and the model file have the sha256 of the run's
   provenance record; the measured cells equal the stored cells; the last step equals the stored generated cells
   of the scored run within 1e-3 per entry (a GPU may differ in the last digits; the largest difference is printed);
   the input vehicle cells and the final cells fall on the coordinates of the Fig. 1e file.
4. Frames at fixed, evenly spaced steps: 51 per model = 50 equal intervals plus the final cells (every step of the
   rewired model; every 20th step of the original model). No frame is chosen by eye.

LOGIC
-----
a. Checks of rule 3 on the files (provenance, sha256).
b. The harness text is read, the four additions are made (each place must occur exactly once), and it is executed
   in this process. For the rewired model the wrapper harness (leakage_test_fm_tahoe.py) is executed with the
   arguments of the scored run (fm_gaussian, 50, euler; no guidance); it loads the base harness text itself, and the
   additions are applied to that text just before it runs.
c. Projection on the two axes of Fig. 1e (PCA of the real cells of the condition, as make_fig1e_cells.py), and per
   frame: spread (mean distance between two cells), share of zero entries, and energy distance to the measured cells.
d. Outputs into --out (never overwritten): video_steps_<arm>.npz (frame coordinates, steps, times, per-frame numbers,
   coordinates of the measured and vehicle cells) and video_steps_<arm>.json (checks, largest differences, sha256).

USAGE (GPU node; squidiff environment)
-----
  python make_video_steps.py --arm base   --code <folder with the evaluation-commit code> --out <folder>
  python make_video_steps.py --arm recipe --code <same folder>                            --out <folder>
"""
import argparse
import hashlib
import json
import os
import sys

import numpy as np

W = '/scratch/ni2071/Diffusion/Squidiff_git/Squidiff'          # evaluation folder: provenance, model files, stored cells
W_MS = '/scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms'    # manuscript worktree: the Fig. 1e job's outputs
SPLIT, SEED = 'drug_split_1', 0
COND = 'SW480_Artesunate_0.005_p4'                              # the condition of Fig. 1e
FIG1E_COORDS = os.path.join(W_MS, 'figures', 'fig1e_cells', 'fig1e_cells_coordinates.csv')
FIG1E_COORD_MD5 = 'c711724e5a55ff9f6817517da566107a'
CODE_FILES = {'harness_base_sha256': 'leakage_test_base_tahoe.py', 'harness_fm_sha256': 'leakage_test_fm_tahoe.py',
              'sampler_sha256': 'sample_squidiff.py', 'flow_matching_sha256': 'Squidiff/flow_matching.py'}
EXPECT_STEPS = {'base': 1000, 'recipe': 50}                     # model calls of the scored protocol (rule 4)
GROUP = {'base': 'original', 'recipe': 'rewired'}               # group name in the Fig. 1e file
N_FRAMES = 51
TOL_FINAL, TOL_COORD = 1e-3, 1e-2
REC = {'on': False, 'x': [], 't': []}                           # filled by the hook while the flag is up


def fail(msg):
    sys.exit('FATAL: ' + msg)


def sha256(path):
    m = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            m.update(chunk)
    return m.hexdigest()


def md5(path):
    return hashlib.md5(open(path, 'rb').read()).hexdigest()


def video_hook(sampler):
    """(c) record what the model receives at each call while the flag is up; the model itself is untouched."""
    def pre(_module, args):
        if REC['on']:
            if len(args) < 2:
                raise RuntimeError('the model was not called as model(x, t, ...); the steps cannot be recorded')
            REC['x'].append(args[0].detach().float().cpu().numpy().copy())
            REC['t'].append(float(args[1].reshape(-1)[0]))
    sampler.model.register_forward_pre_hook(pre)


def video_patch(src):
    """The four in-memory additions of rule 2 to the text of leakage_test_base_tahoe.py."""
    adds = [
        ('    for i_cond, cond in enumerate(np.unique(keys)):\n',                                              # (a)
         '    for i_cond, cond in enumerate(np.unique(keys)):\n'
         '        if str(cond) != _VIDEO_COND: continue\n'),
        ('        _pcB = decode(zB)\n',                                                                         # (b)
         "        _VIDEO_REC['on'] = True\n"
         '        _pcB = decode(zB)\n'
         "        _VIDEO_REC['on'] = False\n"
         "        _VIDEO_REC['final'] = np.asarray(_pcB, dtype=np.float32)\n"
         "        _VIDEO_REC['vehicle'] = np.asarray(pool[cidx], dtype=np.float32)\n"
         "        _VIDEO_REC['measured'] = np.asarray(real_sub, dtype=np.float32)\n"
         "        _VIDEO_REC['i_cond'] = int(i_cond)\n"),
        ('    sampler = sample_squidiff.sampler(model_path, GENE_SIZE, GENE_SIZE, True)\n',                    # (c)
         '    sampler = sample_squidiff.sampler(model_path, GENE_SIZE, GENE_SIZE, True)\n'
         '    _VIDEO_HOOK(sampler)\n'),
    ]
    for a, b in adds:
        if src.count(a) != 1:
            fail('harness place found %d times (must be 1): %r' % (src.count(a), a))
        src = src.replace(a, b)
    cut = '# ---- persist per-condition results (added 2026-07-27) ----\n'                                     # (d)
    if src.count(cut) != 1:
        fail('the start of the writing part of the harness was found %d times' % src.count(cut))
    return src[:src.index(cut)] + "print('[video] harness stopped before its writing part (nothing written by it)')\n"


def pca_real(vehicle, measured):
    """As make_fig1e_cells.pca_real: PCA of the real cells, centred, not scaled; sign: largest |loading| positive."""
    R = np.vstack([vehicle, measured]).astype(np.float64)
    mu = R.mean(0)
    _U, _S, Vt = np.linalg.svd(R - mu, full_matrices=False)
    comps = Vt[:2].copy()
    for k in range(2):
        if comps[k][np.argmax(np.abs(comps[k]))] < 0:
            comps[k] = -comps[k]
    return mu, comps


def energy(X, Y):
    """Energy distance as in the scorer: 2 E|X-Y| - E|X-X'| - E|Y-Y'|."""
    from scipy.spatial.distance import cdist, pdist
    X, Y = np.asarray(X, np.float64), np.asarray(Y, np.float64)
    return float(2 * cdist(X, Y).mean() - pdist(X).mean() - pdist(Y).mean())


def collect(arm, code, ckpt):
    """(b) run the harness of the scored run, with the four additions, for the one condition."""
    os.chdir(code)
    sys.path.insert(0, code)
    for k in ('S12_GUIDANCE_W', 'SQUIDIFF_DRUG_ENCODING', 'SQUIDIFF_SAVE_PER_CELL'):
        os.environ.pop(k, None)                                   # as the scored run (no guidance); nothing is stored
    os.environ['S12_GUIDE_TMIN'] = '0.0'
    tag = 'video_%s' % arm                                        # only printed by the harness; nothing is written
    g = {'__name__': '__main__', '_VIDEO_COND': COND, '_VIDEO_REC': REC, '_VIDEO_HOOK': video_hook,
         '_VIDEO_PATCH': video_patch}
    if arm == 'base':
        name = 'leakage_test_base_tahoe.py'
        src = video_patch(open(os.path.join(code, name)).read())
        sys.argv = [name, SPLIT, ckpt, tag]
    else:
        name = 'leakage_test_fm_tahoe.py'
        src = open(os.path.join(code, name)).read()
        if src.count('exec(_src)\n') != 1:
            fail('the wrapper harness does not end in one exec(_src)')
        src = src.replace('exec(_src)\n', '_src = _VIDEO_PATCH(_src)\nexec(_src)\n')
        sys.argv = [name, SPLIT, ckpt, tag, 'fm_gaussian', '50', 'euler']     # the scored run's arguments
    g['__file__'] = os.path.join(code, name)
    exec(compile(src, name, 'exec'), g)
    for mod in ('sample_squidiff', 'Squidiff'):
        f = getattr(sys.modules.get(mod), '__file__', '') or ''
        if not os.path.realpath(f).startswith(os.path.realpath(code) + os.sep):
            fail('%s was imported from %s, not from the evaluation-commit copy' % (mod, f))
    if 'final' not in REC:
        fail('the condition %s was not generated' % COND)
    return REC


def finish(arm, rec, stored_pred, stored_true, out, extra):
    """Gates of rule 3 on the cells, frames of rule 4, numbers per frame, outputs."""
    import pandas as pd
    from scipy.spatial.distance import pdist
    final, vehicle, measured = rec['final'], rec['vehicle'], rec['measured']
    steps = rec['x']
    # the rewired model must make exactly 50 calls (its scored setting); for the original model the number of calls
    # of the DDIM path is printed and must be at least 50 (1,000 expected; frames stay evenly spaced either way)
    bad_n = (len(steps) != EXPECT_STEPS[arm]) if arm == 'recipe' else (len(steps) < N_FRAMES - 1)
    if bad_n or any(s.shape != final.shape for s in steps):
        fail('%d recorded model calls of shape %s; expected %d of shape %s'
             % (len(steps), steps[0].shape if steps else None, EXPECT_STEPS[arm], final.shape))
    print('[steps] %d model calls recorded (expected %d)' % (len(steps), EXPECT_STEPS[arm]))
    if not np.array_equal(measured, np.asarray(stored_true, np.float32)):
        fail('the measured cells differ from the stored cells of the scored run')
    dev_final = float(np.abs(final.astype(np.float64) - np.asarray(stored_pred, np.float64)).max())
    print('[gate] last step against the stored generated cells: largest difference %.2e (limit %.0e); identical: %s'
          % (dev_final, TOL_FINAL, bool(np.array_equal(final, np.asarray(stored_pred, np.float32)))))
    if dev_final > TOL_FINAL:
        fail('the last step does not reproduce the stored cells of the scored run (%.2e)' % dev_final)
    if not os.path.isfile(FIG1E_COORDS) or md5(FIG1E_COORDS) != FIG1E_COORD_MD5:
        fail('%s is missing or is not the file of the Fig. 1e job' % FIG1E_COORDS)
    ref = pd.read_csv(FIG1E_COORDS, float_precision='round_trip')
    mu, comps = pca_real(vehicle, measured)
    proj = lambda X: (np.asarray(X, np.float64) - mu) @ comps.T          # noqa: E731
    dev = {}
    for grp, X in (('vehicle', vehicle), ('measured', measured), (GROUP[arm], final)):
        dev[grp] = float(np.abs(proj(X) - ref[ref['group'] == grp][['PC1', 'PC2']].values).max())
    print('[gate] coordinates against the Fig. 1e file: ' + ', '.join('%s %.1e' % kv for kv in dev.items()))
    if dev['vehicle'] > 1e-8 or dev['measured'] > 1e-8 or dev[GROUP[arm]] > TOL_COORD:
        fail('the cells do not fall on the coordinates of the Fig. 1e file')
    n = len(steps)
    idx = [int(round(k * n / float(N_FRAMES - 1))) for k in range(N_FRAMES - 1)]     # 50 equal intervals
    if len(set(idx)) != len(idx):
        fail('frame steps are not distinct')
    frames = [steps[i] for i in idx] + [final]
    t = [rec['t'][i] for i in idx] + [float('nan')]
    coords = np.stack([proj(X) for X in frames])
    spread = np.array([pdist(np.asarray(X, np.float64)).mean() for X in frames])
    zeros = np.array([float((X == 0).mean() * 100.0) for X in frames])
    negative = np.array([float((X < 0).mean() * 100.0) for X in frames])
    dist = np.array([energy(X, measured) for X in frames])
    f_npz, f_json = os.path.join(out, 'video_steps_%s.npz' % arm), os.path.join(out, 'video_steps_%s.json' % arm)
    np.savez_compressed(f_npz, coords=coords, step=np.array(idx + [n]), t=np.array(t), spread=spread,
                        zero_percent=zeros, negative_percent=negative, energy_to_measured=dist,
                        measured=proj(measured), vehicle=proj(vehicle))
    summary = dict(rule='see the header of make_video_steps.py (approved 30 Nov 2026)', arm=arm, condition=COND,
                   split=SPLIT, seed=SEED, i_cond=rec.get('i_cond'), model_calls=n, frames=N_FRAMES, frame_steps=idx + [n],
                   last_step_largest_difference=dev_final, last_step_identical=bool(np.array_equal(final, np.asarray(stored_pred, np.float32))),
                   coordinate_differences=dev, first_frame=dict(spread=float(spread[0]), energy=float(dist[0])),
                   last_frame=dict(spread=float(spread[-1]), zero_percent=float(zeros[-1]), energy=float(dist[-1])), **extra)
    json.dump(summary, open(f_json, 'w'), indent=1)
    print('[frames] %d frames at steps %s ... %s; spread first %.2f, last %.2f; energy to measured first %.3f, last %.3f'
          % (N_FRAMES, idx[:3], (idx + [n])[-2:], spread[0], spread[-1], dist[0], dist[-1]))
    for q in (f_npz, f_json):
        print('[out] %s  md5 %s' % (q, md5(q)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', required=True, choices=['base', 'recipe'])
    ap.add_argument('--code', required=True, help='folder holding the code of the evaluation commit')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    arm, code, out = a.arm, os.path.abspath(a.code), os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    for q in ('video_steps_%s.npz' % arm, 'video_steps_%s.json' % arm):
        if os.path.exists(os.path.join(out, q)):
            fail('%s exists in %s; this script never overwrites an output' % (q, out))
    me = os.path.abspath(__file__)
    tag = 's15_%s_%s_seed_%d' % (SPLIT, arm, SEED)
    pv = json.load(open(os.path.join(W, 'provenance', 's15ev_%s.json' % tag)))
    for key, rel in CODE_FILES.items():                              # a. the code of the scored run
        if sha256(os.path.join(code, rel)) != pv[key]:
            fail('%s in %s is not the file of the scored run (sha256)' % (rel, code))
    ckpt = pv['checkpoint']
    if sha256(ckpt) != pv['checkpoint_sha256']:
        fail('the model file differs from the scored run (sha256)')
    f_pc = os.path.join(W, 'tahoe_results', 'vectors_%s_pc.npz' % tag)
    if sha256(f_pc) != pv['per_cell_sha256']:
        fail('the stored cells differ from the scored run (sha256)')
    pc = np.load(f_pc, allow_pickle=True)
    j = np.where(np.array([str(x) for x in pc['cond']]) == COND)[0]
    if len(j) != 1:
        fail('condition %s not found once in the stored cells' % COND)
    stored_pred, stored_true = pc['pred'][int(j[0])], pc['true'][int(j[0])]
    print('[checks] %s: code files, model file and stored cells equal the provenance record (commit %s, node %s)'
          % (tag, str(pv.get('commit'))[:12], pv.get('node')))
    rec = collect(arm, code, ckpt)
    import torch
    extra = dict(provenance_commit=pv.get('commit'), scored_node=pv.get('node'), this_node=os.uname().nodename,
                 gpu=(torch.cuda.get_device_name(0) if torch.cuda.is_available() else None), torch=torch.__version__,
                 code_folder=code, checkpoint_sha256=pv['checkpoint_sha256'], per_cell_sha256=pv['per_cell_sha256'],
                 script_md5=md5(me))
    finish(arm, rec, stored_pred, stored_true, out, extra)
    print('DONE %s' % arm)


if __name__ == '__main__':
    main()
