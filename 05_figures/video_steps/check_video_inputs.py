#!/usr/bin/env python3
"""
check_video_inputs.py  -  read-only check before the Supplementary Video job (item 7; rule approved by Noha on
                          30 Nov 2026). Standard library only: safe on a login node. Nothing is written or changed.

PURPOSE
-------
The video job must generate the cells of the Fig. 1e condition again, with the SAME code and checkpoints as the scored
runs (split 1, seed 0, original and rewired model), while recording every sampling step. Before writing that job we
must know where that exact code is today: the main checkout is now on another branch, so the evaluation code may sit
only in the manuscript worktree. This script finds out and prints everything the job will rely on.

LOGIC
-----
For each of the two runs (s15_drug_split_1_base_seed_0, s15_drug_split_1_recipe_seed_0):
1. Read its provenance record (provenance/s15ev_<TAG>.json in the evaluation folder): sampler, steps, guidance, node,
   commit, checkpoint path, and the sha256 it recorded for the checkpoint and for each code file.
2. Checkpoint: present, and its sha256 equal to the recorded one.
3. Code files (the two harness files, their two sources, sample_squidiff.py, Squidiff/flow_matching.py): sha256 in
   each candidate folder (main checkout and manuscript worktree) against the recorded values.
4. Git: branch and commit of each candidate folder; which files under Squidiff/ (the model package) and which of the
   harness files differ between the recorded evaluation commit and the folder's files as they are now.
5. The four places where the video job will hook into the harness text (to record the steps without editing any
   file): each must occur exactly once.
6. The stored generated cells of the Fig. 1e condition are present in the per-cell files (names only; the arrays are
   not loaded here).
"""
import hashlib
import json
import os
import subprocess
import zipfile

W = '/scratch/ni2071/Diffusion/Squidiff_git/Squidiff'          # folder of the Step 15 evaluation (main checkout)
W_MS = '/scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms'    # manuscript worktree (branch step15-tahoe)
TAGS = ('s15_drug_split_1_base_seed_0', 's15_drug_split_1_recipe_seed_0')
CODE = {'harness_base_sha256': 'leakage_test_base_tahoe.py', 'harness_fm_sha256': 'leakage_test_fm_tahoe.py',
        'harness_src_sha256': 'leakage_test_base_sciplex_array.py', 'fm_src_sha256': 'leakage_test_fm_sciplex.py',
        'sampler_sha256': 'sample_squidiff.py', 'flow_matching_sha256': 'Squidiff/flow_matching.py'}
ANCHORS = {'leakage_test_base_tahoe.py': [
               '    for i_cond, cond in enumerate(np.unique(keys)):\n',
               '        _pcB = decode(zB)\n',
               '    sampler = sample_squidiff.sampler(model_path, GENE_SIZE, GENE_SIZE, True)\n',
               '# ---- persist per-condition results (added 2026-07-27) ----\n'],
           'leakage_test_fm_tahoe.py': ['exec(_src)\n']}


def sha256(path):
    m = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            m.update(chunk)
    return m.hexdigest()


def git(folder, *args):
    r = subprocess.run(['git', '-C', folder] + list(args), capture_output=True, text=True)
    return (r.stdout.strip() or r.stderr.strip())


def main():
    commits = set()
    for tag in TAGS:
        p = os.path.join(W, 'provenance', 's15ev_%s.json' % tag)
        print('=' * 100)
        print('[run] %s' % tag)
        if not os.path.isfile(p):
            print('  MISSING provenance record %s' % p)
            continue
        pv = json.load(open(p))
        print('  provenance: sampler %s | nfe %s | guidance_w %s | fm_source %s | arm %s | node %s | commit %s'
              % (pv.get('sampler'), pv.get('nfe'), pv.get('guidance_w'), pv.get('fm_source'), pv.get('arm'),
                 pv.get('node'), str(pv.get('commit'))[:12]))
        commits.add(pv.get('commit'))
        ck = pv.get('checkpoint')
        if ck and os.path.isfile(ck):
            ok = sha256(ck) == pv.get('checkpoint_sha256')
            print('  checkpoint: %s (%.1f MB) sha256 %s' % (ck, os.path.getsize(ck) / 1e6, 'EQUAL to the record' if ok else 'DIFFERENT'))
            for extra in ('.encoding.json', '.mode.json'):
                print('    sidecar %s: %s' % (extra, 'present' if os.path.isfile(ck + extra) else 'absent'))
        else:
            print('  checkpoint MISSING: %s' % ck)
        for folder in (W, W_MS):
            line = []
            for key, rel in CODE.items():
                q = os.path.join(folder, rel)
                state = 'absent' if not os.path.isfile(q) else ('equal' if sha256(q) == pv.get(key) else 'DIFFERENT')
                line.append('%s %s' % (rel, state))
            print('  code in %s:\n      %s' % (folder, '; '.join(line)))
        pc = os.path.join(W, 'tahoe_results', 'vectors_%s_pc.npz' % tag)
        if os.path.isfile(pc):
            print('  per-cell file: %s (%.1f MB), arrays %s' % (pc, os.path.getsize(pc) / 1e6, zipfile.ZipFile(pc).namelist()))
        else:
            print('  per-cell file MISSING: %s' % pc)
    print('=' * 100)
    for folder in (W, W_MS):
        print('[git] %s: branch %s, commit %s' % (folder, git(folder, 'rev-parse', '--abbrev-ref', 'HEAD'),
                                                  git(folder, 'rev-parse', '--short', 'HEAD')))
        for c in sorted(x for x in commits if x):
            # files that differ between the evaluation commit and the folder as it is now (working tree included)
            d = git(folder, 'diff', '--name-only', c, '--', 'Squidiff', 'sample_squidiff.py',
                    'leakage_test_base_tahoe.py', 'leakage_test_fm_tahoe.py')
            print('  differs from evaluation commit %s in: %s' % (c[:12], d.replace('\n', ', ') if d else 'NOTHING (identical)'))
        for name, anchors in ANCHORS.items():
            q = os.path.join(folder, name)
            if not os.path.isfile(q):
                print('  %s: absent' % name)
                continue
            src = open(q).read()
            print('  %s: hook places found %s (each must be 1)' % (name, [src.count(a) for a in anchors]))
    print('=' * 100)
    print('[gpu] partitions with GPUs you can use (sinfo):')
    print(subprocess.run("sinfo -h -o '%P %G %a' | grep -i gpu | sort -u | head -12", shell=True, capture_output=True,
                         text=True).stdout.strip())
    print('DONE (nothing was written)')


if __name__ == '__main__':
    main()
