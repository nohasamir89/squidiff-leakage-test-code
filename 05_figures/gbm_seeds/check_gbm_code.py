#!/usr/bin/env python3
"""
check_gbm_code.py  -  read-only look at the glioblastoma code copy, before the check run "C" is designed
                      (Noha's choice of 1 Dec 2026: A + C). Standard library only: safe on a login node.
                      Nothing is written, changed or submitted.

PURPOSE
-------
The glioblastoma models of the manuscript were trained with a separate code copy (Squidiff_gbm) whose encoder also
receives a learned embedding of the cell type; the released Squidiff code has no such input. Check "C" will retrain
ONE model (200 genes, the reproduction of the published analysis) WITHOUT that embedding and evaluate it the same
way. Before writing that job, and before the code copy is added to the public package, we must see:
  - where the embedding enters the code and whether a switch already turns it off;
  - how the existing 200-gene model was trained (arguments, seed, steps, node, duration);
  - which files (data, checkpoint, evaluation script and its log) the check must reuse.

LOGIC
-----
1. Code copy /scratch/ni2071/Diffusion/Squidiff_gbm: present? a git repository? branch, commit, remote, uncommitted
   files. sha256 of its main files.
2. Every line of the code copy that mentions the cell-type embedding (cell_id, n_cell_lines, cell_emb), with file
   name and line number, so that the place and the switch can be read without opening the files.
3. The arguments of train_squidiff.py (lines of its argument defaults) and the lines on seeds.
4. Run folder /scratch/ni2071/Diffusion/gbm_run_200: its scripts, logs and checkpoints (name, size, date); the first
   40 lines and the last 12 lines of the newest training log; the last 30 lines of the newest evaluation log.
5. Data folder /scratch/ni2071/Diffusion/datasets_gbm_paper_200: files and sizes (the arrays are not opened).
6. The unpatched source for comparison, if present: the same search (step 2) in the main Squidiff checkout, to show
   whether the embedding exists there too.
"""
import hashlib
import os
import re
import subprocess
import time

GBM = '/scratch/ni2071/Diffusion/Squidiff_gbm'                    # the code copy used for the glioblastoma models
RUN = '/scratch/ni2071/Diffusion/gbm_run_200'                     # run folder of the 200-gene reproduction model
DATA = '/scratch/ni2071/Diffusion/datasets_gbm_paper_200'         # its data files
MAIN = '/scratch/ni2071/Diffusion/Squidiff_git/Squidiff_ms'       # manuscript worktree (released code + rewiring)
WORDS = re.compile(r'cell_id|n_cell_lines|cell_emb|CELL_LINE_TO_ID')
MAX_LINES = 90                                                    # cap of printed matches per folder


def sha256(path):
    m = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            m.update(chunk)
    return m.hexdigest()[:16]


def git(folder, *args):
    r = subprocess.run(['git', '-C', folder] + list(args), capture_output=True, text=True)
    return (r.stdout.strip() or r.stderr.strip())


def py_files(folder):
    """Python files of the code copy: the top folder and the package folder Squidiff/ (no deeper, no caches)."""
    out = []
    for sub in ('', 'Squidiff'):
        d = os.path.join(folder, sub)
        if os.path.isdir(d):
            out += [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.endswith('.py')]
    return out


def show_matches(folder, label):
    print('[%s] lines that mention the cell-type embedding in %s' % (label, folder))
    n = 0
    for p in py_files(folder):
        try:
            lines = open(p, errors='replace').read().split('\n')
        except OSError as e:
            print('  cannot read %s: %s' % (p, e))
            continue
        for i, line in enumerate(lines, 1):
            if WORDS.search(line):
                n += 1
                if n <= MAX_LINES:
                    print('  %s:%d: %s' % (os.path.relpath(p, folder), i, line.rstrip()[:150]))
    print('  -> %d matching lines%s' % (n, '' if n <= MAX_LINES else ' (first %d shown)' % MAX_LINES))


def listing(folder, pattern=None):
    if not os.path.isdir(folder):
        print('  MISSING folder %s' % folder)
        return []
    rows = []
    for f in sorted(os.listdir(folder)):
        p = os.path.join(folder, f)
        if os.path.isfile(p) and (pattern is None or re.search(pattern, f)):
            rows.append((os.path.getmtime(p), f, os.path.getsize(p)))
    for t, f, s in rows:
        print('  %-46s %12.1f kB  %s' % (f, s / 1e3, time.strftime('%Y-%m-%d %H:%M', time.localtime(t))))
    return [os.path.join(folder, f) for _t, f, _s in sorted(rows)]


def head_tail(path, n_head, n_tail):
    lines = open(path, errors='replace').read().split('\n')
    print('  --- %s (%d lines) ---' % (path, len(lines)))
    for line in lines[:n_head]:
        print('  | ' + line[:170])
    if n_tail and len(lines) > n_head:
        print('  | ...')
        for line in lines[-n_tail:]:
            print('  | ' + line[:170])


def main():
    bar = '=' * 100
    print(bar)
    print('[1] code copy %s: %s' % (GBM, 'present' if os.path.isdir(GBM) else 'MISSING'))
    if os.path.isdir(GBM):
        if os.path.isdir(os.path.join(GBM, '.git')) or os.path.isfile(os.path.join(GBM, '.git')):
            print('  git: branch %s, commit %s, remote %s' % (git(GBM, 'rev-parse', '--abbrev-ref', 'HEAD'),
                                                               git(GBM, 'rev-parse', '--short', 'HEAD'),
                                                               git(GBM, 'remote', 'get-url', 'origin')))
            st = git(GBM, 'status', '--short').split('\n')
            print('  uncommitted or untracked entries: %d' % len([x for x in st if x.strip()]))
            for x in st[:25]:
                print('    ' + x)
            print('  files changed against the last commit: %s' % (git(GBM, 'diff', '--stat', 'HEAD').split('\n')[-1]))
        else:
            print('  not a git repository')
        for p in py_files(GBM):
            print('  %-44s %8.1f kB  sha256 %s' % (os.path.relpath(p, GBM), os.path.getsize(p) / 1e3, sha256(p)))
    print(bar)
    if os.path.isdir(GBM):
        show_matches(GBM, '2')
        print(bar)
        t = os.path.join(GBM, 'train_squidiff.py')
        if os.path.isfile(t):
            print('[3] train_squidiff.py: argument defaults and seed lines')
            for i, line in enumerate(open(t, errors='replace').read().split('\n'), 1):
                if re.search(r'seed|add_argument|defaults|=\s*(True|False|None|\d)', line) and len(line) < 170 \
                        and re.search(r'seed|gene_size|output_dim|drug|cell|batch|lr|steps|interval|dim|class', line):
                    print('  %d: %s' % (i, line.rstrip()))
        print(bar)
    print('[4] run folder %s' % RUN)
    listing(RUN)
    print('  results/:')
    listing(os.path.join(RUN, 'results'))
    print('  logs/:')
    logs = listing(os.path.join(RUN, 'logs'))
    train = [p for p in logs if re.search(r'squidiff_200_\d+\.out$', p)]
    evals = [p for p in logs if re.search(r'eval_200.*\.out$', p)]
    if train:
        head_tail(max(train, key=os.path.getmtime), 40, 12)
    if evals:
        head_tail(max(evals, key=os.path.getmtime), 0, 0)
        for line in open(max(evals, key=os.path.getmtime), errors='replace').read().split('\n')[-30:]:
            print('  | ' + line[:170])
    print(bar)
    print('[5] data folder %s' % DATA)
    listing(DATA)
    print(bar)
    if os.path.isdir(MAIN):
        show_matches(MAIN, '6')
    else:
        print('[6] %s not found' % MAIN)
    print(bar)
    print('DONE (nothing was written)')


if __name__ == '__main__':
    main()
