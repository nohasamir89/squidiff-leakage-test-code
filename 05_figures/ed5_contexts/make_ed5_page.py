#!/usr/bin/env python3
"""
make_ed5_page.py  -  builds the single-file interactive page for Extended Data Fig. 5 ("Plate Rank Explorer").

PURPOSE
-------
One HTML file that opens with a double click and works offline: the four rank matrices and the three mean ranks of
Fig. 5a for each of the 42 cell line x dose contexts of split 1. It is made only from the outputs of
make_ed5_contexts.py (Jubail job 19619846); nothing is computed from cells here.

LOGIC
-----
1. Inputs, checked by md5: ed5_heatmaps.npz and ed5_context_numbers.csv (outputs of make_ed5_contexts.py), and the
   page template ed5_page_template.html (layout, styles and the drawing code; it reads its data from one JSON block).
2. Data block: one record per context (key, cell line, dose, plates and compounds in display order, the four seed-0
   matrices, the three numbers of every arm and seed). A rank is 1 - k/(nc - 1) with k a multiple of one half and nc
   the number of candidates of the row, so each square is stored exactly as the whole number 2k (one byte; 255 = not a
   candidate) and the page rebuilds the rank from it. Check: every rebuilt rank equals the job's value (float32 file,
   difference below 1e-6). The three numbers are written with 4 decimals.
3. Output: the template with the data block put in place of its marker -> ed5_plate_rank_explorer.html. No outside
   file, font or script is loaded by the page.
   Usage: python make_ed5_page.py --in <folder with the two job outputs> --out ed5_plate_rank_explorer.html
"""
import argparse
import base64
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
MD5 = {'ed5_heatmaps.npz': 'e634bff26144152a47d9a90b58d377a4',
       'ed5_context_numbers.csv': '1415556dce6fef2c71d1c1a84b67c5b2'}
ARMS = ('duplicate', 'recipe', 'base', 'ctrl_line')
MARKER = '/*__ED5_DATA__*/[]'


def md5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--in', dest='src', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    for f, want in MD5.items():
        if md5(os.path.join(a.src, f)) != want:
            sys.exit('FATAL: %s is not the output of job 19619846 (md5 differs)' % f)
    z = np.load(os.path.join(a.src, 'ed5_heatmaps.npz'))
    num = pd.read_csv(os.path.join(a.src, 'ed5_context_numbers.csv'), dtype={'seed': str})
    recs, worst = [], 0.0
    for k, key in enumerate([str(x) for x in z['context_keys']]):
        t = '%02d' % k
        rec = dict(key=key, line=key.split('|')[0], dose=float(key.split('|')[1]),
                   plates=[int(p) for p in z['plate_' + t]], compounds=[str(c) for c in z['compound_' + t]],
                   arms={}, numbers={})
        for arm in ARMS:
            R = z['rank_%s_%s' % (t, arm)].astype(np.float64)
            ok = np.isfinite(R)
            nc = ok.sum(1, keepdims=True)                              # candidates of each row
            v = np.where(ok, np.rint(np.where(ok, (1 - R) * (nc - 1) * 2, 0)), 255)   # 2k as a whole number
            assert v[ok].max() < 255
            back = 1 - v / (2.0 * (nc - 1))
            worst = max(worst, float(np.abs(np.where(ok, back - R, 0)).max()))
            rec['arms'][arm] = base64.b64encode(v.astype(np.uint8).tobytes()).decode()
            q = num[(num.context == key) & (num.arm == arm)]
            rec['numbers'][arm] = {r.seed: [round(r.own_mean, 4), round(r.same_plate_mean, 4),
                                            round(r.other_plates_mean, 4)] for r in q.itertuples()}
        recs.append(rec)
    if worst > 1e-6:
        sys.exit('FATAL: stored ranks differ from the job output by %.1e' % worst)
    tpl = open(os.path.join(HERE, 'ed5_page_template.html'), encoding='utf-8').read()
    if tpl.count(MARKER) != 1:
        sys.exit('FATAL: the template must hold the data marker exactly once')
    data = json.dumps(recs, separators=(',', ':')).replace('</', '<\\/')   # safe inside a script block
    open(a.out, 'w', encoding='utf-8').write(tpl.replace(MARKER, data))
    print('contexts %d; max |stored rank - job rank| %.1e; wrote %s (%.2f MB, md5 %s)'
          % (len(recs), worst, a.out, os.path.getsize(a.out) / 1e6, md5(a.out)))


if __name__ == '__main__':
    main()
