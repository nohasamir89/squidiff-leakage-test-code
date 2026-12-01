#!/usr/bin/env python3
"""
make_video.py  -  draws the Supplementary Video (item 7) from the outputs of make_video_steps.py (Jubail job 19621074).

PURPOSE
-------
Show how each model makes the cells of the Fig. 1e condition (SW480, artesunate, 50 nM, plate 4; split 1, seed 0):
left the original model (diffusion sampler, 1,000 steps), right the rewired model (flow matching, 50 steps). Both start
from the same random noise. The video adds no result; its last frame is Fig. 1e.

LOGIC
-----
1. Inputs (md5 checked, the values printed by the job): in/video_steps_base.npz and in/video_steps_recipe.npz
   (51 frames each: 50 evenly spaced steps and the final cells; coordinates on the two axes of Fig. 1e; per frame
   the spread, the energy distance to the measured cells, the shares of zero and of negative entries), and the two
   json summaries (the job's gates: last step identical to the stored cells of the scored run).
2. Frame of each panel = the frame of Fig. 1e (range of the real cells plus 8 %). The measured cells are drawn in
   grey in both panels. Cells of a model outside the frame are drawn as open triangles just inside the edge they lie
   beyond, and counted, as in Fig. 1e.
3. Video frame k (k = 0..50) shows data frame k of both models, so the two are compared at the same FRACTION of
   their process (step 20 k of 1,000 on the left, step k of 50 on the right). Under each panel: the step, the spread
   (with the measured cells' value) and the distance to the measured cells, all read from the job's file.
   The last frame is the finished cells (negative values set to zero by the sampler, as in the scored run).
4. Timing: first frame held 1.5 s, then 5 data frames per second, last frame held 4 s; 1280 x 720, 30 frames per
   second, H.264. Usage: python make_video.py [--stills]   (--stills writes three check pictures and no video)
"""
import argparse
import hashlib
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.animation import FFMpegWriter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# inputs: beside this script (as in the code package) or in a sub-folder in/
IN = HERE if os.path.isfile(os.path.join(HERE, 'video_steps_base.npz')) else os.path.join(HERE, 'in')
# typeface of the figures (Liberation Sans): the assembled-figures folder if it is there; otherwise matplotlib's
# default sans-serif is used and the picture is the same apart from the letter shapes
FONT_DIRS = ['/home/claude/figs_build/final_test/research/figures/assembled_figures/fonts',
             os.path.join(HERE, '..', 'assembled_figures', 'fonts')]
MD5 = {'video_steps_base.npz': '4480dc0c207bfa4840e7fefcdbd75c90', 'video_steps_base.json': '98fc763ce3f1aba1b4b9445482d42c05',
       'video_steps_recipe.npz': 'fd93550f31dbe7c1b6d5f772ffaa553d', 'video_steps_recipe.json': '84b2ab6c384ebc2bfb57adcf6f2abda3'}
ARMS = (('base', 'Original model', '#b23a48', 'diffusion sampler, 1,000 steps'),
        ('recipe', 'Rewired model', '#7a3e9d', 'flow matching, 50 steps'))
INK, INK2, MUTED, REF, EDGE = '#222222', '#52514e', '#898781', '#c9c7c0', '#bdbdbd'
W_PX, H_PX, DPI, FPS = 1280, 720, 160, 30


def md5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()


def load():
    for f, want in MD5.items():
        if md5(os.path.join(IN, f)) != want:
            sys.exit('FATAL: %s md5 changed' % f)
    d = {}
    for arm, _t, _c, _s in ARMS:
        z = np.load(os.path.join(IN, 'video_steps_%s.npz' % arm))
        s = json.load(open(os.path.join(IN, 'video_steps_%s.json' % arm)))
        assert s['last_step_identical'] is True and s['frames'] == 51 and z['coords'].shape == (51, 200, 2)
        d[arm] = (z, s)
    a, b = d['base'][0], d['recipe'][0]
    assert np.array_equal(a['measured'], b['measured']) and np.array_equal(a['vehicle'], b['vehicle'])
    assert np.array_equal(a['coords'][0], b['coords'][0])            # both start from the same noise
    return d


def draw(fig, axes, texts, d, k):
    real = np.vstack([d['base'][0]['vehicle'], d['base'][0]['measured']])
    lo, hi = real.min(0), real.max(0)
    pad = 0.08 * (hi - lo)
    lo, hi = lo - pad, hi + pad                                       # the frame of Fig. 1e
    span = hi - lo
    for ax, (arm, title, col, sub), tx in zip(axes, ARMS, texts):
        z, s = d[arm]
        ax.cla()
        ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(EDGE); sp.set_linewidth(0.8)
        ax.scatter(z['measured'][:, 0], z['measured'][:, 1], s=10, c=REF, lw=0, zorder=1)
        P = z['coords'][k]
        inside = np.all((P >= lo) & (P <= hi), axis=1)
        ax.scatter(P[inside, 0], P[inside, 1], s=10, c=col, lw=0, zorder=2, alpha=0.9)
        for x, y in P[~inside]:                                       # off-frame cells, as in Fig. 1e
            ex = max(0.0, x - hi[0], lo[0] - x) / span[0]
            ey = max(0.0, y - hi[1], lo[1] - y) / span[1]
            m = ('>' if x > hi[0] else '<') if ex >= ey else ('^' if y > hi[1] else 'v')
            px = min(max(x, lo[0] + 0.02 * span[0]), hi[0] - 0.02 * span[0])
            py = min(max(y, lo[1] + 0.03 * span[1]), hi[1] - 0.03 * span[1])
            ax.scatter([px], [py], s=16, marker=m, facecolors='none', edgecolors=col, linewidths=0.8, zorder=3)
        n_steps = s['model_calls']
        step = int(z['step'][k])
        last = (k == len(z['step']) - 1)
        tx['title'].set_text(title); tx['title'].set_color(col)
        tx['sub'].set_text(sub)
        tx['step'].set_text(('Finished cells' if last else 'Step %s of %s' % (format(step, ','), format(n_steps, ','))))
        tx['num'].set_text('Spread %.1f      Distance to measured cells %.2f%s'
                           % (z['spread'][k], z['energy_to_measured'][k],
                              ('      %d off frame' % int((~inside).sum())) if (~inside).any() else ''))
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stills', action='store_true')
    args = ap.parse_args()
    d = load()
    fonts = next((q for q in FONT_DIRS if os.path.isdir(q)), None)
    if fonts:
        for f in os.listdir(fonts):
            if f.endswith('.ttf'):
                font_manager.fontManager.addfont(os.path.join(fonts, f))
        plt.rcParams.update({'font.family': 'Liberation Sans'})
    else:
        print('[note] Liberation Sans not found; using the default sans-serif typeface')
    fig = plt.figure(figsize=(W_PX / DPI, H_PX / DPI), dpi=DPI, facecolor='white')
    fig.text(0.04, 0.955, 'How each model generates the cells of one held-out condition', fontsize=13, color=INK, va='top')
    fig.text(0.04, 0.895, 'SW480, artesunate 50 nM, plate 4 (the condition of Fig. 1e). Both models start from the same '
             'random noise. Grey: measured treated cells.', fontsize=8, color=MUTED, va='top')
    axes, texts = [], []
    for j in range(2):
        x0 = 0.04 + j * 0.49
        ax = fig.add_axes([x0, 0.17, 0.43, 0.59])
        axes.append(ax)
        texts.append(dict(title=fig.text(x0, 0.815, '', fontsize=11, fontweight='bold', va='bottom'),
                          sub=fig.text(x0 + 0.43, 0.815, '', fontsize=8, color=MUTED, va='bottom', ha='right'),
                          step=fig.text(x0, 0.135, '', fontsize=10, color=INK, va='top'),
                          num=fig.text(x0, 0.088, '', fontsize=8.5, color=INK2, va='top')))
    fig.text(0.04, 0.012, 'Axes: first two principal components of the real cells of the condition, as in Fig. 1e. '
             'Spread: mean distance between two cells (measured cells: 11.7). Triangles: cells outside the frame.',
             fontsize=6.5, color=MUTED, va='bottom')
    os.makedirs(os.path.join(HERE, 'out'), exist_ok=True)
    if args.stills:
        for k in (0, 25, 50):
            draw(fig, axes, texts, d, k)
            fig.savefig(os.path.join(HERE, 'out', 'still_%02d.png' % k), dpi=DPI)
        print('stills written')
        return
    order = [0] * int(1.5 * FPS) + [k for k in range(1, 50) for _ in range(FPS // 5)] + [50] * (4 * FPS)
    out = os.path.join(HERE, 'out', 'Supplementary_Video_1.mp4')
    tmp = out.replace('.mp4', '.tmp.mp4')
    w = FFMpegWriter(fps=FPS, codec='libx264', extra_args=['-crf', '18', '-preset', 'veryfast', '-pix_fmt', 'yuv420p'])
    with w.saving(fig, tmp, dpi=DPI):
        prev = None
        for k in order:
            if k != prev:
                draw(fig, axes, texts, d, k)
                prev = k
            w.grab_frame()
    os.replace(tmp, out)
    print('wrote %s: %d video frames = %.1f s, md5 %s' % (out, len(order), len(order) / float(FPS), md5(out)))


if __name__ == '__main__':
    main()
