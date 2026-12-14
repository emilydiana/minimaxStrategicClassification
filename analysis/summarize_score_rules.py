"""
Summarizes analysis/score_rules_exact.py output for the paper: prints the LaTeX rows of the
exact-benchmark table and the headline numbers quoted in the text, and draws the comparison figure.

Usage: python analysis/summarize_score_rules.py RESULTS_DIR [FIGURE.png] [FULL_RERUN_DIR]
RESULTS_DIR holds the *.jsonl files written by score_rules_exact.py. The runs of Algorithm 1 with the Robust PRC
heuristic on the same splits are read from FULL_RERUN_DIR/ours/ (written by full_rerun.py) when that folder
is given, and otherwise from RESULTS_DIR/heuristic/ (written by robust_prc_train_test.py).
"""
import sys, os, json, glob, collections
import numpy as np

res_dir = sys.argv[1]
fig_path = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != '-' else None
full_dir = sys.argv[3] if len(sys.argv) > 3 else None
rows = [json.loads(l) for f in sorted(glob.glob(os.path.join(res_dir, '*.jsonl'))) for l in open(f)]
if full_dir:
    exact_taus = {r['tau'] for r in rows}
    heur = []
    for f in sorted(glob.glob(os.path.join(full_dir, 'ours', '*.jsonl'))):
        for l in open(f):
            r = json.loads(l)
            if r['learner'] == 'ours' and r['tau'] in exact_taus:
                heur.append(dict(dataset=r['dataset'], fracs=r['fracs'], tau=r['tau'], seed=r['seed'], T=r['T'],
                                 ours_train=max(r['tr_group_err']), ours_test=max(r['te_group_err'])))
else:
    heur = [json.loads(l) for f in sorted(glob.glob(os.path.join(res_dir, 'heuristic', '*.jsonl'))) for l in open(f)]

A = collections.defaultdict(dict)       # (dataset, fracs, class, tau) -> seed -> record
for r in rows:
    A[(r['dataset'], tuple(r['fracs']), r['cls'], r['tau'])][r['seed']] = r
H = collections.defaultdict(dict)       # (dataset, fracs, tau) -> seed -> record
for r in heur:
    H[(r['dataset'], tuple(r['fracs']), r['tau'])][r['seed']] = r
DATASETS = ['Heart', 'Credit', 'COMPAS', 'Communities']


def mean(D, key, seeds=None):
    return float(np.mean([D[s][key] for s in (seeds or D)]))


def fmt_profile(p):
    return '$(' + ','.join(('%g' % v) for v in p) + ')$'


# ---------------------------------------------------------------- table (tau = 3, menu class)
TAU = 3.0
print('%% LaTeX rows: dataset & f & train: naive, lottery, Alg. 1, single rule, Robust PRC & test: naive, lottery, single rule, Robust PRC')
for ds in DATASETS:
    profiles = sorted({k[1] for k in A if k[0] == ds}, key=lambda p: (len(set(p)) > 1, p))
    for p in profiles:
        a = A[(ds, p, 'menu', TAU)]; h = H[(ds, p, TAU)]
        assert sorted(a) == sorted(h), 'exact and heuristic runs must use the same splits'
        vals = [mean(a, c) for c in ('naive_rand_train', 'opt_rand_train', 'alg1_train', 'opt_det_train')] + [mean(h, 'ours_train')]
        vals += [mean(a, c) for c in ('naive_rand_test', 'opt_rand_test', 'opt_det_test')] + [mean(h, 'ours_test')]
        print('%s & %s & %s \\\\' % (ds, fmt_profile(p), ' & '.join('%.3f' % v for v in vals)))

# ---------------------------------------------------------------- headline numbers
menu = {k: v for k, v in A.items() if k[2] == 'menu'}
single = {k: v for k, v in A.items() if k[2] == 'single'}
unequal = lambda k: len(set(k[1])) > 1 and k[3] > 0
equal = lambda k: len(set(k[1])) == 1 and k[3] > 0

print('\n% runs:', len(rows), '| menu sizes K:', {ds: max(r['K'] for k in menu if k[0] == ds for r in menu[k].values()) for ds in DATASETS},
      '| rules:', {ds: max(r['n_rules'] for k in menu if k[0] == ds for r in menu[k].values()) for ds in DATASETS})
gap = [abs(r['naive_rand_train'] - r['opt_rand_train']) for k in menu if equal(k) for r in menu[k].values()]
gap += [abs(r['naive_rand_test'] - r['opt_rand_test']) for k in menu if equal(k) for r in menu[k].values()]
print('%% equal budgets: max |naive - optimum| over %d comparisons = %.1e' % (len(gap), max(gap)))
for tau in range(1, 7):
    ks = [k for k in menu if unequal(k) and k[3] == tau]
    tr = [mean(menu[k], 'naive_rand_train') - mean(menu[k], 'opt_rand_train') for k in ks]
    te = [mean(menu[k], 'naive_rand_test') - mean(menu[k], 'opt_rand_test') for k in ks]
    print('%% unequal budgets, tau=%d: naive minus optimum, train mean %.3f [%.3f, %.3f]; test mean %.3f [%.3f, %.3f]; optimum better on test in %d/%d profiles'
          % (tau, np.mean(tr), min(tr), max(tr), np.mean(te), min(te), max(te), sum(t > 0 for t in te), len(te)))
n_uneq = sum(1 for k in menu if unequal(k))
behind = [(k, mean(menu[k], 'naive_rand_test') - mean(menu[k], 'opt_rand_test'),
           mean(menu[k], 'naive_rand_train') - mean(menu[k], 'opt_rand_train')) for k in sorted(menu) if unequal(k)]
behind = [b for b in behind if b[1] < 0]
print('%% unequal budgets: naive ahead on test in %d of %d combinations of profile and budget:' % (len(behind), n_uneq))
for k, te, tr in behind:
    print('%%     %s %s tau=%g: test %.3f, train %.3f' % (k[0], fmt_profile(k[1]), k[3], te, tr))
print('% ratio of naive to optimal lottery (test) at tau=6: ' + '; '.join(
    '%s %s %.2f' % (k[0], fmt_profile(k[1]), mean(menu[k], 'naive_rand_test') / mean(menu[k], 'opt_rand_test'))
    for k in sorted(menu) if unequal(k) and k[3] == 6))
ex = [r['alg1_train'] - r['opt_rand_train'] for k in menu for r in menu[k].values()]
ext = [abs(r['alg1_test'] - r['opt_rand_test']) for k in menu for r in menu[k].values()]
print('%% Algorithm 1 (exact oracle, T=%d) minus LP value on train: mean %.4f, max %.4f; |test difference| mean %.4f'
      % (rows[0]['T'], np.mean(ex), max(ex), np.mean(ext)))
pd = [(r['opt_det_train'] - r['opt_rand_train'], r['opt_det_train'] / r['opt_rand_train'], r['opt_rand_support'], r['G'],
       r['opt_det_test'] - r['opt_rand_test']) for k in menu for r in menu[k].values()]
print('%% price of derandomization on train: mean %.3f, max %.3f, max ratio %.2f; on test: mean %.3f, single rule better in %.0f%% of %d instances; '
      'lottery support counts %s (never above G: %s)'
      % (np.mean([x[0] for x in pd]), max(x[0] for x in pd), max(x[1] for x in pd), np.mean([x[4] for x in pd]),
         100 * np.mean([x[4] < -1e-12 for x in pd]), len(pd),
         dict(sorted(collections.Counter(x[2] for x in pd).items())), all(x[2] <= x[3] for x in pd)))
big = max((r for k in menu for r in menu[k].values()), key=lambda r: r['opt_det_train'] - r['opt_rand_train'])
print('%% largest price of derandomization: %s %s tau=%g' % (big['dataset'], big['fracs'], big['tau']))
# Robust PRC (searches all linear classifiers, heuristically) versus the exact optimum over the score menu.
# The menu is a subset of the linear classifiers, so a positive training difference certifies that the
# heuristic is at least that far from the optimum over linear classifiers on that training sample.
cmp_rows = []
for (ds, p, tau), h in sorted(H.items()):
    if tau < 1:
        continue                        # at tau = 0 nobody can move and the problem is not strategic
    a = A[(ds, p, 'menu', tau)]; seeds = sorted(h)
    assert seeds == sorted(a)
    cmp_rows.append((ds, p, tau, mean(h, 'ours_train') - mean(a, 'opt_rand_train'), mean(h, 'ours_test') - mean(a, 'opt_rand_test'),
                     np.mean([h[s]['ours_train'] > a[s]['opt_rand_train'] + 1e-9 for s in seeds])))
for label, sel in [('all', lambda r: True)] + [(ds, (lambda r, ds=ds: r[0] == ds)) for ds in DATASETS]:
    R = [r for r in cmp_rows if sel(r)]
    tr, te = np.array([r[3] for r in R]), np.array([r[4] for r in R])
    print('%% Robust PRC (T=%s) minus exact optimum over the menu (%s, tau >= 1, %d settings x %d splits): train mean %.3f [%.3f, %.3f], PRC higher in %.0f%% of runs; '
          'test mean %.3f [%.3f, %.3f], mean abs %.3f, PRC higher in %.0f%% of settings'
          % (sorted({r.get('T') for r in heur}), label, len(R), len(next(iter(H.values()))), tr.mean(), tr.min(), tr.max(),
             100 * np.mean([r[5] for r in R]), te.mean(), te.min(), te.max(), np.abs(te).mean(), 100 * (te > 0).mean()))
worst = max(cmp_rows, key=lambda r: r[3])
print('%% largest training difference: %s %s tau=%g: %.3f' % (worst[0], worst[1], worst[2], worst[3]))
S = [r for k in single if unequal(k) for r in single[k].values()]
ratio = np.array([r['naive_gap_train'] / (2 * r['M']) for r in S])
print('%% Section 5 bound (single score): %d runs, violations %d, realized gap / bound: median %.2f, max %.2f; OPT < V0 in %d runs'
      % (len(S), int((ratio > 1 + 1e-12).sum()), np.median(ratio), ratio.max(), sum(r['opt_det_train'] < r['v0_det'] - 1e-12 for r in S)))
from scipy.stats import spearmanr
cfg = sorted({k for k in single if unequal(k)})
cm = [np.mean([r['M'] for r in single[k].values()]) for k in cfg]
cg = [np.mean([r['naive_gap_train'] for r in single[k].values()]) for k in cfg]
print('%% Section 5 bound: median M %.2f; Spearman correlation of M and the realized gap: %.2f over %d configurations, %.2f over runs'
      % (np.median([r['M'] for r in S]), spearmanr(cm, cg)[0], len(cfg), spearmanr([r['M'] for r in S], [r['naive_gap_train'] for r in S])[0]))
for lo, hi in ((1, 1), (2, 2), (3, 3), (4, 4), (5, 5), (1, 5), (1, 2), (3, 5), (6, 6)):
    T = [r for r in S if lo <= r['tau'] <= hi]
    err = np.array([np.max(np.abs(np.array(r['tau_hat']) - np.array(r['tau_true']))) for r in T])
    dte = np.array([r['bunch_test'] - r['opt_det_test'] for r in T])
    print('%% bunching, tau in [%d, %d]: budget error median %.3f, 90th pct %.3f; test error vs known budgets: mean %.4f, mean abs %.4f; deployments mean %.2f max %d'
          % (lo, hi, np.median(err), np.quantile(err, .9), dte.mean(), np.abs(dte).mean(),
             np.mean([r['bunch_rounds'] for r in T]), max(r['bunch_rounds'] for r in T)))

# ---------------------------------------------------------------- figure
if fig_path:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
    SERIES = [('naive_rand_test', 'Naïve correction, exact', '#f47230', 's'),
              ('opt_rand_test', 'Optimal lottery, exact', '#257de0', 'o'),
              ('opt_det_test', 'Optimal single rule, exact', '#00b894', '^')]
    PANELS = [('Heart', (0.5, 1.0)), ('Credit', (1.0, 0.5, 0.0, 0.0)), ('COMPAS', (1.0, 1.0, 0.0, 0.0))]
    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'text.color': INK,
                         'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.linewidth': 0.6})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharex=True, sharey=True)
    taus = [float(t) for t in range(7)]
    handles = []
    for ax, (ds, p) in zip(axes, PANELS):
        # budgets for which heuristic runs exist (robust_prc_train_test.py starts at tau = 1, the full rerun at 0)
        ht = [t for t in taus if (ds, p, t) in H]
        hv = np.array([[r['ours_test'] for r in H[(ds, p, t)].values()] for t in ht])
        hmu, hhalf = hv.mean(1), 1.96 * hv.std(1, ddof=1) / np.sqrt(hv.shape[1])
        ax.fill_between(ht, hmu - hhalf, hmu + hhalf, color=MUTED, alpha=0.10, lw=0, zorder=1)
        hl, = ax.plot(ht, hmu, color=MUTED, lw=1.5, ls=(0, (6, 4)), marker='D', ms=3.5, zorder=2,
                      label='Robust PRC heuristic, all linear rules')
        for key, lab, col, mk in SERIES:
            vals = np.array([[r[key] for r in A[(ds, p, 'menu', t)].values()] for t in taus])
            mu, half = vals.mean(1), 1.96 * vals.std(1, ddof=1) / np.sqrt(vals.shape[1])
            ax.fill_between(taus, mu - half, mu + half, color=col, alpha=0.10, lw=0, zorder=1)
            ln, = ax.plot(taus, mu, color=col, lw=2, marker=mk, ms=5.5, mec='white', mew=1.0, zorder=3, label=lab,
                          solid_capstyle='round', solid_joinstyle='round')
            if ax is axes[0]:
                handles.append(ln)
        if ax is axes[0]:
            handles.append(hl)
        ax.set_title('%s, $\\mathbf{f}=(%s)$' % (ds, ','.join('%g' % v for v in p)), fontsize=8, color=INK)
        ax.set_xlabel('Budget scale $\\tau$')
        ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
        ax.set_ylim(0.15, 0.72); ax.set_xticks(range(7))
    axes[0].set_ylabel('Worst-group test error')
    fig.legend(handles=handles, loc='upper center', ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.02),
               handlelength=2.4, columnspacing=1.2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(fig_path, dpi=300)
    print('% wrote', fig_path)
