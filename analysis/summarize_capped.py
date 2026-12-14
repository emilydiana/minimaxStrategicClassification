"""
Summarizes analysis/capped_exact.py output: the LaTeX rows of the capped-regulator table and the numbers
quoted with it. Averages are over budget profiles, budget levels 1..6 and splits.

Usage: python analysis/summarize_capped.py RESULTS_DIR
"""
import sys, os, json, glob, collections
import numpy as np

A = collections.defaultdict(list)       # (dataset, profile, tau, alpha) -> records (one per split)
for f in sorted(glob.glob(os.path.join(sys.argv[1], '*.jsonl'))):
    for line in open(f):
        r = json.loads(line)
        A[(r['dataset'], tuple(r['fracs']), r['tau'], r['alpha'])].append(r)
ALPHAS = sorted({k[3] for k in A})
PROFILES = {'Credit': [(1, 1, 1, 1), (1, 1, 0, 0), (1, 0.5, 0, 0), (0.25, 0.5, 1, 1)],
            'Communities': [(1, 1, 1, 1)],
            'COMPAS': [(1, 1, 1, 1), (0, 1, 0.75, 0), (0.25, 1, 1, 0.25), (1, 0.5, 0.5, 1)],
            'Heart': [(1, 1), (1, 0), (1, 0.5), (0.5, 1)]}
TAUS = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]


def cells(ds, a, profiles=None, taus=TAUS):
    return [r for p in (profiles or PROFILES[ds]) for t in taus for r in A[(ds, tuple(float(v) for v in p), t, a)]]


def avg(C, key):
    return float(np.mean([r[key] for r in C]))


for ds in PROFILES:
    C = cells(ds, ALPHAS[0])
    print('%% %s: train group shares %s, %d instances per alpha' % (ds, np.round(C[0]['shares_train'], 3).tolist(), len(C)))
print('% LaTeX rows in percentage points: alpha & (gap, worst-group test, overall test) for Credit, Communities, COMPAS, Heart')
TABLE_ALPHAS = [a for a in ALPHAS if a not in (0.05,)]
for a in TABLE_ALPHAS:
    cols = []
    for ds in PROFILES:
        C = cells(ds, a)
        cols += ['%.1f' % (100 * (avg(C, 'opt_test_obj') - avg(C, 'opt_train_obj'))), '%.1f' % (100 * avg(C, 'opt_test_max')), '%.1f' % (100 * avg(C, 'opt_test_pop'))]
    print('%s & %s \\\\' % ('minimax' if a == ALPHAS[0] else '$%g$' % a, ' & '.join(cols)))


def per_split(ds, a, key):
    """Average of `key` over profiles and budgets, separately for every split."""
    out = collections.defaultdict(list)
    for r in cells(ds, a):
        out[r['seed']].append(r[key])
    return np.array([np.mean(out[s]) for s in sorted(out)])


print()
print('% paired comparison with the minimax solution, split by split (differences in percentage points, standard errors over splits)')
for ds in PROFILES:
    b_max, b_pop = per_split(ds, ALPHAS[0], 'opt_test_max'), per_split(ds, ALPHAS[0], 'opt_test_pop')
    b_gap = per_split(ds, ALPHAS[0], 'opt_test_obj') - per_split(ds, ALPHAS[0], 'opt_train_obj')
    for a in ALPHAS[1:]:
        d, dp = 100 * (per_split(ds, a, 'opt_test_max') - b_max), 100 * (per_split(ds, a, 'opt_test_pop') - b_pop)
        gap = per_split(ds, a, 'opt_test_obj') - per_split(ds, a, 'opt_train_obj')
        n = len(d); se = lambda v: v.std(ddof=1) / np.sqrt(len(v))
        print('%% %-11s alpha %-5g worst-group %+.1f (se %.1f; lower in %d/%d splits) | overall %+.1f (se %.1f) | gap %.1f vs %.1f under minimax, smaller in %d/%d splits'
              % (ds, a, d.mean(), se(d), int((d < -1e-10).sum()), n, dp.mean(), se(dp), 100 * gap.mean(), 100 * b_gap.mean(), int((gap < b_gap - 1e-12).sum()), n))
print()
for ds in PROFILES:
    un = [p for p in PROFILES[ds] if len(set(p)) > 1]
    for a in ALPHAS:
        C = cells(ds, a); line = '%% %-11s alpha %-5g objective train %.3f test %.3f' % (ds, a, avg(C, 'opt_train_obj'), avg(C, 'opt_test_obj'))
        if un:
            U = cells(ds, a, un)
            line += ' | unequal budgets: optimum vs naive, test objective %.3f vs %.3f, worst-group test %.3f vs %.3f; optimum better on the test objective in %.0f%% of %d instances' % (
                avg(U, 'opt_test_obj'), avg(U, 'naive_test_obj'), avg(U, 'opt_test_max'), avg(U, 'naive_test_max'),
                100 * np.mean([r['opt_test_obj'] < r['naive_test_obj'] - 1e-12 for r in U]), len(U))
        E = cells(ds, a, [p for p in PROFILES[ds] if len(set(p)) == 1])
        line += ' | equal budgets: max |optimum - naive| on train %.1e' % max(abs(r['opt_train_obj'] - r['naive_train_obj']) for r in E)
        print(line)
# settings (profile, budget level) in which the naive correction is ahead on the test objective, by alpha
print()
for ds in PROFILES:
    un = [p for p in PROFILES[ds] if len(set(p)) > 1]
    for a in ALPHAS:
        behind = []
        for p in un:
            for t in TAUS:
                C = A[(ds, tuple(float(v) for v in p), t, a)]
                d = avg(C, 'naive_test_obj') - avg(C, 'opt_test_obj')
                if d < 0:
                    behind.append((p, t, round(d, 3)))
        if un:
            print('%% %-7s alpha %-5g settings (of %d) where the naive correction is ahead on the test objective: %d %s'
                  % (ds, a, len(un) * len(TAUS), len(behind), behind[:8]))
