"""
Summarizes the capped-regulator runs of Algorithm 1 with the Robust PRC heuristic (analysis/full_rerun.py capped):
for every cap alpha the generalization gap of the capped objective, the worst-group and the overall test error
of the three learners, next to the minimax runs (no cap) of the same splits.

Usage: python analysis/summarize_capped_heuristic.py FULL_RERUN_DIR
"""
import sys, os, json, glob, collections
import numpy as np

RES = sys.argv[1]


def capped_value(err, shares, alpha):
    """max of sum_g w_g err_g over weights with w_g <= shares_g / alpha that sum to one."""
    err, shares = np.asarray(err, float), np.asarray(shares, float)
    left, val = 1.0, 0.0
    for g in np.argsort(-err):
        w = min(left, shares[g] / alpha)
        val += w * err[g]; left -= w
        if left <= 1e-15:
            break
    return val


C = collections.defaultdict(dict)        # (dataset, profile, tau, alpha, learner) -> seed -> record
for f in sorted(glob.glob(os.path.join(RES, 'capped', '*.jsonl'))):
    for line in open(f):
        r = json.loads(line)
        C[(r['dataset'], r['fracs_key'], r['tau'], r['alpha'], r['learner'])][r['seed']] = r
M = collections.defaultdict(dict)        # minimax runs: (dataset, profile, tau, learner) -> seed -> record
for sub in ('base', 'ours'):
    for f in sorted(glob.glob(os.path.join(RES, sub, '*.jsonl'))):
        for line in open(f):
            r = json.loads(line)
            M[(r['dataset'], r['fracs_key'], r['tau'], r['learner'])][r['seed']] = r

settings = sorted({k[:3] for k in C})
alphas = sorted({k[3] for k in C})
se = lambda v: float(np.std(v, ddof=1) / np.sqrt(len(v)))
print('% cap alpha: generalization gap of the capped objective (test minus train), worst-group test error, overall test error;')
print('% all in percentage points, means over splits; differences from the minimax run are paired by split (standard error)')
pooled = collections.defaultdict(list)
for ds, fk, tau in settings:
    seeds = sorted(C[(ds, fk, tau, alphas[0], 'ours')])
    shares = {s: (C[(ds, fk, tau, alphas[0], 'ours')][s]['shares_train'], C[(ds, fk, tau, alphas[0], 'ours')][s]['shares_test']) for s in seeds}
    print('%% %s %s tau=%g, %d splits, smallest training share %.3f' % (ds, fk, tau, len(seeds), min(shares[seeds[0]][0])))
    for learner in ('ours', 'naive'):
        base = M[(ds, fk, tau, learner)]
        assert sorted(base) == seeds
        b_gap = np.array([max(base[s]['te_group_err']) - max(base[s]['tr_group_err']) for s in seeds])
        b_max = np.array([max(base[s]['te_group_err']) for s in seeds]); b_pop = np.array([base[s]['te_pop_err'] for s in seeds])
        print('%%   %-5s minimax : gap %5.1f | worst %5.1f | overall %5.1f' % (learner, 100 * b_gap.mean(), 100 * b_max.mean(), 100 * b_pop.mean()))
        for a in alphas:
            run = C[(ds, fk, tau, a, learner)]
            assert sorted(run) == seeds
            gap = np.array([capped_value(run[s]['te_group_err'], shares[s][1], a) - capped_value(run[s]['tr_group_err'], shares[s][0], a) for s in seeds])
            mx = np.array([max(run[s]['te_group_err']) for s in seeds]); pop = np.array([run[s]['te_pop_err'] for s in seeds])
            print('%%   %-5s a=%-5g: gap %5.1f | worst %5.1f (%+.1f, se %.1f, lower in %d/%d) | overall %5.1f (%+.1f, se %.1f)'
                  % (learner, a, 100 * gap.mean(), 100 * mx.mean(), 100 * (mx - b_max).mean(), 100 * se(mx - b_max), int((mx < b_max - 1e-12).sum()),
                     len(seeds), 100 * pop.mean(), 100 * (pop - b_pop).mean(), 100 * se(pop - b_pop)))
            if learner == 'ours':
                pooled[(ds, a)].append((gap, mx, pop, b_gap, b_max, b_pop))
    # ours against naive under the same cap (capped objective on the test sample)
    for a in alphas:
        o, n = C[(ds, fk, tau, a, 'ours')], C[(ds, fk, tau, a, 'naive')]
        d = np.array([capped_value(o[s]['te_group_err'], shares[s][1], a) - capped_value(n[s]['te_group_err'], shares[s][1], a) for s in seeds])
        print('%%   ours minus naive, capped objective on test, a=%-5g: %+.1f (se %.1f; ours lower in %d/%d)'
              % (a, 100 * d.mean(), 100 * se(d), int((d < -1e-12).sum()), len(seeds)))
    o, n = M[(ds, fk, tau, 'ours')], M[(ds, fk, tau, 'naive')]
    d = np.array([max(o[s]['te_group_err']) - max(n[s]['te_group_err']) for s in seeds])
    print('%%   ours minus naive, worst-group test error, minimax: %+.1f (se %.1f; ours lower in %d/%d)'
          % (100 * d.mean(), 100 * se(d), int((d < -1e-12).sum()), len(seeds)))

print('% pooled over the profiles of a dataset (ours): gap, worst-group test error (change from minimax), overall test error (change)')
for ds in sorted({k[0] for k in pooled}):
    for a in alphas:
        P = pooled[(ds, a)]
        g = np.mean([p[0] for p in P], axis=0); mx = np.mean([p[1] for p in P], axis=0); pop = np.mean([p[2] for p in P], axis=0)
        bg = np.mean([p[3] for p in P], axis=0); bm = np.mean([p[4] for p in P], axis=0); bp = np.mean([p[5] for p in P], axis=0)
        print('%%   %-7s a=%-5g (%d profiles): gap %5.1f (minimax %5.1f) | worst %5.1f (%+.1f, se %.1f, lower in %d/%d splits) | overall %5.1f (%+.1f, se %.1f)'
              % (ds, a, len(P), 100 * g.mean(), 100 * bg.mean(), 100 * mx.mean(), 100 * (mx - bm).mean(), 100 * se(mx - bm),
                 int((mx < bm - 1e-12).sum()), len(mx), 100 * pop.mean(), 100 * (pop - bp).mean(), 100 * se(pop - bp)))
