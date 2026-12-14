"""
Accuracy versus fairness: the report and the figure for the experiments with the constrained algorithm.

Usage: python analysis/summarize_tradeoff.py RESULTS_DIR [FIGURE.png]

RESULTS_DIR is the output folder of analysis/full_rerun.py. The script reads
  RESULTS_DIR/tradeoff_exact/*.jsonl   exact curves for score-based rules and the check of the constrained
                                       algorithm against them (analysis/tradeoff_exact.py),
  RESULTS_DIR/tradeoff/*.jsonl         the constrained algorithm with the Robust PRC heuristic on the bounds
                                       that can bind (the tradeoff job of analysis/full_rerun.py),
  RESULTS_DIR/pareto/*.jsonl           the earlier runs, whose 20 bounds were spread up to 0.5,
and prints every number quoted in the text. A curve is an average over the splits at matching positions
between its two ends. Files may be gzipped.
"""
import sys, os, json, glob, gzip, collections
import numpy as np

RES = sys.argv[1]
FIG = sys.argv[2] if len(sys.argv) > 2 else None
FIGURE_SETTINGS = [('COMPAS', '1,0.5,0.5,1', 3.0), ('Credit', '0.25,0.5,1,1', 3.0), ('Credit', '1,0.5,0,0', 3.0), ('Heart', '1,0.5', 3.0)]
SEED0 = 4235255


def read(pattern):
    out = []
    for f in sorted(glob.glob(os.path.join(RES, pattern)) + glob.glob(os.path.join(RES, pattern + '.gz'))):
        with (gzip.open(f, 'rt') if f.endswith('.gz') else open(f)) as fh:
            out += [json.loads(l) for l in fh if l.strip()]
    return out


def se(v):
    v = np.asarray(v, float)
    return float(v.std(ddof=1) / np.sqrt(len(v))) if len(v) > 1 else 0.0


def ms(v):
    return '%.3f (%.3f)' % (float(np.mean(v)), se(v))


# ---------------------------------------------------------------- load
EX = collections.defaultdict(dict)        # (dataset, profile, tau) -> seed -> record
for r in read('tradeoff_exact/*.jsonl'):
    EX[(r['dataset'], r['fracs_key'], float(r['tau']))][r['seed']] = r
HE = collections.defaultdict(lambda: collections.defaultdict(dict))   # setting -> seed -> (learner, bound_idx) -> record
for r in read('tradeoff/*.jsonl'):
    HE[(r['dataset'], r['fracs_key'], float(r['tau']))][r['seed']][(r['learner'], r['bound_idx'])] = r
OLD = read('pareto/*.jsonl')


def exact_curve(setting, learner, sample):
    """(splits, positions, 2): max group error and overall error of the exact curve of `learner`."""
    out = []
    for s in sorted(EX[setting]):
        r = EX[setting][s]
        sh = np.array(r['sizes_train' if sample == 'tr' else 'sizes_test'], float); sh /= sh.sum()
        Gm = np.array(r[learner][sample + '_group'])
        out.append(np.c_[Gm.max(1), Gm @ sh])
    return np.array(out)


def heuristic_curve(setting, learner, sample):
    """
    (splits, positions, 2) for the runs with the heuristic. Positions are the bounds 0, .., n_bounds - 1 and then
    the unconstrained solution. On a split where the unconstrained solution already attains the minimax value
    found, no bound binds and every position is that solution.
    """
    out = []
    for s in sorted(HE[setting]):
        D = HE[setting][s]
        n = D[(learner, -1)]['n_bounds']
        last = D[(learner, n)]
        out.append([[D.get((learner, i), last)[sample + '_max'], D.get((learner, i), last)[sample + '_pop']] for i in range(n + 1)])
    return np.array(out)


def minimax_point(setting, learner, sample):
    return np.array([[HE[setting][s][(learner, -1)][sample + '_max'], HE[setting][s][(learner, -1)][sample + '_pop']]
                     for s in sorted(HE[setting])])


def at_level(curve, level):
    """Overall error of one split's curve at a max group error `level` (linear interpolation, clipped at the ends)."""
    o = np.argsort(curve[:, 0])
    return float(np.interp(level, curve[o, 0], curve[o, 1]))


# ---------------------------------------------------------------- 1. the earlier grid
def audit_earlier_grid():
    print('% ---- earlier runs (20 bounds between the minimax value and 0.5): bounds that never bind')
    print('%      a run that stops after 3 rounds kept the dual variables at zero: it returned the unconstrained solution')
    tot = collections.Counter()
    by = collections.defaultdict(lambda: [0, 0])
    for r in OLD:
        if r['gamma_idx'] < 0:
            continue
        k = (r['dataset'], r['fracs_key'], r['tau'], 'ours' if r['learner'] == 'ours' else 'baselines')
        if r['learner'] == 'naive':          # the two baselines share their training runs
            continue
        by[k][0] += r['rounds'] <= 3; by[k][1] += 1
    for k in sorted(by):
        print('%% %-11s %-14s tau=%-3g %-9s %3d of %3d bounds never bind (%.0f%%)' % (k + (by[k][0], by[k][1], 100 * by[k][0] / by[k][1])))
        tot[k[3]] += by[k][0]; tot[k[3] + '_n'] += by[k][1]
    for w in ('ours', 'baselines'):
        if tot[w + '_n']:
            print('%% all settings, %-9s %d of %d (%.1f%%)' % (w, tot[w], tot[w + '_n'], 100 * tot[w] / tot[w + '_n']))
    # distinct models per split and setting among the 20 bounds
    D = collections.defaultdict(set)
    for r in OLD:
        if r['gamma_idx'] >= 0 and r['learner'] == 'ours':
            D[(r['dataset'], r['fracs_key'], r['tau'], r['seed'])].add((round(r['tr_max'], 6), round(r['tr_pop'], 6)))
    by = collections.defaultdict(list)
    for k, v in D.items():
        by[k[:3]].append(len(v))
    for k in sorted(by):
        print('%% %-11s %-14s tau=%-3g ours: distinct solutions among the 20 bounds, per split: %s (mean %.1f)' % (k + (sorted(by[k]), np.mean(by[k]))))


# ---------------------------------------------------------------- 2. the algorithm against the linear program
def check_algorithm():
    print('\n% ---- the constrained algorithm with the exact oracle against the linear program (training split)')
    print('%      violation: max group error of the output minus the bound; distance: overall error of the output minus')
    print('%      the smallest overall error of any lottery with the same max group error (both in points)')
    allv, alld, v3, d3, n3 = [], [], [], [], 0
    rep = collections.Counter()
    for setting in sorted(EX):
        v, d, dev, ndev, ties, npos, rounds = [], [], [], 0, 0, 0, None
        for s, r in sorted(EX[setting].items()):
            sh = np.array(r['sizes_train'], float); sh /= sh.sum()
            A = np.array(r['algorithm']['tr_group']); b = np.array(r['bounds'])
            v += list(100 * (A.max(1) - b)); d += list(100 * (A @ sh - np.array(r['algorithm']['optimum_at_attained'])))
            rounds = r['T']
            if 'repository_learner' in r:
                rp = r['repository_learner']; Rg = np.array(rp['tr_group'])
                dd = np.abs(Rg - A[rp['pos']]).max(1)
                dev.append(dd.max()); npos += len(dd); ndev += int((dd > 1e-6).sum())
                # where the two differ, is it a tie (same overall error)?
                ties += int(((dd > 1e-6) & (np.abs(Rg @ sh - A[rp['pos']] @ sh) < 5e-4)).sum())
        allv += v; alld += d
        if setting[2] == 3.0:
            v3 += v; d3 += d; n3 += 1
        line = '%% %-11s %-14s tau=%-3g T=%d: violation mean %.2f max %.2f | distance mean %.2f max %.2f' % (
            setting + (rounds, np.mean(np.maximum(v, 0)), np.max(v), np.mean(d), np.max(d)))
        if dev:
            rep['runs'] += npos; rep['differ'] += ndev; rep['ties'] += ties; rep['settings'] += 1
            line += ' | repository learner vs reference: %d of %d runs differ by more than 1e-6 (largest %.4f; %d of them with the same overall error to 0.05 points)' % (
                ndev, npos, max(dev), ties)
        print(line)
    print('%% all settings: violation mean %.2f max %.2f | distance mean %.2f max %.2f (%d runs)' % (
        np.mean(np.maximum(allv, 0)), np.max(allv), np.mean(alld), np.max(alld), len(allv)))
    # the dual variables are not capped in the code; compare their largest sum with the cap B = 4 / eps of the
    # algorithm's statement, where eps solves T = ((4 / eps) (8 / eps^2 + G))^2 for the number of rounds used
    def cap(T, G):
        lo, hi = 1e-3, 10.0
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if ((4 / mid) * (8 / mid ** 2 + G)) ** 2 > T else (lo, mid)
        return 4 / hi
    peaks = collections.defaultdict(list)
    for setting in EX:
        for r in EX[setting].values():
            peaks[(len(r['sizes_train']), r['T'])] += list(np.atleast_1d(r['algorithm']['peak_dual']))
    for (G, T), v in sorted(peaks.items()):
        print('%% dual variables, G = %d, T = %d: largest sum over rounds and runs %.2f (median over runs %.2f); '
              'the cap that corresponds to T rounds is B = %.2f' % (G, T, np.max(v), np.median(v), cap(T, G)))
    if rep['runs']:
        print('%% repository learner with the exact oracle against the reference implementation: %d settings, %d runs; '
              '%d differ by more than 1e-6 in a group error, %d of these with the same overall error to 0.05 points'
              % (rep['settings'], rep['runs'], rep['differ'], rep['ties']))
    if v3:
        print('%% the %d profiles at tau = 3: violation mean %.2f max %.2f | distance mean %.2f max %.2f (%d runs); '
              'violation above 1 point in %.1f%% of the runs, distance above 0.5 points in %.1f%%' % (
                  n3, np.mean(np.maximum(v3, 0)), np.max(v3), np.mean(d3), np.max(d3), len(v3),
                  100 * np.mean(np.array(v3) > 1.0), 100 * np.mean(np.array(d3) > 0.5)))


# ---------------------------------------------------------------- 3. where is there a tradeoff
def ranges():
    print('\n% ---- exact curve for score-based rules: its two ends (max group error, overall error), averages over splits')
    print('% setting | training: fair end -> accurate end (range in points) | held-out: fair end -> accurate end')
    at3 = []
    for setting in sorted(EX):
        tr, te = exact_curve(setting, 'ours', 'tr'), exact_curve(setting, 'ours', 'te')
        a, b = tr[:, 0].mean(0), tr[:, -1].mean(0); c, d = te[:, 0].mean(0), te[:, -1].mean(0)
        print('%% %-11s %-14s tau=%-3g  (%.3f, %.3f) -> (%.3f, %.3f)  [%.1f x %.1f]  |  (%.3f, %.3f) -> (%.3f, %.3f)  [%+.1f x %+.1f]  %d splits' % (
            setting + (a[0], a[1], b[0], b[1], 100 * (b[0] - a[0]), 100 * (a[1] - b[1]), c[0], c[1], d[0], d[1],
                       100 * (d[0] - c[0]), 100 * (c[1] - d[1]), len(tr))))
        if setting[2] == 3.0:
            at3.append((100 * (b[0] - a[0]), '%s (%s)' % setting[:2]))
    eq = []
    for setting in sorted(EX):
        if len(set(setting[1].split(','))) == 1:
            eq.append(float(np.abs(exact_curve(setting, 'ours', 'tr') - exact_curve(setting, 'naive', 'tr')).max()))
    if eq:
        print('%% equal budgets (%d settings): largest difference between the exact curves of our method and of the naive '
              'baseline, over positions and splits: %.1e' % (len(eq), max(eq)))
    if at3:
        at3.sort()
        print('% profiles at tau = 3 by the range of the max group error on the training sample, in points:')
        print('%    ' + '; '.join('%s %.1f' % (name, v) for v, name in at3))
        cuts = [(-np.inf, 1.5), (1.5, 10.0), (10.0, np.inf)]
        print('%    ' + ', '.join('%d with a range %s' % (sum(lo <= v < hi for v, _ in at3),
              ('below %.1f' % hi) if lo == -np.inf else ('of %.1f or more' % lo) if hi == np.inf else ('from %.1f to %.1f' % (lo, hi)))
              for lo, hi in cuts))


# ---------------------------------------------------------------- 4. the curves of the figure
def describe(setting):
    print('\n%% ==== %s %s tau=%g' % setting)
    for method, curve in (('exact, score-based rules', exact_curve), ('Robust PRC heuristic', heuristic_curve)):
        if method.startswith('Robust') and setting not in HE:
            continue
        for sample, sname in (('tr', 'training'), ('te', 'held-out')):
            print('%% -- %s, %s' % (method, sname))
            C = {ln: curve(setting, ln, sample) for ln in ('ours', 'naive', 'nonstrategic')}
            for ln in ('ours', 'naive', 'nonstrategic'):
                m = C[ln].mean(0)
                idx = np.unique(np.round(np.linspace(0, len(m) - 1, 6)).astype(int))
                print('%%    %-12s %d splits: %s' % (ln, len(C[ln]), ' '.join('(%.3f, %.3f)' % tuple(m[i]) for i in idx)))
            o, nv = C['ours'], C['naive']
            print('%%    ours: fair end max group %s overall %s; accurate end max group %s overall %s' % (
                ms(o[:, 0, 0]), ms(o[:, 0, 1]), ms(o[:, -1, 0]), ms(o[:, -1, 1])))
            print('%%    ours, accurate end minus fair end, paired over splits: max group %s, overall %s' % (
                ms(o[:, -1, 0] - o[:, 0, 0]), ms(o[:, -1, 1] - o[:, 0, 1])))
            # the baseline's unconstrained solution, and our curve at the same max group error
            lvl = nv[:, -1, 0]
            ours_there = np.array([at_level(o[i], lvl[i]) for i in range(len(o))])
            print('%%    naive, unconstrained: max group %s overall %s; our curve at that max group error: overall %s; naive minus ours %s' % (
                ms(lvl), ms(nv[:, -1, 1]), ms(ours_there), ms(nv[:, -1, 1] - ours_there)))
            print('%%    unconstrained models, naive minus ours: max group %s, overall %s' % (
                ms(nv[:, -1, 0] - o[:, -1, 0]), ms(nv[:, -1, 1] - o[:, -1, 1])))
            print('%%    naive unconstrained minus ours at the tightest bound: max group %s, overall %s' % (
                ms(nv[:, -1, 0] - o[:, 0, 0]), ms(nv[:, -1, 1] - o[:, 0, 1])))
            best = nv[:, :, 0].min(1)
            print('%%    lowest max group error on the naive curve %s; on ours %s; naive minus ours %s' % (
                ms(best), ms(o[:, :, 0].min(1)), ms(best - o[:, :, 0].min(1))))
            if method.startswith('Robust'):
                mm = minimax_point(setting, 'ours', sample)
                print('%%    ours, minimax solution without a bound: max group %s overall %s; first bound minus it: max group %s overall %s' % (
                    ms(mm[:, 0]), ms(mm[:, 1]), ms(o[:, 0, 0] - mm[:, 0]), ms(o[:, 0, 1] - mm[:, 1])))
    if setting in HE:
        # vertical distance between the heuristic's curve and the exact curve of the score-based class, on the
        # training sample, at the heuristic's own max group errors (inside the range of the exact curve)
        e, h = exact_curve(setting, 'ours', 'tr'), heuristic_curve(setting, 'ours', 'tr')
        gaps = [[100 * (h[i, k, 1] - at_level(e[i], h[i, k, 0])) for k in range(h.shape[1])
                 if e[i, :, 0].min() <= h[i, k, 0] <= e[i, :, 0].max()] for i in range(len(h))]
        flat = [g for row in gaps for g in row]
        if flat:
            print('%% -- heuristic above the exact curve on the training sample, in points of overall error at the same max group error: '
                  'mean %.1f, smallest %.1f, largest %.1f (%d points of %d inside the exact range)' % (
                      np.mean(flat), np.min(flat), np.max(flat), len(flat), h.shape[0] * h.shape[1]))
    recs = [EX[setting][s] for s in sorted(EX[setting])]
    fmt = lambda v: '(' + ', '.join('%.3f' % x for x in v) + ')'
    print('%% -- groups: shares of the training sample %s; training sizes %s; held-out sizes %s' % (
        fmt(np.mean([np.array(r['sizes_train'], float) / np.sum(r['sizes_train']) for r in recs], 0)),
        [int(x) for x in recs[0]['sizes_train']], [int(x) for x in recs[0]['sizes_test']]))
    print('%%    exact, training, group errors at the fair end %s; at the accurate end %s' % (
        fmt(np.mean([np.array(r['ours']['tr_group'])[0] for r in recs], 0)),
        fmt(np.mean([np.array(r['ours']['tr_group'])[-1] for r in recs], 0))))
    if setting in HE:
        for ln in ('ours', 'naive'):
            distinct, binding, total = [], 0, 0
            for s in sorted(HE[setting]):
                D = HE[setting][s]
                nb = D[(ln, -1)]['n_bounds']
                pts = [D[(ln, i)] for i in range(nb + 1) if (ln, i) in D]
                distinct.append(len({(round(r['tr_max'], 6), round(r['tr_pop'], 6)) for r in pts}))
                binding += sum(D[(ln, i)]['rounds'] > 3 for i in range(nb) if (ln, i) in D); total += nb
            print('%%    heuristic, %-5s: bounds with a nonzero dual variable %d of %d; distinct models among the %d positions, per split: %s (mean %.1f)' % (
                ln, binding, total, nb + 1, sorted(distinct), np.mean(distinct)))
        nb = HE[setting][sorted(HE[setting])[0]][('ours', -1)]['n_bounds']
        worst = [int(np.argmax(HE[setting][s][('ours', nb)]['tr_group_err'])) + 1 for s in sorted(HE[setting])]
        print('%%    heuristic, ours, no bound: group with the largest training error, per split: %s' % worst)
        n = [HE[setting][s][('ours', -1)]['n_bounds'] for s in sorted(HE[setting])]
        empty = {ln: sum((ln, 0) not in HE[setting][s] for s in HE[setting]) for ln in ('ours', 'naive')}
        lo = [HE[setting][s][('ours', -1)]['believed_max'] for s in sorted(HE[setting])]
        hi = [HE[setting][s][('ours', n[0])]['believed_max'] for s in sorted(HE[setting])]
        blo = [HE[setting][s][('naive', -1)]['believed_max'] for s in sorted(HE[setting])]
        bhi = [HE[setting][s][('naive', n[0])]['believed_max'] for s in sorted(HE[setting])]
        print('%% -- heuristic: %d bounds; range of bounds, ours: %s to %s; baselines (errors without manipulation): %s to %s' % (
            n[0], ms(lo), ms(hi), ms(blo), ms(bhi)))
        print('%%    splits on which no bound binds (the unconstrained solution attains the minimax value found): ours %d, baselines %d of %d' % (
            empty['ours'], empty['naive'], len(n)))


def nonstrategic_range():
    """Where the non-strategic baseline lies in the settings of the figure (it is outside the panels)."""
    lo, hi = np.full(2, np.inf), np.full(2, -np.inf)
    for setting in FIGURE_SETTINGS:
        for curve in (exact_curve, heuristic_curve):
            if setting not in (EX if curve is exact_curve else HE):
                continue
            for sample in ('tr', 'te'):
                m = curve(setting, 'nonstrategic', sample).mean(0)
                lo, hi = np.minimum(lo, m.min(0)), np.maximum(hi, m.max(0))
    print('\n%% non-strategic baseline in the settings of the figure (both oracles, both samples): max group error %.2f to %.2f, overall error %.2f to %.2f'
          % (lo[0], hi[0], lo[1], hi[1]))


# ---------------------------------------------------------------- 5. figure
def figure(path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
    COL = {'ours': '#00b894', 'naive': '#f47230', 'nonstrategic': '#257de0'}
    MK = {'ours': '^', 'naive': 's'}
    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'text.color': INK,
                         'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.linewidth': 0.6})
    settings = [s for s in FIGURE_SETTINGS if s in EX and s in HE]
    from matplotlib.ticker import MaxNLocator, FormatStrFormatter
    fig, axes = plt.subplots(2, len(settings), figsize=(7.2, 4.3), squeeze=False)
    for j, setting in enumerate(settings):
        for i, (sample, sname) in enumerate((('tr', 'training'), ('te', 'held-out'))):
            ax = axes[i, j]
            xs, ys = [], []
            for ln in ('naive', 'ours'):
                e = exact_curve(setting, ln, sample).mean(0)
                h = heuristic_curve(setting, ln, sample).mean(0)
                ax.plot(e[:, 0], e[:, 1], color=COL[ln], lw=2, zorder=3, solid_capstyle='round', solid_joinstyle='round')
                ax.plot(h[:, 0], h[:, 1], color=COL[ln], lw=0.9, ls=(0, (2, 1.5)), marker=MK[ln], ms=5.2, mec='white', mew=0.9,
                        zorder=4, alpha=0.95)
                for c in (e, h):        # a ring marks the tightest bound, so that the direction of a curve can be read
                    ax.plot(c[0, 0], c[0, 1], marker='o', ms=7.5, mfc='none', mec=INK, mew=0.8, zorder=5, ls='none')
                xs += list(e[:, 0]) + list(h[:, 0]); ys += list(e[:, 1]) + list(h[:, 1])
            padx, pady = 0.07 * (max(xs) - min(xs)), 0.09 * (max(ys) - min(ys))
            ax.set_xlim(min(xs) - padx, max(xs) + padx); ax.set_ylim(min(ys) - pady, max(ys) + pady)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10])); ax.yaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 5, 10]))
            ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f')); ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
            ax.tick_params(labelsize=7, length=2.5)
            ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
            if i == 0:
                ax.set_title('%s, $\\boldsymbol{f} = (%s)$' % (setting[0], setting[1].replace(',', ', ')), fontsize=7.6, color=INK)
            if i == 1:
                ax.set_xlabel('Max group error')
            if j == 0:
                ax.set_ylabel('Overall error (%s)' % sname)
    handles = [Line2D([], [], color=COL['ours'], lw=2, label='Ours, exact (score-based rules)'),
               Line2D([], [], color=COL['ours'], lw=0.9, ls=(0, (2, 1.5)), marker='^', ms=5.2, mec='white', mew=0.9, label='Ours, Robust PRC'),
               Line2D([], [], color=COL['naive'], lw=2, label='Naïve strategic, exact'),
               Line2D([], [], color=COL['naive'], lw=0.9, ls=(0, (2, 1.5)), marker='s', ms=5.2, mec='white', mew=0.9, label='Naïve strategic, Robust PRC'),
               Line2D([], [], ls='none', marker='o', ms=7.5, mfc='none', mec=INK, mew=0.8, label='Tightest bound')]
    fig.legend(handles=handles, loc='upper center', ncol=3, frameon=False, fontsize=7.2, bbox_to_anchor=(0.5, 1.0),
               handlelength=2.6, columnspacing=1.6, handletextpad=0.5)
    fig.tight_layout(rect=(0, 0, 1, 0.915), w_pad=0.9, h_pad=0.8)
    fig.savefig(path, dpi=300)
    print('wrote', path)


if __name__ == '__main__':
    if OLD:
        audit_earlier_grid()
    if EX:
        check_algorithm()
        ranges()
    for setting in sorted(set(EX) & (set(HE) | set(FIGURE_SETTINGS))):
        describe(setting)
    if EX:
        nonstrategic_range()
    if FIG:
        figure(FIG)
