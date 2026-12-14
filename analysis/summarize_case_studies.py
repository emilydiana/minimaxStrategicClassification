"""
Tables and quoted numbers for the two case studies (credit scores, law school admissions).

Reads the output of credit_scores_exact.py and law_school_exact.py:
  RESULTS/credit_scores.jsonl
  RESULTS/law_school_retake.jsonl[.gz]     budgets from the published gains of repeat test takers
  RESULTS/law_school_access.jsonl[.gz]     the same budgets scaled by family income bracket (stress scenario)
and prints the LaTeX rows of both tables and every number quoted in the text. With a second argument it
also draws the figure of the case studies (losses relative to the optimal lottery as the budgets grow).

Usage: python analysis/summarize_case_studies.py [RESULTS=analysis/results/case_studies] [FIGURE.png]
"""
import sys, os, json, gzip, collections
import numpy as np

RACE, CELLS, OVERALL = list(range(0, 5)), list(range(7, 17)), 17


def read(path):
    if not os.path.exists(path) and os.path.exists(path + '.gz'):
        path += '.gz'
    op = gzip.open if path.endswith('.gz') else open
    with op(path, 'rt') as f:
        return [json.loads(line) for line in f]


def pct(x):
    return '%.1f' % (100 * x)


# ---------------------------------------------------------------- credit scores
def credit(path):
    recs = read(path)
    get = lambda prof, tau, fam: [r for r in recs if r['profile'] == list(prof) and r['tau'] == tau and r['family'] == fam][0]
    cols = recs[0]['columns']
    print('=== credit scores (population tables, exact)')
    r0 = get((1, 1, 1, 1), 0, 'error')
    n = np.array(r0['group_sizes'])
    print('individuals %d, shares %s' % (n.sum(), np.round(n / n.sum(), 3)))
    for fam in ('error', 'rates'):
        r = get((1, 1, 1, 1), 0, fam); c = r['protected']
        v = np.array(r['opt_det'])
        print('non-strategic, family %s: lottery %.4f single %.4f; single cutoff %.2f; values %s; binding %s; overall error %.4f'
              % (fam, r['opt_rand_value'], r['opt_det_value'], r['opt_det_rule'],
                 dict(zip([cols[j] for j in c], np.round(v[c], 3))), cols[c[int(np.argmax(v[c]))]], v[12]))
    worst = lambda r, key: max(np.array(r[key])[r['protected']])
    print('\nLaTeX rows: profile & tau & [error: non-strategic, uniform, optimal] & [rates: non-strategic, uniform, single, lottery]')
    for prof in [(1, 1, 1, 1), (1, 0.5, 0.5, 1), (1, 0, 0, 1)]:
        for tau in (5, 10):
            e, s = get(prof, tau, 'error'), get(prof, tau, 'rates')
            assert abs(e['opt_rand_value'] - e['opt_det_value']) < 5e-4, 'lottery and single differ in the error family'
            cells = [pct(worst(e, 'nonstrategic_rand')), pct(worst(e, 'naive_rand')), pct(e['opt_rand_value']),
                     pct(worst(s, 'nonstrategic_rand')), pct(worst(s, 'naive_rand')), pct(s['opt_det_value']), pct(s['opt_rand_value'])]
            name = '$(%s)$' % ', '.join('%g' % x for x in prof)
            print('%s & %d & %s \\\\' % (name, tau, ' & '.join(cells)))
    print('\nerror family: optimum by profile and budget (equal to the non-strategic value %.4f unless shown)' % r0['opt_det_value'])
    for prof in sorted(set(tuple(r['profile']) for r in recs)):
        dev = [(r['tau'], round(r['opt_det_value'], 4)) for r in recs if tuple(r['profile']) == prof and r['family'] == 'error'
               and abs(r['opt_det_value'] - r0['opt_det_value']) > 1e-9]
        print('  ', prof, dev if dev else 'no change up to tau = 20')
    print('\nloss of the uniform correction and of the non-strategic rule (points), bound 2M, binding group of the optimum')
    for prof in [(1, 1, 1, 1), (1, 0.75, 0.75, 1), (1, 0.5, 0.5, 1), (1, 0.25, 0.25, 1), (1, 0, 0, 1), (0.5, 1, 1, 0.5)]:
        for tau in (2, 5, 10, 20):
            e, s = get(prof, tau, 'error'), get(prof, tau, 'rates')
            ce = e['protected']; cs = s['protected']
            print('  %-22s tau %2d | error: uniform %+.2f nonstrat %+.2f, 2M = %.1f pts, binds %s | rates: opt lottery %.2f single %.2f (non-strategic %.2f), uniform %+.2f / %+.2f over lottery / single, nonstrat %+.2f, binds %s, support %d'
                  % (prof, tau, 100 * (worst(e, 'naive_rand') - e['opt_rand_value']), 100 * (worst(e, 'nonstrategic_rand') - e['opt_rand_value']),
                     200 * max(e['modulus']), cols[ce[int(np.argmax(np.array(e['opt_det'])[ce]))]],
                     100 * s['opt_rand_value'], 100 * s['opt_det_value'], 100 * s['v0_rand'],
                     100 * (worst(s, 'naive_rand') - s['opt_rand_value']), 100 * (worst(s, 'naive_rand') - s['opt_det_value']),
                     100 * (worst(s, 'nonstrategic_rand') - s['opt_rand_value']),
                     '+'.join(cols[j] for j in cs if np.array(s['opt_rand'])[j] > s['opt_rand_value'] - 1e-6), len(s['opt_rand_rules'])))


# ---------------------------------------------------------------- law school
def law_data():
    path = os.path.join('datasets', 'law_school.csv')
    if not os.path.exists(path):
        print('(datasets/law_school.csv not found: run analysis/get_law_school.py for the data description)')
        return
    import pandas as pd
    d = pd.read_csv(path)
    print('applicants %d, pass rate %.3f; LSAT mean %.2f sd %.2f; UGPA mean %.2f sd %.2f'
          % (len(d), d['bar'].mean(), d['lsat'].mean(), d['lsat'].std(), d['ugpa'].mean(), d['ugpa'].std()))
    print('by race:  ', {k: (int(v['bar'].count()), round(float(v['bar'].mean()), 3)) for k, v in d.groupby('race')})
    print('by gender:', {k: (int(v['bar'].count()), round(float(v['bar'].mean()), 3)) for k, v in d.groupby('gender')})
    print('by cell:  ', {k: (int(v['bar'].count()), round(float(v['bar'].mean()), 3)) for k, v in d.groupby(['race', 'gender'])})
    print('smallest cell %d, largest cell %d' % (d.groupby(['race', 'gender']).size().min(), d.groupby(['race', 'gender']).size().max()))


def law(path, label, table):
    recs = read(path)
    names = recs[0]['groups']
    by = collections.defaultdict(dict)
    for r in recs:
        by[(r['mult'], r['family'])][r['seed']] = r
    seeds = sorted(by[(1.0, 'all')])
    col = lambda mult, fam, key, f: 100 * np.array([f(np.array(by[(mult, fam)][s][key]), by[(mult, fam)][s]) for s in seeds])
    ms = lambda x: '%.2f (%.2f)' % (x.mean(), x.std(ddof=1) / np.sqrt(len(x)))
    wprot = lambda v, r: v[r['protected']].max()
    wcell = lambda v, r: v[CELLS].max()
    wrace = lambda v, r: v[RACE].max()
    ov = lambda v, r: v[OVERALL]
    r1 = by[(1.0, 'all')][seeds[0]]
    print('\n=== law school, scenario %s: %d splits, n_train %d, n_test %d' % (label, len(seeds), r1['n_train'], r1['n_test']))
    print('budgets of the ten cells at multiplier 1 (LSAT standard deviations): %s; average budget %.3f'
          % (dict(zip([names[j][5:] for j in CELLS], np.round(r1['tau_cells'], 3))), r1['tbar']))
    methods = [('Non-strategic', 'nonstrategic_rand'), ('Uniform correction', 'naive_rand'),
               ('Optimal single rule', 'opt_det'), ('Optimal lottery', 'opt_rand')]
    mults = [1.0, 2.0, 4.0]
    if table:
        for fam, title in (('race', 'five race groups'), ('all', 'all seventeen groups')):
            print('\nLaTeX rows, protected = %s: method & (train, test) for multipliers %s' % (title, mults))
            for name, key in methods:
                cells = []
                for m in mults:
                    cells += ['%.1f' % col(m, fam, key + '_train', wprot).mean(), '%.1f' % col(m, fam, key + '_test', wprot).mean()]
                print('%s & %s \\\\' % (name, ' & '.join(cells)))
    print('\npaired differences in worst protected-group error, points, mean (s.e. over splits)')
    for fam in ('race', 'all'):
        for m in (1.0, 1.5, 2.0, 4.0):
            out = []
            for split in ('train', 'test'):
                o = col(m, fam, 'opt_rand_' + split, wprot)
                out.append('%s: uniform - opt %s, non-strategic - opt %s, single - lottery %s'
                           % (split, ms(col(m, fam, 'naive_rand_' + split, wprot) - o), ms(col(m, fam, 'nonstrategic_rand_' + split, wprot) - o),
                              ms(col(m, fam, 'opt_det_' + split, wprot) - o)))
            print('  %-5s m=%.1f | %s' % (fam, m, ' | '.join(out)))
    print('\nuniform correction minus non-strategic rule, worst protected-group error, points, mean (s.e.)')
    for fam in ('race', 'all'):
        print('  %-5s' % fam, '; '.join('m=%g: train %s, test %s' % (m, ms(col(m, fam, 'naive_rand_train', wprot) - col(m, fam, 'nonstrategic_rand_train', wprot)),
                                                             ms(col(m, fam, 'naive_rand_test', wprot) - col(m, fam, 'nonstrategic_rand_test', wprot)))
                                    for m in (1.0, 2.0, 3.0, 4.0)))
    print('\noptimal lottery, levels: worst protected error and overall error')
    for fam in ('race', 'all'):
        for m in (0.0, 1.0, 4.0):
            print('  %-5s m=%.1f | train worst %s overall %s | test worst %s overall %s'
                  % (fam, m, ms(col(m, fam, 'opt_rand_train', wprot)), ms(col(m, fam, 'opt_rand_train', ov)),
                     ms(col(m, fam, 'opt_rand_test', wprot)), ms(col(m, fam, 'opt_rand_test', ov))))
    print('\nintersections: error of the worst race-by-gender cell and of the worst race group under the optimal lottery,')
    print('by protected family (race / marginals / cells / all)')
    for m in (0.0, 1.0, 4.0):
        for split in ('train', 'test'):
            a = {fam: col(m, fam, 'opt_rand_' + split, wcell) for fam in ('race', 'marginals', 'cells', 'all')}
            b = {fam: col(m, fam, 'opt_rand_' + split, wrace) for fam in ('race', 'marginals', 'cells', 'all')}
            print('  m=%.1f %-5s worst cell: %s | race - all %s' % (m, split, ', '.join('%s %s' % (k, ms(v)) for k, v in a.items()), ms(a['race'] - a['all'])))
            print('             worst race: %s | all - race %s' % (', '.join('%s %s' % (k, ms(v)) for k, v in b.items()), ms(b['all'] - b['race'])))
    print('\ncomputation (family of all seventeen groups)')
    for m in (1.0, 4.0):
        rs = [by[(m, 'all')][s] for s in seeds]
        gap = lambda T: 100 * np.array([r['dynamics_T%d_value' % T] - r['opt_rand_value'] for r in rs])
        print('  m=%.1f: rules %.0f (distinct %.0f), LP %.2f s, support mean %.2f max %d; minimax algorithm above the LP optimum by %.2f (max %.2f) points after 1,000 rounds (%.2f s) and %.2f (max %.2f) after 10,000 (%.2f s)'
              % (m, np.mean([r['n_rules'] for r in rs]), np.mean([r['n_distinct'] for r in rs]), np.mean([r['lp_seconds'] for r in rs]),
                 np.mean([r['opt_rand_support'] for r in rs]), max(r['opt_rand_support'] for r in rs),
                 gap(1000).mean(), gap(1000).max(), np.mean([r['dynamics_T1000_seconds'] for r in rs]),
                 gap(10000).mean(), gap(10000).max(), np.mean([r['dynamics_T10000_seconds'] for r in rs])))
        c = collections.Counter(names[r['protected'][int(np.argmax(np.array(r['opt_rand_train'])[r['protected']]))]] for r in rs)
        print('     binding group on the training split:', dict(c))
        print('     LSAT weights of the rules in the optimal lottery:', dict(collections.Counter(round(x[0], 1) for r in rs for x in r['opt_rand_rules'])))
    rs = [by[(1.0, 'race')][s] for s in seeds]
    c = collections.Counter(names[r['protected'][int(np.argmax(np.array(r['opt_rand_train'])[r['protected']]))]] for r in rs)
    print('  family race, m=1: binding group', dict(c), '; support max', max(r['opt_rand_support'] for r in rs))


# ---------------------------------------------------------------- figure
def figure(res, fig_path):
    """Worst-group error above the optimal lottery, for the non-strategic rule and the uniform correction."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
    SERIES = [('nonstrategic_rand', 'Non-strategic rule', '#257de0', 'o'), ('naive_rand', 'Uniform correction', '#f47230', 's')]
    plt.rcParams.update({'font.size': 8, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'text.color': INK,
                         'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.linewidth': 0.6})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.55))

    law_recs = read(os.path.join(res, 'law_school_retake.jsonl'))
    by = collections.defaultdict(dict)
    for r in law_recs:
        if r['family'] == 'race':
            by[r['mult']][r['seed']] = r
    mults = sorted(by)
    seeds = sorted(by[mults[0]])
    worst = lambda r, key: np.array(r[key])[r['protected']].max()
    handles = []
    for ax, split, title in ((axes[0], 'train', 'Law school, training samples'), (axes[1], 'test', 'Law school, held-out data')):
        for key, lab, colr, mk in SERIES:
            d = 100 * np.array([[worst(by[m][s], '%s_%s' % (key, split)) - worst(by[m][s], 'opt_rand_' + split) for s in seeds]
                                for m in mults])
            mu, half = d.mean(1), 1.96 * d.std(1, ddof=1) / np.sqrt(d.shape[1])
            ax.fill_between(mults, mu - half, mu + half, color=colr, alpha=0.12, lw=0, zorder=1)
            ln, = ax.plot(mults, mu, color=colr, lw=2, marker=mk, ms=5.5, mec='white', mew=1.0, zorder=3, label=lab,
                          solid_capstyle='round', solid_joinstyle='round')
            if ax is axes[0]:
                handles.append(ln)
        ax.axvline(1.0, color=MUTED, lw=0.8, ls=(0, (2, 2)), zorder=2)
        ax.set_title(title, fontsize=8, color=INK)
        ax.set_xlabel('Budget multiplier $m$')
        ax.set_xticks([0, 1, 2, 3, 4]); ax.set_ylim(-1.0, 3.5)
    axes[0].set_ylabel('Worst-group error above the\noptimal lottery (points)')
    axes[0].annotate('documented\nretake gain', xy=(1.0, 3.05), xytext=(1.12, 3.05), fontsize=6.5, color=MUTED, va='center')

    cr = read(os.path.join(res, 'credit_scores.jsonl'))
    prof = [1, 0.5, 0.5, 1]
    rows = sorted([r for r in cr if r['profile'] == prof and r['family'] == 'rates' and r['tau'] <= 10], key=lambda r: r['tau'])
    taus = [r['tau'] for r in rows]
    for key, lab, colr, mk in SERIES:
        v = [100 * (worst(r, key) - r['opt_rand_value']) for r in rows]
        axes[2].plot(taus, v, color=colr, lw=2, marker=mk, ms=5.5, mec='white', mew=1.0, zorder=3,
                     solid_capstyle='round', solid_joinstyle='round')
    axes[2].set_title('Credit scores, error rates by outcome', fontsize=8, color=INK)
    axes[2].set_xlabel('Budget scale $\\tau$ (score points)')
    axes[2].set_xticks([0, 2, 4, 6, 8, 10]); axes[2].set_ylim(-1.0, 14.5)
    for ax in axes:
        ax.axhline(0.0, color=INK, lw=0.8, zorder=2)
        ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
    fig.legend(handles=handles, loc='upper center', ncol=2, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.02),
               handlelength=2.4, columnspacing=1.6)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(fig_path, dpi=300)
    print('wrote', fig_path)


if __name__ == '__main__':
    res = sys.argv[1] if len(sys.argv) > 1 else os.path.join('analysis', 'results', 'case_studies')
    credit(os.path.join(res, 'credit_scores.jsonl'))
    print()
    law_data()
    law(os.path.join(res, 'law_school_retake.jsonl'), 'retake', table=True)
    law(os.path.join(res, 'law_school_access.jsonl'), 'access', table=False)
    if len(sys.argv) > 2:
        figure(res, sys.argv[2])
