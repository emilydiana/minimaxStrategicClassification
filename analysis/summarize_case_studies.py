"""
Tables and quoted numbers for the two case studies (credit scores, law school admissions).

Reads the output of credit_scores_exact.py and law_school_exact.py:
  RESULTS/credit_scores.jsonl
  RESULTS/law_school_retake.jsonl[.gz]     budgets from the published gains of repeat test takers
  RESULTS/law_school_access.jsonl[.gz]     the same budgets scaled by family income bracket (stress scenario)
and prints the LaTeX rows of both tables and every number quoted in the text.

Usage: python analysis/summarize_case_studies.py [RESULTS=analysis/results/case_studies]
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


if __name__ == '__main__':
    res = sys.argv[1] if len(sys.argv) > 1 else os.path.join('analysis', 'results', 'case_studies')
    credit(os.path.join(res, 'credit_scores.jsonl'))
    print()
    law_data()
    law(os.path.join(res, 'law_school_retake.jsonl'), 'retake', table=True)
    law(os.path.join(res, 'law_school_access.jsonl'), 'access', table=False)
