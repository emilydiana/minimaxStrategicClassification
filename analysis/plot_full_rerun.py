"""
Figures, the deployment table and the numbers quoted in the text, from the output of analysis/full_rerun.py.

Usage: python analysis/plot_full_rerun.py RESULTS_DIR FIG_DIR [report|figures|all]
Run from the repository root. Figure file names match the ones the paper includes.
"""
import sys, os, json, glob, collections
import numpy as np
sys.path.insert(0, os.getcwd())

RES, FIG = sys.argv[1], sys.argv[2]
WHAT = sys.argv[3] if len(sys.argv) > 3 else 'all'
os.makedirs(FIG, exist_ok=True)

DATASETS = ['COMPAS', 'Credit', 'Communities', 'Heart']
EQUAL = {'COMPAS': '1,1,1,1', 'Credit': '1,1,1,1', 'Communities': '1,1,1,1', 'Heart': '1,1'}
UNEQUAL = {'Heart': ['1,0', '1,0.5', '0.5,1'],
           'Credit': ['1,1,0,0', '1,0.5,0,0', '0.25,0.5,1,1'],
           'COMPAS': ['0,1,0.75,0', '0.25,1,1,0.25', '1,0.5,0.5,1']}
EXTRA = {'Credit': ['1,1,0.1,0.1'], 'COMPAS': ['1,1,0,0']}      # used by the exact benchmarks and the deployment table
LEARNERS = [('nonstrategic', 'Non-Strategic', '#257de0', 'o'), ('naive', 'Naïve Strategic', '#f47230', 's'),
            ('ours', 'Ours', '#00b894', '^')]
INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'

# ---------------------------------------------------------------- load
R = collections.defaultdict(lambda: collections.defaultdict(dict))   # (dataset, profile, learner) -> tau -> seed -> record
for sub in ('base', 'ours'):
    for f in sorted(glob.glob(os.path.join(RES, sub, '*.jsonl'))):
        for line in open(f):
            r = json.loads(line)
            R[(r['dataset'], r['fracs_key'], r['learner'])][r['tau']][r['seed']] = r
TAUS = [0.5 * i for i in range(13)]


def metric(r, m):
    if m == 'err':
        return max(r['te_group_err'])
    if m == 'err_train':
        return max(r['tr_group_err'])
    if m == 'pop':
        return r['te_pop_err']
    if m == 'sb':
        return max(r['te_sb'])
    raise KeyError(m)


def seeds_of(ds, fk):
    """Seeds for which all three learners have every budget level."""
    s = None
    for ln, _, _, _ in LEARNERS:
        for t in TAUS:
            have = set(R[(ds, fk, ln)].get(t, {}))
            s = have if s is None else s & have
    return sorted(s or [])


def series(ds, fk, learner, m, seeds=None):
    """mean and 95% half-width (1.96 standard errors across splits) for every budget level."""
    seeds = seeds or seeds_of(ds, fk)
    V = np.array([[metric(R[(ds, fk, learner)][t][s], m) for s in seeds] for t in TAUS])
    half = 1.96 * V.std(1, ddof=1) / np.sqrt(V.shape[1]) if V.shape[1] > 1 else np.zeros(len(TAUS))
    return V.mean(1), half, V


def fkey_title(fk):
    return '(' + fk.replace(',', ', ') + ')'


# ---------------------------------------------------------------- figures
def setup():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK, 'text.color': INK,
                         'xtick.color': MUTED, 'ytick.color': MUTED, 'axes.linewidth': 0.6, 'legend.fontsize': 7.5})
    return plt


def new_ax(plt):
    fig, ax = plt.subplots(figsize=(3.0, 2.3))
    ax.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    return fig, ax


def legend_top(ax, ncol):
    """Legend in one or two rows above the axes, so that it never covers the data."""
    ax.legend(frameon=False, loc='lower left', bbox_to_anchor=(-0.02, 1.0), ncol=ncol, handlelength=1.3,
              columnspacing=0.9, handletextpad=0.4, borderaxespad=0.1, fontsize=7)


def save(plt, fig, name):
    fig.savefig(os.path.join(FIG, name), dpi=300, bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)


def fig_vs_tau(plt, ds, fk, m, name, ylabel):
    if not seeds_of(ds, fk):
        return
    fig, ax = new_ax(plt)
    for ln, lab, col, mk in LEARNERS:
        mu, half, _ = series(ds, fk, ln, m)
        ax.fill_between(TAUS, mu - half, mu + half, color=col, alpha=0.13, lw=0)
        ax.plot(TAUS, mu, color=col, lw=1.8, marker=mk, ms=3.6, mec='white', mew=0.6, label=lab,
                solid_capstyle='round', solid_joinstyle='round')
    ax.set_xlabel('Manipulation budget $\\tau$'); ax.set_ylabel(ylabel); ax.set_xticks(range(7))
    legend_top(ax, 3)
    save(plt, fig, name)


def fig_sb_vs_err(plt, ds, fk, name):
    if not seeds_of(ds, fk):
        return
    fig, ax = new_ax(plt)
    for ln, lab, col, mk in LEARNERS:
        e, half, _ = series(ds, fk, ln, 'err'); sb, _, _ = series(ds, fk, ln, 'sb')
        ax.fill_between(sb, e - half, e + half, color=col, alpha=0.13, lw=0)
        ax.plot(sb, e, color=col, lw=1.8, marker=mk, ms=3.6, mec='white', mew=0.6, label=lab,
                solid_capstyle='round', solid_joinstyle='round')
    ax.set_xlabel('Max group social burden'); ax.set_ylabel('Max group error')
    legend_top(ax, 3)
    save(plt, fig, name)


def fig_convergence(plt, ds, name, seedidx=0, tau=1.0):
    path = os.path.join(RES, 'ours_rounds', '%s_%s_%d_tau%s.npz' % (ds, EQUAL[ds], seedidx, tau))
    if not os.path.exists(path):
        return
    z = np.load(path)
    run = np.cumsum(z['Etr'] / z['ntr'], axis=0) / np.arange(1, len(z['Etr']) + 1)[:, None]
    try:
        from analysis.full_rerun import Data
        names = [str(v).strip() for v in np.ravel(Data(ds).gnames)]
    except Exception:
        names = ['%d' % (k + 1) for k in range(run.shape[1])]
    fig, ax = new_ax(plt)
    for k, col in zip(range(run.shape[1]), ['#257de0', '#f47230', '#00b894', '#f2a600']):
        ax.plot(np.arange(1, len(run) + 1), run[:, k], color=col, lw=1.4, label='Group %s (n = %d)' % (names[k], z['ntr'][k]))
    ax.set_xlabel('Rounds'); ax.set_ylabel('Group error of the mixture (train)')
    legend_top(ax, 2)
    save(plt, fig, name)


def load_pareto():
    P = collections.defaultdict(lambda: collections.defaultdict(dict))  # (dataset, profile, tau, learner) -> gamma_idx -> seed -> rec
    for f in sorted(glob.glob(os.path.join(RES, 'pareto', '*.jsonl'))):
        for line in open(f):
            r = json.loads(line)
            P[(r['dataset'], r['fracs_key'], r['tau'], r['learner'])][r['gamma_idx']][r['seed']] = r
    return P


def frontier(pts):
    """Non-dominated points (smaller is better in both coordinates), sorted by the first coordinate."""
    out, best = [], np.inf
    for x, y in sorted(pts):
        if y < best - 1e-12:
            out.append((x, y)); best = y
    return np.array(out)


def pareto_points(P, ds, fk, tau, ln):
    """Per bound gamma, the average over splits of (max group test error, population test error)."""
    G = P[(ds, fk, tau, ln)]
    if not G:
        return None, 0
    seeds = set.intersection(*[set(v) for v in G.values()]) if G else set()
    pts = [(np.mean([G[gi][s]['te_max'] for s in seeds]), np.mean([G[gi][s]['te_pop'] for s in seeds])) for gi in sorted(G)]
    return np.array(pts), len(seeds)


def fig_pareto(plt, P, ds, fk, tau, name):
    fig, ax = new_ax(plt); drawn = False
    for ln, lab, col, mk in LEARNERS:
        pts, n = pareto_points(P, ds, fk, tau, ln)
        if pts is None or n == 0:
            continue
        drawn = True
        fr = frontier([tuple(p) for p in pts])
        ax.scatter(pts[:, 0], pts[:, 1], s=14, color=col, alpha=0.35, lw=0, marker=mk)
        ax.plot(fr[:, 0], fr[:, 1], color=col, lw=1.8, marker=mk, ms=4.2, mec='white', mew=0.6, label=lab)
    if drawn:
        ax.set_xlabel('Max group error'); ax.set_ylabel('Population error')
        legend_top(ax, 3)
        save(plt, fig, name)
    else:
        plt.close(fig)


def figures():
    plt = setup()
    for ds in DATASETS:
        fig_vs_tau(plt, ds, EQUAL[ds], 'err', '%s_MaxGroupError.png' % ds, 'Max group error')
        fig_vs_tau(plt, ds, EQUAL[ds], 'sb', 'val_MaxGroupSocialBurden_%s_%s.png' % (ds, EQUAL[ds].replace(',', '_')),
                   'Max group social burden')
        fig_sb_vs_err(plt, ds, EQUAL[ds], 'valMaxGroupSocialBurden_vs_valMaxGroupError_%s_%s.png' % (ds, EQUAL[ds].replace(',', '_')))
        fig_convergence(plt, ds, '%s_GroupError_vs_Rounds.png' % ds)
        for fk in UNEQUAL.get(ds, []):
            fig_vs_tau(plt, ds, fk, 'err', '%s_MaxGroupError_(%s).png' % (ds, fk), 'Max group error')
            fig_vs_tau(plt, ds, fk, 'sb', 'val_MaxGroupSocialBurden_%s_%s.png' % (ds, fk.replace(',', '_')), 'Max group social burden')
            fig_sb_vs_err(plt, ds, fk, 'valMaxGroupSocialBurden_vs_valMaxGroupError_%s_%s.png' % (ds, fk.replace(',', '_')))
    P = load_pareto()
    fig_pareto(plt, P, 'Communities', '1,1,1,1', 1.0, 'Val_PopError_vs_MaxGroupError_Budget_Communities.png')
    fig_pareto(plt, P, 'Credit', '1,0.5,0,0', 3.0, 'Val_PopError_vs_MaxGroupError_Credit.png')
    fig_pareto(plt, P, 'COMPAS', '0.25,1,1,0.25', 0.5, 'Val_PopError_vs_MaxGroupError_Compas_Budget_half.png')
    fig_pareto(plt, P, 'COMPAS', '0.25,1,1,0.25', 3.0, 'Val_PopError_vs_MaxGroupError_Compas_Budget_3.png')
    fig_pareto(plt, P, 'Heart', '0.5,1', 0.5, 'Val_PopError_vs_MaxGroupError_Heart_Budget_Half.png')


# ---------------------------------------------------------------- deployment table
def deploy_rows(settings, taus=(1.0, 3.0)):
    """Deployment statistics per run, computed from the per-round files in RES/ours_rounds. The statistics are
    also stored in RES/deploy_stats.json and read from there when the per-round files are not available."""
    from scipy.optimize import linprog
    cache_path = os.path.join(RES, 'deploy_stats.json')
    cache = json.load(open(cache_path)) if os.path.exists(cache_path) else {}
    rows = []; fresh = False
    for ds, fk in settings:
        for tau in taus:
            stats = []; key = '%s|%s|%s' % (ds, fk, tau)
            for path in sorted(glob.glob(os.path.join(RES, 'ours_rounds', '%s_%s_*_tau%s.npz' % (ds, fk, tau)))):
                z = np.load(path)
                TR, TE = z['Etr'] / z['ntr'], z['Ete'] / z['nte']
                T, G = TR.shape
                res = linprog(np.r_[np.zeros(T), 1.0], A_ub=np.c_[TR.T, -np.ones(G)], b_ub=np.zeros(G),
                              A_eq=np.r_[np.ones(T), 0.0][None, :], b_eq=[1.0],
                              bounds=[(0, None)] * T + [(None, None)], method='highs-ds')
                q = np.clip(res.x[:T], 0, None); q[q < 1e-9] = 0; q /= q.sum()
                draw = TE.max(1); best = int(np.argmin(TR.max(1)))
                stats.append(dict(mix=TE.mean(0).max(), draw=draw.mean(), lo=np.quantile(draw, 0.05), hi=np.quantile(draw, 0.95),
                                  supp=int((q > 0).sum()), sparse=(q @ TE).max(), best=TE[best].max(),
                                  qdraw=float(q @ draw), qworst=float(draw[q > 0].max()),
                                  mix_tr=TR.mean(0).max(), sparse_tr=float(res.fun), best_tr=TR[best].max()))
                stats[-1] = {k: (int(v) if k == 'supp' else float(v)) for k, v in stats[-1].items()}
            if len(stats) >= len(cache.get(key, [])) and stats:
                fresh = fresh or cache.get(key) != stats
                cache[key] = stats
            else:
                stats = cache.get(key, [])
            if stats:
                rows.append((ds, fk, tau, len(stats), {k: (max if k == 'supp' else np.mean)([s[k] for s in stats]) for k in stats[0]},
                             stats))
    if fresh:
        try:
            json.dump(cache, open(cache_path, 'w'))
        except OSError:
            pass
    return rows


def print_deploy():
    settings = [('Heart', '0.5,1'), ('Heart', '1,0'), ('Heart', '1,1'), ('Credit', '1,0.5,0,0'), ('Credit', '1,1,0,0'),
                ('Credit', '1,1,1,1'), ('COMPAS', '0,1,0.75,0'), ('COMPAS', '1,1,0,0'), ('COMPAS', '1,1,1,1'),
                ('Communities', '1,1,1,1')]
    rows = deploy_rows(settings)
    print('\n% deployment table: dataset & f & tau & mixture & draw & 5-95% & |supp| & sparse & best single   (splits)')
    for ds, fk, tau, n, a, _ in rows:
        print('%s & $(%s)$ & %g & %.3f & %.3f & [%.3f, %.3f] & %d & %.3f & %.3f \\\\   %% %d splits'
              % (ds, fk, tau, a['mix'], a['draw'], a['lo'], a['hi'], a['supp'], a['sparse'], a['best'], n))
    if rows:
        A = [a for _, _, _, _, a, _ in rows]; S = [s for r in rows for s in r[5]]
        print('%% draw mean minus mixture: max over settings %.4f; 95th pct of a draw minus mixture: max %.4f'
              % (max(a['draw'] - a['mix'] for a in A), max(a['hi'] - a['mix'] for a in A)))
        print('%% sparse minus mixture (test): min %.4f max %.4f; best single minus mixture (test): min %.4f max %.4f; max support %d; support counts over runs %s'
              % (min(a['sparse'] - a['mix'] for a in A), max(a['sparse'] - a['mix'] for a in A),
                 min(a['best'] - a['mix'] for a in A), max(a['best'] - a['mix'] for a in A), max(a['supp'] for a in A),
                 dict(sorted(collections.Counter(s['supp'] for s in S).items()))))
        print('%% a single draw from the sparse lottery minus the lottery (test): max over settings of the mean %.4f; '
              'worst rule in its support minus the lottery: max %.4f'
              % (max(a['qdraw'] - a['sparse'] for a in A), max(a['qworst'] - a['sparse'] for a in A)))
        print('%% on train: sparse minus mixture mean %.4f (min %.4f); best single minus sparse: mean %.4f max %.4f'
              % (np.mean([s['sparse_tr'] - s['mix_tr'] for s in S]), min(s['sparse_tr'] - s['mix_tr'] for s in S),
                 np.mean([s['best_tr'] - s['sparse_tr'] for s in S]), max(s['best_tr'] - s['sparse_tr'] for s in S)))


# ---------------------------------------------------------------- numbers quoted in the text
def report():
    print('% splits per setting:', {(ds, fk): len(seeds_of(ds, fk)) for ds in DATASETS for fk in [EQUAL[ds]] + UNEQUAL.get(ds, []) + EXTRA.get(ds, [])})
    devs = [max(r.get('check_tr_dev', 0), r.get('check_te_dev', 0)) for k in R for t in R[k] for r in R[k][t].values()]
    print('%% consistency of the scoring with do_learning: max deviation %.1e over %d records' % (max(devs), len(devs)))
    pos = [t for t in TAUS if t > 0]; ip = [TAUS.index(t) for t in pos]
    print('\n% ---- equal budgets (max group test error, mean over splits)')
    for ds in DATASETS:
        fk = EQUAL[ds]
        if not seeds_of(ds, fk):
            continue
        ns, _, _ = series(ds, fk, 'nonstrategic', 'err'); na, _, _ = series(ds, fk, 'naive', 'err'); ou, _, V = series(ds, fk, 'ours', 'err')
        both = (na + ou) / 2
        print('%% %-11s non-strategic vs mean of the two strategic methods over tau>0: +%.0f%% (%.3f vs %.3f); ours minus naive: mean %.4f, max abs %.4f; '
              'at tau=6: non-strategic %.3f naive %.3f ours %.3f'
              % (ds, 100 * np.mean(ns[ip] / both[ip] - 1), ns[ip].mean(), both[ip].mean(), np.mean(ou[ip] - na[ip]), np.max(np.abs(ou[ip] - na[ip])),
                 ns[-1], na[-1], ou[-1]))
    print('\n% ---- unequal budgets (max group test error)')
    for ds in ['Heart', 'Credit', 'COMPAS']:
        for fk in UNEQUAL[ds] + EXTRA.get(ds, []):
            if not seeds_of(ds, fk):
                continue
            ns, _, _ = series(ds, fk, 'nonstrategic', 'err'); na, nh, Vn = series(ds, fk, 'naive', 'err'); ou, oh, Vo = series(ds, fk, 'ours', 'err')
            d = Vn - Vo; dm = d.mean(1); dse = d.std(1, ddof=1) / np.sqrt(d.shape[1])
            worse = [TAUS[i] for i in ip if dm[i] < 0]
            print('%% %-7s %-14s naive minus ours: mean over tau>0 %.3f; tau=1 %.3f, tau=3 %.3f, tau=6 %.3f (ratio %.2f); ours ahead at %d/12 budgets; '
                  'ours behind at tau=%s (largest deficit %.3f)'
                  % (ds, fk, dm[ip].mean(), dm[2], dm[6], dm[12], na[12] / ou[12], sum(dm[i] > 0 for i in ip), worse, -min(dm[ip].min(), 0)))
            print('%%         levels at tau=6: non-strategic %.3f naive %.3f ours %.3f | at tau=3: %.3f %.3f %.3f' % (ns[12], na[12], ou[12], ns[6], na[6], ou[6]))
            # the same comparison on the training sample, split by split
            _, _, Tn = series(ds, fk, 'naive', 'err_train'); _, _, To = series(ds, fk, 'ours', 'err_train')
            dt = To - Tn
            bi = [i for i in ip if dm[i] < 0]
            print('%%         training sample, ours minus naive: over tau>0 in [%.3f, %.3f]; ours lower in every split at %d/12 budgets%s'
                  % (dt.mean(1)[ip].min(), dt.mean(1)[ip].max(), sum(bool(np.all(dt[i] < -1e-12)) for i in ip),
                     ('; at the budgets where ours is behind on test: in [%.3f, %.3f]' % (dt.mean(1)[bi].min(), dt.mean(1)[bi].max())) if bi else ''))
    print('\n% ---- social burden (max group, test)')
    for ds in DATASETS:
        for fk in [EQUAL[ds]] + UNEQUAL.get(ds, []):
            if not seeds_of(ds, fk):
                continue
            S = {ln: series(ds, fk, ln, 'sb') for ln, _, _, _ in LEARNERS}
            mono = {ln: bool(np.all(np.diff(S[ln][0]) >= -1e-9)) for ln in S}
            d = S['naive'][0] - S['ours'][0]
            print('%% %-11s %-14s at tau=6: non-strategic %.2f naive %.2f ours %.2f; at tau=3: %.2f %.2f %.2f; ours below naive at %d/12 budgets (above at tau=%s); '
                  'monotone in tau: %s' % (ds, fk, S['nonstrategic'][0][12], S['naive'][0][12], S['ours'][0][12], S['nonstrategic'][0][6],
                                           S['naive'][0][6], S['ours'][0][6], sum(d[i] > 1e-9 for i in ip),
                                           [TAUS[i] for i in ip if d[i] < -1e-9], mono))
            e_o, _, _ = series(ds, fk, 'ours', 'err'); e_n, _, _ = series(ds, fk, 'naive', 'err')
            small = [i for i in ip if TAUS[i] <= 1.0]
            print('%%         ours minus naive: in [%.3f, %.3f] over tau>0, %+.1f%% at tau=6, at most %+.3f for tau<=1; max group error of ours for tau>=2 in '
                  '[%.3f, %.3f], of naive at tau=6 %.3f; largest social burden: ours %.2f, naive %.2f'
                  % (-d[ip].max(), -d[ip].min(), 100 * (S['ours'][0][12] / S['naive'][0][12] - 1), max(-d[i] for i in small),
                     e_o[4:].min(), e_o[4:].max(), e_n[12], S['ours'][0].max(), S['naive'][0].max()))
    P = load_pareto()
    print('\n% ---- accuracy versus fairness (per-gamma averages over splits; frontier of test points)')
    for ds, fk, tau in [('Communities', '1,1,1,1', 1.0), ('Credit', '1,0.5,0,0', 3.0), ('COMPAS', '0.25,1,1,0.25', 0.5),
                        ('COMPAS', '0.25,1,1,0.25', 3.0), ('Heart', '0.5,1', 0.5)]:
        for ln, _, _, _ in LEARNERS:
            pts, n = pareto_points(P, ds, fk, tau, ln)
            if pts is None or n == 0:
                continue
            fr = frontier([tuple(p) for p in pts])
            print('%% %-11s %-14s tau=%g %-12s %d splits, %d bounds: max-group error range [%.3f, %.3f], population error range [%.3f, %.3f]; frontier %s'
                  % (ds, fk, tau, ln, n, len(pts), pts[:, 0].min(), pts[:, 0].max(), pts[:, 1].min(), pts[:, 1].max(),
                     ' '.join('(%.3f, %.3f)' % tuple(p) for p in fr)))
    print_deploy()


if WHAT in ('figures', 'all'):
    figures()
if WHAT in ('report', 'all'):
    report()
