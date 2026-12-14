"""
Exact tradeoff between the largest group error and the overall error for score-based rules, and a check of
the constrained algorithm (objective II) against it.

For thresholds on K fixed scores, the strategic problem is a threshold problem on reach values
(analysis/score_rules_exact.py). For every bound beta, the problem

    minimize the overall error of a lottery over rules   subject to   every group's error <= beta

is therefore a linear program with G + 1 rows. Solving it for bounds between the minimax value and the
largest group error of the error-minimizing rule gives the whole tradeoff curve on the training split, with
no heuristic oracle, no step size and no grid of bounds that may fail to bind. Per split the script records

  * the curve of the strategic-aware learner, on the training split and on held-out data,
  * the two baselines inside the same class: the same program solved as if nobody manipulated, deployed as
    it is (non-strategic) or with every threshold raised by the average budget (naive strategic),
  * the constrained algorithm run with the exact oracle (projected gradient ascent on the dual variables,
    best responses by enumeration), which should reach the linear program,
  * with `check`, the repository's learner (src.minmaxML.do_learning with relaxed=True) with the exact
    oracle in place of the heuristic. This runs the code path of the experiments (dual update, sample
    weights, averaging over rounds), so a disagreement with the linear program would be a bug there.

Usage: python analysis/tradeoff_exact.py DATASET f1,f2,.. TAU N_SEEDS OUT.jsonl [T] [check]
Run from the repository root.
"""
import sys, os, json, types, warnings, time
import numpy as np
from scipy.optimize import linprog
sys.path.insert(0, os.getcwd())
warnings.filterwarnings('ignore')
from analysis.score_rules_exact import fit_directions, ScoreClass, solve_minimax_lp, load
from src.train_test_split import create_validation_split

N_POS = 21          # positions on a curve: bound = minimax value + u * (largest bound that binds - minimax value)
CHECK_POS = [0, 4, 8, 12, 16, 20]     # positions at which the repository's learner is run with the exact oracle
SEED0 = 4235255
TOL = 1e-9


def lp_min_error(E, shares, beta):
    """min_q q.E.shares subject to (q.E)_g <= beta for every group, q in the simplex. Returns (value, q)."""
    N, G = E.shape
    res = linprog(E @ shares, A_ub=E.T, b_ub=np.full(G, beta), A_eq=np.ones((1, N)), b_eq=[1.0],
                  bounds=[(0, None)] * N, method='highs-ds')
    if res.status != 0:
        return None, None
    q = np.clip(res.x, 0, None); q[q < 1e-12] = 0; q /= q.sum()
    return float(res.fun), q


def lp_min_bound(E, shares, level):
    """The smallest max group error among the lotteries whose overall error is at most `level`."""
    N, G = E.shape
    A_ub = np.r_[np.c_[E.T, -np.ones(G)], np.r_[E @ shares, 0.0][None, :]]
    res = linprog(np.r_[np.zeros(N), 1.0], A_ub=A_ub, b_ub=np.r_[np.zeros(G), level],
                  A_eq=np.r_[np.ones(N), 0.0][None, :], b_eq=[1.0],
                  bounds=[(0, None)] * N + [(None, None)], method='highs-ds')
    return float(res.fun)


def exact_curve(E, shares, U):
    """
    The exact tradeoff curve. Its left end is the minimax value. Its right end is the smallest max group
    error among the error-minimizing lotteries, and a larger bound does not bind. Returns the two ends and,
    for every position u in U, the bound and the optimal lottery.
    """
    lo, _ = solve_minimax_lp(E)
    hi = lp_min_bound(E, shares, float((E @ shares).min()) + 1e-10)
    hi = max(hi, lo)
    out = []
    for u in U:
        beta = lo + u * (hi - lo)
        val, q = lp_min_error(E, shares, beta + TOL)
        out.append((beta, q))
    return lo, hi, out


def project(z, B):
    """Euclidean projection onto {lam >= 0, sum(lam) <= B}."""
    c = np.maximum(z, 0)
    if B is None or c.sum() <= B:
        return c
    u = np.sort(z)[::-1]; css = np.cumsum(u) - B
    k = np.nonzero(u - css / (np.arange(len(u)) + 1) > 0)[0][-1]
    return np.maximum(z - css[k] / (k + 1), 0)


def constrained_exact(E, shares, bound, T, B=None):
    """
    The constrained algorithm with the exact oracle. In round t the learner plays the rule that minimizes
    the error weighted by shares + lam, and the dual player takes a projected gradient step of size
    t^(-1/2) towards the groups whose error exceeds the bound. Returns the uniform mixture over the rounds
    (as a distribution over the rows of E) and the largest total dual weight that occurred.
    """
    N, G = E.shape
    lam = np.zeros(G); counts = np.zeros(N); peak = 0.0
    for t in range(1, T + 1):
        j = int(np.argmin(E @ (shares + lam)))
        counts[j] += 1
        lam = project(lam + t ** -0.5 * (E[j] - bound), B)
        peak = max(peak, lam.sum())
    return counts / T, peak


class _Linear:
    def __init__(self, w, b):
        self.coef_, self.intercept_ = w, b

    def predict(self, X):
        return X @ self.coef_ + self.intercept_


def oracle_class(W, cls, ks, ths, E):
    """
    The exact oracle with the interface of the paired regression classifier that do_learning expects:
    fit(X, y, sample_weight) returns the rule of the class with the smallest weighted error under best
    responses. `cls` is the ScoreClass of the training split and E the error matrix of its candidate rules.
    """
    class ExactOracle:
        def __init__(self, regressor_class=None):
            self.regressor = None

        def fit(self, X, y, w):
            assert len(w) == len(cls.g)
            j = int(np.argmin(E @ np.bincount(cls.g, weights=w, minlength=cls.G)))
            self.regressor = _Linear(W[ks[j]], -float(ths[j]))
            return self

        def predict(self, X):
            return self.regressor.predict(X) >= 0
    return ExactOracle


def repository_learner(data, oracle, seed, fracs, tau, bound, steps):
    """do_learning (relaxed) with `oracle` in place of the heuristic; returns the mixture's training errors."""
    import src.minmaxML as mm
    saved = mm.PairedRegressionClassifier
    mm.PairedRegressionClassifier = oracle
    try:
        tauv = data.tau_vector(fracs, tau)
        ret = mm.do_learning(data.X.copy(), data.y, steps, data.gl, 1, 0.5, model_type='PairedRegressionClassifier',
                             group_names=data.gnames, group_types=data.gtypes, data_name=data.name,
                             error_type='0/1 Loss', extra_error_types={}, pop_error_type='',
                             convergence_threshold=1e-12, test_size=0.3, random_split_seed=seed, gamma=bound,
                             relaxed=True, display_plots=False, save_plots=False, save_models=False, dirname='unused',
                             use_input_commands=False, strategic_learner=[False, False], strategic_agent=True,
                             tau=tau, tau_vector=tauv, learner_tau_min_frac=fracs.min(),
                             learner_tau_max_frac=fracs.max(), learner_tau_mean=float(np.mean(tauv)),
                             learner_tau_step=0.1, curr_idx=0, max_error=[0] * 6, avg_error=[0] * 6,
                             val_max_error=[0] * 6, val_avg_error=[0] * 6)
    finally:
        mm.PairedRegressionClassifier = saved
    return np.asarray(ret[3][0][-1], float), float(ret[4][-1]), int(ret[7]) - 1


def main(name, fkey, tau, nseeds, out, T, check):
    X, y, gl2, _ = load(name)
    gl2 = np.atleast_2d(gl2); gl = gl2.flatten()
    G = len(np.unique(gl)); fracs = np.array([float(v) for v in fkey.split(',')])
    U = np.linspace(0, 1, N_POS)
    data = None
    if check:
        from analysis.full_rerun import Data
        data = Data(name)
    done = set()
    if os.path.exists(out):
        for line in open(out):
            try:
                done.add(json.loads(line)['seed'])
            except Exception:
                pass
    for s in range(nseeds):
        seed = SEED0 + s
        if seed in done:
            continue
        t0 = time.time()
        Xtr, Xte, ytr, yte, gtr, gte, _, _ = create_validation_split(X, y, fracs[gl], gl2, 0.3, seed)
        gtr, gte = gtr.flatten(), gte.flatten()
        ntr = np.bincount(gtr, minlength=G).astype(float); nte = np.bincount(gte, minlength=G).astype(float)
        sh, sh_te = ntr / ntr.sum(), nte / nte.sum()
        W, names = fit_directions(Xtr, ytr, gtr, G)
        tr = ScoreClass(Xtr @ W.T, ytr, gtr, G); te = ScoreClass(Xte @ W.T, yte, gte, G)
        tg = fracs * tau; tbar = float(tg[gtr].mean()); zero = np.zeros(G)
        rec = dict(dataset=name, fracs_key=fkey, tau=tau, seed=seed, G=G, K=len(W), n_train=int(ntr.sum()),
                   n_test=int(nte.sum()), sizes_train=ntr.tolist(), sizes_test=nte.tolist(), T=T, tbar=tbar)

        # the strategic-aware learner: the exact curve under the budgets
        ks, th = tr.candidates(tg)
        E = tr.error_matrix(ks, th, tg); Ete = te.error_matrix(ks, th, tg)
        lo, hi, pts = exact_curve(E, sh, U)
        rec.update(n_rules=len(E), lo=lo, hi=hi, bounds=[b for b, _ in pts])
        rec['ours'] = dict(tr_group=[(q @ E).tolist() for _, q in pts], te_group=[(q @ Ete).tolist() for _, q in pts],
                           support=[int((q > 0).sum()) for _, q in pts])

        # the baselines: the same program without manipulation, deployed against the budgets
        ks0, th0 = tr.candidates(zero)
        E0 = tr.error_matrix(ks0, th0, zero)
        lo0, hi0, pts0 = exact_curve(E0, sh, U)
        rec.update(lo0=lo0, hi0=hi0, bounds0=[b for b, _ in pts0])
        for learner, shift in (('nonstrategic', 0.0), ('naive', tbar)):
            trg, teg = [], []
            for _, q in pts0:
                m = q > 0
                trg.append((q[m] @ tr.error_matrix(ks0[m], th0[m] + shift, tg)).tolist())
                teg.append((q[m] @ te.error_matrix(ks0[m], th0[m] + shift, tg)).tolist())
            rec[learner] = dict(tr_group=trg, te_group=teg, believed_group=[(q @ E0).tolist() for _, q in pts0])

        # the constrained algorithm with the exact oracle, at the same bounds
        # `optimum_at_attained` is the smallest overall error of any lottery whose max group error is at most
        # the one the algorithm attained, so the algorithm's overall error minus it is its distance from the curve
        alg = dict(tr_group=[], te_group=[], peak_dual=[], optimum_at_attained=[])
        for beta, _ in pts:
            p, peak = constrained_exact(E, sh, beta, T)
            alg['tr_group'].append((p @ E).tolist()); alg['te_group'].append((p @ Ete).tolist()); alg['peak_dual'].append(peak)
            alg['optimum_at_attained'].append(lp_min_error(E, sh, float((p @ E).max()) + TOL)[0])
        rec['algorithm'] = alg

        # the repository's learner with the exact oracle
        if check:
            oracle = oracle_class(W, tr, ks, th, E)
            rep = dict(pos=CHECK_POS, tr_group=[], tr_pop=[], rounds=[])
            for i in CHECK_POS:
                g_err, pop, rounds = repository_learner(data, oracle, seed, fracs, tau, pts[i][0], T)
                rep['tr_group'].append(g_err.tolist()); rep['tr_pop'].append(pop); rep['rounds'].append(rounds)
            rec['repository_learner'] = rep
        rec['secs'] = round(time.time() - t0, 1)
        with open(out, 'a') as f:
            f.write(json.dumps(rec) + '\n')


if __name__ == '__main__':
    if len(sys.argv) < 6:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), sys.argv[5],
         int(sys.argv[6]) if len(sys.argv) > 6 else 3000, len(sys.argv) > 7 and sys.argv[7] == 'check')
