"""
Exact computations for score-based rules (journal revision: results that do not rely on the heuristic oracle).

Hypothesis class: thresholds on K fixed score directions, H_K = { 1[w_k . x >= theta] }.
With l2 costs c_g(x, z) = ||x - z|| / tau_g, an agent (x, g) is accepted by (k, theta) iff its
"reach" w_k . x + tau_g clears theta, so the strategic problem over H_K is a non-strategic
threshold problem on reach values and everything below is exact (no heuristic oracle):

  * weighted ERM over H_K (a sweep over the sorted reach values),
  * the best deterministic rule in H_K (enumeration),
  * the best randomized rule in Delta(H_K) (a linear program with G + 1 rows),
  * Algorithm 1 (the minimax algorithm for objective I; Algorithm 2 in the journal draft) run with
    the exact oracle (to check it reaches the LP value),
  * the naive strategic baseline inside the same class (non-strategic optimum shifted by the mean budget),
  * for the single-score class (K = 1): V_0, OPT, the naive gap, the modulus M of the uniform-correction
    bound, and the bunching estimate of the budgets from one simulated past deployment.

Score directions are fit on the training split without regard to strategic behaviour:
pooled logistic regression, group-balanced logistic regression, pooled least squares, and one
logistic regression per group.

Usage: python analysis/score_rules_exact.py DATASET f1,f2,.. taus(comma) n_seeds out.jsonl [T]
Run from the repository root.
"""
import sys, os, json, types, warnings
import numpy as np
from scipy.optimize import linprog
sys.path.insert(0, os.getcwd())
warnings.filterwarnings('ignore')
try:
    import torch  # noqa
except ImportError:
    _tw = types.ModuleType('src.torch_wrapper'); _tw.MLPClassifier = None
    sys.modules['src.torch_wrapper'] = _tw
from sklearn.linear_model import LinearRegression, LogisticRegression
from analysis.deployed_guarantee import load
from src.train_test_split import create_validation_split


def fit_directions(X, y, g, G):
    """Unit-norm score directions, fit non-strategically on the training split."""
    dirs, names = [], []

    def add(w, name):
        nw = np.linalg.norm(w)
        if nw > 1e-10:
            dirs.append(w / nw); names.append(name)

    add(LogisticRegression(max_iter=5000).fit(X, y).coef_.ravel(), 'lr')
    sizes = np.bincount(g, minlength=G)
    add(LogisticRegression(max_iter=5000).fit(X, y, sample_weight=(len(y) / (G * sizes))[g]).coef_.ravel(), 'lr_balanced')
    add(LinearRegression().fit(X, y).coef_.ravel(), 'ols')
    for k in range(G):
        m = g == k
        if len(np.unique(y[m])) == 2:
            add(LogisticRegression(max_iter=5000).fit(X[m], y[m]).coef_.ravel(), 'lr_group%d' % k)
    return np.array(dirs), names


class ScoreClass:
    """Thresholds on fixed scores; group errors under best responses are computed exactly."""

    def __init__(self, U, y, g, G):
        self.U, self.y, self.g, self.G = U, y, g, G      # U: n x K matrix of scores w_k . x
        self.K = U.shape[1]

    def group_errors(self, k, thetas, taus):
        """Error of every group at thresholds `thetas` on score k when group budgets are `taus` (length G)."""
        E = np.zeros((len(thetas), self.G))
        for a in range(self.G):
            m = self.g == a
            r = self.U[m, k] + taus[a]
            # accepted iff reach > theta (budget > 0) or score >= theta (budget = 0)
            side = 'right' if taus[a] > 0 else 'left'
            rp, rn = np.sort(r[self.y[m] == 1]), np.sort(r[self.y[m] == 0])
            rejected_pos = np.searchsorted(rp, thetas, side=side)
            accepted_neg = len(rn) - np.searchsorted(rn, thetas, side=side)
            E[:, a] = (rejected_pos + accepted_neg) / m.sum()
        return E

    def candidates(self, taus):
        """All labelings of the sample: midpoints between consecutive distinct reach values, per score."""
        ks, ths = [], []
        for k in range(self.K):
            r = np.unique(np.round(self.U[:, k] + taus[self.g], 9))   # merge reach values equal up to rounding
            th = np.r_[r[0] - 1.0, 0.5 * (r[1:] + r[:-1]), r[-1] + 1.0]
            ks.append(np.full(len(th), k)); ths.append(th)
        return np.concatenate(ks), np.concatenate(ths)

    def error_matrix(self, ks, ths, taus):
        E = np.zeros((len(ks), self.G))
        for k in range(self.K):
            m = ks == k
            if m.any():
                E[m] = self.group_errors(k, ths[m], taus)
        return E


def solve_minimax_lp(E):
    """min_q max_g (q^T E)_g over the simplex. Returns (value, q); a vertex solution has support <= G."""
    N, G = E.shape
    c = np.r_[np.zeros(N), 1.0]
    A_ub = np.c_[E.T, -np.ones(G)]
    A_eq = np.r_[np.ones(N), 0.0][None, :]
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(G), A_eq=A_eq, b_eq=[1.0],
                  bounds=[(0, None)] * N + [(None, None)], method='highs-ds')
    q = np.clip(res.x[:N], 0, None); q[q < 1e-10] = 0; q /= q.sum()
    return float(res.fun), q


def alg1_exact(E, sizes, T):
    """Algorithm 1 with the exact oracle: the best response to lambda is argmin_j (E lambda)_j."""
    lam = sizes / sizes.sum()
    counts = np.zeros(len(E))
    for t in range(1, T + 1):
        j = int(np.argmin(E @ lam))
        counts[j] += 1
        lam = lam * np.exp(t ** -0.5 * E[j]); lam /= lam.sum()
    return counts / T


def modulus(u, y, delta):
    """sup_u sup_{|v| <= delta} |e(u + v) - e(u)| for the empirical error profile e of one group:
    the largest net label imbalance, as a fraction of the group, among agents whose scores fall in a
    window of width at most delta. Agents with equal scores are kept together."""
    if delta <= 0:
        return 0.0
    vals, inv = np.unique(u, return_inverse=True)
    steps = np.bincount(inv, weights=np.where(y == 1, 1.0, -1.0), minlength=len(vals)) / len(u)
    P = np.r_[0.0, np.cumsum(steps)]                       # e jumps by steps[k] as the threshold passes vals[k]
    hi = np.searchsorted(vals, vals + delta, side='right')
    best = 0.0
    for i in range(len(vals)):
        seg = P[i:hi[i] + 1] - P[i]
        best = max(best, seg.max(), -seg.min())
    return float(best)


def bunching_estimate(u, g, tg, theta, G, max_rounds=8):
    """Budgets from the hole that manipulation leaves below a deployed threshold.
    Under threshold theta, group-a agents with theta - tau_a < u < theta move to theta, so the largest
    observed score below theta sits at theta - tau_a. If nobody in a group is left below the threshold
    the budget is censored (only tau_a >= theta - min u is learned) and the threshold is raised and redeployed."""
    tau_hat = np.full(G, np.nan); rounds = 0
    while np.isnan(tau_hat).any() and rounds < max_rounds:
        rounds += 1
        lower = 0.0
        for a in range(G):
            if not np.isnan(tau_hat[a]):
                continue
            ua = u[g == a]
            stay_below = ua[(ua < theta) & ~(ua + tg[a] > theta)]
            if len(stay_below):
                tau_hat[a] = theta - stay_below.max()
            else:
                lower = max(lower, theta - ua.min())
        theta = theta + max(lower, 1e-9)
    for a in range(G):                                   # still censored after max_rounds: use the lower bound
        if np.isnan(tau_hat[a]):
            tau_hat[a] = theta - u[g == a].min()
    return tau_hat, rounds


def main(name, fracs, taus, nseeds, out, T):
    X, y, gl2, _ = load(name)
    gl2 = np.atleast_2d(gl2); gl = gl2.flatten()
    G = len(np.unique(gl)); fracs = np.array(fracs, float)
    for s in range(nseeds):
        seed = 4235255 + s
        Xtr, Xte, ytr, yte, gtr, gte, _, _ = create_validation_split(X, y, fracs[gl], gl2, 0.3, seed)
        gtr, gte = gtr.flatten(), gte.flatten()
        sizes = np.bincount(gtr, minlength=G).astype(float)
        W, names = fit_directions(Xtr, ytr, gtr, G)
        for label, cols in (('single', [0]), ('menu', list(range(len(W))))):
            tr = ScoreClass(Xtr @ W[cols].T, ytr, gtr, G)
            te = ScoreClass(Xte @ W[cols].T, yte, gte, G)
            zero = np.zeros(G)
            ks0, th0 = tr.candidates(zero)
            E0 = tr.error_matrix(ks0, th0, zero)
            v0_rand, q0 = solve_minimax_lp(E0)
            j0 = int(np.argmin(E0.max(1))); v0_det = float(E0[j0].max())
            for tau in taus:
                tg = fracs * tau
                tbar = float(tg[gtr].mean())
                ks, th = tr.candidates(tg)
                E = tr.error_matrix(ks, th, tg)
                Ete = te.error_matrix(ks, th, tg)
                opt_rand, q = solve_minimax_lp(E)
                jd = int(np.argmin(E.max(1)))
                p1 = alg1_exact(E, sizes, T)
                rec = dict(dataset=name, fracs=fracs.tolist(), tau=tau, seed=seed, cls=label, K=len(cols), G=G,
                           n_train=len(ytr), n_rules=len(E), tbar=tbar, T=T,
                           v0_rand=v0_rand, v0_det=v0_det,
                           opt_rand_train=opt_rand, opt_rand_test=float((q @ Ete).max()),
                           opt_rand_support=int((q > 0).sum()),
                           opt_det_train=float(E[jd].max()), opt_det_test=float(Ete[jd].max()),
                           alg1_train=float((p1 @ E).max()), alg1_test=float((p1 @ Ete).max()))
                # baselines inside the same class, built from the non-strategic optimum
                for tag, kk, tt, qq in (('rand', ks0[q0 > 0], th0[q0 > 0], q0[q0 > 0]),
                                        ('det', ks0[[j0]], th0[[j0]], np.ones(1))):
                    for bname, shift in (('nonstrategic', 0.0), ('naive', tbar)):
                        rec['%s_%s_train' % (bname, tag)] = float((qq @ tr.error_matrix(kk, tt + shift, tg)).max())
                        rec['%s_%s_test' % (bname, tag)] = float((qq @ te.error_matrix(kk, tt + shift, tg)).max())
                if label == 'single':
                    # uniform-correction bound: gap <= 2 M with M = max_g omega_g(|tau_g - tbar|)
                    M = max(modulus(tr.U[gtr == a, 0], ytr[gtr == a], abs(tg[a] - tbar)) for a in range(G))
                    rec['M'] = M
                    rec['naive_gap_train'] = rec['naive_det_train'] - rec['opt_det_train']
                    # bunching estimate of the budgets from past deployments, starting at the non-strategic rule
                    tau_hat, rounds = bunching_estimate(tr.U[:, 0], gtr, tg, th0[j0], G)
                    rec['bunch_rounds'] = rounds
                    ksh, thh = tr.candidates(tau_hat)
                    jh = int(np.argmin(tr.error_matrix(ksh, thh, tau_hat).max(1)))
                    rec['tau_hat'] = tau_hat.tolist(); rec['tau_true'] = tg.tolist()
                    rec['bunch_train'] = float(tr.error_matrix(ksh[[jh]], thh[[jh]], tg).max())
                    rec['bunch_test'] = float(te.error_matrix(ksh[[jh]], thh[[jh]], tg).max())
                with open(out, 'a') as f:
                    f.write(json.dumps(rec) + '\n')


if __name__ == '__main__':
    name = sys.argv[1]
    fracs = [float(v) for v in sys.argv[2].split(',')]
    taus = [float(v) for v in sys.argv[3].split(',')]
    nseeds = int(sys.argv[4]); out = sys.argv[5]
    T = int(sys.argv[6]) if len(sys.argv) > 6 else 1000
    main(name, fracs, taus, nseeds, out, T)
