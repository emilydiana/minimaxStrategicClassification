"""
Self-test of analysis/tradeoff_exact.py on small random instances. Run from the repository root:
    python analysis/test_tradeoff_exact.py

Checks
  1. the projection onto {lam >= 0, sum(lam) <= B} against a bisection on its threshold and random feasible points,
  2. the linear program of objective II against a brute-force search over lotteries on two rules
     (with two groups an optimal lottery needs at most two rules),
  3. the shape of the exact curve: the overall error is non-increasing and convex in the bound, its right
     end is the error-minimizing rule, and no bound below its left end is feasible,
  4. the constrained algorithm with the exact oracle: its bound violation and its distance from the curve
     shrink as the number of rounds grows,
  5. the error matrix of the score class against the repository's computation of errors under best responses
     (src.minmaxML.compute_model_errors), for the rule that the exact oracle returns.
"""
import sys, os, itertools
import numpy as np
sys.path.insert(0, os.getcwd())
from analysis.tradeoff_exact import (lp_min_error, lp_min_bound, exact_curve, project, constrained_exact,
                                     oracle_class, TOL)
from analysis.score_rules_exact import ScoreClass, solve_minimax_lp
from src.minmaxML import compute_model_errors

rng = np.random.default_rng(7)


def test_projection(trials=200):
    for _ in range(trials):
        G = int(rng.integers(2, 6)); z = rng.normal(0, 2, G); B = float(rng.uniform(0.2, 3))
        p = project(z, B)
        assert (p >= -1e-12).all() and p.sum() <= B + 1e-9
        # reference: the projection is max(z - theta, 0) with theta = 0 if that sums to at most B, and otherwise
        # the theta at which it sums to B (found by bisection)
        lo, hi = 0.0, float(np.abs(z).max()) + 1.0
        if np.maximum(z, 0).sum() > B:
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                lo, hi = (mid, hi) if np.maximum(z - mid, 0).sum() > B else (lo, mid)
        ref = np.maximum(z - hi if np.maximum(z, 0).sum() > B else z, 0)
        assert np.abs(p - ref).max() < 1e-9, (z, B, p, ref)
        # and it is at least as close to z as random feasible points
        for _ in range(20):
            x = rng.dirichlet(np.ones(G)) * rng.uniform(0, B)
            assert ((p - z) ** 2).sum() <= ((x - z) ** 2).sum() + 1e-12
        assert np.allclose(project(z, None), np.maximum(z, 0))


def random_errors(N, G):
    """Group errors of N rules; rules that are good for one group tend to be bad for another."""
    base = rng.uniform(0.1, 0.6, (N, G))
    k = rng.integers(0, G, N)
    base[np.arange(N), k] *= rng.uniform(0.2, 1.0, N)
    return base


def test_lp_two_groups(trials=60):
    for _ in range(trials):
        N = int(rng.integers(3, 9)); E = random_errors(N, 2)
        sh = rng.dirichlet(np.ones(2) * 3)
        lo, _ = solve_minimax_lp(E)
        beta = lo + rng.uniform(0, 0.2)
        val, q = lp_min_error(E, sh, beta + TOL)
        assert q is not None and (q @ E).max() <= beta + 1e-7
        best = np.inf
        w = np.linspace(0, 1, 4001)[:, None]
        for i, j in itertools.combinations_with_replacement(range(N), 2):
            mix = w * E[i] + (1 - w) * E[j]
            ok = mix.max(1) <= beta + 1e-9
            if ok.any():
                best = min(best, float((mix[ok] @ sh).min()))
        assert abs(val - best) < 2e-4, (val, best)


def test_curve_shape(trials=40):
    for _ in range(trials):
        N = int(rng.integers(5, 40)); G = int(rng.integers(2, 5)); E = random_errors(N, G)
        sh = rng.dirichlet(np.ones(G) * 3)
        U = np.linspace(0, 1, 11)
        lo, hi, pts = exact_curve(E, sh, U)
        vals = np.array([q @ E @ sh for _, q in pts]); mx = np.array([(q @ E).max() for _, q in pts])
        bounds = np.array([b for b, _ in pts])
        assert (mx <= bounds + 1e-7).all()
        assert (np.diff(vals) <= 1e-9).all(), 'overall error must not increase as the bound loosens'
        assert (np.diff(vals, 2) >= -1e-8).all(), 'the curve must be convex'
        assert abs(vals[-1] - (E @ sh).min()) < 1e-8, 'right end: the error-minimizing rule'
        assert abs(lp_min_bound(E, sh, 1.0) - lo) < 1e-8
        if lo > 1e-3:
            assert lp_min_error(E, sh, lo - 1e-4)[1] is None, 'no lottery is below the minimax value'


def test_algorithm(trials=12):
    worse = 0
    for _ in range(trials):
        N = int(rng.integers(10, 60)); G = int(rng.integers(2, 5)); E = random_errors(N, G)
        sh = rng.dirichlet(np.ones(G) * 3)
        lo, hi, pts = exact_curve(E, sh, [0.0, 0.5])
        for beta, _ in pts:
            out = []
            for T in (500, 50000):
                p, _ = constrained_exact(E, sh, beta, T)
                attained = float((p @ E).max())
                out.append((attained - beta, float(p @ E @ sh) - lp_min_error(E, sh, attained + TOL)[0]))
            assert out[1][1] > -1e-7, 'no lottery beats the exact curve'
            assert out[1][0] < 0.02 and out[1][1] < 0.02, out
            worse += (out[1][0] > out[0][0] + 1e-3) + (out[1][1] > out[0][1] + 1e-3)
    assert worse <= trials // 2, 'more rounds should not make the output worse in general'


def test_error_matrix(trials=25):
    for _ in range(trials):
        n = int(rng.integers(40, 200)); d = int(rng.integers(2, 6)); G = int(rng.integers(2, 4)); K = int(rng.integers(1, 4))
        X = rng.normal(0, 1, (n, d)); g = rng.integers(0, G, n)
        g[:G] = np.arange(G)
        y = (X[:, 0] + rng.normal(0, 1, n) > 0).astype(int)
        W = rng.normal(0, 1, (K, d)); W /= np.linalg.norm(W, axis=1, keepdims=True)
        tg = rng.choice([0.0, 0.3, 0.8, 1.5], G)
        cls = ScoreClass(X @ W.T, y, g, G)
        ks, ths = cls.candidates(tg)
        E = cls.error_matrix(ks, ths, tg)
        w = rng.uniform(0.2, 2.0, G)[g] / n
        model = oracle_class(W, cls, ks, ths, E)().fit(X, y, w)
        errs = np.zeros((1, n))
        compute_model_errors(model, X, y, 0, errs, '0/1 Loss', 'none', 1.0, True, tg[g])
        ge = np.array([errs[0, g == a].mean() for a in range(G)])
        gw = np.bincount(g, weights=w, minlength=G)
        j = int(np.argmin(E @ gw))
        assert np.abs(ge - E[j]).max() < 1e-12, (ge, E[j])
        # no rule of the class has a lower weighted error under the repository's own scoring
        assert (E @ gw).min() >= ge @ gw - 1e-12


if __name__ == '__main__':
    test_projection(); print('projection: ok')
    test_lp_two_groups(); print('linear program against brute force (two groups): ok')
    test_curve_shape(); print('shape of the exact curve: ok')
    test_algorithm(); print('constrained algorithm with the exact oracle: ok')
    test_error_matrix(); print('error matrix against compute_model_errors: ok')
    print('self-test passed')
