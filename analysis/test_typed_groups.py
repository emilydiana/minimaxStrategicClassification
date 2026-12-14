# Brute-force check of analysis/typed_groups.py on random instances with overlapping protected groups.
import sys, os, itertools
sys.path.insert(0, os.getcwd())
import numpy as np
from scipy.optimize import linprog
from analysis.typed_groups import effective_reach, candidates, on_grid, GroupErrors, type_weights

rng = np.random.default_rng(0)
for trial in range(300):
    n = int(rng.integers(15, 60)); C = int(rng.integers(2, 6)); K = int(rng.integers(1, 4))
    # All numbers are binary fractions, so that sums are exact and a threshold can tie exactly with a score
    # or with a reach value. Half the trials use a coarse grid, which produces many ties.
    grid = 8 if trial % 2 else 64
    S = np.round(rng.normal(size=(n, K)) * grid) / grid
    typ = rng.integers(0, C, size=n); typ[:C] = np.arange(C)
    y = (rng.random(n) < 0.5).astype(int)
    tau = np.round(rng.random(C) * 8) / 4; tau[rng.integers(0, C)] = 0.0  # one type cannot move
    a = np.round(rng.random(K) * 4) / 4; a[rng.integers(0, K)] = 0.0       # one score cannot be moved
    # random overlapping groups: every type alone, plus random unions of types
    J_extra = int(rng.integers(1, 5))
    mot = np.zeros((C, C + J_extra), bool); mot[np.arange(C), np.arange(C)] = True
    for j in range(J_extra):
        members = rng.random(C) < 0.5
        if not members.any():
            members[rng.integers(0, C)] = True
        mot[:, C + j] = members
    member = mot[typ]                                                    # n x J
    move = tau[typ][:, None] * a[None, :]
    R = effective_reach(S, move)
    ge = GroupErrors(y, member)
    ks, ths = candidates(R)
    E = ge.error_matrix(R, ks, ths)

    def brute(k, t):
        # A candidate threshold just above a grid value v stands for the real threshold v
        # ("accept ties at v"); every other candidate is a real threshold that ties with nothing.
        if abs(t - np.round(t, 9)) < 2e-10:
            t = np.round(t, 9)
        s = S[:, k]; mv = move[:, k]
        acc = (s >= t) | ((s < t) & (t - s < mv))
        err = acc != (y == 1)
        return np.array([err[member[:, j]].mean() for j in range(member.shape[1])])

    # 1. candidate rules: errors agree with the definition of the best response
    for j in rng.choice(len(ks), size=min(25, len(ks)), replace=False):
        assert np.allclose(brute(ks[j], ths[j]), E[j]), (trial, j)
    # 2. arbitrary thresholds, including exact ties with scores and with reach values
    for k in range(K):
        pool = np.r_[S[:, k], S[:, k] + move[:, k], on_grid(rng.uniform(S[:, k].min() - 1, S[:, k].max() + 3, size=10))]
        for t in rng.choice(pool, size=15):
            got = ge.errors(R[:, k], np.array([t]))[0]
            assert np.allclose(brute(k, t), got), (trial, k, t)
            # ... and each of them induces the labeling of some candidate
            assert (np.abs(E[ks == k] - got).sum(1) < 1e-12).any()
    # 3. weights on overlapping groups are equivalent to weights on types
    lam = rng.random(member.shape[1]); lam /= lam.sum()
    tsz = np.bincount(typ, minlength=C).astype(float)
    w = type_weights(lam, mot, tsz)
    Etype = E[:, :C]                                                     # the first C groups are the types
    assert abs(w.sum() - 1) < 1e-12 and np.allclose(E @ lam, Etype @ w)
    # 4. the LP over lotteries: value, support, and optimality against the dual bound
    N, J = E.shape
    res = linprog(np.r_[np.zeros(N), 1.0], A_ub=np.c_[E.T, -np.ones(J)], b_ub=np.zeros(J),
                  A_eq=np.r_[np.ones(N), 0.0][None, :], b_eq=[1.0],
                  bounds=[(0, None)] * N + [(None, None)], method='highs-ds')
    q = np.clip(res.x[:N], 0, None); q[q < 1e-10] = 0; q /= q.sum()
    assert abs((q @ E).max() - res.fun) < 1e-8 and (q > 0).sum() <= J
    assert res.fun <= E.max(1).min() + 1e-12
    # dual check: for the weights of the regulator at the optimum, no rule does better than the value
    lam_star = -res.ineqlin.marginals
    assert abs(lam_star.sum() - 1) < 1e-7 and (E @ lam_star).min() >= res.fun - 1e-7
print('self-test passed')
