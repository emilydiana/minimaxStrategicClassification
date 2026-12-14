"""
Brute-force check of a hardness reduction for separable costs with protected groups that contain several
cost types.

Claim: with separable costs, finding a deterministic classifier that minimizes the largest error rate over
protected groups is NP-hard once a protected group may contain several cost types, by a reduction from
Clique. This script builds the instance of the reduction for small random graphs (one point and one cost
type per edge and per vertex, four auxiliary types, two disjoint protected groups), enumerates every
classifier on the instance, and confirms that a classifier with both group error rates at most the
target exists if and only if the graph has a clique of the given size. It also checks that the instance
satisfies the assumption on separable costs (a common maximizer over every feasible region).

Usage: python analysis/test_clique_reduction.py        (about a minute)
"""
import itertools, random
import numpy as np

def has_clique(V, E, k):
    Es = set(map(frozenset, E))
    return any(all(frozenset((a, b)) in Es for a, b in itertools.combinations(c, 2)) for c in itertools.combinations(V, k))

def check(V, E, k):
    m = len(E); kappa = k * (k - 1) // 2
    assert m >= kappa
    # points: z_e (m), x_v (|V|), o_1..o_4
    pts = [('z', e) for e in E] + [('x', v) for v in V] + [('o', i) for i in range(4)]
    idx = {p: i for i, p in enumerate(pts)}
    P = len(pts)
    # zero sets of the cost types (feasible regions)
    Z = {}
    for e in E: Z[('e', e)] = [idx[('z', e)]]
    for v in V: Z[('v', v)] = [idx[('x', v)]] + [idx[('z', e)] for e in E if v in e]
    for i in range(4): Z[('a', i)] = [idx[('o', i)]]
    # Assumption 1: some point of Z_g maximizes every b_g' over Z_g  (b_g'(z) = 0 iff z in Z_g')
    for g, Zg in Z.items():
        ok = False
        for z in Zg:
            if all((0 if z in Z[g2] else 1) >= max((0 if w in Z[g2] else 1) for w in Zg) for g2 in Z):
                ok = True; break
        assert ok, ('assumption fails', g)
    M = max(k, m - kappa); PA = M - k; PB = M - (m - kappa)
    N = max(len(V) + 2 * PA, m + 2 * PB)
    QA = N - len(V) - 2 * PA; QB = N - m - 2 * PB
    assert QA >= 0 and QB >= 0
    # agents: (type, label, protected group)
    agents = [(('e', e), 1, 'B') for e in E] + [(('v', v), 0, 'A') for v in V]
    agents += [(('a', 0), 1, 'A')] * PA + [(('a', 0), 0, 'A')] * PA
    agents += [(('a', 1), 1, 'B')] * PB + [(('a', 1), 0, 'B')] * PB
    agents += [(('a', 2), 0, 'A')] * QA + [(('a', 3), 0, 'B')] * QB
    assert sum(1 for a in agents if a[2] == 'A') == N and sum(1 for a in agents if a[2] == 'B') == N
    H = np.arange(1 << P, dtype=np.int64)                       # every classifier = set of accepted points
    masks = {g: sum(1 << z for z in Zg) for g, Zg in Z.items()}
    acc = {g: (H & mk) != 0 for g, mk in masks.items()}         # accepted iff some point of cost < 1 is accepted
    errA = np.zeros(len(H), np.int64); errB = np.zeros(len(H), np.int64)
    for g, y, grp in agents:
        e = (acc[g] != bool(y)).astype(np.int64)
        if grp == 'A': errA += e
        else: errB += e
    feasible = bool(((errA <= M) & (errB <= M)).any())          # error rates <= beta = M / N
    best = int(np.maximum(errA, errB).min())
    return feasible, has_clique(V, E, k), best, M

random.seed(1)
n_checked = 0; n_yes = 0
for trial in range(400):
    nv = random.choice([3, 4, 5])
    V = list(range(nv))
    allE = list(itertools.combinations(V, 2))
    p = random.choice([0.3, 0.5, 0.7, 0.9])
    E = [e for e in allE if random.random() < p]
    for k in (2, 3, 4):
        if k > nv or len(E) < k * (k - 1) // 2 or len(E) + nv + 4 > 19:
            continue
        feas, clique, best, M = check(V, E, k)
        assert feas == clique, (V, E, k, feas, clique, best, M)
        assert (best <= M) == clique
        n_checked += 1; n_yes += clique
print('instances checked: %d (with a clique: %d, without: %d); the reduction agreed on all' % (n_checked, n_yes, n_checked - n_yes))
