"""
Brute-force checks of analysis/separable_poly.py on random instances.

An instance is a finite set P of index vectors (the image of the feature space under z -> (b_1(z), ..., b_G(z)),
integer valued) and agents (group g, level a): the agent reaches the points p with p[g] <= a. Only levels whose
reachable set has a greatest element are used, which is the assumption of the separable-cost section.
P is not required to be closed under coordinatewise minima or maxima.

Checked against the enumeration of all 2^|P| classifiers:
  1. the labelings of the grid enumeration (Algorithm 1 of the paper) are exactly the labelings of all classifiers;
  2. these are exactly the sets of agents closed under the implications "accepting i forces accepting j";
  3. minimax() returns the optimal value of Objective I, with a threshold that induces the reported labeling;
  4. min_error() returns the optimal value of Objective II for several bounds, also with integer weights.
Usage: python analysis/test_separable_poly.py [seed] [trials]
"""
import itertools, random, sys, os, time
sys.path.insert(0, os.getcwd())
import numpy as np
from analysis.separable_poly import Structure, minimax, min_error, implications, grid_enumeration, feasible


def join_closure(pts):
    pts = set(pts); changed = True
    while changed:
        changed = False
        for p, q in itertools.combinations(list(pts), 2):
            m = tuple(max(a, b) for a, b in zip(p, q))
            if m not in pts:
                pts.add(m); changed = True
    return pts


def top(P, g, a):
    S = [p for p in P if p[g] <= a]
    if not S:
        return None
    j = tuple(max(p[i] for p in S) for i in range(len(S[0])))
    return j if j in S else None


def random_instance(rng, G, L, npts, n):
    while True:
        P = {tuple(rng.randrange(L) for _ in range(G)) for _ in range(npts)}
        mode = rng.randrange(3)
        if mode == 1:                       # closed under coordinatewise maxima: every level is usable
            P = join_closure(P)
        elif mode == 2:                     # repair a few levels by adding the join of their reachable set
            for _ in range(3):
                g = rng.randrange(G); a = rng.randrange(L)
                S = [p for p in P if p[g] <= a]
                if S:
                    P.add(tuple(max(p[i] for p in S) for i in range(G)))
        if len(P) > 13:
            continue
        levels = {g: [a for a in range(L) if top(P, g, a) is not None] for g in range(G)}
        if sum(len(v) for v in levels.values()) >= 3:
            break
    agents = []
    groups = [g for g in range(G) if levels[g]]
    for _ in range(n):
        g = rng.choice(groups); a = rng.choice(levels[g]); y = rng.randrange(2)
        agents.append((g, a, y))
    return sorted(P), agents


def run(seed, trials):
    rng = random.Random(seed); t0 = time.time()
    stats = dict(instances=0, labelings=0, constrained_checks=0, infeasible=0, nonlattice_P=0)
    for it in range(trials):
        G = rng.choice([2, 2, 3, 3, 4]); L = rng.choice([2, 3, 4, 5])
        P, agents = random_instance(rng, G, L, rng.randrange(2, 8), rng.randrange(3, 12))
        n = len(agents)
        g = np.array([a[0] for a in agents]); y = np.array([a[2] for a in agents])
        R = np.array([top(P, a[0], a[1]) for a in agents], dtype=float)
        # all classifiers: any subset of P as the positive region
        brute = set()
        for mask in range(1 << len(P)):
            A = [P[i] for i in range(len(P)) if mask >> i & 1]
            brute.add(tuple(int(any(p[gg] <= a for p in A)) for (gg, a, _) in agents))
        # 1. grid enumeration of the paper
        grid = grid_enumeration(R, g, y, G)
        assert grid == brute, ('grid enumeration differs from all classifiers', P, agents)
        # 2. closed sets of the implication relation
        F = implications(R, g, G)
        closed = set()
        for mask in range(1 << n):
            acc = np.array([mask >> i & 1 for i in range(n)], dtype=bool)
            if not np.any(F[acc][:, ~acc]):
                closed.add(tuple(acc.astype(int)))
        assert closed == brute, ('closed sets differ from all classifiers', P, agents)
        # group error rates of every labeling
        size = np.maximum(np.bincount(g, minlength=G), 1)

        def rates(lab):
            return np.bincount(g, weights=(np.array(lab) != y).astype(float), minlength=G) / size
        table = {lab: rates(lab) for lab in brute}
        # 3. Objective I
        v_star = min(r.max() for r in table.values())
        v, cuts, p, lab = minimax(R, g, y, G)
        assert abs(v - v_star) < 1e-12, ('minimax value', v, v_star, P, agents)
        assert tuple(lab) in brute and abs(table[tuple(lab)].max() - v) < 1e-12
        assert np.array_equal(np.all(R >= p, axis=1).astype(int), lab), 'threshold does not induce the labeling'
        # 4. Objective II, unweighted and weighted
        w = np.array([rng.randrange(1, 6) for _ in range(n)])
        for bound in (v_star, v_star + 0.1, v_star + 0.3, None, v_star - 0.01):
            for weights in (None, w):
                ww = np.ones(n) if weights is None else weights
                feas = [lab_ for lab_, r in table.items() if bound is None or r.max() <= bound + 1e-12]
                out = min_error(R, g, y, G, bound=bound, weights=weights)
                stats['constrained_checks'] += 1
                if not feas:
                    assert out is None; stats['infeasible'] += 1
                    continue
                best = min(float(ww[np.array(lab_) != y].sum()) for lab_ in feas)
                assert out is not None and abs(out[0] - best) < 1e-9, ('objective II', bound, out, best, P, agents)
                lab2 = tuple(out[3])
                assert lab2 in brute and (bound is None or table[lab2].max() <= bound + 1e-12)
                assert abs(float(ww[np.array(lab2) != y].sum()) - best) < 1e-9
                assert np.array_equal(np.all(R >= out[2], axis=1).astype(int), out[3])
        stats['instances'] += 1; stats['labelings'] += len(brute)
        meets = all(tuple(min(a, b) for a, b in zip(p_, q_)) in set(P) for p_ in P for q_ in P)
        stats['nonlattice_P'] += (not meets)
    print('ok', stats, 'in %.1fs' % (time.time() - t0))


def larger(seed, trials):
    """Larger instances with two or three groups: the new algorithms against the grid enumeration."""
    rng = np.random.default_rng(seed); t0 = time.time(); count = 0
    for it in range(trials):
        G = int(rng.choice([2, 3])); n = int(rng.integers(15, 41 if G == 2 else 19))
        L = int(rng.integers(3, 9))
        pr = random.Random(int(rng.integers(1 << 30)))
        P = sorted(join_closure({tuple(pr.randrange(L) for _ in range(G)) for _ in range(int(rng.integers(3, 12)))}))
        levels = {h: [a for a in range(L) if top(P, h, a) is not None] for h in range(G)}
        g = rng.integers(0, G, size=n); a = np.array([pr.choice(levels[h]) for h in g]); y = rng.integers(0, 2, size=n)
        R = np.array([top(P, int(h), int(a_)) for h, a_ in zip(g, a)], dtype=float)
        labs = grid_enumeration(R, g, y, G)
        size = np.maximum(np.bincount(g, minlength=G), 1)
        tab = [(np.bincount(g, weights=(np.array(l) != y).astype(float), minlength=G) / size, int((np.array(l) != y).sum())) for l in labs]
        v_star = min(r.max() for r, _ in tab)
        v = minimax(R, g, y, G)[0]
        assert abs(v - v_star) < 1e-12, (v, v_star)
        for slack in (0.0, 0.05, 0.2):
            best = min(e for r, e in tab if r.max() <= v_star + slack + 1e-12)
            out = min_error(R, g, y, G, bound=v_star + slack)
            assert out is not None and abs(out[0] - best) < 1e-9, (out[0], best)
        count += 1
    print('ok larger', count, 'in %.1fs' % (time.time() - t0))


if __name__ == '__main__':
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    trials = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    run(seed, trials)
    larger(seed, max(trials // 5, 20))
