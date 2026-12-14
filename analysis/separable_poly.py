"""
Exact algorithms for separable costs whose running time is polynomial in the sample size n and in the
number of groups G (the enumeration over the grid of thresholds takes (n+1)^G evaluations).

Input. For every sample point i: its group g[i], its label y[i], and its reach vector R[i] in R^G, where
R[i, h] is the largest value of the index b_h among the points that agent i can reach at a cost below one.
It is assumed that for every agent a single reachable point attains all G maxima. Under this condition the
threshold classifier f_t(z) = 1[b_h(z) >= t_h for all h] accepts agent i if and only if R[i] >= t in every
coordinate, and every classifier induces the same labeling as some f_t.

Structure that the algorithms use.
  (a) Within a group the distinct reach vectors form a chain, ordered by their own coordinate R[i, g[i]].
  (b) If p is a coordinatewise minimum of reach vectors (a "meet"), then f_p accepts agent i if and only
      if R[i, g[i]] >= p[g[i]]: only the agent's own coordinate matters.
  (c) Every labeling induced by a classifier is induced by the meet of the reach vectors of the agents it
      accepts. Hence accepting agent i forces accepting agent j exactly when R[j, g[j]] >= R[i, g[j]], and the
      labelings are the sets of agents that are closed under these implications.

Algorithms.
  minimax(...)        smallest achievable maximum group error (Objective I): binary search over the
                      O(n) candidate values, each tested by a monotone pass in O(n G log n) time.
  min_error(...)      smallest overall (or weighted) error subject to a bound on every group error
                      (Objective II): one minimum cut in a network with at most n + 2 nodes and n (G + 1) + G arcs.
  grid_enumeration(...)  the enumeration over the product grid of thresholds, for checking small instances.

Run `python analysis/test_separable_poly.py` for the brute-force checks.
"""
import itertools
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order


class Structure:
    """Per-group chains of distinct reach vectors and the error counts of every cut."""

    def __init__(self, R, g, y, G, weights=None):
        R = np.asarray(R, dtype=float); g = np.asarray(g, dtype=int); y = np.asarray(y, dtype=int)
        self.G = G; self.n = len(g)
        w = np.ones(self.n) if weights is None else np.asarray(weights, dtype=float)
        self.rho, self.V, self.level, self.size = [], [], np.zeros(self.n, dtype=int), np.zeros(G)
        self.err, self.cost = [], []           # err[h][c]: number of errors in group h under cut c; cost: weighted
        for h in range(G):
            idx = np.where(g == h)[0]
            self.size[h] = len(idx)
            own = R[idx, h]
            rho, inv = np.unique(own, return_inverse=True)
            V = np.full((len(rho), G), -np.inf)
            np.maximum.at(V, inv, R[idx])
            if not np.all(V[inv] == R[idx]):
                raise ValueError('two agents of group %d reach the same own level with different reach vectors' % h)
            if len(rho) > 1 and not np.all(V[1:] >= V[:-1]):
                raise ValueError('reach vectors of group %d are not a chain' % h)
            self.rho.append(rho); self.V.append(V); self.level[idx] = inv
            L = len(rho)
            pos = np.bincount(inv, weights=(y[idx] == 1).astype(float), minlength=L)
            neg = np.bincount(inv, weights=(y[idx] != 1).astype(float), minlength=L)
            wpos = np.bincount(inv, weights=w[idx] * (y[idx] == 1), minlength=L)
            wneg = np.bincount(inv, weights=w[idx] * (y[idx] != 1), minlength=L)
            # cut c in 0..L: levels >= c are accepted. Errors: rejected positives (levels < c), accepted negatives.
            self.err.append(np.concatenate([[0.0], np.cumsum(pos)]) + np.concatenate([np.cumsum(neg[::-1])[::-1], [0.0]]))
            self.cost.append(np.concatenate([[0.0], np.cumsum(wpos)]) + np.concatenate([np.cumsum(wneg[::-1])[::-1], [0.0]]))
        self.g = g; self.y = y

    def cuts_of(self, p):
        """Lowest accepted level of every group under the threshold p (a meet of reach vectors or +inf)."""
        return np.array([np.searchsorted(self.rho[h], p[h], side='left') for h in range(self.G)])

    def labels(self, cuts):
        return (self.level >= np.asarray(cuts)[self.g]).astype(int)

    def threshold(self, cuts):
        """Meet of the accepted reach vectors: the threshold of a classifier f_t with this labeling."""
        p = np.full(self.G, np.inf)
        for h in range(self.G):
            if cuts[h] < len(self.rho[h]):
                p = np.minimum(p, self.V[h][cuts[h]])
        return p

    def group_error_rates(self, cuts):
        return np.array([self.err[h][cuts[h]] / max(self.size[h], 1) for h in range(self.G)])


def feasible(st, allowed):
    """Finds a labeling whose cut in every group h satisfies allowed[h][cut]; returns its cuts, or None.

    The pass starts from the classifier that rejects everyone and only ever accepts more agents. Invariant:
    every admissible labeling accepts all agents that the current one accepts. If the current cut of a group
    is not allowed, every admissible labeling must accept the next allowed level below it, and by (b) and (c)
    it must then lie below the meet with that level's reach vector.
    """
    G = st.G
    p = np.full(G, np.inf)
    cuts = np.array([len(st.rho[h]) for h in range(G)])
    while True:
        bad = [h for h in range(G) if not allowed[h][cuts[h]]]
        if not bad:
            return cuts
        h = bad[0]
        c = cuts[h] - 1
        while c >= 0 and not allowed[h][c]:
            c -= 1
        if c < 0:
            return None
        p = np.minimum(p, st.V[h][c])
        cuts = st.cuts_of(p)


def minimax(R, g, y, G):
    """Objective I on the sample: (value, cuts, threshold, labels)."""
    st = R if isinstance(R, Structure) else Structure(R, g, y, G)
    rates = [st.err[h] / max(st.size[h], 1) for h in range(G)]
    cand = np.unique(np.concatenate(rates))
    lo, hi, best = 0, len(cand) - 1, None
    while lo <= hi:
        mid = (lo + hi) // 2
        cuts = feasible(st, [r <= cand[mid] + 1e-12 for r in rates])
        if cuts is None:
            lo = mid + 1
        else:
            best = (cand[mid], cuts); hi = mid - 1
    value, cuts = best
    return float(max(st.group_error_rates(cuts))), cuts, st.threshold(cuts), st.labels(cuts)


def min_error(R, g, y, G, bound=None, weights=None, scale=1):
    """Objective II on the sample: smallest total cost subject to every group error rate <= bound.

    The cost of a labeling is the number of errors, or the sum of `weights` over misclassified points
    (multiplied by `scale` and rounded to integers, which the flow routine requires). Returns
    (cost, cuts, threshold, labels), or None when no labeling meets the bound.
    """
    st = R if isinstance(R, Structure) else Structure(R, g, y, G, weights)
    L = [len(st.rho[h]) for h in range(G)]
    off = np.concatenate([[2], 2 + np.cumsum(L)])           # node of level j of group h: off[h] + j; 0 = s, 1 = t
    cost = [np.rint(st.cost[h] * scale).astype(np.int64) for h in range(G)]
    total = int(sum(c.max() for c in cost))
    big = total + 1                                           # a forbidden cut
    inf = G * big + 1                                         # an implication that must hold
    rows, cols, caps = [], [], []

    def arcs(u, v, c):
        u = np.atleast_1d(u); rows.append(u); cols.append(np.atleast_1d(v)); caps.append(np.broadcast_to(np.asarray(c, dtype=np.int64), u.shape))

    for h in range(G):
        if L[h] == 0:
            continue
        ok = np.ones(L[h] + 1, dtype=bool) if bound is None else st.err[h] / max(st.size[h], 1) <= bound + 1e-12
        cap = np.where(ok, cost[h], big)
        lev = off[h] + np.arange(L[h])
        arcs(0, lev[-1], cap[L[h]])                           # nobody in the group is accepted
        arcs(lev[1:], lev[:-1], cap[1:L[h]])                  # level j accepted, level j - 1 rejected
        arcs(lev[:-1], lev[1:], inf)                          # accepted levels form an upper set
        arcs(lev[0], 1, cap[0])                               # everybody in the group is accepted
        for k in range(G):
            if k == h or L[k] == 0:
                continue
            tgt = np.searchsorted(st.rho[k], st.V[h][:, k], side='left')   # lowest level of k forced by each level of h
            keep = tgt < L[k]
            arcs(lev[keep], off[k] + tgt[keep], inf)
    rows, cols, caps = np.concatenate(rows), np.concatenate(cols), np.concatenate(caps)
    nn = int(off[-1])
    cap = csr_matrix((caps, (rows, cols)), shape=(nn, nn))
    cap.sum_duplicates()
    res = maximum_flow(cap.astype(np.int32) if inf < 2 ** 31 else cap, 0, 1)
    if res.flow_value > total:
        return None
    residual = (cap - res.flow).tocsr()
    residual.data = np.where(residual.data > 0, 1, 0); residual.eliminate_zeros()
    side = np.zeros(nn, dtype=bool)
    side[breadth_first_order(residual, 0, directed=True, return_predecessors=False)] = True
    cuts = np.array([L[h] - int(side[off[h]:off[h] + L[h]].sum()) for h in range(G)])
    return res.flow_value / scale, cuts, st.threshold(cuts), st.labels(cuts)


def implications(R, g, G):
    """Boolean matrix F with F[i, j] = True when accepting agent i forces accepting agent j."""
    R = np.asarray(R, dtype=float); g = np.asarray(g, dtype=int)
    own = R[np.arange(len(g)), g]
    return own[None, :] >= R[:, g]


def grid_enumeration(R, g, y, G):
    """All labelings of the grid T(S) = prod_h ({R[i, h]} + {inf}), as a set of tuples (for small instances)."""
    R = np.asarray(R, dtype=float)
    axes = [np.concatenate([np.unique(R[:, h]), [np.inf]]) for h in range(G)]
    out = set()
    for t in itertools.product(*axes):
        out.add(tuple(np.all(R >= np.array(t), axis=1).astype(int)))
    return out
