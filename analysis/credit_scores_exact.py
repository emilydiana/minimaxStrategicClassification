"""
Credit scores: exact population-level comparison of cutoff rules when groups differ in how far they can
raise their score.

Data: the TransRisk score tables by race (run analysis/get_credit_scores.py first): for each of four
groups, the distribution of a credit score on a 0-100 scale and the share of good performers at every
score. The tables describe 174,047 individuals, and we treat them as the population, so nothing here
is estimated from a sample and there is no train/test split.

Rules: accept iff score >= theta (one score, K = 1), or a lottery over such cutoffs.

Strategic behavior: a member of group g can raise the score by any amount below tau_g = f_g * tau
(score points; the score is close to a percentile rank, so tau_g is roughly the number of percentiles
that an applicant can climb). With tau_g = 0 the group cannot move.

Two families of protected groups:
  error  the four race groups, error rate of each (the objective of the paper);
  rates  the eight race-by-outcome groups: the false negative rate (good performers rejected) and the
         false positive rate (bad performers accepted) of each race group. These are protected groups
         that are defined with the label; cost types are still the four race groups.

For each family, budget profile f and scale tau we compute exactly: the optimal lottery (linear program),
the optimal single cutoff, the non-strategic optimum deployed as it is, and the uniform correction
(the non-strategic optimum with every cutoff raised by the population-average budget). For the error
family we also report the quantities of the uniform-correction bound: M = max_g omega_g(|tau_g - taubar|),
where omega_g is the modulus of group g's error profile.

Usage: python analysis/credit_scores_exact.py OUT.jsonl
Run from the repository root. Overwrites OUT.jsonl.
"""
import sys, os, json
import numpy as np
import pandas as pd
sys.path.insert(0, os.getcwd())
from scipy.optimize import linprog
from analysis.typed_groups import DECIMALS, TIE, on_grid

NAMES = ['White', 'Black', 'Hispanic', 'Asian']
DATA = os.path.join('datasets', 'credit_scores')
PROFILES = [(1, 1, 1, 1), (1, 0.75, 0.75, 1), (1, 0.5, 0.5, 1), (1, 0.25, 0.25, 1), (1, 0, 0, 1),
            (0.5, 1, 1, 0.5), (0, 1, 1, 0)]
TAUS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20]
FAMILIES = {'error': list(range(0, 4)), 'rates': list(range(4, 12))}
COLUMNS = ['err:' + g for g in NAMES] + ['fnr:' + g for g in NAMES] + ['fpr:' + g for g in NAMES] + ['overall']


def load(path=DATA):
    """score (S,), and population masses of good and bad performers at every score, (S, 4) each."""
    cdf = pd.read_csv(os.path.join(path, 'transrisk_cdf_by_race_ssa.csv'))
    perf = pd.read_csv(os.path.join(path, 'transrisk_performance_by_race_ssa.csv'))
    tot = pd.read_csv(os.path.join(path, 'totals.csv'))
    score = cdf.iloc[:, 0].to_numpy(float)
    assert np.array_equal(score, perf.iloc[:, 0].to_numpy(float))
    C = cdf.iloc[:, 1:].to_numpy(float) / 100.0
    pmf = np.diff(np.vstack([np.zeros(4), C]), axis=0)
    pmf = pmf / pmf.sum(0)
    good = 1.0 - perf.iloc[:, 1:].to_numpy(float) / 100.0      # the file gives the share of bad performers
    n = tot.iloc[0, 1:].to_numpy(float)
    share = n / n.sum()
    return score, share[None, :] * pmf * good, share[None, :] * pmf * (1 - good), n


class Population:
    def __init__(self, score, pos, neg):
        self.score, self.pos, self.neg = score, pos, neg
        self.mass = pos.sum(0) + neg.sum(0)

    def reach(self, budget):
        """(S, 4): a member of group g with score s is accepted by the cutoff theta iff reach > theta."""
        b = np.asarray(budget, float)[None, :]
        s = self.score[:, None]
        return np.where(b > 0, np.round(s + b, DECIMALS), np.round(s, DECIMALS) + TIE)

    @staticmethod
    def candidates(R):
        r = np.unique(R)
        return np.r_[r[0] - 1.0, 0.5 * (r[1:] + r[:-1]), r[-1] + 1.0]

    def table(self, R, thetas):
        """len(thetas) x 13: error, false negative and false positive rate of each group, overall error."""
        thetas = np.asarray(thetas, float)
        out = np.zeros((len(thetas), 13))
        for g in range(4):
            idx = np.searchsorted(R[:, g], thetas, side='right')       # scores with reach <= theta: rejected
            cp = np.r_[0.0, np.cumsum(self.pos[:, g])]; cn = np.r_[0.0, np.cumsum(self.neg[:, g])]
            rej_pos = cp[idx]; acc_neg = cn[-1] - cn[idx]
            out[:, g] = (rej_pos + acc_neg) / self.mass[g]
            out[:, 4 + g] = rej_pos / cp[-1]
            out[:, 8 + g] = acc_neg / cn[-1]
            out[:, 12] += rej_pos + acc_neg
        return out


def solve_lottery(E):
    """min over lotteries q of max_j (q E)_j, as a basic optimal solution (at most J rules in the support)."""
    N, J = E.shape
    res = linprog(np.r_[np.zeros(N), 1.0], A_ub=np.c_[E.T, -np.ones(J)], b_ub=np.zeros(J),
                  A_eq=np.r_[np.ones(N), 0.0][None, :], b_eq=[1.0],
                  bounds=[(0, None)] * N + [(None, None)], method='highs-ds')
    q = np.clip(res.x[:N], 0, None); q[q < 1e-10] = 0; q /= q.sum()
    return float(res.fun), q


def modulus(score, pos_g, neg_g, delta):
    """sup_u sup_{|v| <= delta} |e_g(u + v) - e_g(u)| for the error profile of one group: the largest net
    imbalance between good and bad performers, as a share of the group, in a score window of width delta."""
    if delta <= 0:
        return 0.0
    steps = (pos_g - neg_g) / (pos_g.sum() + neg_g.sum())
    P = np.r_[0.0, np.cumsum(steps)]
    hi = np.searchsorted(score, score + delta, side='right')
    best = 0.0
    for i in range(len(score)):
        seg = P[i:hi[i] + 1] - P[i]
        best = max(best, seg.max(), -seg.min())
    return float(best)


def main(out):
    score, pos, neg, n = load()
    pop = Population(score, pos, neg)
    share = pop.mass
    R0 = pop.reach(np.zeros(4))
    th0 = pop.candidates(R0)
    T0 = pop.table(R0, th0)
    nonstrat = {}
    for fam, cols in FAMILIES.items():
        v, q = solve_lottery(T0[:, cols])
        j = int(np.argmin(T0[:, cols].max(1)))
        nonstrat[fam] = dict(v_rand=v, v_det=float(T0[j, cols].max()),
                             rand=(th0[q > 0], q[q > 0]), det=(th0[[j]], np.ones(1)))
    with open(out, 'w') as f:
        for prof in PROFILES:
            for tau in TAUS:
                b = tau * np.array(prof, float)
                tbar = float(b @ share)
                R = pop.reach(b)
                ths = pop.candidates(R)
                T = pop.table(R, ths)
                for fam, cols in FAMILIES.items():
                    v, q = solve_lottery(T[:, cols])
                    jd = int(np.argmin(T[:, cols].max(1)))
                    rec = dict(profile=list(prof), tau=tau, family=fam, columns=COLUMNS, protected=cols,
                               group_sizes=n.tolist(), tbar=tbar, n_rules=int(len(ths)),
                               v0_rand=nonstrat[fam]['v_rand'], v0_det=nonstrat[fam]['v_det'],
                               opt_rand_value=v, opt_rand=(q[q > 0] @ T[q > 0]).tolist(),
                               opt_rand_rules=[[float(t), float(p)] for t, p in zip(ths[q > 0], q[q > 0])],
                               opt_det_value=float(T[jd, cols].max()), opt_det=T[jd].tolist(),
                               opt_det_rule=float(ths[jd]))
                    for tag in ('rand', 'det'):
                        t0, q0 = nonstrat[fam][tag]
                        rec['nonstrategic_' + tag] = (q0 @ pop.table(R, t0)).tolist()
                        rec['naive_' + tag] = (q0 @ pop.table(R, on_grid(t0 + tbar))).tolist()
                        rec['nonstrategic_%s_rules' % tag] = [[float(t), float(p)] for t, p in zip(t0, q0)]
                    if fam == 'error':
                        rec['modulus'] = [modulus(score, pos[:, g], neg[:, g], abs(b[g] - tbar)) for g in range(4)]
                    f.write(json.dumps(rec) + '\n')
    print('wrote', out)


if __name__ == '__main__':
    main(sys.argv[1])
