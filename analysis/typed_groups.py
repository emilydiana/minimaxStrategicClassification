"""
Exact minimax solutions for score-based rules when cost types and protected groups differ.

Every agent has a *type* (for example a race-by-gender cell) that determines how far it can move,
and it belongs to every *protected group* that contains its type. Protected groups are arbitrary sets of
types, so they may overlap (all women, all Black applicants, Black women) and a group may contain agents
with different budgets. The setting of `score_rules_exact.py` is the special case in which every
protected group is a single type.

Hypothesis class: cutoffs on K fixed scores, accept iff s_k(x) >= theta. An agent with score s on rule k
and budget tau can raise its score by any amount below move = a_k * tau, where a_k >= 0 says how much a
unit of budget moves score k (a_k = 1 for l2 costs and unit-norm score directions; a_k is the weight of
the manipulable feature when only one feature can be changed). The agent is accepted iff
s >= theta, or s < theta and theta - s < move. Hence, as in `score_rules_exact.py`, the strategic problem
is a threshold problem on reach values and everything is exact:

  * the error of every protected group under every rule (`error_matrix`),
  * the best lottery over rules for any family of protected groups: a linear program with one row per
    protected group, so an optimal lottery mixes at most as many rules as there are groups,
  * the best single rule (enumeration).

Run the self-test with: python analysis/test_typed_groups.py
"""
import numpy as np


DECIMALS = 9          # scores, reach values and deployed thresholds live on a grid of 1e-9
TIE = 2.5e-10         # offset, below the grid step, that encodes "accepted on a tie"


def effective_reach(S, move):
    """n x K matrix R such that agent i is accepted by (k, theta) iff R[i, k] > theta.

    S: n x K scores. move: n x K, how far agent i can raise score k (strictly less than this amount).
    With move > 0 the agent is accepted iff s + move > theta. With move = 0 it is accepted iff
    s >= theta, which is encoded as s + TIE > theta. Values are rounded to the grid first, so that
    reach values that are equal up to floating-point noise are equal, and `theta` must be on the grid
    (see `on_grid`) or be one of the thresholds returned by `candidates`.
    """
    S = np.asarray(S, float); move = np.asarray(move, float)
    return np.where(move > 0, np.round(S + move, DECIMALS), np.round(S, DECIMALS) + TIE)


def on_grid(thetas):
    """Round thresholds that are deployed (for example shifted thresholds) to the grid."""
    return np.round(np.asarray(thetas, float), DECIMALS)


def candidates(R):
    """Thresholds that realize every labeling of the sample: per score, one below all reach values,
    one between each pair of consecutive distinct reach values, one above all."""
    ks, ths = [], []
    for k in range(R.shape[1]):
        r = np.unique(R[:, k])
        th = np.r_[r[0] - 1.0, 0.5 * (r[1:] + r[:-1]), r[-1] + 1.0]
        ks.append(np.full(len(th), k)); ths.append(th)
    return np.concatenate(ks), np.concatenate(ths)


class GroupErrors:
    """Error rates of protected groups under cutoff rules, for one sample.

    y: labels in {0, 1}. member: n x J boolean matrix, member[i, j] = agent i belongs to group j
    (columns may overlap; a column of ones gives the overall error).
    """

    def __init__(self, y, member):
        self.y = np.asarray(y).astype(int)
        self.member = np.asarray(member, bool)
        self.sizes = self.member.sum(0).astype(float)
        if (self.sizes == 0).any():
            raise ValueError('empty protected group')

    def errors(self, r, thetas):
        """len(thetas) x J matrix of group error rates when agents with r > theta are accepted."""
        thetas = np.asarray(thetas, float)
        E = np.zeros((len(thetas), self.member.shape[1]))
        for j in range(self.member.shape[1]):
            m = self.member[:, j]
            rp = np.sort(r[m & (self.y == 1)]); rn = np.sort(r[m & (self.y == 0)])
            rejected_pos = np.searchsorted(rp, thetas, side='right')          # positives with r <= theta
            accepted_neg = len(rn) - np.searchsorted(rn, thetas, side='right')  # negatives with r > theta
            E[:, j] = (rejected_pos + accepted_neg) / self.sizes[j]
        return E

    def error_matrix(self, R, ks, ths):
        E = np.zeros((len(ks), self.member.shape[1]))
        for k in np.unique(ks):
            m = ks == k
            E[m] = self.errors(R[:, k], ths[m])
        return E


def type_weights(lam, member_of_type, type_sizes):
    """Weights on types that are equivalent to the weights `lam` on (possibly overlapping) groups:
    sum_g lam_g * err_g(h) = sum_c w_c * err_c(h) with w_c = n_c * sum_{g contains c} lam_g / n_g.

    member_of_type: C x J boolean, type c is part of group j. type_sizes: length C.
    """
    member_of_type = np.asarray(member_of_type, bool)
    group_sizes = member_of_type.T @ type_sizes
    return type_sizes * (member_of_type @ (np.asarray(lam, float) / group_sizes))
