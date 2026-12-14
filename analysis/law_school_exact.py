"""
Law school admissions with intersecting protected groups and evidence-based manipulation budgets.

Data: Law School Admission Council data (run analysis/get_law_school.py first). An applicant has an LSAT
score, an undergraduate GPA, a race (five categories) and a gender; the label is passing the bar exam on
the first attempt.

Rules: cutoffs on admission indices  s_w(x) = w * zLSAT + (1 - w) * zUGPA  for a menu of weights w, where
z denotes standardization on the training split. The firm chooses the index and the cutoff, or a
lottery over such rules.

Strategic behavior: an applicant can raise the LSAT score (by retaking the test), not the GPA. The budget
of an applicant is the score gain that a retake buys a typical member of the applicant's race-by-gender
cell, taken from the published statistics on repeat test takers (see BUDGETS below), in standard deviations
of the LSAT, times a multiplier (1 = one retake). On the index with weight w a budget tau moves the score
by w * tau, so the rule that leans on the LSAT is the rule that is easier to game.

Protected groups: any family of sets of cells. We solve the minimax problem exactly (linear program over
all rules, see analysis/typed_groups.py) for five families: race, gender, both sets of marginal groups
(overlapping), the ten race-by-gender cells, and all seventeen groups. Every solution is evaluated on all
seventeen groups, on the training and on the test split.

Baselines in the same class: the non-strategic optimum for the family, deployed as it is, and the same
rule(s) with every cutoff raised by the average budget (the uniform correction).

For the family of all seventeen groups we also run the minimax algorithm itself (exponential weights
over the seventeen overlapping groups, exact oracle called at the equivalent weights on the ten cells)
and record how close it gets to the linear-programming optimum.

Usage: python analysis/law_school_exact.py OUT.jsonl [n_seeds=8] [scenario=retake]
Run from the repository root. Appends to OUT.jsonl; delete the file before a rerun.
"""
import sys, os, json, time
import numpy as np
import pandas as pd
sys.path.insert(0, os.getcwd())
from scipy.optimize import linprog
from analysis.typed_groups import effective_reach, candidates, on_grid, GroupErrors, type_weights

RACES = ['asian', 'black', 'hisp', 'other', 'white']
GENDERS = ['female', 'male']
WEIGHTS = [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]          # weight of the LSAT in the admission index
MULTIPLIERS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
DYNAMICS_MULTIPLIERS = [1.0, 4.0]                       # run the minimax algorithm itself at these multipliers
DYNAMICS_ROUNDS = [1000, 10000]

# Mean score gain from the first to the second LSAT attempt, in points on the 120-180 scale, as reported
# by the Law School Admission Council (Technical Report 14-01, testing years 2006-07 to 2012-13).
# The report gives the gains by race/ethnicity and by gender, not by their combinations; a cell gets
# gain_race * gain_gender / gain_all. No figure is reported for "other", which gets the overall mean.
GAIN_ALL = 2.8
GAIN_RACE = {'white': 2.9, 'asian': 2.8, 'hisp': 2.5, 'black': 2.0, 'other': GAIN_ALL}
GAIN_GENDER = {'male': 2.9, 'female': 2.6}
LSAT_SD = 10.0                                          # standard deviation of LSAT scores, same scale

# Scenario "access": the gain of the cell, scaled by a factor that depends on the family income bracket
# (1 = lowest, 5 = highest). This is a stress scenario, not an estimate: it asks what happens when
# retakes and preparation are out of reach for applicants with few resources.
ACCESS = {1: 0.0, 2: 0.5, 3: 1.0, 4: 1.0, 5: 1.0}


def base_budget(race, gender):
    """Budget of a race-by-gender cell at multiplier 1, in standard deviations of the LSAT."""
    return GAIN_RACE[race] * GAIN_GENDER[gender] / GAIN_ALL / LSAT_SD


def build_groups(race, gender):
    """n x 18 membership matrix: 5 race groups, 2 gender groups, 10 cells, and everybody."""
    names, cols = [], []
    for r in range(len(RACES)):
        names.append('race:' + RACES[r]); cols.append(race == r)
    for s in range(len(GENDERS)):
        names.append('gender:' + GENDERS[s]); cols.append(gender == s)
    for r in range(len(RACES)):
        for s in range(len(GENDERS)):
            names.append('cell:%s/%s' % (RACES[r], GENDERS[s])); cols.append((race == r) & (gender == s))
    names.append('overall'); cols.append(np.ones(len(race), bool))
    return names, np.array(cols).T


FAMILIES = {                      # columns of the membership matrix that each family protects
    'race': list(range(0, 5)),
    'gender': list(range(5, 7)),
    'marginals': list(range(0, 7)),
    'cells': list(range(7, 17)),
    'all': list(range(0, 17)),
}


def solve_lottery(E):
    """min over lotteries q of max_j (q E)_j. Returns value, q, and the regulator's optimal weights."""
    N, J = E.shape
    res = linprog(np.r_[np.zeros(N), 1.0], A_ub=np.c_[E.T, -np.ones(J)], b_ub=np.zeros(J),
                  A_eq=np.r_[np.ones(N), 0.0][None, :], b_eq=[1.0],
                  bounds=[(0, None)] * N + [(None, None)], method='highs-ds')
    q = np.clip(res.x[:N], 0, None); q[q < 1e-10] = 0; q /= q.sum()
    return float(res.fun), q, (-res.ineqlin.marginals).tolist()


def minimax_dynamics(E_types, member_of_type, type_sizes, T):
    """The minimax algorithm for overlapping protected groups: the regulator keeps exponential weights on
    the J groups, the learner best responds with the rule that minimizes the type-weighted error at the
    equivalent weights on types. Returns the group errors (length J) of the uniform lottery over the T
    rules played."""
    M = member_of_type * (type_sizes[:, None] / (member_of_type.T @ type_sizes)[None, :])   # C x J
    J = M.shape[1]
    eta = np.sqrt(8 * np.log(J) / T)
    lam = np.full(J, 1.0 / J); total = np.zeros(J)
    for _ in range(T):
        w = type_weights(lam, member_of_type, type_sizes)
        j = int(np.argmin(E_types @ w))                     # exact oracle
        loss = E_types[j] @ M                               # errors of the J protected groups under rule j
        total += loss
        lam = lam * np.exp(eta * loss); lam /= lam.sum()
    return total / T


def dedupe(E, cols):
    """Indices of one representative per distinct row of E[:, cols] (rules with equal protected errors)."""
    _, first = np.unique(np.round(E[:, cols], 12), axis=0, return_index=True)
    return np.sort(first)


def main(out, nseeds, scenario):
    d = pd.read_csv(os.path.join('datasets', 'law_school.csv'))
    race = d['race'].map({r: i for i, r in enumerate(RACES)}).to_numpy()
    gender = d['gender'].map({s: i for i, s in enumerate(GENDERS)}).to_numpy()
    cell = race * len(GENDERS) + gender
    y = d['bar'].to_numpy().astype(int)
    lsat = d['lsat'].to_numpy(float); ugpa = d['ugpa'].to_numpy(float)
    base = np.array([base_budget(RACES[r], GENDERS[s]) for r in range(len(RACES)) for s in range(len(GENDERS))])
    tau1 = base[cell]                                   # every applicant's budget at multiplier 1
    if scenario == 'access':
        tau1 = tau1 * d['fam_inc'].round().astype(int).map(ACCESS).to_numpy()
    elif scenario != 'retake':
        raise ValueError(scenario)
    names, member = build_groups(race, gender)
    a = np.array(WEIGHTS)

    for s in range(nseeds):
        seed = 4235255 + s
        rng = np.random.default_rng(seed)
        test = np.zeros(len(y), bool)
        for c in np.unique(cell):                       # 30% of every cell goes to the test split
            idx = rng.permutation(np.flatnonzero(cell == c))
            test[idx[:int(round(0.3 * len(idx)))]] = True
        tr, te = ~test, test
        zl = (lsat - lsat[tr].mean()) / lsat[tr].std(); zg = (ugpa - ugpa[tr].mean()) / ugpa[tr].std()
        S = zl[:, None] * a[None, :] + zg[:, None] * (1 - a[None, :])
        ge_tr, ge_te = GroupErrors(y[tr], member[tr]), GroupErrors(y[te], member[te])

        # non-strategic optimum of every family (no budgets), on the training split
        R0 = np.round(S, 9)
        ks0, th0 = candidates(R0[tr])
        E0 = ge_tr.error_matrix(R0[tr], ks0, th0)
        nonstrat = {}
        for fam, cols in FAMILIES.items():
            keep = dedupe(E0, cols)
            v0, q0, _ = solve_lottery(E0[keep][:, cols])
            sup = keep[q0 > 0]
            j0 = keep[int(np.argmin(E0[keep][:, cols].max(1)))]
            nonstrat[fam] = dict(v_rand=v0, v_det=float(E0[j0, cols].max()),
                                 rand=(ks0[sup], th0[sup], q0[q0 > 0]), det=(ks0[[j0]], th0[[j0]], np.ones(1)))

        for mult in MULTIPLIERS:
            tau = mult * tau1
            move = tau[:, None] * a[None, :]
            R = effective_reach(S, move)
            ks, ths = candidates(R[tr])
            Etr = ge_tr.error_matrix(R[tr], ks, ths); Ete = ge_te.error_matrix(R[te], ks, ths)
            tbar = float(tau[tr].mean())
            for fam, cols in FAMILIES.items():
                keep = dedupe(Etr, cols)
                t0 = time.time()
                v, q, lam = solve_lottery(Etr[keep][:, cols])
                lp_seconds = time.time() - t0
                sup = keep[q > 0]; qs = q[q > 0]
                jd = keep[int(np.argmin(Etr[keep][:, cols].max(1)))]
                rec = dict(scenario=scenario, seed=seed, mult=mult, family=fam, groups=names, protected=cols,
                           n_train=int(tr.sum()), n_test=int(te.sum()), n_rules=int(len(ks)), n_distinct=int(len(keep)),
                           tbar=tbar, tau_cells=(mult * base).tolist(), lp_seconds=lp_seconds,
                           v0_rand=nonstrat[fam]['v_rand'], v0_det=nonstrat[fam]['v_det'],
                           opt_rand_value=v, opt_rand_support=int(len(sup)), opt_rand_lambda=lam,
                           opt_rand_rules=[[float(a[ks[j]]), float(ths[j]), float(p)] for j, p in zip(sup, qs)],
                           opt_rand_train=(qs @ Etr[sup]).tolist(), opt_rand_test=(qs @ Ete[sup]).tolist(),
                           opt_det_rule=[float(a[ks[jd]]), float(ths[jd])],
                           opt_det_train=Etr[jd].tolist(), opt_det_test=Ete[jd].tolist())
                for tag in ('rand', 'det'):
                    kk, tt, qq = nonstrat[fam][tag]
                    for bname, shift in (('nonstrategic', 0.0), ('naive', tbar)):
                        th = on_grid(tt + shift * a[kk])
                        rec['%s_%s_train' % (bname, tag)] = (qq @ ge_tr.error_matrix(R[tr], kk, th)).tolist()
                        rec['%s_%s_test' % (bname, tag)] = (qq @ ge_te.error_matrix(R[te], kk, th)).tolist()
                    rec['nonstrategic_%s_rules' % tag] = [[float(a[k]), float(t), float(p)] for k, t, p in zip(kk, tt, qq)]
                if fam == 'all' and mult in DYNAMICS_MULTIPLIERS:
                    cells = FAMILIES['cells']
                    mot = np.array([[bool(member[cell == c][0, j]) for j in cols] for c in range(len(cells))])
                    sizes = np.array([float((cell[tr] == c).sum()) for c in range(len(cells))])
                    for T in DYNAMICS_ROUNDS:
                        t0 = time.time()
                        errs = minimax_dynamics(Etr[keep][:, cells], mot, sizes, T)
                        rec['dynamics_T%d_value' % T] = float(errs.max())
                        rec['dynamics_T%d_seconds' % T] = time.time() - t0
                with open(out, 'a') as f:
                    f.write(json.dumps(rec) + '\n')
        print('seed %d done' % seed, flush=True)


if __name__ == '__main__':
    out = sys.argv[1]
    nseeds = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    scenario = sys.argv[3] if len(sys.argv) > 3 else 'retake'
    main(out, nseeds, scenario)
