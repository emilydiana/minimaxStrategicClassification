"""
Exact results for the capped (diversified) regulator on score-based rules.

For alpha in (0, 1], the capped objective of a randomized rule q with group errors e_g(q) is
    l_alpha(q) = max { sum_g lam_g e_g(q) : lam in the simplex, lam_g <= share_g / alpha },
the average error of the worst-off alpha fraction of the population (filled with whole groups).
alpha = 1 is the overall error and alpha <= min_g share_g is the worst-group error.
Over cutoff rules on the score menu of analysis/score_rules_exact.py, minimizing l_alpha is a linear
program, so no heuristic oracle is involved. For every alpha the script reports the optimum and, as the
baseline, the non-strategic optimum for the same alpha with every cutoff raised by the average budget.

Usage: python analysis/capped_exact.py DATASET f1,f2,.. taus(comma) n_seeds out.jsonl [alphas(comma)]
Run from the repository root.
"""
import sys, os, json, warnings
import numpy as np
from scipy.optimize import linprog
sys.path.insert(0, os.getcwd())
warnings.filterwarnings('ignore')
from analysis.score_rules_exact import fit_directions, ScoreClass, load, create_validation_split

ALPHAS = [0.01, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0]   # 0.01 is below every group share: the minimax objective


def capped_value(e, shares, alpha):
    """l_alpha for group errors e: put weight share_g / alpha on groups in decreasing order of error."""
    rem, val = 1.0, 0.0
    for a in np.argsort(-np.asarray(e)):
        w = min(shares[a] / alpha, rem)
        val += w * e[a]; rem -= w
        if rem <= 1e-15:
            break
    return float(val)


def solve_capped_lp(E, shares, alpha):
    """min_q l_alpha(q) over the simplex of rules. By LP duality of the inner maximum,
    l_alpha(q) = min { u + sum_g (share_g / alpha) v_g : u + v_g >= e_g(q), v >= 0 }."""
    N, G = E.shape
    c = np.r_[np.zeros(N), 1.0, shares / alpha]
    A_ub = np.c_[E.T, -np.ones(G), -np.eye(G)]
    A_eq = np.r_[np.ones(N), 0.0, np.zeros(G)][None, :]
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(G), A_eq=A_eq, b_eq=[1.0],
                  bounds=[(0, None)] * N + [(None, None)] + [(0, None)] * G, method='highs-ds')
    q = np.clip(res.x[:N], 0, None); q[q < 1e-10] = 0; q /= q.sum()
    return float(res.fun), q


def main(name, fracs, taus, nseeds, out, alphas):
    X, y, gl2, _ = load(name)
    gl2 = np.atleast_2d(gl2); gl = gl2.flatten()
    G = len(np.unique(gl)); fracs = np.array(fracs, float)
    for s in range(nseeds):
        seed = 4235255 + s
        Xtr, Xte, ytr, yte, gtr, gte, _, _ = create_validation_split(X, y, fracs[gl], gl2, 0.3, seed)
        gtr, gte = gtr.flatten(), gte.flatten()
        ntr, nte = np.bincount(gtr, minlength=G).astype(float), np.bincount(gte, minlength=G).astype(float)
        ptr, pte = ntr / ntr.sum(), nte / nte.sum()
        W, _ = fit_directions(Xtr, ytr, gtr, G)
        tr = ScoreClass(Xtr @ W.T, ytr, gtr, G); te = ScoreClass(Xte @ W.T, yte, gte, G)
        zero = np.zeros(G)
        ks0, th0 = tr.candidates(zero); E0 = tr.error_matrix(ks0, th0, zero)
        q0 = {a: solve_capped_lp(E0, ptr, a)[1] for a in alphas}
        for tau in taus:
            tg = fracs * tau; tbar = float(tg[gtr].mean())
            ks, th = tr.candidates(tg)
            E = tr.error_matrix(ks, th, tg); Ete = te.error_matrix(ks, th, tg)
            for a in alphas:
                val, q = solve_capped_lp(E, ptr, a)
                etr, ete = q @ E, q @ Ete
                assert abs(val - capped_value(etr, ptr, a)) < 1e-7
                keep = q0[a] > 0
                ntr_e = q0[a][keep] @ tr.error_matrix(ks0[keep], th0[keep] + tbar, tg)
                nte_e = q0[a][keep] @ te.error_matrix(ks0[keep], th0[keep] + tbar, tg)
                rec = dict(dataset=name, fracs=fracs.tolist(), tau=tau, seed=seed, alpha=a, G=G,
                           shares_train=ptr.tolist(), n_rules=len(E), support=int((q > 0).sum()),
                           opt_train_obj=val, opt_test_obj=capped_value(ete, pte, a),
                           opt_train_max=float(etr.max()), opt_test_max=float(ete.max()),
                           opt_train_pop=float(ptr @ etr), opt_test_pop=float(pte @ ete),
                           opt_test_group=ete.tolist(),
                           naive_train_obj=capped_value(ntr_e, ptr, a), naive_test_obj=capped_value(nte_e, pte, a),
                           naive_train_max=float(ntr_e.max()), naive_test_max=float(nte_e.max()),
                           naive_test_pop=float(pte @ nte_e), naive_test_group=nte_e.tolist())
                with open(out, 'a') as f:
                    f.write(json.dumps(rec) + '\n')


if __name__ == '__main__':
    name = sys.argv[1]
    fracs = [float(v) for v in sys.argv[2].split(',')]
    taus = [float(v) for v in sys.argv[3].split(',')]
    nseeds = int(sys.argv[4]); out = sys.argv[5]
    alphas = [float(v) for v in sys.argv[6].split(',')] if len(sys.argv) > 6 else ALPHAS
    main(name, fracs, taus, nseeds, out, alphas)
