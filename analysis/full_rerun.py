"""
Full rerun of the paper's experiments with the repository's learner (src.minmaxML.do_learning,
Paired Regression Classifier, a=1, b=1/2, 0/1 loss, 30% test split, split seeds 4235255 + k).

Every model sequence is trained by do_learning itself; this script only captures the per-round
classifiers and scores them. Three job kinds:

  base DATASET SEEDIDX OUTDIR [T]
      Trains the non-strategic minimax model once (its training does not depend on the budgets) and
      scores the non-strategic and the naive strategic rule (every round's classifier shifted by the
      population-average budget) under every budget profile and budget level.

  ours DATASET f1,f2,.. SEEDIDX OUTDIR [T]
      Trains the strategic-aware learner (Robust PRC with the weighted shift search) for every budget
      level of one profile. Besides the errors that do_learning reports, stores for every round the
      number of errors per group (train and test) and the total movement of positives per group, so the
      deployment analysis, the convergence plots and the social burden can be recomputed without retraining.

  pareto_base DATASET SEEDIDX OUTDIR [T]
  pareto_ours DATASET f1,f2,.. TAU SEEDIDX OUTDIR [T]
      Constrained (relaxed) runs: an unconstrained run gives the minimax value gamma_hat, then 20 equally
      spaced bounds gamma in [gamma_hat, 0.5].

  tradeoff DATASET f1,f2,.. TAU SEEDIDX OUTDIR [T]
      Constrained runs on the range of bounds that can bind. The grid of pareto_base and pareto_ours runs up
      to 0.5, but every bound above the largest group error of the unconstrained solution leaves the dual
      variables at zero and returns that same solution. Here the N_BOUNDS bounds are equally spaced between
      the minimax value and the largest group error of the unconstrained solution, for the strategic-aware
      learner and for the two baselines (whose bounds refer to the errors they believe in, without
      manipulation).

  capped DATASET f1,f2,.. TAU SEEDIDX OUTDIR [T]
      The capped (diversified) regulator: group weights are restricted to share_g / alpha. For every alpha
      in CAP_ALPHAS, the strategic-aware learner and the two baselines trained with the same cap.

Results are appended per budget level (or per gamma), so an interrupted job resumes where it stopped.
Run from the repository root.
"""
import sys, os, json, types, warnings, time, shutil
import numpy as np
sys.path.insert(0, os.getcwd())
warnings.filterwarnings('ignore')
try:
    import torch  # noqa
except ImportError:
    _tw = types.ModuleType('src.torch_wrapper'); _tw.MLPClassifier = None
    sys.modules['src.torch_wrapper'] = _tw
import matplotlib; matplotlib.use('Agg')
from dataset_mapping import get_dataset_features
from src.setup_matrices import setup_matrices
import src.minmaxML as mm
from src.minmaxML import do_learning, rescale_feature_matrix
from src.train_test_split import create_validation_split

mm.save_models_to_os = lambda *a, **k: None   # keep the models in memory only

TAUS = [0.5 * i for i in range(13)]
PROFILES = {
    'Heart': ['1,1', '1,0', '1,0.5', '0.5,1'],
    'Credit': ['1,1,1,1', '1,1,0,0', '1,0.5,0,0', '0.25,0.5,1,1', '1,1,0.1,0.1'],
    'COMPAS': ['1,1,1,1', '0,1,0.75,0', '0.25,1,1,0.25', '1,0.5,0.5,1', '1,1,0,0'],
    'Communities': ['1,1,1,1'],
}
PARETO = {  # budget profile and budget level of each accuracy-versus-fairness experiment
    'Communities': [('1,1,1,1', 1.0)],
    'Credit': [('1,0.5,0,0', 3.0)],
    'COMPAS': [('0.25,1,1,0.25', 0.5), ('0.25,1,1,0.25', 3.0)],
    'Heart': [('0.5,1', 0.5)],
}
N_GAMMAS = 20
N_BOUNDS = 10     # bounds of the tradeoff job, between the minimax value and the unconstrained solution
CAP_ALPHAS = [0.1, 0.15, 0.2, 0.3, 0.5, 1.0]
SEED0 = 4235255


def parse(f):
    return np.array([float(v) for v in f.split(',')])


class Data:
    def __init__(self, name):
        path, label, groups, feats, cats, drop, _ = get_dataset_features(name)
        X, y, gl, gnames, gtypes, _ = setup_matrices(path, label, groups, usable_features=feats,
                                                     drop_group_as_feature=True, categorical_columns=cats,
                                                     groups_to_drop=drop, verbose=False, save_data=False)
        self.name, self.X, self.y, self.gl, self.gnames, self.gtypes = name, X, y, gl, gnames, gtypes
        # The same preprocessing do_learning applies before it splits the data
        self.Xr = rescale_feature_matrix(X.copy()).astype(np.float64)
        y01 = (y >= 1) if set(np.unique(y)) == {-1, 1} else y
        self.y01 = np.asarray(y01).astype(int)
        self.gl2 = np.atleast_2d(gl)
        self.g = self.gl2.flatten()
        self.G = len(np.unique(self.g))

    def tau_vector(self, fracs, tau):
        return fracs[self.g] * tau

    def split(self, fracs, tau, seed):
        Xtr, Xte, ytr, yte, gtr, gte, ttr, tte = create_validation_split(
            self.Xr, self.y01, self.tau_vector(fracs, tau), self.gl2, 0.3, random_seed=seed)
        return Xtr, Xte, ytr, yte, gtr.flatten(), gte.flatten(), ttr, tte


def train(d, steps, seed, fracs, tau, strategic, gamma=0.0, relaxed=False):
    """One call of do_learning; returns the per-round classifiers (W, b) and the errors it reports."""
    tau_vector = d.tau_vector(fracs, tau)
    t0 = time.time()
    ret = do_learning(d.X.copy(), d.y, steps, d.gl, 1, 0.5, model_type='PairedRegressionClassifier',
                      group_names=d.gnames, group_types=d.gtypes, data_name=d.name, error_type='0/1 Loss',
                      extra_error_types={}, pop_error_type='', convergence_threshold=1e-12, test_size=0.3,
                      random_split_seed=seed, gamma=gamma, relaxed=relaxed, display_plots=False, save_plots=False,
                      save_models=True, dirname='unused', use_input_commands=False,
                      strategic_learner=[bool(strategic), False], strategic_agent=bool(strategic),
                      tau=tau, tau_vector=tau_vector,
                      learner_tau_min_frac=fracs.min(), learner_tau_max_frac=fracs.max(),
                      learner_tau_mean=float(np.mean(tau_vector)), learner_tau_step=0.1, curr_idx=0,
                      max_error=[0] * 6, avg_error=[0] * 6, val_max_error=[0] * 6, val_avg_error=[0] * 6)
    models = ret[8]
    W = np.array([np.ravel(m.regressor.coef_) for m in models], dtype=np.float64)
    b = np.array([float(m.regressor.intercept_) for m in models], dtype=np.float64)
    rep = dict(tr_group=np.asarray(ret[3][0][-1], float), tr_pop=float(ret[4][-1]),
               te_group=np.asarray(ret[11][0][-1], float), te_pop=float(ret[12][-1]),
               minimax_value=float(ret[0]), rounds=len(models), secs=round(time.time() - t0, 1))
    return W, b, rep


def score(W, b, X, y, g, tauv, G, shift=0.0):
    """
    Strategic outcomes of every round's classifier on (X, y, g), by the rule of compute_model_errors:
    an agent is accepted if her score is nonnegative, or if it is negative and her distance to the boundary
    is below her budget. `shift` moves every boundary by that distance towards the positive side.
    Returns, per round and group, the number of errors and the total distance moved by positives.
    """
    norm = np.array([np.linalg.norm(w) for w in W])
    raw = X @ W.T + (b - shift * norm)
    dist = np.abs(raw) / norm
    move = (dist < tauv[:, None]) & (raw < 0)
    err = ((raw >= 0) | move) != (y[:, None] == 1)
    moved = np.where(move & (y[:, None] == 1), dist, 0.0)
    E = np.stack([err[g == k].sum(0) for k in range(G)], 1)
    M = np.stack([moved[g == k].sum(0) for k in range(G)], 1)
    return E, M


def summarize(E, M, y, g, G):
    n = np.array([np.sum(g == k) for k in range(G)], float)
    npos = np.array([np.sum((g == k) & (y == 1)) for k in range(G)], float)
    return dict(group_err=(E.mean(0) / n).tolist(), pop_err=float(E.sum(1).mean() / n.sum()),
                sb=(M.mean(0) / np.maximum(npos, 1)).tolist()), n, npos


def read_done(path, key):
    done = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                done.add(tuple(json.loads(line)[k] for k in key))
            except Exception:
                pass
    return done


class Out:
    """Appends records to a local file and mirrors the whole file to the shared results folder."""
    def __init__(self, outdir, sub, tag):
        self.local = os.path.join(os.environ.get('RERUN_LOCAL', '/tmp/full_rerun'), sub); os.makedirs(self.local, exist_ok=True)
        self.shared = os.path.join(outdir, sub); os.makedirs(self.shared, exist_ok=True)
        self.name = tag + '.jsonl'
        lp, sp = os.path.join(self.local, self.name), os.path.join(self.shared, self.name)
        if not os.path.exists(lp) and os.path.exists(sp):
            shutil.copy(sp, lp)
        self.path = lp

    def add(self, rec):
        with open(self.path, 'a') as f:
            f.write(json.dumps(rec) + '\n')
        shutil.copy(self.path, os.path.join(self.shared, self.name + '.part'))
        os.replace(os.path.join(self.shared, self.name + '.part'), os.path.join(self.shared, self.name))

    def save_npz(self, sub, fname, **arrays):
        ld = os.path.join(os.path.dirname(self.local), sub); os.makedirs(ld, exist_ok=True)
        sd = os.path.join(os.path.dirname(self.shared), sub); os.makedirs(sd, exist_ok=True)
        np.savez_compressed(os.path.join(ld, fname), **arrays)
        shutil.copy(os.path.join(ld, fname), os.path.join(sd, fname + '.part'))
        os.replace(os.path.join(sd, fname + '.part'), os.path.join(sd, fname))


def job_base(name, seedidx, outdir, steps):
    d = Data(name); seed = SEED0 + seedidx
    out = Out(outdir, 'base', f'{name}_{seedidx}')
    done = read_done(out.path, ('fracs_key', 'tau', 'learner'))
    ones = np.ones(d.G)
    W, b, rep = train(d, steps, seed, ones, 0.0, strategic=False)
    for fkey in PROFILES[name]:
        fracs = parse(fkey)
        for tau in TAUS:
            if all((fkey, tau, m) in done for m in ('nonstrategic', 'naive')):
                continue
            Xtr, Xte, ytr, yte, gtr, gte, ttr, tte = d.split(fracs, tau, seed)
            tau_mean = float(np.mean(d.tau_vector(fracs, tau)))
            for learner, shift in (('nonstrategic', 0.0), ('naive', tau_mean)):
                if (fkey, tau, learner) in done:
                    continue
                Etr, Mtr = score(W, b, Xtr, ytr, gtr, ttr, d.G, shift)
                Ete, Mte = score(W, b, Xte, yte, gte, tte, d.G, shift)
                tr, _, _ = summarize(Etr, Mtr, ytr, gtr, d.G); te, _, _ = summarize(Ete, Mte, yte, gte, d.G)
                rec = dict(kind='base', dataset=name, fracs_key=fkey, fracs=fracs.tolist(), tau=tau, seed=seed, T=steps,
                           rounds=rep['rounds'], learner=learner, shift=shift,
                           tr_group_err=tr['group_err'], tr_pop_err=tr['pop_err'], tr_sb=tr['sb'],
                           te_group_err=te['group_err'], te_pop_err=te['pop_err'], te_sb=te['sb'],
                           nonstrategic_train_value=rep['minimax_value'], secs=rep['secs'])
                if learner == 'nonstrategic' and tau == 0.0:
                    # do_learning scored this case itself (no budgets): keep its numbers as a check
                    rec['check_te_dev'] = float(np.max(np.abs(np.array(te['group_err']) - rep['te_group'])))
                    rec['check_tr_dev'] = float(np.max(np.abs(np.array(tr['group_err']) - rep['tr_group'])))
                out.add(rec)


def job_ours(name, fkey, seedidx, outdir, steps):
    d = Data(name); seed = SEED0 + seedidx; fracs = parse(fkey)
    tag = f'{name}_{fkey}_{seedidx}'
    out = Out(outdir, 'ours', tag)
    done = read_done(out.path, ('tau',))
    for tau in TAUS:
        if (tau,) in done:
            continue
        W, b, rep = train(d, steps, seed, fracs, tau, strategic=True)
        Xtr, Xte, ytr, yte, gtr, gte, ttr, tte = d.split(fracs, tau, seed)
        Etr, Mtr = score(W, b, Xtr, ytr, gtr, ttr, d.G); Ete, Mte = score(W, b, Xte, yte, gte, tte, d.G)
        tr, ntr, ptr = summarize(Etr, Mtr, ytr, gtr, d.G); te, nte, pte = summarize(Ete, Mte, yte, gte, d.G)
        out.save_npz('ours_rounds', f'{tag}_tau{tau}.npz', Etr=Etr.astype(np.int16), Ete=Ete.astype(np.int16),
                     Mtr=Mtr.astype(np.float32), Mte=Mte.astype(np.float32), ntr=ntr, nte=nte, ptr=ptr, pte=pte)
        out.add(dict(kind='ours', dataset=name, fracs_key=fkey, fracs=fracs.tolist(), tau=tau, seed=seed, T=steps,
                     rounds=rep['rounds'], learner='ours',
                     tr_group_err=rep['tr_group'].tolist(), tr_pop_err=rep['tr_pop'], tr_sb=tr['sb'],
                     te_group_err=rep['te_group'].tolist(), te_pop_err=rep['te_pop'], te_sb=te['sb'],
                     check_tr_dev=float(np.max(np.abs(np.array(tr['group_err']) - rep['tr_group']))),
                     check_te_dev=float(np.max(np.abs(np.array(te['group_err']) - rep['te_group']))),
                     secs=rep['secs']))


def job_pareto_base(name, seedidx, outdir, steps):
    d = Data(name); seed = SEED0 + seedidx
    out = Out(outdir, 'pareto', f'{name}_{seedidx}_base')
    done = read_done(out.path, ('gamma_idx',))
    ones = np.ones(d.G)
    gamma_hat = None
    for gi in range(-1, N_GAMMAS):
        if (gi,) in done and gamma_hat is not None:
            continue
        if gi == -1:
            W, b, rep = train(d, steps, seed, ones, 0.0, strategic=False)
            gamma_hat = rep['minimax_value']; gamma = None
            if (gi,) in done:
                continue
        else:
            gamma = float(np.linspace(gamma_hat, 0.5, N_GAMMAS)[gi])
            W, b, rep = train(d, steps, seed, ones, 0.0, strategic=False, gamma=gamma, relaxed=True)
        for fkey, tau in PARETO[name]:
            fracs = parse(fkey)
            Xtr, Xte, ytr, yte, gtr, gte, ttr, tte = d.split(fracs, tau, seed)
            tau_mean = float(np.mean(d.tau_vector(fracs, tau)))
            for learner, shift in (('nonstrategic', 0.0), ('naive', tau_mean)):
                Etr, Mtr = score(W, b, Xtr, ytr, gtr, ttr, d.G, shift); Ete, Mte = score(W, b, Xte, yte, gte, tte, d.G, shift)
                tr, _, _ = summarize(Etr, Mtr, ytr, gtr, d.G); te, _, _ = summarize(Ete, Mte, yte, gte, d.G)
                out.add(dict(kind='pareto', dataset=name, fracs_key=fkey, tau=tau, seed=seed, T=steps, learner=learner,
                             gamma_idx=gi, gamma=gamma, gamma_hat=gamma_hat, rounds=rep['rounds'],
                             te_max=max(te['group_err']), te_pop=te['pop_err'], tr_max=max(tr['group_err']),
                             tr_pop=tr['pop_err'], te_group_err=te['group_err'], secs=rep['secs']))


def job_pareto_ours(name, fkey, tau, seedidx, outdir, steps):
    d = Data(name); seed = SEED0 + seedidx; fracs = parse(fkey)
    out = Out(outdir, 'pareto', f'{name}_{fkey}_{tau}_{seedidx}_ours')
    done = read_done(out.path, ('gamma_idx',))
    gamma_hat = None
    for gi in range(-1, N_GAMMAS):
        if (gi,) in done and gamma_hat is not None:
            continue
        if gi == -1:
            W, b, rep = train(d, steps, seed, fracs, tau, strategic=True)
            gamma_hat = rep['minimax_value']; gamma = None
            if (gi,) in done:
                continue
        else:
            gamma = float(np.linspace(gamma_hat, 0.5, N_GAMMAS)[gi])
            W, b, rep = train(d, steps, seed, fracs, tau, strategic=True, gamma=gamma, relaxed=True)
        out.add(dict(kind='pareto', dataset=name, fracs_key=fkey, tau=tau, seed=seed, T=steps, learner='ours',
                     gamma_idx=gi, gamma=gamma, gamma_hat=gamma_hat, rounds=rep['rounds'],
                     te_max=float(rep['te_group'].max()), te_pop=rep['te_pop'], tr_max=float(rep['tr_group'].max()),
                     tr_pop=rep['tr_pop'], te_group_err=rep['te_group'].tolist(), secs=rep['secs']))


def job_tradeoff(name, fkey, tau, seedidx, outdir, steps):
    d = Data(name); seed = SEED0 + seedidx; fracs = parse(fkey)
    out = Out(outdir, 'tradeoff', f'{name}_{fkey}_{tau}_{seedidx}')
    have = {}
    if os.path.exists(out.path):
        for line in open(out.path):
            try:
                r = json.loads(line); have[(r['learner'], r['bound_idx'])] = r
            except Exception:
                pass
    Xtr, Xte, ytr, yte, gtr, gte, ttr, tte = d.split(fracs, tau, seed)
    tau_mean = float(np.mean(d.tau_vector(fracs, tau)))
    common = dict(kind='tradeoff', dataset=name, fracs_key=fkey, tau=tau, seed=seed, T=steps, n_bounds=N_BOUNDS)
    # 'ours' is trained against the budgets; 'base' is trained without manipulation and gives both baselines
    for trained, args, learners in (('ours', (fracs, tau, True), (('ours', 0.0),)),
                                    ('base', (np.ones(d.G), 0.0, False), (('nonstrategic', 0.0), ('naive', tau_mean)))):
        lo = hi = None
        for idx in [-1, N_BOUNDS] + list(range(N_BOUNDS)):
            if all((learner, idx) in have for learner, _ in learners):
                r = have[(learners[0][0], idx)]
                lo = r['believed_max'] if idx == -1 else lo
                hi = r['believed_max'] if idx == N_BOUNDS else hi
                continue
            if idx == -1:                       # the minimax solution (no bound)
                bound = None
                W, b, rep = train(d, steps, seed, args[0], args[1], strategic=args[2])
                lo = float(rep['tr_group'].max())
            elif idx == N_BOUNDS:               # the unconstrained solution: a bound that cannot bind
                bound = 1.0
                W, b, rep = train(d, steps, seed, args[0], args[1], strategic=args[2], gamma=bound, relaxed=True)
                hi = float(rep['tr_group'].max())
            else:
                if hi <= lo + 1e-9:             # the unconstrained solution already attains the minimax value found
                    continue
                bound = float(lo + (hi - lo) * idx / N_BOUNDS)
                W, b, rep = train(d, steps, seed, args[0], args[1], strategic=args[2], gamma=bound, relaxed=True)
            for learner, shift in learners:
                if (learner, idx) in have:
                    continue
                Etr, Mtr = score(W, b, Xtr, ytr, gtr, ttr, d.G, shift); Ete, Mte = score(W, b, Xte, yte, gte, tte, d.G, shift)
                tr, _, _ = summarize(Etr, Mtr, ytr, gtr, d.G); te, _, _ = summarize(Ete, Mte, yte, gte, d.G)
                out.add(dict(common, trained=trained, learner=learner, bound_idx=idx, bound=bound, rounds=rep['rounds'],
                             believed_max=float(rep['tr_group'].max()), believed_pop=rep['tr_pop'],
                             tr_group_err=tr['group_err'], tr_pop=tr['pop_err'], tr_max=max(tr['group_err']),
                             te_group_err=te['group_err'], te_pop=te['pop_err'], te_max=max(te['group_err']),
                             secs=rep['secs']))


def job_capped(name, fkey, tau, seedidx, outdir, steps):
    d = Data(name); seed = SEED0 + seedidx; fracs = parse(fkey)
    out = Out(outdir, 'capped', f'{name}_{fkey}_{tau}_{seedidx}')
    done = read_done(out.path, ('alpha', 'learner'))
    Xtr, Xte, ytr, yte, gtr, gte, ttr, tte = d.split(fracs, tau, seed)
    tau_mean = float(np.mean(d.tau_vector(fracs, tau)))
    ntr = np.array([np.sum(gtr == k) for k in range(d.G)], float); nte = np.array([np.sum(gte == k) for k in range(d.G)], float)
    common = dict(kind='capped', dataset=name, fracs_key=fkey, tau=tau, seed=seed, T=steps,
                  shares_train=(ntr / ntr.sum()).tolist(), shares_test=(nte / nte.sum()).tolist())
    for alpha in CAP_ALPHAS:
        mm.GROUP_CAP_ALPHA = alpha
        if not all((alpha, m) in done for m in ('nonstrategic', 'naive')):
            W, b, rep = train(d, steps, seed, np.ones(d.G), 0.0, strategic=False)
            for learner, shift in (('nonstrategic', 0.0), ('naive', tau_mean)):
                Etr, Mtr = score(W, b, Xtr, ytr, gtr, ttr, d.G, shift); Ete, Mte = score(W, b, Xte, yte, gte, tte, d.G, shift)
                tr, _, _ = summarize(Etr, Mtr, ytr, gtr, d.G); te, _, _ = summarize(Ete, Mte, yte, gte, d.G)
                out.add(dict(common, alpha=alpha, learner=learner, rounds=rep['rounds'], tr_group_err=tr['group_err'],
                             tr_pop_err=tr['pop_err'], te_group_err=te['group_err'], te_pop_err=te['pop_err'], secs=rep['secs']))
        if (alpha, 'ours') not in done:
            W, b, rep = train(d, steps, seed, fracs, tau, strategic=True)
            out.add(dict(common, alpha=alpha, learner='ours', rounds=rep['rounds'], tr_group_err=rep['tr_group'].tolist(),
                         tr_pop_err=rep['tr_pop'], te_group_err=rep['te_group'].tolist(), te_pop_err=rep['te_pop'], secs=rep['secs']))
    mm.GROUP_CAP_ALPHA = None


if __name__ == '__main__':
    kind = sys.argv[1]
    if kind == 'base':
        job_base(sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 3000)
    elif kind == 'ours':
        job_ours(sys.argv[2], sys.argv[3], int(sys.argv[4]), sys.argv[5], int(sys.argv[6]) if len(sys.argv) > 6 else 3000)
    elif kind == 'pareto_base':
        job_pareto_base(sys.argv[2], int(sys.argv[3]), sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 3000)
    elif kind == 'pareto_ours':
        job_pareto_ours(sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5]), sys.argv[6],
                        int(sys.argv[7]) if len(sys.argv) > 7 else 3000)
    elif kind == 'tradeoff':
        job_tradeoff(sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5]), sys.argv[6],
                     int(sys.argv[7]) if len(sys.argv) > 7 else 3000)
    elif kind == 'capped':
        job_capped(sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5]), sys.argv[6],
                   int(sys.argv[7]) if len(sys.argv) > 7 else 3000)
    else:
        raise SystemExit(__doc__)
