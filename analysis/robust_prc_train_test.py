"""
Worst-group TRAIN and TEST error of Algorithm 1 with the Robust PRC heuristic ("ours"), with the same
settings as analysis/regen_figures.py (PRC, a=1, b=1/2, 0/1 loss, test_size=0.3, learner_tau_step=0.1,
split seeds 4235255, 4235256, ...). regen_figures.py keeps only the test error; the training error is
needed to compare the heuristic with the exact optimum over score-based rules on the same sample
(analysis/score_rules_exact.py): the score-based class is a subset of the linear classifiers, so its exact
training optimum is an upper bound on what an exact oracle for linear classifiers would reach.

Usage: python analysis/robust_prc_train_test.py DATASET f1,f2,.. taus(comma) n_seeds numsteps out.jsonl
Run from the repository root.
"""
import sys, os, json, types, warnings, time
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
from src.minmaxML import do_learning

name = sys.argv[1]; fracs = np.array([float(v) for v in sys.argv[2].split(',')])
taus = [float(v) for v in sys.argv[3].split(',')]; nseeds = int(sys.argv[4]); steps = int(sys.argv[5]); out = sys.argv[6]
path, label, groups, feats, cats, drop, _ = get_dataset_features(name)
X, y, gl, gnames, gtypes, _ = setup_matrices(path, label, groups, usable_features=feats, drop_group_as_feature=True,
                                             categorical_columns=cats, groups_to_drop=drop, verbose=False, save_data=False)
STRATEGIC_LEARNER, STRATEGIC_AGENT = [True, False], True      # "ours" in regen_figures.py
IDX = STRATEGIC_LEARNER[0] * 4 + STRATEGIC_LEARNER[1] * 2 + STRATEGIC_AGENT

for s in range(nseeds):
    seed = 4235255 + s
    for tau in taus:
        tau_vector = fracs[gl.flatten()] * tau
        me, ae, vme, vae = [0] * 6, [0] * 6, [0] * 6, [0] * 6
        t0 = time.time()
        do_learning(X.copy(), y, steps, gl, 1, 0.5, model_type='PairedRegressionClassifier',
                    group_names=gnames, group_types=gtypes, data_name=name, error_type='0/1 Loss', extra_error_types={},
                    pop_error_type='', convergence_threshold=1e-12, test_size=0.3, random_split_seed=seed, gamma=0.0,
                    relaxed=False, display_plots=False, save_plots=True, dirname=os.environ.get('PLOTDIR', '/tmp/regen_plots'),
                    use_input_commands=False, strategic_learner=STRATEGIC_LEARNER, strategic_agent=STRATEGIC_AGENT,
                    tau=tau, tau_vector=tau_vector, learner_tau_min_frac=fracs.min(), learner_tau_max_frac=fracs.max(),
                    learner_tau_mean=float(np.mean(tau_vector)), learner_tau_step=0.1, curr_idx=IDX,
                    max_error=me, avg_error=ae, val_max_error=vme, val_avg_error=vae)
        rec = dict(dataset=name, fracs=fracs.tolist(), tau=tau, seed=seed, T=steps,
                   ours_train=float(np.ravel(me[IDX])[-1]), ours_test=float(np.ravel(vme[IDX])[-1]),
                   secs=round(time.time() - t0, 1))
        with open(out, 'a') as f:
            f.write(json.dumps(rec) + '\n')
