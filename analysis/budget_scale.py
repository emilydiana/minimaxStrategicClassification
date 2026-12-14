"""
How large are the manipulation budgets of the main experiments, relative to the spread of the score?

In the main experiments a member of group g can move the features by any distance below tau_g, so a
linear rule with a unit-norm weight vector sees its score move by up to tau_g. To put the budget scales
on a common footing with settings where the size of the manipulation is documented (for example the
score gain of a repeat test taker, in standard deviations of the test score), this script prints, for
each dataset, the standard deviation of the unit-norm logistic score, overall and by group. A budget
of tau equals tau divided by this number, in standard deviations of the score.

Usage: python analysis/budget_scale.py        (run from the repository root)
"""
import sys, os, types, warnings
import numpy as np
sys.path.insert(0, os.getcwd())
warnings.filterwarnings('ignore')
try:
    import torch  # noqa: F401
except ImportError:                      # the data loaders import a torch wrapper that is not needed here
    _tw = types.ModuleType('src.torch_wrapper')
    _tw.MLPClassifier = None
    sys.modules['src.torch_wrapper'] = _tw
from sklearn.linear_model import LogisticRegression
from analysis.deployed_guarantee import load

DATASETS = ['Heart', 'Credit', 'COMPAS', 'Communities']


def main():
    print('%-12s %7s %4s  %-22s %s' % ('dataset', 'n', 'd', 'SD of unit-norm score', 'by group'))
    for ds in DATASETS:
        out = load(ds)
        X = np.asarray(out[0], float)
        y = np.asarray(out[1]).ravel()
        g = np.asarray(out[2]).ravel()
        w = LogisticRegression(max_iter=5000).fit(X, y).coef_.ravel()
        s = X @ (w / np.linalg.norm(w))
        by_group = ', '.join('%.3f' % s[g == k].std() for k in np.unique(g))
        print('%-12s %7d %4d  %-22.3f %s' % (ds, X.shape[0], X.shape[1], s.std(), by_group))
        for tau in (1, 6):
            print('%-12s budget tau = %d is %.1f standard deviations of the score' % ('', tau, tau / s.std()))


if __name__ == '__main__':
    main()
