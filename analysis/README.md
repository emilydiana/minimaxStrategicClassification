# Analyses for the Management Science revision

All scripts run from the repository root. They use the repo's data loading, train/test split, and PRC code.
Set `OMP_NUM_THREADS=1` when running several in parallel (BLAS oversubscription makes them very slow).

| Script | What it answers | Output |
|---|---|---|
| `response_rounding_impact.py`, `run_rounding.sh` | How much the boundary-rounding issue in `compute_model_errors` (fixed on this branch) changes the paper's non-strategic / naive / ours comparison. `EXACT_RESPONSE=0` reproduces the old scoring. | `results/rounding_impact.jsonl` |
| `deployed_guarantee.py`, `run_all.sh`, `summarize_deployed.py` | OR AE critique 2: worst-group error of a single realized draw vs. the uniform mixture, the LP-sparsified mixture (support <= G+1), and the best single iterate. | `results/deployed_*.jsonl` (exact scoring), `results/repo_response/` (partial, old scoring) |
| `oracle_gap.py`, `run_oracle.sh` | OR AE critique 3: how far Robust PRC is from a stronger oracle (direction search with exact threshold sweep) at the same group weights, and what that does to Algorithm 1. | `results/oracle_gap.jsonl` |
| `score_rules_exact.py`, `test_score_rules_exact.py` | OR AE critiques 1 and 3, SaTML reviewer C: exact results with no heuristic oracle, for cutoffs on a menu of fixed scores (Theorem "Oracle-Free Learning of Score-Based Rules" in the MS draft). Computes the exact optimal lottery (LP), the exact best single rule, the minimax algorithm with the exact oracle, and the naive baseline in the same class; for the single-score class also the Section 5 bound (modulus form) and a simulation of the bunching estimator of the budgets. `test_score_rules_exact.py` is a brute-force self-test on random instances. | `results/score_rules/*.jsonl` (8 splits, tau = 0..6, T = 1000) |
| `robust_prc_train_test.py` | Training and test error of the minimax algorithm with the Robust PRC heuristic on the same splits, so that the heuristic can be compared with the exact optimum over the score menu (a subset of the linear classifiers, hence a certified bound on the heuristic's optimization gap). | `results/score_rules/heuristic/*.jsonl` (8 splits, tau = 1..6, T = 1000) |
| `summarize_score_rules.py` | Prints the LaTeX rows of the exact-benchmark table and every number quoted in the "Exact Benchmarks" subsection, and draws its figure. | stdout, figure PNG |

Settings: Robust PRC with shift grid step 0.1 on [0, max_g tau_g], test_size 0.3, eta_t = t^(-1/2).
`deployed_guarantee.py` uses T = 3000 and 3 seeds; the other two use T = 1000 / 500 and one seed, so treat them as indicative.

Exact benchmarks, to reproduce (about 3 minutes for the exact runs and 25 CPU-minutes for the heuristic runs):

```
export OMP_NUM_THREADS=1
python analysis/test_score_rules_exact.py
python analysis/score_rules_exact.py Heart 0.5,1 0,1,2,3,4,5,6 8 analysis/results/score_rules/Heart_0.5,1.jsonl 1000
python analysis/robust_prc_train_test.py Heart 0.5,1 1,2,3,4,5,6 8 1000 analysis/results/score_rules/heuristic/Heart_0.5,1.jsonl
python analysis/summarize_score_rules.py analysis/results/score_rules figure.png
```

Profiles run: Heart (1,1), (1,0), (1,0.5), (0.5,1); Credit (1,1,1,1), (1,1,0,0), (1,0.5,0,0), (1,1,0.1,0.1);
COMPAS (1,1,1,1), (0,1,0.75,0), (0.25,1,1,0.25), (1,1,0,0); Communities (1,1,1,1). Both scripts append to the output
file, so delete it before rerunning a profile. In these scripts "Algorithm 1" means the minimax algorithm for
objective I, which is Algorithm 2 in the Management Science draft.
