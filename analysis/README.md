# Analyses for the journal revision

All scripts run from the repository root. They use the repo's data loading, train/test split, and PRC code.
Set `OMP_NUM_THREADS=1` when running several in parallel (BLAS oversubscription makes them very slow).

| Script | What it answers | Output |
|---|---|---|
| `response_rounding_impact.py`, `run_rounding.sh` | How much the boundary-rounding issue in `compute_model_errors` (fixed on this branch) changes the paper's non-strategic / naive / ours comparison. `EXACT_RESPONSE=0` reproduces the old scoring. | `results/rounding_impact.jsonl` |
| `deployed_guarantee.py`, `run_all.sh`, `summarize_deployed.py` | Deployed classifier: worst-group error of a single realized draw vs. the uniform mixture, the LP-sparsified mixture (support <= G+1), and the best single iterate. | `results/deployed_*.jsonl` (exact scoring), `results/repo_response/` (partial, old scoring) |
| `oracle_gap.py`, `run_oracle.sh` | Oracle quality: how far Robust PRC is from a stronger oracle (direction search with exact threshold sweep) at the same group weights, and what that does to Algorithm 1. | `results/oracle_gap.jsonl` |
| `score_rules_exact.py`, `test_score_rules_exact.py` | Exact results with no heuristic oracle, for cutoffs on a menu of fixed scores (Theorem "Oracle-Free Learning of Score-Based Rules" in the journal draft). Computes the exact optimal lottery (LP), the exact best single rule, the minimax algorithm with the exact oracle, and the naive baseline in the same class; for the single-score class also the Section 5 bound (modulus form) and a simulation of the bunching estimator of the budgets. `test_score_rules_exact.py` is a brute-force self-test on random instances. | `results/score_rules/*.jsonl` (8 splits, tau = 0..6, T = 1000) |
| `robust_prc_train_test.py` | Training and test error of the minimax algorithm with the Robust PRC heuristic on the same splits, so that the heuristic can be compared with the exact optimum over the score menu (a subset of the linear classifiers, hence a certified bound on the heuristic's optimization gap). | `results/score_rules/heuristic/*.jsonl` (8 splits, tau = 1..6, T = 1000) |
| `summarize_score_rules.py` | Prints the LaTeX rows of the exact-benchmark table and every number quoted in the "Exact Benchmarks" subsection, and draws its figure. With a third argument it takes the heuristic runs from the full rerun (below) instead of `results/score_rules/heuristic/`. | stdout, figure PNG |
| `full_rerun.py`, `run_full_rerun.sh` | The paper's main experiments, rerun with the corrected scoring: the non-strategic, naive strategic and strategic-aware learners on every budget profile and budget level, the accuracy-versus-fairness runs, and the capped-regulator runs with the heuristic. 8 splits, T = 3000. Jobs resume, so the launcher can be restarted. | `results/full_rerun/{base,ours,pareto,capped,tradeoff}/*.jsonl` |
| `plot_full_rerun.py` | The figures of the experiments section (same file names as in the paper), the deployment table, and the numbers quoted in the text. The accuracy-versus-fairness figure is drawn by `summarize_tradeoff.py` (below); this script still draws the earlier panels from the `pareto` stage. | figures, stdout |
| `full_rerun.py tradeoff` (stage `tradeoff` of `run_full_rerun.sh`) | Accuracy versus fairness with the constrained algorithm and the Robust PRC heuristic, with the bounds placed where they can bind: ten bounds between the minimax value and the largest group error of the unconstrained solution, plus the unconstrained solution, for the strategic-aware learner and for the two baselines (whose bounds refer to the errors without manipulation). The earlier `pareto` stage spreads 20 bounds up to 0.5; about nine in ten of them are above the largest group error of the unconstrained solution, so they never bind. | `results/full_rerun/tradeoff/*.jsonl` |
| `tradeoff_exact.py`, `test_tradeoff_exact.py` | The exact tradeoff curve over the score menu (one linear program per bound), the two baselines in the same class, and the constrained algorithm with the exact oracle compared with the linear program. With `check`, the repository's learner (`do_learning` with `relaxed=True`) is also run with the exact oracle in place of the heuristic, which tests the code path of the experiments. The self-test compares the linear program with brute force, checks the shape of the curve, and compares the error matrix with the repository's scoring. | `results/full_rerun/tradeoff_exact/*.jsonl` |
| `summarize_tradeoff.py` | Every number quoted in the accuracy-versus-fairness subsection, and its figure (exact curves and heuristic runs, training and held-out). | stdout, figure PNG |
| `capped_exact.py`, `summarize_capped.py` | The capped regulator (weights restricted to share_g / alpha) solved exactly as a linear program over the score menu, for alpha from the minimax objective to the overall error; table rows and paired comparisons. | `results/capped_exact/*.jsonl` |
| `summarize_capped_heuristic.py` | The same quantities for the capped runs of the minimax algorithm with the Robust PRC heuristic. | stdout |
| `separable_poly.py`, `test_separable_poly.py` | Exact algorithms for separable costs that are polynomial in the sample size and in the number of groups: the minimax objective by a monotone search and the constrained objective by one minimum cut. The test compares them with brute force over all classifiers and with the grid enumeration on random instances. | stdout |
| `typed_groups.py`, `test_typed_groups.py` | Exact solver for cutoff rules when the groups that set an agent's cost (cost types) differ from the protected groups, which may be any sets of cost types and may overlap. The weighted problem over protected groups is the same problem at equivalent weights on the cost types, so one sort per score solves it. The test compares with brute force on random instances. | stdout |
| `test_clique_reduction.py` | Brute-force check, on small random graphs, of the reduction from Clique that shows the best deterministic classifier under separable costs is hard to find once a protected group contains several cost types. | stdout |
| `get_law_school.py`, `law_school_exact.py` | Case study, law school admissions: cutoffs on admission indices that mix the LSAT and the GPA, budgets taken from the published score gains of repeat test takers (by race and by gender), protected groups from five race groups up to all seventeen race, gender and race-by-gender groups. Exact optimal lottery and single rule, the non-strategic rule, the uniform correction, and the minimax algorithm on the overlapping family. A second scenario scales the budgets by family income (stress test). | `results/case_studies/law_school_{retake,access}.jsonl.gz` (40 splits) |
| `get_credit_scores.py`, `credit_scores_exact.py` | Case study, credit scores: population tables of a credit score by race (174,047 individuals), cutoff rules, groups that differ in how far they can raise the score. Exact comparison for the error objective and for protected groups defined with the outcome (false negative and false positive rates by race). | `results/case_studies/credit_scores.jsonl` |
| `summarize_case_studies.py` | Table rows and every number quoted for the two case studies; with a second argument, the figure of the case studies (loss of the non-strategic rule and of the uniform correction relative to the optimal lottery as budgets grow). | stdout, figure PNG |
| `budget_scale.py` | Standard deviation of the unit-norm logistic score on the four datasets of the main experiments, to express their budgets in standard deviations of the score. | stdout |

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

Profiles run: Heart (1,1), (1,0), (1,0.5), (0.5,1); Credit (1,1,1,1), (1,1,0,0), (1,0.5,0,0), (0.25,0.5,1,1),
(1,1,0.1,0.1); COMPAS (1,1,1,1), (0,1,0.75,0), (0.25,1,1,0.25), (1,0.5,0.5,1), (1,1,0,0); Communities (1,1,1,1).
Both scripts append to the output file, so delete it before rerunning a profile. In these scripts "Algorithm 1"
means the minimax algorithm for objective I.

Full rerun, to reproduce (about 13 CPU-hours of training for the three main stages and 1.5 for the capped runs):

```
bash analysis/run_full_rerun.sh OUTDIR 4 "base ours pareto capped"
python analysis/plot_full_rerun.py OUTDIR FIGDIR all
python analysis/summarize_score_rules.py analysis/results/score_rules FIGDIR/ScoreRules_ExactBenchmark.png OUTDIR
python analysis/summarize_capped.py analysis/results/capped_exact
python analysis/summarize_capped_heuristic.py OUTDIR
python analysis/test_separable_poly.py 0 200
```

`results/full_rerun/` holds the records of the run that the paper's figures use, so the three summary commands
work with `OUTDIR = analysis/results/full_rerun` without retraining. The per-round files that `full_rerun.py ours`
writes to `OUTDIR/ours_rounds/` (about 60 MB) are not stored here, except the four that the convergence plots
need; the deployment statistics computed from them are kept in `results/full_rerun/deploy_stats.json`.
At budget 0 the three learners coincide.

Accuracy versus fairness, to reproduce (about 15 minutes for the exact curves and 3 CPU-hours for the heuristic runs):

```
python analysis/test_tradeoff_exact.py
python analysis/tradeoff_exact.py COMPAS 1,0.5,0.5,1 3 8 OUTDIR/tradeoff_exact/COMPAS_1,0.5,0.5,1_3.jsonl 3000 check
bash analysis/run_full_rerun.sh OUTDIR 4 "tradeoff"
python analysis/summarize_tradeoff.py OUTDIR FIGDIR/Tradeoff_Curves.png
```

The exact script was run for the fifteen profiles listed above at tau = 3 and for three of the earlier settings
(Heart (0.5,1) and COMPAS (0.25,1,1,0.25) at tau = 0.5, Communities at tau = 1), with `check` for the four settings
of the figure and for COMPAS (0.25,1,1,0.25) at tau = 3. It appends to its output file, so delete the file before
rerunning a setting. The `tradeoff` stage runs the four settings of the figure. `summarize_tradeoff.py` also reads
`OUTDIR/pareto/` to count how many of the earlier bounds never bind, and works with
`OUTDIR = analysis/results/full_rerun` without retraining. The code does not cap the dual variables and takes the
dual step at the bound itself; with the exact oracle their sum stays below the cap that the algorithm's statement
prescribes for 3000 rounds, so the cap would not have been active (the summary prints both numbers).

Case studies, to reproduce (about 10 minutes for each law school scenario, seconds for the rest):

```
pip install pyreadr
python analysis/test_typed_groups.py
python analysis/get_law_school.py
python analysis/law_school_exact.py OUT/law_school_retake.jsonl 40 retake
python analysis/law_school_exact.py OUT/law_school_access.jsonl 40 access
python analysis/get_credit_scores.py
python analysis/credit_scores_exact.py OUT/credit_scores.jsonl
python analysis/summarize_case_studies.py OUT FIGDIR/CaseStudies_Loss.png
python analysis/test_clique_reduction.py
python analysis/budget_scale.py
```

The two `get_*` scripts download public copies of the data into `datasets/`; the data files are not stored
here. `summarize_case_studies.py` reads `analysis/results/case_studies` by default and accepts gzipped records.
