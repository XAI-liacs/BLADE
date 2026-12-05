# Pre-screen in the loop on Bragg

* runs: 12 seeds paired
* best true fitness: shadow 0.709, screened 0.693; diff -0.016 [95% CI -0.113, +0.089], screened wins 5/12, Wilcoxon p = 0.569
* shadow: failure rate 0.256, probe AUROC 0.809, flagged 0.166, precision 0.568, failures caught 0.368
* screened: evaluations skipped 0.166; evaluation time of flagged children 0.237 of the total (time saved if not evaluated)
* median evaluation time: failing 5.4 s, working 7.1 s
