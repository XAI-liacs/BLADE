# Bragg (problem bragg2), stage B

60 runs (5 configurations x seeds 410-421) x 100 algorithms.

## Tests: best AOCC @100 vs control (two-sided paired t, Holm over four)

```
       a       b metric  n    diff    lo95    hi95  wins       t      p role  p_holm
adaptive control   best 12 -0.0941 -0.1857 -0.0000     5 -1.8998 0.0840 test  0.2519
 explore control   best 12 -0.0624 -0.1174 -0.0073     3 -2.0972 0.0599 test  0.2396
 exploit control   best 12 -0.0744 -0.1825  0.0110     5 -1.4380 0.1783 test  0.3565
fixed025 control   best 12 -0.0349 -0.1300  0.0643     5 -0.6777 0.5120 test  0.5120
```

## Arm means

```
           best    auc  fail_init  fail_later  stack  n_families
arm                                                             
control   0.765  0.630      0.583       0.277    1.0      32.417
adaptive  0.671  0.555      0.646       0.300    1.0      30.167
explore   0.702  0.593      0.438       0.315    1.0      30.000
exploit   0.690  0.580      0.625       0.418    1.0      25.000
fixed025  0.730  0.621      0.458       0.235    1.0      27.417
```

## Descriptive: area under the best-so-far curve vs control

```
       a       b metric  n    diff    lo95   hi95  wins       t      p        role  p_holm
adaptive control    auc 12 -0.0751 -0.1628 0.0184     4 -1.5586 0.1474 descriptive     NaN
 explore control    auc 12 -0.0366 -0.1314 0.0623     5 -0.7052 0.4954 descriptive     NaN
 exploit control    auc 12 -0.0496 -0.1745 0.0647     6 -0.7763 0.4539 descriptive     NaN
fixed025 control    auc 12 -0.0092 -0.1318 0.1140     8 -0.1418 0.8898 descriptive     NaN
```

Initial population size per run: [np.int64(4)].

