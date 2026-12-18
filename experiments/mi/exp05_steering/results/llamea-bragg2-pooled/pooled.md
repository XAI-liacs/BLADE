# Bragg (problem bragg2), 50 seeds (amendment 3)

200 runs (control, adaptive, explore, exploit x seeds 410-459) x 100 algorithms; seeds 410-421 from llamea-bragg2, 422-459 from llamea-bragg2-ext.

## Tests: best AOCC @100 vs control (two-sided paired t, Holm over three)

```
       a       b metric  n    diff    lo95   hi95  wins       t      p role  p_holm
adaptive control   best 50  0.0324 -0.0371 0.1014    29  0.8990 0.3730 test  0.7461
 explore control   best 50  0.0463 -0.0123 0.1068    26  1.4925 0.1420 test  0.4260
 exploit control   best 50 -0.0114 -0.0837 0.0607    24 -0.3075 0.7597 test  0.7597
```

## Equivalence: TOST vs control, margin +-0.05 AOCC

```
       a       b metric  n    diff    lo90   hi90  margin  p_tost  equivalent
adaptive control   best 50  0.0324 -0.0280 0.0928    0.05  0.3138       False
 explore control   best 50  0.0463 -0.0057 0.0983    0.05  0.4525       False
 exploit control   best 50 -0.0114 -0.0736 0.0508    0.05  0.1515       False
```

## Arm means

```
           best    auc  fail_init  fail_later  stack
arm                                                 
control   0.670  0.545      0.580       0.272   0.98
adaptive  0.702  0.566      0.575       0.279   1.00
explore   0.716  0.599      0.535       0.298   0.98
exploit   0.658  0.524      0.690       0.431   0.96
```

## Descriptive: area under the best-so-far curve vs control

```
       a       b metric  n    diff    lo95   hi95  wins       t      p        role  p_holm
adaptive control    auc 50  0.0211 -0.0424 0.0843    25  0.6427 0.5234 descriptive     NaN
 explore control    auc 50  0.0541 -0.0020 0.1101    31  1.8500 0.0703 descriptive     NaN
 exploit control    auc 50 -0.0212 -0.0928 0.0524    25 -0.5640 0.5754 descriptive     NaN
```

## Descriptive: best AOCC vs control, stage-B seeds and new seeds apart

```
       a       b metric  n    diff    lo95    hi95  wins       t      p                role  p_holm
adaptive control   best 12 -0.0941 -0.1867 -0.0002     5 -1.8998 0.0840 split seeds 410-421     NaN
 explore control   best 12 -0.0624 -0.1199 -0.0073     3 -2.0972 0.0599 split seeds 410-421     NaN
 exploit control   best 12 -0.0744 -0.1823  0.0122     5 -1.4380 0.1783 split seeds 410-421     NaN

       a       b metric  n   diff    lo95   hi95  wins      t      p                role  p_holm
adaptive control   best 38 0.0724 -0.0133 0.1528    24 1.6805 0.1013 split seeds 422-459     NaN
 explore control   best 38 0.0806  0.0086 0.1571    23 2.1099 0.0417 split seeds 422-459     NaN
 exploit control   best 38 0.0085 -0.0803 0.1001    19 0.1853 0.8540 split seeds 422-459     NaN
```

