# Fixed +0.25 after an unsteered start (pre-registered)

24 runs (seeds 316-339) x 200 algorithms, paired with the four arms of `llamea-confirm`.

**Primary (H3, adaptive vs fixed025, best AOCC @200, two-sided paired t): NOT REJECTED.** diff +0.011 [95% CI -0.040, +0.061], t = 0.40, p = 0.6942, adaptive wins 13/24 seeds.

**Secondary (fixed025 > control, one-sided): SUPPORTED.** diff +0.065 [+0.005, +0.126], t = 2.05, p = 0.0259, wins 15/24.

## Arm means

```
                 best100  best200  auc200  failure_rate  timeout_rate  mean_dose
arm                                                                             
control            0.585    0.664   0.568         0.142         0.011        NaN
adaptive           0.679    0.739   0.639         0.198         0.005      0.256
adaptive_prompt    0.647    0.711   0.630         0.148         0.004      0.269
temp11             0.638    0.725   0.620         0.179         0.005        NaN
fixed025           0.677    0.729   0.629         0.159         0.003        NaN
```

## Descriptive comparisons

```
       a               b  metric  n    diff    lo95   hi95  wins       t      p alternative        role
fixed025          temp11 best200 24  0.0036 -0.0421 0.0520    11  0.1474 0.8841   two-sided descriptive
fixed025 adaptive_prompt best200 24  0.0181 -0.0386 0.0766    11  0.5972 0.5562   two-sided descriptive
adaptive        fixed025 best100 24  0.0024 -0.0543 0.0633    11  0.0786 0.9380   two-sided descriptive
fixed025         control best100 24  0.0919  0.0157 0.1645    15  2.3580 0.0273   two-sided descriptive
fixed025          temp11 best100 24  0.0390 -0.0296 0.1069    15  1.0950 0.2848   two-sided descriptive
fixed025 adaptive_prompt best100 24  0.0302 -0.0493 0.1089    13  0.7335 0.4706   two-sided descriptive
adaptive        fixed025  auc200 24  0.0105 -0.0458 0.0686    11  0.3576 0.7239   two-sided descriptive
fixed025         control  auc200 24  0.0610 -0.0047 0.1258    15  1.8041 0.0843   two-sided descriptive
fixed025          temp11  auc200 24  0.0085 -0.0479 0.0635    14  0.2964 0.7696   two-sided descriptive
fixed025 adaptive_prompt  auc200 24 -0.0011 -0.0709 0.0691    12 -0.0303 0.9761   two-sided descriptive
adaptive        fixed025  auc100 24  0.0139 -0.0547 0.0826    12  0.3845 0.7041   two-sided descriptive
fixed025         control  auc100 24  0.0496 -0.0214 0.1243    14  1.3015 0.2060   two-sided descriptive
fixed025          temp11  auc100 24  0.0081 -0.0571 0.0733    13  0.2361 0.8154   two-sided descriptive
fixed025 adaptive_prompt  auc100 24 -0.0228 -0.1028 0.0555    11 -0.5498 0.5877   two-sided descriptive
```

