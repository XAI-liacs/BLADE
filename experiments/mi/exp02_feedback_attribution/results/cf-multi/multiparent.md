# Ranked multi-parent counterfactuals (review follow-up)

36 parent sets x 4 replicates; 576 children. Variant means:

```
                  tilt  sim_1  sim_4  follows_best  follows_worst  failed  score  beats_best  identical
variant                                                                                                
no_scores        0.283  0.747  0.464         0.451          0.069   0.153  0.394       0.125      0.014
reversed_labels  0.267  0.738  0.471         0.438          0.111   0.174  0.373       0.125      0.042
reversed_ranked  0.170  0.681  0.511         0.444          0.160   0.188  0.350       0.090      0.000
true_ranked      0.321  0.780  0.459         0.549          0.083   0.097  0.397       0.118      1.000
```

Effects against `true_ranked` (paired by set and replicate; CI over sets):

```
        variant        metric  n_pairs  n_sets    ref    diff    lo95    hi95
      no_scores          tilt      144      36 0.3211 -0.0381 -0.0569 -0.0204
      no_scores         sim_1      144      36 0.7802 -0.0333 -0.0507 -0.0171
      no_scores         sim_4      144      36 0.4591  0.0049 -0.0057  0.0165
      no_scores  follows_best      144      36 0.5486 -0.0972 -0.1667 -0.0417
      no_scores follows_worst      144      36 0.0833 -0.0139 -0.0625  0.0208
      no_scores        failed      144      36 0.0972  0.0556 -0.0208  0.1389
      no_scores         score      112      36 0.3975 -0.0102 -0.0280  0.0081
      no_scores    beats_best      144      36 0.1181  0.0069 -0.0417  0.0556
reversed_labels          tilt      144      36 0.3211 -0.0540 -0.0868 -0.0245
reversed_labels         sim_1      144      36 0.7802 -0.0422 -0.0671 -0.0211
reversed_labels         sim_4      144      36 0.4591  0.0118 -0.0020  0.0271
reversed_labels  follows_best      144      36 0.5486 -0.1111 -0.1806 -0.0486
reversed_labels follows_worst      144      36 0.0833  0.0278 -0.0139  0.0764
reversed_labels        failed      144      36 0.0972  0.0764  0.0000  0.1528
reversed_labels         score      109      36 0.3975 -0.0253 -0.0473 -0.0044
reversed_labels    beats_best      144      36 0.1181  0.0069 -0.0486  0.0625
reversed_ranked          tilt      144      36 0.3211 -0.1510 -0.1952 -0.1066
reversed_ranked         sim_1      144      36 0.7802 -0.0990 -0.1323 -0.0684
reversed_ranked         sim_4      144      36 0.4591  0.0520  0.0247  0.0798
reversed_ranked  follows_best      144      36 0.5486 -0.1042 -0.2222  0.0208
reversed_ranked follows_worst      144      36 0.0833  0.0764 -0.0139  0.1736
reversed_ranked        failed      144      36 0.0972  0.0903  0.0000  0.1806
reversed_ranked         score      107      34 0.3975 -0.0530 -0.0857 -0.0256
reversed_ranked    beats_best      144      36 0.1181 -0.0278 -0.1042  0.0347
```
