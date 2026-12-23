# Temperature 1.1 on BBOB (PREREG_bbob_temp11.md)

Best AOCC @100, paired by seed (500-509); exact sign-flip test; 95% bootstrap CI; equiv_bound = largest |diff| inside the 90% CI.

## Primary: temp11 vs control (Holm over the three functions)

```
function      a       b  n    diff    lo95   hi95  equiv_bound  wins      p  p_holm
     f20 temp11 control 10  0.0145 -0.0067 0.0468       0.0419     6 0.5098     1.0
      f2 temp11 control 10 -0.0260 -0.2633 0.2174       0.2237     5 0.8418     1.0
      f9 temp11 control 10  0.0047 -0.0069 0.0156       0.0138     6 0.4629     1.0
```

## Descriptive: temp11 vs explore, adaptive, prompt explore

```
function      a              b  n    diff    lo95   hi95  equiv_bound  wins      p
     f20 temp11        explore 10 -0.0037 -0.0094 0.0023       0.0085     3 0.2676
     f20 temp11       adaptive 10 -0.0043 -0.0132 0.0052       0.0118     4 0.3906
     f20 temp11 prompt_explore 10  0.0002 -0.0077 0.0082       0.0069     5 0.9434
      f2 temp11        explore 10  0.0301 -0.2173 0.2737       0.2382     6 0.8242
      f2 temp11       adaptive 10 -0.0312 -0.3020 0.2492       0.2618     5 0.8340
      f2 temp11 prompt_explore 10  0.2152  0.0638 0.3785       0.3476     7 0.0430
      f9 temp11        explore 10 -0.0086 -0.0234 0.0060       0.0210     4 0.3125
      f9 temp11       adaptive 10  0.0069 -0.0057 0.0179       0.0164     7 0.3125
      f9 temp11 prompt_explore 10  0.0045 -0.0082 0.0174       0.0154     5 0.5273
```

## Per-configuration means (de_share: share of working algorithms with DE)

```
           arm  best_aocc  failed  n_families  div_concepts  exploration_pct  de_share function
       control      0.240   0.161        27.4         0.546           39.463     0.198      f20
       explore      0.258   0.190        24.9         0.581           36.697     0.374      f20
       exploit      0.255   0.108        15.9         0.511           18.913     0.000      f20
      adaptive      0.259   0.231        30.3         0.583           44.185     0.256      f20
prompt_explore      0.254   0.206        12.1         0.568           46.091     0.160      f20
prompt_exploit      0.259   0.094        17.0         0.501           20.270     0.009      f20
        temp11      0.255   0.210        35.1         0.607           35.503     0.391      f20
       control      0.593   0.179        29.8         0.560           38.090     0.368       f2
       explore      0.537   0.219        25.6         0.500           49.959     0.536       f2
       exploit      0.381   0.174        20.7         0.606           29.823     0.048       f2
      adaptive      0.598   0.214        32.6         0.560           42.253     0.597       f2
prompt_explore      0.352   0.186        14.2         0.522           47.366     0.220       f2
prompt_exploit      0.359   0.143        22.2         0.569           26.039     0.076       f2
        temp11      0.567   0.180        33.8         0.633           41.636     0.299       f2
       control      0.333   0.187        31.4         0.548           36.555     0.456       f9
       explore      0.347   0.178        29.0         0.548           36.243     0.280       f9
       exploit      0.337   0.133        18.0         0.523           25.795     0.067       f9
      adaptive      0.331   0.183        27.9         0.558           33.621     0.274       f9
prompt_explore      0.333   0.204        13.5         0.512           35.858     0.202       f9
prompt_exploit      0.340   0.114        21.6         0.542           16.491     0.084       f9
        temp11      0.338   0.188        34.5         0.618           35.106     0.296       f9
```

