# Regex concept labels vs an LLM judge (review follow-up)

240 algorithms of `llamea-confirm` (balanced over configurations), judge `Qwen/Qwen3-14B` (greedy).

```
               concept   n  judge  regex  agreement  kappa  precision  recall
            population 240  0.704  0.708      0.954  0.890      0.965   0.970
differential_evolution 240  0.379  0.392      0.979  0.956      0.957   0.989
             crossover 240  0.396  0.362      0.942  0.876      0.966   0.884
        particle_swarm 240  0.046  0.146      0.900  0.439      0.314   1.000
            covariance 240  0.138  0.112      0.975  0.886      1.000   0.818
  step_size_adaptation 240  0.612  0.454      0.783  0.575      0.936   0.694
               restart 240  0.121  0.125      0.954  0.787      0.800   0.828
   simulated_annealing 240  0.021  0.033      0.988  0.763      0.625   1.000
          local_search 240  0.467  0.083      0.608  0.171      0.950   0.170
              gradient 240  0.600  0.496      0.896  0.792      1.000   0.826
           levy_flight 240  0.000  0.000      1.000    NaN        NaN     NaN
               elitism 240  0.950  0.192      0.242  0.025      1.000   0.202
               archive 240  0.021  0.008      0.979  0.277      0.500   0.200
            opposition 240  0.000  0.000      1.000    NaN        NaN     NaN
             surrogate 240  0.033  0.033      1.000  1.000      1.000   1.000
     quasi_random_init 240  0.000  0.000      1.000    NaN        NaN     NaN
  tournament_selection 240  0.012  0.012      1.000  1.000      1.000   1.000
   adaptive_parameters 240  0.667  0.196      0.496  0.162      0.915   0.269
```

Mean kappa 0.64 (median 0.79); overall label agreement 0.872.

Simulated annealing over all 19200 algorithms of the campaign: regex 0.021, of which only through `\btemp\b` 0.000 (7 algorithms).

Distinct concept sets per configuration in the sample (judge vs regex):

```
                 judge  regex
arm                          
adaptive            42     45
adaptive_prompt     31     40
control             37     32
temp11              40     44
```
