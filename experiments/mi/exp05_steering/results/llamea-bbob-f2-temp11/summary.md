# LLaMEA campaign `llamea-bbob-f2-temp11`

1 arms, 10 runs, 1000 algorithms. Means over runs with 95% bootstrap CIs.

## Arms

| arm | runs | best_aocc | failed | div_codebleu | div_ast | div_concepts | div_final_codebleu | family_entropy | n_families | exploration_pct | exploration_pct_final | intensification | intensification_final |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| temp11 | 10 | 0.567 (0.407 to 0.727) | 0.180 (0.144 to 0.220) | 0.600 (0.581 to 0.619) | 0.721 (0.693 to 0.744) | 0.633 (0.596 to 0.671) | 0.341 (0.259 to 0.421) | 4.126 (3.834 to 4.422) | 33.800 (30.300 to 37.800) | 41.636 (33.263 to 50.010) | 19.096 (9.740 to 29.771) | 0.362 (0.289 to 0.437) | 0.591 (0.430 to 0.733) |

## Operators (children pooled over runs, CIs over runs)

| arm | operator | n | failed | aocc | improved | novelty_codebleu | novelty_concepts | step_codebleu |
|---|---|---|---|---|---|---|---|---|
| temp11 | new | 314 | 0.274 (0.207 to 0.343) | 0.147 (0.125 to 0.178) | 0.140 (0.109 to 0.180) | 0.438 (0.413 to 0.464) | 0.223 (0.205 to 0.249) | 0.465 (0.436 to 0.495) |
| temp11 | refine | 332 | 0.166 (0.123 to 0.230) | 0.242 (0.175 to 0.304) | 0.274 (0.219 to 0.309) | 0.321 (0.309 to 0.338) | 0.105 (0.084 to 0.140) | 0.333 (0.320 to 0.351) |
| temp11 | simplify | 314 | 0.089 (0.049 to 0.125) | 0.275 (0.201 to 0.363) | 0.194 (0.146 to 0.242) | 0.224 (0.197 to 0.245) | 0.038 (0.024 to 0.054) | 0.239 (0.215 to 0.258) |
