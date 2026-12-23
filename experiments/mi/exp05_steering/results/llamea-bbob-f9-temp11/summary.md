# LLaMEA campaign `llamea-bbob-f9-temp11`

1 arms, 10 runs, 1000 algorithms. Means over runs with 95% bootstrap CIs.

## Arms

| arm | runs | best_aocc | failed | div_codebleu | div_ast | div_concepts | div_final_codebleu | family_entropy | n_families | exploration_pct | exploration_pct_final | intensification | intensification_final |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| temp11 | 10 | 0.338 (0.329 to 0.347) | 0.188 (0.158 to 0.214) | 0.605 (0.597 to 0.613) | 0.748 (0.728 to 0.766) | 0.618 (0.575 to 0.665) | 0.385 (0.307 to 0.461) | 4.046 (3.668 to 4.431) | 34.500 (29.500 to 39.500) | 35.106 (28.355 to 41.153) | 8.835 (2.917 to 16.230) | 0.388 (0.317 to 0.463) | 0.591 (0.447 to 0.736) |

## Operators (children pooled over runs, CIs over runs)

| arm | operator | n | failed | aocc | improved | novelty_codebleu | novelty_concepts | step_codebleu |
|---|---|---|---|---|---|---|---|---|
| temp11 | new | 331 | 0.263 (0.213 to 0.307) | 0.146 (0.133 to 0.161) | 0.151 (0.132 to 0.176) | 0.436 (0.408 to 0.475) | 0.208 (0.171 to 0.268) | 0.460 (0.430 to 0.502) |
| temp11 | refine | 293 | 0.171 (0.130 to 0.208) | 0.204 (0.182 to 0.224) | 0.218 (0.161 to 0.287) | 0.324 (0.314 to 0.336) | 0.102 (0.074 to 0.129) | 0.342 (0.331 to 0.358) |
| temp11 | simplify | 336 | 0.122 (0.076 to 0.183) | 0.215 (0.194 to 0.236) | 0.205 (0.163 to 0.249) | 0.251 (0.225 to 0.274) | 0.061 (0.047 to 0.074) | 0.272 (0.243 to 0.298) |
