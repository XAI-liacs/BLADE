# LLaMEA campaign `llamea-fixed`

1 arms, 24 runs, 4800 algorithms. Means over runs with 95% bootstrap CIs.

## Arms

| arm | runs | best_aocc | failed | div_codebleu | div_ast | div_concepts | div_final_codebleu | family_entropy | n_families | exploration_pct | exploration_pct_final | intensification | intensification_final |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fixed025 | 24 | 0.729 (0.692 to 0.761) | 0.159 (0.139 to 0.182) | 0.490 (0.469 to 0.512) | 0.641 (0.608 to 0.673) | 0.425 (0.396 to 0.455) | 0.218 (0.186 to 0.252) | 3.863 (3.616 to 4.102) | 44.250 (40.457 to 48.083) | 25.522 (22.234 to 29.305) | 9.510 (7.326 to 12.172) | 0.664 (0.623 to 0.700) | 0.881 (0.859 to 0.901) |

## Operators (children pooled over runs, CIs over runs)

| arm | operator | n | failed | aocc | improved | novelty_codebleu | novelty_concepts | step_codebleu |
|---|---|---|---|---|---|---|---|---|
| fixed025 | new | 1505 | 0.229 (0.200 to 0.266) | 0.351 (0.319 to 0.382) | 0.130 (0.109 to 0.144) | 0.269 (0.247 to 0.295) | 0.115 (0.101 to 0.131) | 0.307 (0.283 to 0.336) |
| fixed025 | refine | 1614 | 0.184 (0.156 to 0.212) | 0.394 (0.357 to 0.430) | 0.134 (0.111 to 0.157) | 0.238 (0.227 to 0.249) | 0.055 (0.047 to 0.064) | 0.276 (0.267 to 0.285) |
| fixed025 | simplify | 1585 | 0.062 (0.050 to 0.077) | 0.506 (0.466 to 0.543) | 0.186 (0.172 to 0.205) | 0.106 (0.096 to 0.118) | 0.014 (0.010 to 0.018) | 0.143 (0.128 to 0.156) |

## Per lever

| steer | n | failed | aocc | novelty_codebleu | novelty_concepts |
|---|---|---|---|---|---|
| b_exploration_pct_resid@L27 | 4704 | 0.157 | 0.418 | 0.204 | 0.060 |
