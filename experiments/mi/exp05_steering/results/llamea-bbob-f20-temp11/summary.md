# LLaMEA campaign `llamea-bbob-f20-temp11`

1 arms, 10 runs, 1000 algorithms. Means over runs with 95% bootstrap CIs.

## Arms

| arm | runs | best_aocc | failed | div_codebleu | div_ast | div_concepts | div_final_codebleu | family_entropy | n_families | exploration_pct | exploration_pct_final | intensification | intensification_final |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| temp11 | 10 | 0.255 (0.249 to 0.261) | 0.210 (0.184 to 0.238) | 0.599 (0.582 to 0.617) | 0.732 (0.712 to 0.753) | 0.607 (0.555 to 0.667) | 0.328 (0.259 to 0.397) | 4.157 (3.815 to 4.400) | 35.100 (31.300 to 38.300) | 35.503 (26.837 to 43.696) | 18.600 (6.314 to 34.117) | 0.380 (0.283 to 0.484) | 0.711 (0.570 to 0.848) |

## Operators (children pooled over runs, CIs over runs)

| arm | operator | n | failed | aocc | improved | novelty_codebleu | novelty_concepts | step_codebleu |
|---|---|---|---|---|---|---|---|---|
| temp11 | new | 343 | 0.327 (0.270 to 0.380) | 0.091 (0.075 to 0.109) | 0.131 (0.094 to 0.163) | 0.427 (0.397 to 0.455) | 0.214 (0.187 to 0.248) | 0.457 (0.428 to 0.488) |
| temp11 | refine | 299 | 0.187 (0.141 to 0.252) | 0.130 (0.104 to 0.160) | 0.214 (0.152 to 0.277) | 0.309 (0.293 to 0.336) | 0.095 (0.074 to 0.115) | 0.327 (0.308 to 0.361) |
| temp11 | simplify | 318 | 0.101 (0.076 to 0.121) | 0.159 (0.142 to 0.180) | 0.198 (0.161 to 0.251) | 0.223 (0.198 to 0.238) | 0.050 (0.037 to 0.060) | 0.246 (0.217 to 0.267) |
