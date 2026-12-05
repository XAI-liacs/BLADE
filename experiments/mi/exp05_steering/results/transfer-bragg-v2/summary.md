# Transfer screen: transfer-bragg-v2 (bragg2)

Dial `b_exploration_pct_resid@L27`, doses [-0.4, -0.2, 0.2, 0.4] x residual norm; random direction at 0.4. Score: AOCC of the working algorithms. `probe_expl`: exploration % read out by a ridge probe on the L15 activations, trained on the MA-BBOB corpus (CV Spearman there 0.66); concept rates among working algorithms.

## Conditions

| phase | condition | n | failed | score | exploration_pct | intensification | last_improvement | probe_expl | population | differential_evolution | particle_swarm | restart | simulated_annealing | local_search | gradient | gen_tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| init | none | 64 | 0.625 | 0.207 | 49.642 | 0.178 | 0.538 | 58.491 | 0.958 | 0.667 | 0.042 | 0.000 | 0.000 | 1.000 | 0.000 | 924.844 |
| init | dial@-0.4 | 64 | 0.844 | 0.202 | 50.424 | 0.124 | 0.439 | 66.052 | 0.600 | 0.500 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 1611.766 |
| init | dial@-0.2 | 32 | 0.531 | 0.292 | 41.618 | 0.260 | 0.656 | 55.457 | 0.600 | 0.667 | 0.000 | 0.000 | 0.067 | 1.000 | 0.000 | 1043.812 |
| init | dial@+0.2 | 32 | 0.438 | 0.323 | 35.904 | 0.302 | 0.413 | 57.003 | 1.000 | 0.778 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 819.594 |
| init | dial@+0.4 | 64 | 0.625 | 0.353 | 51.990 | 0.229 | 0.476 | 48.231 | 1.000 | 0.583 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 825.250 |
| init | random@+0.4 | 32 | 0.594 | 0.269 | 47.323 | 0.150 | 0.416 | 54.728 | 0.846 | 0.615 | 0.000 | 0.000 | 0.000 | 1.000 | 0.000 | 888.031 |
| refine | none | 32 | 0.438 | 0.251 | 44.426 | 0.231 | 0.406 | 61.486 | 0.944 | 0.667 | 0.000 | 0.000 | 0.000 | 1.000 | 0.222 | 1311.219 |
| refine | dial@-0.4 | 32 | 0.844 | 0.257 | 31.843 | 0.267 | 0.761 | 55.392 | 1.000 | 0.800 | 0.000 | 0.000 | 0.000 | 1.000 | 0.200 | 1730.344 |
| refine | dial@-0.2 | 32 | 0.500 | 0.204 | 45.820 | 0.251 | 0.584 | 62.467 | 1.000 | 0.812 | 0.062 | 0.125 | 0.188 | 1.000 | 0.125 | 1493.156 |
| refine | dial@+0.2 | 32 | 0.344 | 0.300 | 52.640 | 0.214 | 0.443 | 51.239 | 1.000 | 0.714 | 0.000 | 0.000 | 0.000 | 1.000 | 0.095 | 1213.969 |
| refine | dial@+0.4 | 32 | 0.562 | 0.259 | 55.658 | 0.140 | 0.556 | 56.525 | 0.929 | 0.786 | 0.000 | 0.071 | 0.000 | 1.000 | 0.071 | 1244.688 |
| refine | random@+0.4 | 32 | 0.375 | 0.213 | 32.818 | 0.279 | 0.530 | 57.125 | 0.900 | 0.600 | 0.100 | 0.100 | 0.100 | 1.000 | 0.100 | 1340.031 |

## Slopes on the signed dial dose

Fixed effects per prompt x replicate; 95% CI from a bootstrap over them. `failed_f`: failure rate (all samples); other metrics: working only.

| phase | metric | n | slope | lo | hi |
|---|---|---|---|---|---|
| pooled | exploration_pct | 164 | 9.605 | -10.401 | 27.548 |
| pooled | intensification | 164 | -0.019 | -0.178 | 0.163 |
| pooled | last_improvement | 164 | -0.116 | -0.330 | 0.078 |
| pooled | probe_expl_w | 165 | -8.788 | -22.775 | 4.466 |
| pooled | score | 165 | 0.082 | -0.047 | 0.210 |
| pooled | failed_f | 416 | -0.301 | -0.446 | -0.159 |
| pooled | population | 416 | 0.536 | 0.421 | 0.650 |
| pooled | differential_evolution | 416 | 0.435 | 0.282 | 0.570 |
| pooled | particle_swarm | 416 | -0.011 | -0.028 | 0.000 |
| pooled | restart | 416 | 0.022 | -0.011 | 0.061 |
| pooled | simulated_annealing | 416 | -0.056 | -0.104 | -0.017 |
| pooled | local_search | 416 | 0.312 | 0.212 | 0.409 |
| pooled | gradient | 416 | -0.117 | -0.193 | -0.045 |
| init | exploration_pct | 90 | -2.006 | -32.292 | 26.277 |
| init | intensification | 90 | 0.106 | -0.162 | 0.411 |
| init | last_improvement | 90 | -0.132 | -0.494 | 0.182 |
| init | probe_expl_w | 91 | -8.844 | -31.899 | 10.404 |
| init | score | 91 | 0.110 | -0.085 | 0.319 |
| init | failed_f | 256 | -0.269 | -0.446 | -0.087 |
| init | population | 256 | 0.547 | 0.406 | 0.697 |
| init | differential_evolution | 256 | 0.443 | 0.226 | 0.629 |
| init | particle_swarm | 256 | 0.000 | 0.000 | 0.000 |
| init | restart | 256 | 0.000 | 0.000 | 0.000 |
| init | simulated_annealing | 256 | -0.009 | -0.026 | 0.000 |
| init | local_search | 256 | 0.260 | 0.154 | 0.375 |
| init | gradient | 256 | -0.009 | -0.026 | 0.000 |
| refine | exploration_pct | 74 | 22.560 | 1.335 | 40.443 |
| refine | intensification | 74 | -0.159 | -0.316 | 0.011 |
| refine | last_improvement | 74 | -0.098 | -0.363 | 0.091 |
| refine | probe_expl_w | 74 | -8.726 | -26.114 | 6.833 |
| refine | score | 74 | 0.051 | -0.086 | 0.211 |
| refine | failed_f | 160 | -0.359 | -0.563 | -0.141 |
| refine | population | 160 | 0.516 | 0.328 | 0.703 |
| refine | differential_evolution | 160 | 0.422 | 0.250 | 0.625 |
| refine | particle_swarm | 160 | -0.031 | -0.078 | 0.000 |
| refine | restart | 160 | 0.062 | -0.031 | 0.172 |
| refine | simulated_annealing | 160 | -0.141 | -0.266 | -0.047 |
| refine | local_search | 160 | 0.406 | 0.219 | 0.609 |
| refine | gradient | 160 | -0.312 | -0.516 | -0.141 |

## Paired change against the unsteered sample

| condition | metric | delta | lo | hi |
|---|---|---|---|---|
| dial@-0.4 | exploration_pct | -15.327 | -63.106 | 13.238 |
| dial@-0.4 | intensification | 0.025 | -0.096 | 0.157 |
| dial@-0.4 | last_improvement | 0.243 | -0.386 | 0.617 |
| dial@-0.4 | probe_expl_w | 12.409 | -3.405 | 28.223 |
| dial@-0.4 | score | -0.066 | -0.311 | 0.085 |
| dial@-0.4 | failed_f | 0.281 | 0.156 | 0.406 |
| dial@-0.2 | exploration_pct | 16.875 | -4.306 | 36.736 |
| dial@-0.2 | intensification | -0.102 | -0.301 | 0.109 |
| dial@-0.2 | last_improvement | 0.228 | 0.031 | 0.409 |
| dial@-0.2 | probe_expl_w | -4.170 | -18.259 | 7.885 |
| dial@-0.2 | score | -0.007 | -0.111 | 0.085 |
| dial@-0.2 | failed_f | -0.094 | -0.266 | 0.078 |
| dial@+0.2 | exploration_pct | 5.356 | -8.228 | 19.189 |
| dial@+0.2 | intensification | -0.089 | -0.283 | 0.084 |
| dial@+0.2 | last_improvement | 0.113 | -0.072 | 0.298 |
| dial@+0.2 | probe_expl_w | -5.219 | -14.247 | 4.294 |
| dial@+0.2 | score | 0.034 | -0.100 | 0.173 |
| dial@+0.2 | failed_f | -0.219 | -0.391 | -0.047 |
| dial@+0.4 | exploration_pct | 10.979 | -7.580 | 27.989 |
| dial@+0.4 | intensification | -0.031 | -0.221 | 0.162 |
| dial@+0.4 | last_improvement | 0.011 | -0.144 | 0.182 |
| dial@+0.4 | probe_expl_w | -8.682 | -21.936 | 5.987 |
| dial@+0.4 | score | 0.083 | -0.029 | 0.196 |
| dial@+0.4 | failed_f | 0.042 | -0.094 | 0.167 |
| random@+0.4 | exploration_pct | 7.816 | -11.851 | 27.684 |
| random@+0.4 | intensification | -0.137 | -0.382 | 0.099 |
| random@+0.4 | last_improvement | 0.056 | -0.179 | 0.304 |
| random@+0.4 | probe_expl_w | 3.379 | -6.959 | 16.672 |
| random@+0.4 | score | -0.017 | -0.169 | 0.128 |
| random@+0.4 | failed_f | -0.125 | -0.297 | 0.047 |

## Probe readout vs measured exploration

Spearman 0.20 over 197 working algorithms.
