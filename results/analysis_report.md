# Benchmark Analysis Report

- **Records analyzed:** 14184
- **Overall accuracy:** 90.9%

---

## 1. Descriptive statistics

### Accuracy by rung

| rung | accuracy | correct | total |
|---|---|---|---|
| 1.0 | 88.6% | 4212 | 4752 |
| 2.0 | 94.1% | 4402 | 4680 |
| 3.0 | 90.2% | 4285 | 4752 |

### Accuracy by structure

| structure | accuracy | correct | total |
|---|---|---|---|
| chain | 96.9% | 2092 | 2160 |
| collider | 84.6% | 1828 | 2160 |
| confounder | 90.8% | 1177 | 1296 |
| diamond | 95.3% | 1235 | 1296 |
| fork | 94.7% | 2046 | 2160 |
| front_door | 89.7% | 1162 | 1296 |
| instrumental_variable | 83.6% | 1084 | 1296 |
| m_bias | 84.6% | 1096 | 1296 |
| mediator | 96.3% | 1179 | 1224 |

### Accuracy by size_class

| size_class | accuracy | correct | total |
|---|---|---|---|
| medium | 88.3% | 4577 | 5184 |
| small | 92.5% | 8322 | 9000 |

### Accuracy by naming_style

| naming_style | accuracy | correct | total |
|---|---|---|---|
| grounded | 90.9% | 6446 | 7092 |
| nonsense | 91.0% | 6453 | 7092 |

### Accuracy by direction

| direction | accuracy | correct | total |
|---|---|---|---|
| inverted | 92.7% | 6571 | 7092 |
| normal | 89.2% | 6328 | 7092 |

### Accuracy by inversion_type

| inversion_type | accuracy | correct | total |
|---|---|---|---|
| edge_deletion | 91.6% | 3562 | 3888 |
| edge_reversal | 91.5% | 3556 | 3888 |
| sign_flip_all | 88.9% | 3393 | 3816 |
| topology_swap_chain | 90.6% | 783 | 864 |
| topology_swap_collider | 93.1% | 804 | 864 |
| topology_swap_fork | 92.7% | 801 | 864 |

### Accuracy by domain

| domain | accuracy | correct | total |
|---|---|---|---|
| behavioral | 86.5% | 1370 | 1584 |
| clinical | 93.1% | 5562 | 5976 |
| economic | 90.4% | 2865 | 3168 |
| educational | 86.1% | 372 | 432 |
| environmental | 89.3% | 2314 | 2592 |
| everyday | 96.3% | 416 | 432 |

### Accuracy by prior_strength

| prior_strength | accuracy | correct | total |
|---|---|---|---|
| high | 93.6% | 6155 | 6576 |
| low | 86.8% | 1500 | 1728 |
| medium | 89.2% | 5244 | 5880 |

## 2. Marginal accuracy with 95% bootstrap CIs

### direction × naming_style (the prior-interference cells)

| direction | naming_style | n | accuracy | 95% CI |
|---|---|---|---|---|
| inverted | grounded | 3546 | 92.0% | [91.2%, 92.8%] |
| inverted | nonsense | 3546 | 93.3% | [92.4%, 94.0%] |
| normal | grounded | 3546 | 89.7% | [88.7%, 90.8%] |
| normal | nonsense | 3546 | 88.7% | [87.7%, 89.7%] |

### direction × size_class (the scaling view)

| direction | size_class | n | accuracy | 95% CI |
|---|---|---|---|---|
| inverted | medium | 2592 | 91.7% | [90.6%, 92.7%] |
| inverted | small | 4500 | 93.2% | [92.5%, 93.9%] |
| normal | medium | 2592 | 84.8% | [83.4%, 86.1%] |
| normal | small | 4500 | 91.8% | [90.9%, 92.6%] |

## 3. Regression: decomposition of effects

Records are clustered by grounding (many rows per grounding). All standard errors below are **cluster-robust** (clustered by grounding) to avoid pseudoreplication. A Bayesian random-intercept mixed model is reported as a companion where it converged.

### Model A: motif-level (`direction × naming_style`, `direction × rung`)

Reference: direction=normal, naming_style=nonsense, structure=chain, rung=1. The `direction[inverted] × naming_style[grounded]` term is the headline prior-interference estimate.

| term | coef | std err | p | 95% CI | odds ratio |
|---|---|---|---|---|---|
| `Intercept` | 2.310 | 596075.796 | 1 | [-1168284.783, 1168289.402] | 10.07 |
| `C(direction, Treatment(reference='normal'))[T.inverted]` | 0.785 | 0.409 | 0.0551 | [-0.017, 1.587] | 2.19 |
| `C(naming_style, Treatment(reference='nonsense'))[T.grounded]` | 0.123 | 0.080 | 0.123 | [-0.033, 0.279] | 1.13 |
| `C(structure, Treatment(reference='chain'))[T.collider]` | -1.823 | 0.165 | 2.52e-28 *** | [-2.147, -1.499] | 0.16 |
| `C(structure, Treatment(reference='chain'))[T.confounder]` | -1.568 | 0.149 | 9.41e-26 *** | [-1.861, -1.275] | 0.21 |
| `C(structure, Treatment(reference='chain'))[T.diamond]` | -0.342 | 0.162 | 0.035 * | [-0.660, -0.024] | 0.71 |
| `C(structure, Treatment(reference='chain'))[T.fork]` | -0.528 | 0.132 | 6.26e-05 *** | [-0.787, -0.269] | 0.59 |
| `C(structure, Treatment(reference='chain'))[T.front_door]` | -1.733 | 0.135 | 1.82e-37 *** | [-1.998, -1.467] | 0.18 |
| `C(structure, Treatment(reference='chain'))[T.instrumental_variable]` | -1.934 | 0.159 | 6.84e-34 *** | [-2.247, -1.622] | 0.14 |
| `C(structure, Treatment(reference='chain'))[T.m_bias]` | -1.769 | 0.164 | 4.4e-27 *** | [-2.091, -1.448] | 0.17 |
| `C(structure, Treatment(reference='chain'))[T.mediator]` | -0.562 | 0.143 | 8.49e-05 *** | [-0.842, -0.282] | 0.57 |
| `C(rung_str, Treatment(reference='1'))[T.2]` | 0.796 | 183695.887 | 1 | [-360036.527, 360038.118] | 2.22 |
| `C(rung_str, Treatment(reference='1'))[T.3]` | 0.446 | 0.248 | 0.0717 | [-0.039, 0.931] | 1.56 |
| `C(gt_category)[T.increases]` | 0.832 | 0.435 | 0.056 | [-0.021, 1.685] | 2.30 |
| `C(gt_category)[T.no]` | -0.220 | 625328.302 | 1 | [-1225621.170, 1225620.731] | 0.80 |
| `C(gt_category)[T.no_effect]` | 3.510 | 0.407 | 6.68e-18 *** | [2.712, 4.308] | 33.43 |
| `C(gt_category)[T.yes]` | 1.734 | 498115.411 | 1 | [-976286.532, 976290.000] | 5.66 |
| `C(direction, Treatment(reference='normal'))[T.inverted]:C(naming_style, Treatment(reference='nonsense'))[T.grounded]` | -0.324 | 0.113 | 0.00406 ** | [-0.545, -0.103] | 0.72 |
| `C(direction, Treatment(reference='normal'))[T.inverted]:C(rung_str, Treatment(reference='1'))[T.2]` | -0.698 | 0.379 | 0.0659 | [-1.442, 0.046] | 0.50 |
| `C(direction, Treatment(reference='normal'))[T.inverted]:C(rung_str, Treatment(reference='1'))[T.3]` | -0.253 | 0.354 | 0.475 | [-0.946, 0.440] | 0.78 |

*Significance: \* p<.05, \*\* p<.01, \*\*\* p<.001. Standard errors are cluster-robust, clustered by grounding.*

### Model B: size-level (`direction × size_class`, the scaling test)

Reference: size_class=small. The `direction[inverted] × size_class[medium/large]` terms test whether prior interference grows with DAG size.

| term | coef | std err | p | 95% CI | odds ratio |
|---|---|---|---|---|---|
| `Intercept` | 1.623 | nan | nan | [nan, nan] | 5.07 |
| `C(direction, Treatment(reference='normal'))[T.inverted]` | 0.254 | 0.432 | 0.556 | [-0.592, 1.101] | 1.29 |
| `C(naming_style, Treatment(reference='nonsense'))[T.grounded]` | 0.117 | 0.076 | 0.122 | [-0.031, 0.265] | 1.12 |
| `C(size_class, Treatment(reference='small'))[T.medium]` | -0.734 | 0.455 | 0.107 | [-1.625, 0.158] | 0.48 |
| `C(rung_str, Treatment(reference='1'))[T.2]` | 0.384 | 109357297.508 | 1 | [-214336364.179, 214336364.947] | 1.47 |
| `C(rung_str, Treatment(reference='1'))[T.3]` | 0.302 | 0.230 | 0.19 | [-0.149, 0.753] | 1.35 |
| `C(gt_category)[T.increases]` | 0.270 | 0.400 | 0.5 | [-0.515, 1.055] | 1.31 |
| `C(gt_category)[T.no]` | -0.305 | 63858012.350 | 1 | [-125159404.636, 125159404.025] | 0.74 |
| `C(gt_category)[T.no_effect]` | 3.382 | 0.412 | 2.38e-16 *** | [2.574, 4.190] | 29.42 |
| `C(gt_category)[T.yes]` | 1.546 | nan | nan | [nan, nan] | 4.69 |
| `C(direction, Treatment(reference='normal'))[T.inverted]:C(naming_style, Treatment(reference='nonsense'))[T.grounded]` | -0.309 | 0.107 | 0.004 ** | [-0.519, -0.098] | 0.73 |
| `C(direction, Treatment(reference='normal'))[T.inverted]:C(size_class, Treatment(reference='small'))[T.medium]` | 0.602 | 0.474 | 0.204 | [-0.327, 1.531] | 1.83 |

*Significance: \* p<.05, \*\* p<.01, \*\*\* p<.001. Standard errors are cluster-robust, clustered by grounding.*

### Companion: Bayesian random-intercept mixed model (Model A)

Random intercept for grounding; fixed-effect posteriors (mean, SD, 95% credible interval):

| term | post. mean | post. SD | 95% CrI | odds ratio |
|---|---|---|---|---|
| `Intercept` | 2.292 | 0.031 | [2.230, 2.354] | 9.89 |
| `C(direction, Treatment(reference='normal'))[T.inverted]` | 0.791 | 0.048 | [0.696, 0.886] | 2.21 |
| `C(naming_style, Treatment(reference='nonsense'))[T.grounded]` | 0.125 | 0.044 | [0.039, 0.212] | 1.13 |
| `C(structure, Treatment(reference='chain'))[T.collider]` | -1.783 | 0.064 | [-1.909, -1.657] | 0.17 |
| `C(structure, Treatment(reference='chain'))[T.confounder]` | -1.524 | 0.100 | [-1.720, -1.327] | 0.22 |
| `C(structure, Treatment(reference='chain'))[T.diamond]` | -0.280 | 0.134 | [-0.544, -0.017] | 0.76 |
| `C(structure, Treatment(reference='chain'))[T.fork]` | -0.473 | 0.099 | [-0.667, -0.278] | 0.62 |
| `C(structure, Treatment(reference='chain'))[T.front_door]` | -1.692 | 0.096 | [-1.880, -1.503] | 0.18 |
| `C(structure, Treatment(reference='chain'))[T.instrumental_variable]` | -1.894 | 0.081 | [-2.054, -1.735] | 0.15 |
| `C(structure, Treatment(reference='chain'))[T.m_bias]` | -1.727 | 0.082 | [-1.888, -1.565] | 0.18 |
| `C(structure, Treatment(reference='chain'))[T.mediator]` | -0.496 | 0.156 | [-0.801, -0.190] | 0.61 |
| `C(rung_str, Treatment(reference='1'))[T.2]` | 0.788 | 0.066 | [0.659, 0.917] | 2.20 |
| `C(rung_str, Treatment(reference='1'))[T.3]` | 0.449 | 0.052 | [0.347, 0.551] | 1.57 |
| `C(gt_category)[T.increases]` | 0.845 | 0.300 | [0.258, 1.432] | 2.33 |
| `C(gt_category)[T.no]` | -0.237 | 0.042 | [-0.318, -0.155] | 0.79 |
| `C(gt_category)[T.no_effect]` | 3.657 | 0.290 | [3.089, 4.226] | 38.75 |
| `C(gt_category)[T.yes]` | 1.741 | 0.071 | [1.602, 1.879] | 5.70 |
| `C(direction, Treatment(reference='normal'))[T.inverted]:C(naming_style, Treatment(reference='nonsense'))[T.grounded]` | -0.326 | 0.066 | [-0.456, -0.196] | 0.72 |
| `C(direction, Treatment(reference='normal'))[T.inverted]:C(rung_str, Treatment(reference='1'))[T.2]` | -0.690 | 0.100 | [-0.886, -0.494] | 0.50 |
| `C(direction, Treatment(reference='normal'))[T.inverted]:C(rung_str, Treatment(reference='1'))[T.3]` | -0.248 | 0.082 | [-0.408, -0.088] | 0.78 |

## 4. McNemar paired test (normal vs inverted on same scenario)

- **Paired (scenario × naming style) cells:** 1182
- **Normal-right / Inverted-wrong (b):** 102
- **Normal-wrong / Inverted-right (c):** 153
- **McNemar χ² (continuity-corrected):** 9.80
- **Exact two-sided binomial p:** 0.00169
- **Direction with advantage:** inverted

## 5. Remediation: does the prompting strategy shrink prior interference?

Prior-interference gap = acc(inverted, nonsense) − acc(inverted, grounded). Smaller = the strategy better helps the model override real-world priors. Compare each strategy to `baseline`.

| strategy | acc(inv,grounded) | acc(inv,nonsense) | prior-interference gap |
|---|---|---|---|
| explicit_dsep | 92.6% | 93.2% | 0.7 pp  (Δ vs baseline -1.0 pp) |
| graph_extraction | 92.2% | 93.5% | 1.3 pp  (Δ vs baseline -0.4 pp) |
| baseline | 91.4% | 93.1% | 1.7 pp |
