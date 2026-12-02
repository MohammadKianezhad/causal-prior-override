# Benchmark Results: Tables

*14,181 scored model responses · 2 models · 3 prompting strategies · 9 causal motifs · 132 groundings. Tables below use the baseline (no-intervention) condition unless noted.*

## Table 1. Overall accuracy by model

| Model | Accuracy | n |
|---|---:|---:|
| Llama-3.3 70B (standard) | 84.2% | 7,091 |
| gpt-oss 120B (reasoning) | 97.7% | 7,090 |

## Table 2. Accuracy by causal structure

Structures ordered by difficulty (standard-model accuracy, ascending).

| Causal structure | Nodes | Llama-3.3 70B | gpt-oss 120B |
|---|---:|---:|---:|
| Instrumental variable | 4 | 69.9% | 97.4% |
| M-bias | 5 | 72.7% | 96.5% |
| Collider | 3 | 73.1% | 96.1% |
| Front-door | 4 | 82.1% | 97.4% |
| Confounder | 3 | 84.0% | 97.7% |
| Fork | 3 | 90.6% | 98.9% |
| Diamond | 4 | 92.0% | 98.6% |
| Mediator | 3 | 93.6% | 99.0% |
| Chain | 3 | 95.6% | 98.2% |

## Table 3. Accuracy by Pearl rung

| Rung | Question type | Llama-3.3 70B | gpt-oss 120B |
|---|---|---:|---:|
| 1 | Association (seeing) | 77.3% | 100.0% |
| 2 | Intervention (doing) | 93.8% | 94.4% |
| 3 | Counterfactual (imagining) | 81.5% | 98.8% |

## Table 4. Prior-override on flipped-world prompts

Among incorrect answers on *flipped-world*, real-world-named, baseline prompts: the share that revert to the real-world (prior) answer.

| Model | Items | Wrong | Prior-overrides | Prior-override rate |
|---|---:|---:|---:|---:|
| Llama-3.3 70B (standard) | 591 | 89 | 34 | 38% |
| gpt-oss 120B (reasoning) | 590 | 12 | 0 | 0% |

## Table 5. Which contradiction triggers prior-override? (Llama-3.3 70B)

Failure breakdown on flipped-world, real-world-named prompts, by the *type* of contradiction applied. (Inversion types with ≥8 failures.)

| Contradiction type | Wrong | Prior-overrides | Prior-override rate |
|---|---:|---:|---:|
| Reverse arrow | 19 | 16 | 84% |
| Swap→collider | 9 | 6 | 67% |
| Delete edge | 18 | 6 | 33% |
| Flip sign | 38 | 4 | 11% |

## Table 6. Flipped-world penalty by prior strength (Llama-3.3 70B)

Accuracy on real-world-named prompts. The penalty (Normal − Flipped) is positive only when the real-world prior is strong.

| Prior strength | Normal world | Flipped world | Penalty (N − F) |
|---|---:|---:|---:|
| High | 90.9% | 85.8% | +5.1 pp |
| Medium | 75.9% | 85.3% | -9.4 pp |
| Low | 72.2% | 80.6% | -8.3 pp |

## Table 7. Effect of prompting strategies (remediation)

Flipped-world accuracy on real-world-named prompts, by prompting strategy. Δ vs baseline in parentheses.

| Strategy | Llama-3.3 70B | gpt-oss 120B |
|---|---:|---:|
| Baseline (none) | 84.9% | 98.0% |
| Graph extraction | 86.0% (+1.0) | 98.5% (+0.5) |
| Explicit d-separation | 86.3% (+1.4) | 99.0% (+1.0) |
