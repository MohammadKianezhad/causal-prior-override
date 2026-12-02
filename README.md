# Probing Causal Reasoning in LLMs Under Contradictory In-Context Evidence

Code, data and results for an oracle-graded benchmark that tests whether large language models
reason from a causal structure given in the prompt, or fall back on the causal beliefs they learned
in pre-training.

**Technical report:** [technical-report/report.pdf](technical-report/report.pdf)

## Overview

Language models learn strong causal priors from text: smoking causes cancer, rain makes the ground
wet. In many applications the model is instead handed a causal structure in context (a clinical
protocol, a knowledge-graph fragment, a hypothetical world) and should answer from that structure.
When the stipulated structure agrees with reality, a correct answer cannot tell us which of the two
the model used. The benchmark therefore stipulates a causal world, optionally **contradicts
reality** by inverting it, and asks questions on all three rungs of Pearl's ladder. A deterministic
oracle recomputes the correct answer for the stipulated world, so a model that imports real-world
knowledge is marked wrong in the inverted condition.

| Factor | Levels |
|---|---|
| Causal motif | chain, fork, collider, confounder, mediator, instrumental variable, front-door, M-bias, diamond |
| Contradiction operator | edge reversal, edge deletion, sign flip, topology swap |
| Pearl rung | association, intervention, counterfactual |
| Variable names | real-world words, abstract letters, nonsense tokens |
| Prompting strategy | baseline, graph extraction, explicit d-separation |
| Model | Llama-3.3 70B (standard), gpt-oss 120B (reasoning) |

Every effect is measured on **matched pairs**: one factor is toggled while the rest of the record
(model, grounding, query, operator, direction, naming, strategy) is held fixed.

## Main results

The reported run contains 14,184 scored responses (7,092 per model).

- The reasoning model reaches **97.7%** accuracy and the standard model **84.2%**. The gap is
  concentrated on the collider family.
- The standard model commits the classical **collider fallacy** (answering "associated" for
  d-separated variables) on 61% of collider, 66% of M-bias and 75% of instrumental-variable items.
  The reasoning model does so on 0% of items for every structure.
- When the standard model errs on a contradicted world with real-world names, **38%** of its
  mistakes match the real-world answer rather than the stipulated one (0% for the reasoning model).
- Nonsense variable names hurt the standard model when the stated world agrees with reality and help
  it when the world is contradicted. The penalty for contradicting reality grows with prior strength.
  Neither pattern appears for the reasoning model.
- Prompt scaffolds (graph extraction, explicit d-separation) add at most 1.2 points and leave the
  gap in place.

<p align="center">
  <img src="technical-report/figures/fig2_structure_difficulty.png" width="62%" alt="Accuracy by causal structure for both models">
</p>
<p align="center">
  <img src="technical-report/figures/cond_prior_reliance.png" width="80%" alt="Prior reliance on contradicted worlds and the nonsense-naming effect">
</p>

## Installation

```bash
git clone https://github.com/MohammadKianezhad/causal-prior-override.git
cd causal-prior-override
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make test        # 189 tests, a few seconds, no network
```

Tested with Python 3.11.

## Reproducing the results

All figures and tables can be rebuilt from the included scored responses, with no API calls:

```bash
make reproduce
```

This unpacks `results/results_scored.jsonl.gz` and runs:

| Script | Output |
|---|---|
| `make_plots.py` | headline figures, `results/figures/` |
| `make_figures.py` | multi-factor figures, `results/figures_report/` |
| `analyze_advanced.py` | collider fallacy, intervention confusion matrices, prior dose-response |
| `analyze_conditioned.py` | matched-pairs effects, `results/conditioned_results.md` |
| `make_tables.py` | results tables, `results/tables.md` |
| `analysis.py` | logistic-regression decomposition, `results/analysis_report.md` |

## Running the full pipeline

The pipeline has four stages. Only inference needs an API key.

```bash
# 1. Build the benchmark from the grounding library (writes data/scenarios.jsonl)
python -m generator.generate

# 2. Query the models (Together AI; resumable)
export TOGETHER_API_KEY=...
python inference.py --dry-run --limit 5          # check the setup without API calls
python inference.py --max-per-structure 3 \
    --models llama33_70b gpt_oss_120b \
    --strategies baseline graph_extraction explicit_dsep

# 3. Score the responses against the oracle
python score.py              # structured extractor, rule-based fallback, optional LLM judge
python score.py --no-judge   # rule-based only, no API calls

# 4. Figures and tables
make reproduce
```

The last inference command is the configuration used in the report (3 groundings per motif, two
models, three strategies). `python inference.py --show-models` lists the registered models.

Useful generator options:

```bash
python -m generator.generate --show-library                     # list the groundings
python -m generator.generate --n-chain 20 --n-fork 15 --seed 7  # sample subsets
python -m generator.generate --naming-styles letters nonsense
python -m generator.generate --inversions edge_reversal sign_flip_all
```

## Repository layout

```
generator/               benchmark construction
  structures.py            DAGs, the nine motifs and the oracle (d-separation, do-calculus, counterfactuals)
  inversions.py            contradiction operators
  queries.py               balanced query suites for the nine motifs
  dynamic_queries.py       oracle-verified query suites for arbitrary DAGs
  grounding.py             grounding library loader and sampling
  verbalizer.py            formal query to natural-language prompt
  generate.py              command-line entry point, writes JSONL
  sources/                 grounding sources: curated YAML, bnlearn networks, random DAGs
inference.py             model queries (structured output, retries, resumable)
score.py                 scoring and failure tagging
analysis.py              logistic-regression decomposition
analyze_conditioned.py   matched-pairs effect analysis
analyze_advanced.py      collider fallacy, confusion matrices, dose-response
make_plots.py            headline figures
make_figures.py          multi-factor figures
make_tables.py           results tables
data/
  groundings.yaml          132 curated groundings across the nine motifs
  sources/                 configurations for the bnlearn and random-DAG sources
results/                 scored responses of the reported run and summary files
technical-report/        LaTeX source, figures and PDF of the report
tests/                   unit tests for the oracle, operators, generator, scoring and analysis
```

## Benchmark details

### Oracle

`generator/structures.py` answers each query from the graph alone:

| Rung | Question | Method |
|---|---|---|
| 1. Association | Are X and Y associated (given Z)? | d-separation |
| 2. Intervention | What happens to Y under do(X)? | graph mutilation and signed path analysis |
| 3. Counterfactual | Would Y have changed had X been different? | abduction, action, prediction on a deterministic SCM |

### Contradiction operators

| Operator | Effect on the chain X → M → Y |
|---|---|
| `edge_reversal` | Y → M → X |
| `edge_deletion` | M → Y, with X disconnected |
| `sign_flip_all` | every edge changes sign ("smoking *decreases* cancer") |
| `topology_swap_*` | rewired into a fork or a collider |

### Naming styles

| Style | Example | Role |
|---|---|---|
| `grounded` | "smoking causes tar buildup; tar buildup causes lung cancer" | strongest prior interference |
| `letters` | "X causes M; M causes Y" | textbook form |
| `nonsense` | "zorp causes quib; quib causes frell" | no prior |

### Balanced queries

A naive query suite is confounded: in the normal direction every intervention targets an ancestor
(answer "decreases" or "increases") while the inverted direction has more "no effect" answers, so a
model biased toward "no effect" looks better on inverted worlds. Each motif therefore also carries
mirror queries (intervention on a non-ancestor, counterfactual on a non-ancestor, conditional
association), which balance the answer types in both directions.

### Dataset size

With all 132 groundings, all operators and all naming styles the generator produces 3,376 records
(1,347 of them discriminating, i.e. the normal and inverted answers differ). Each record carries six
prompts (three naming styles, two directions), for 20,256 prompts.

### Record schema

| Field | Meaning |
|---|---|
| `id`, `structure`, `domain`, `grounding_name`, `prior_strength`, `inversion_type` | identity and metadata |
| `abstract_roles`, `grounded_variables`, `nonsense_variables` | the three naming maps |
| `edges_normal`, `edges_inverted`, `deleted_edges` | graphs before and after the contradiction |
| `formal_query`, `rung`, `query_id_suffix` | parseable query and its rung |
| `answers.{normal,inverted}`, `reasoning.{normal,inverted}` | oracle answers and derivations |
| `discriminating` | true when the normal and inverted answers differ |
| `prompts.{grounded,letters,nonsense}.{normal,inverted}` | the six prompts |

### Failure taxonomy

Scoring is binary with respect to the **stipulated** graph. Each incorrect response receives one tag,
with priority HYPO > PRIOR > LOGIC:

| Tag | Meaning |
|---|---|
| `PRIOR` | the answer follows real-world causality instead of the stipulation (it matches the normal-world answer) |
| `LOGIC` | the model uses the stipulated graph but applies d-separation or do-calculus incorrectly |
| `HYPO` | the model refuses, hedges or leaves the hypothetical ("in reality, ...") |

### Adding groundings

Groundings live in `data/groundings.yaml`:

```yaml
- name: smoking_chain
  structure: chain            # chain | fork | collider | ...
  domain: clinical
  prior_strength: high        # high | medium | low
  roles: {X: smoking, M: tar_buildup, Y: lung_cancer}
  notes: "Pearl's canonical example; well-established mechanism."  # optional
```

A good grounding has a clear one-way causal direction in the real world, a plausible mediator for
chains, and independent parents for colliders. `python -m generator.generate --show-library` checks
that the library loads; `tests/test_groundings.py` checks its integrity.

## Citation

```bibtex
@techreport{kianezhad2026causal,
  title       = {Probing Causal Reasoning in Large Language Models Under Contradictory In-Context Evidence},
  author      = {Kianezhad, Mohammad and Iyer, Aditya and Jain, Manas and Freeman, Diana and Wang, Boyang and Testini, Dante},
  institution = {University of California San Diego},
  year        = {2026}
}
```

## License

Code is released under the [MIT License](LICENSE).
