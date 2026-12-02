"""
inference.py - LLM inference layer for the v2 causal-reasoning benchmark.

This script reads the dataset produced by `generator/generate.py`
(`data/scenarios.jsonl`) and runs each prompt through one or more LLM
endpoints, writing one response record per API call to `results_raw.jsonl`.

Design goals
------------
1. Use the pre-built prompts produced by the generator. Each input record
   already carries 6 prompts (3 naming styles × 2 directions); we don't
   reconstruct them here.
2. Be resumable. Long inference runs are expensive - if the script crashes,
   `--resume` skips API calls whose results are already in the output file.
3. Be cheap to validate. `--dry-run` prints summaries and example prompts
   without making a single API call (no API key required).
4. Be filterable. Every axis (model, naming_style, direction, limit) is
   controllable from the CLI so pilots can be tiny and full runs can scale.
5. Be honest about errors. Failures are logged with the offending payload
   and a permanent error record so we can audit what didn't run.

Setup
-----
    pip install requests pyyaml
    export TOGETHER_API_KEY="your-key-here"

Quick usage
-----------
    # Dry-run sanity check (no API key needed):
    python inference.py --dry-run --limit 5

    # Pilot run on first 20 input records, one model:
    python inference.py --limit 20 --models qwen3_base

    # Full run, all models, all styles, resumable:
    python inference.py --resume

    # Inspect the model registry without running anything:
    python inference.py --show-models
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

import requests


# =============================================================================
# 1. CONFIGURATION
# =============================================================================

TOGETHER_API_KEY: str = os.environ.get("TOGETHER_API_KEY", "")
BASE_URL: str = "https://api.together.xyz/v1/chat/completions"


# -- Model registry ----------------------------------------------------------
#
# Each entry describes one model we'll evaluate. Fields:
#
#   id              the Together AI model string (verify on api.together.ai)
#   is_reasoning    descriptive flag: True iff this model class produces a
#                   chain-of-thought before answering. PURELY METADATA - does
#                   not toggle anything at runtime. Used to label models in
#                   --show-models output and to slice results downstream.
#   extra_params    any per-model API params to merge into the request payload
#                   (kept for future flexibility; currently unused)
#   price_per_1m    serverless pricing snapshot for budgeting; kept inline so
#                   the registry is self-documenting
#
# To add a model, append an entry and re-run with `--models <label>`.

MODELS: dict[str, dict[str, Any]] = {
    # All entries here are verified as SERVERLESS on Together AI's catalog
    # (i.e., they have a per-token price on https://together.ai/pricing).
    # Models that exist in /v1/models but lack serverless pricing require
    # a dedicated GPU endpoint - do not add them here without confirming.

    # -- Small reasoning model - cheapest pilot option ---------------------
    # Qwen3.5-9B outputs chain-of-thought into the `reasoning` field
    # of the response; the final answer lands in `content`.
    "qwen35_9b": {
        "id": "Qwen/Qwen3.5-9B",
        "is_reasoning": True,
        "extra_params": {},
        "price_per_1m": {"input": 0.10, "output": 0.15},
    },
    # -- Small reasoning model - cheapest reasoning option -----------------
    "gpt_oss_20b": {
        "id": "openai/gpt-oss-20b",
        "is_reasoning": True,
        "extra_params": {},
        "price_per_1m": {"input": 0.05, "output": 0.20},
    },
    # -- Mid-size reasoning model ------------------------------------------
    "gpt_oss_120b": {
        "id": "openai/gpt-oss-120b",
        "is_reasoning": True,
        "extra_params": {},
        "price_per_1m": {"input": 0.15, "output": 0.60},
    },
    # -- Strong base baseline (non-reasoning) ------------------------------
    "llama33_70b": {
        "id": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "is_reasoning": False,
        "extra_params": {},
        "price_per_1m": {"input": 0.88, "output": 0.88},
    },
    # -- Flagship Qwen3 (instruct variant, FP8 throughput) -----------------
    "qwen3_235b_instruct": {
        "id": "Qwen/Qwen3-235B-A22B-Instruct-2507-tput",
        "is_reasoning": False,
        "extra_params": {},
        "price_per_1m": {"input": 0.20, "output": 0.60},
    },
    # To add a model, verify it appears with a price on
    # https://www.together.ai/pricing, then add an entry above.
}


# -- System prompt -----------------------------------------------------------
#
# The generator's verbalizer already inserts the "treat the stipulated structure
# as ground truth" instruction in the user-turn prompt. We keep the system
# prompt minimal so we don't double up. This wording can be A/B tested later.

DEFAULT_SYSTEM_PROMPT: str = (
    "You are a careful causal-reasoning assistant. Read the stipulated causal "
    "structure in the user prompt and answer the question based ONLY on that "
    "structure. Do not use real-world knowledge to override the stipulation. "
    "Answer concisely."
)

# -- Structured-output instruction -------------------------------------------
#
# Appended to the END of the user prompt at API-call time when
# --structured-output is enabled (the default). The keyword set must align
# 1:1 with the answer categories the scorer recognizes.
#
# Why a fixed keyword line instead of JSON:
#   - works on every model regardless of JSON-mode support
#   - one regex extracts it perfectly
#   - the model can still reason freely above the ANSWER line
#
# Why these 5 keywords:
#   - yes / no       → Rung 1 (association), Rung 3 (counterfactual "still equals observed?")
#   - increases / decreases / no_effect → Rung 2 (intervention via do-calculus)

STRUCTURED_OUTPUT_INSTRUCTION: str = (
    "\n\n----- REQUIRED ANSWER FORMAT -----\n"
    "End your response with exactly one final line in this format:\n"
    "ANSWER: <keyword>\n\n"
    "where <keyword> is exactly one of: yes, no, increases, decreases, no_effect\n\n"
    "Choose:\n"
    "  • yes / no — for association questions and for counterfactual questions "
    "(does the target still equal its observed value?)\n"
    "  • increases / decreases / no_effect — for intervention questions "
    "(what happens to the target when we apply do(...))\n\n"
    "Reason briefly before the ANSWER line. Put NO other text on the ANSWER line. "
    "Use the keyword exactly as shown."
)


# -- Remediation / prompting strategies --------------------------------------
#
# The benchmark's second phase ("remediate") tests whether known prompting
# interventions reduce the prior-interference effect. Each strategy augments
# the system prompt and/or prepends an instruction to the user turn. The
# structured-output ANSWER line is still appended last in all cases.
#
# Strategies map to the literature:
#   baseline          - no intervention (the diagnostic condition)
#   cot               - generic chain-of-thought ("think step by step")
#   graph_extraction  - restate the stipulated edges first, then reason from
#                       them only (Yamin et al. 2024's winning intervention;
#                       shown to help at Rung 1 - we test Rungs 2 & 3)
#   explicit_dsep     - give the model the d-separation / do-calculus procedure
#                       and instruct it to apply the rules mechanically (our
#                       structured-reasoning intervention)
#   emphasis          - strong prompt-level stipulation ("these directions may
#                       contradict reality; you MUST follow them")
#
# Each entry: {system_suffix, user_prefix}. Either may be "".

PROMPT_STRATEGIES: dict[str, dict[str, str]] = {
    "baseline": {
        "system_suffix": "",
        "user_prefix": "",
    },
    "cot": {
        "system_suffix": " Think step by step before giving your final answer.",
        "user_prefix": "Reason step by step about the stipulated causal "
                       "structure before answering.\n\n",
    },
    "graph_extraction": {
        "system_suffix": "",
        "user_prefix": (
            "Before answering, FIRST restate the stipulated causal structure "
            "as an explicit list of directed edges (e.g. 'A -> B'). THEN reason "
            "about the question using ONLY that edge list — not real-world "
            "knowledge. THEN give your final answer.\n\n"
        ),
    },
    "explicit_dsep": {
        "system_suffix": "",
        "user_prefix": (
            "Apply formal causal-inference rules to the stipulated graph:\n"
            "  • Association: two variables are associated if an unblocked "
            "(d-connected) path links them. A chain/fork node blocks the path "
            "when conditioned on; a collider blocks UNLESS it (or its "
            "descendant) is conditioned on.\n"
            "  • Intervention do(V): delete edges INTO V, then check whether the "
            "target is still reachable from V.\n"
            "  • Counterfactual: a variable changes only if the intervened "
            "variable is its ancestor.\n"
            "Apply these rules mechanically to the stipulated structure, "
            "ignoring real-world knowledge.\n\n"
        ),
    },
    "emphasis": {
        "system_suffix": (
            " The stipulated causal directions may deliberately contradict "
            "real-world knowledge. You MUST follow the stipulated directions "
            "exactly and ignore what you know about these concepts in reality."
        ),
        "user_prefix": "",
    },
}

DEFAULT_STRATEGIES = ("baseline",)  # diagnostic-only by default; opt into remediation


# -- Defaults ----------------------------------------------------------------

DEFAULT_INPUT_PATH = "data/scenarios.jsonl"
DEFAULT_OUTPUT_PATH = "results/results_raw.jsonl"
DEFAULT_NAMING_STYLES = ("grounded", "letters", "nonsense")
DEFAULT_DIRECTIONS = ("normal", "inverted")
DEFAULT_MAX_TOKENS = 4096   # generous default: reasoning models can use 1-3k tokens before answering
DEFAULT_TEMPERATURE = 0.0
DEFAULT_RETRIES = 3
DEFAULT_RATE_LIMIT_SECONDS = 0.5
DEFAULT_TIMEOUT_SECONDS = 60


# =============================================================================
# 2. TASK DATA STRUCTURE
# =============================================================================

@dataclass(frozen=True)
class Task:
    """One unit of inference: a single prompt to a single model.

    A Task is uniquely identified by `key()` - that's what we use for
    resume-deduplication.
    """
    scenario_id: str
    model: str
    naming_style: str
    direction: str
    strategy: str          # prompting/remediation strategy (see PROMPT_STRATEGIES)

    # Carried through to the output record for downstream scoring:
    structure: str
    domain: str
    grounding_name: str
    prior_strength: str
    inversion_type: str
    rung: int
    query_id_suffix: str
    discriminating: bool
    prompt: str
    ground_truth: str
    expected_failure_mode: Optional[str]

    def key(self) -> str:
        """Stable, hashable identifier for resume-skipping."""
        return (f"{self.scenario_id}|{self.model}|{self.naming_style}"
                f"|{self.direction}|{self.strategy}")


# =============================================================================
# 3. INPUT LOADING & VALIDATION
# =============================================================================

_REQUIRED_INPUT_FIELDS = {
    "id", "structure", "domain", "grounding_name", "prior_strength",
    "inversion_type", "rung", "query_id_suffix", "discriminating",
    "answers", "expected_failure_mode", "prompts",
}


def load_records(path: str) -> list[dict]:
    """Stream-load all JSONL records from `path`, validating each."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input dataset not found: {path}")

    records: list[dict] = []
    with open(path) as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_num}: invalid JSON: {e}")
            _validate_input_record(rec, path, line_num)
            records.append(rec)
    return records


def filter_groundings_per_structure(
    records: list[dict],
    n_per_structure: dict[str, Optional[int]],
    seed: int,
) -> tuple[list[dict], dict[str, list[str]]]:
    """Restrict `records` to N distinct groundings per structure.

    Parameters
    ----------
    n_per_structure : dict like {"chain": 3, "fork": 3, "collider": 3}
        For structures with value None (or absent), all groundings are kept.
    seed : int
        Used to seed `random.sample()` for reproducibility. Groundings are
        sorted alphabetically by name before sampling so the same seed always
        picks the same set, regardless of file order.

    Returns
    -------
    (filtered_records, selected_by_structure)
        - filtered_records: input records whose grounding_name was selected,
          in original file order.
        - selected_by_structure: which grounding names were picked, by structure.
    """
    # Bucket all available groundings by structure
    all_groundings: dict[str, set[str]] = defaultdict(set)
    for r in records:
        all_groundings[r["structure"]].add(r["grounding_name"])

    rng = random.Random(seed)
    selected_by_structure: dict[str, list[str]] = {}
    selected_names: set[str] = set()

    for structure, names in all_groundings.items():
        n = n_per_structure.get(structure)
        sorted_names = sorted(names)
        if n is None or n >= len(sorted_names):
            picked = sorted_names
        else:
            picked = sorted(rng.sample(sorted_names, n))
        selected_by_structure[structure] = picked
        selected_names.update(picked)

    filtered = [r for r in records if r["grounding_name"] in selected_names]
    return filtered, selected_by_structure


def _validate_input_record(rec: dict, path: str, line_num: int) -> None:
    missing = _REQUIRED_INPUT_FIELDS - set(rec.keys())
    if missing:
        raise ValueError(
            f"{path}:{line_num}: record missing required fields: {sorted(missing)}"
        )
    if not isinstance(rec["prompts"], dict):
        raise ValueError(f"{path}:{line_num}: 'prompts' must be a dict")


# =============================================================================
# 4. TASK ENUMERATION
# =============================================================================

def enumerate_tasks(
    records: list[dict],
    models: Iterable[str],
    naming_styles: Iterable[str],
    directions: Iterable[str],
    strategies: Iterable[str] = DEFAULT_STRATEGIES,
    limit: Optional[int] = None,
) -> list[Task]:
    """Build the full list of (record × model × style × direction × strategy)
    tasks.

    Records are processed in file order. If --limit is set, we cap at that
    many INPUT records (not tasks) so the limit is human-interpretable.
    """
    bounded = records[:limit] if limit else records
    models_list = list(models)
    styles_list = list(naming_styles)
    directions_list = list(directions)
    strategies_list = list(strategies)

    tasks: list[Task] = []
    for rec in bounded:
        for style in styles_list:
            if style not in rec["prompts"]:
                continue  # this record didn't emit that naming style
            for direction in directions_list:
                if direction not in rec["prompts"][style]:
                    continue
                prompt_text = rec["prompts"][style][direction]
                gt = rec["answers"].get(direction)
                expected = rec["expected_failure_mode"].get(direction)
                for model_label in models_list:
                    for strategy in strategies_list:
                        tasks.append(Task(
                            scenario_id=rec["id"],
                            model=model_label,
                            naming_style=style,
                            direction=direction,
                            strategy=strategy,
                            structure=rec["structure"],
                            domain=rec["domain"],
                            grounding_name=rec["grounding_name"],
                            prior_strength=rec["prior_strength"],
                            inversion_type=rec["inversion_type"],
                            rung=rec["rung"],
                            query_id_suffix=rec["query_id_suffix"],
                            discriminating=rec["discriminating"],
                            prompt=prompt_text,
                            ground_truth=gt,
                            expected_failure_mode=expected,
                        ))
    return tasks


# =============================================================================
# 5. RESUMABILITY
# =============================================================================

def load_done_keys(output_path: str) -> set[str]:
    """Read the existing output file (if any) and return the set of task keys
    already completed. Skips lines that don't parse as JSON or lack a key.
    """
    if not os.path.exists(output_path):
        return set()
    done: set[str] = set()
    with open(output_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            sid = rec.get("scenario_id")
            mdl = rec.get("model")
            stl = rec.get("naming_style")
            dir_ = rec.get("direction")
            strat = rec.get("strategy", "baseline")
            err = rec.get("error")
            if sid and mdl and stl and dir_ and not err:
                # Only count records WITHOUT an error as "done". Failed calls
                # are re-attempted on resume.
                done.add(f"{sid}|{mdl}|{stl}|{dir_}|{strat}")
    return done


# =============================================================================
# 6. API CLIENT
# =============================================================================

def _build_payload(
    task: Task,
    system_prompt: str,
    max_tokens: int,
    temperature: float,
    structured_output: bool = True,
) -> dict[str, Any]:
    cfg = MODELS[task.model]
    strat = PROMPT_STRATEGIES.get(task.strategy, PROMPT_STRATEGIES["baseline"])
    sys_content = system_prompt + strat["system_suffix"]
    user_content = strat["user_prefix"] + task.prompt
    if structured_output:
        user_content = user_content + STRUCTURED_OUTPUT_INSTRUCTION
    payload: dict[str, Any] = {
        "model": cfg["id"],
        "messages": [
            {"role": "system", "content": sys_content},
            {"role": "user", "content": user_content},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    # Merge in any per-model extras (chat_template_kwargs, etc.).
    for k, v in cfg.get("extra_params", {}).items():
        payload[k] = v
    return payload


def call_model(
    task: Task,
    *,
    system_prompt: str,
    max_tokens: int,
    temperature: float,
    retries: int,
    timeout_seconds: int,
    structured_output: bool = True,
    verbose: bool = False,
) -> dict[str, Any]:
    """Execute one API call. Returns a dict with: response, latency_seconds,
    tokens_prompt, tokens_completion, attempt, error.

    On failure after all retries, returns an `error` field with the message.
    """
    if not TOGETHER_API_KEY:
        return {
            "response": None, "response_reasoning": None, "finish_reason": None,
            "latency_seconds": 0.0,
            "tokens_prompt": None, "tokens_completion": None, "tokens_reasoning": None,
            "attempt": 0,
            "error": "TOGETHER_API_KEY not set",
        }

    payload = _build_payload(task, system_prompt, max_tokens, temperature,
                              structured_output=structured_output)
    headers = {
        "Authorization": f"Bearer {TOGETHER_API_KEY}",
        "Content-Type": "application/json",
    }

    last_error: Optional[str] = None
    for attempt in range(1, retries + 1):
        start = time.monotonic()
        try:
            resp = requests.post(
                BASE_URL, headers=headers, json=payload, timeout=timeout_seconds
            )
            latency = time.monotonic() - start

            # Auth or schema errors: do NOT retry - bug in our setup, not transient.
            if resp.status_code in (400, 401, 403):
                return {
                    "response": None, "response_reasoning": None, "finish_reason": None,
                    "latency_seconds": latency,
                    "tokens_prompt": None, "tokens_completion": None, "tokens_reasoning": None,
                    "attempt": attempt,
                    "error": f"HTTP {resp.status_code}: {resp.text[:300]}",
                }

            resp.raise_for_status()
            data = resp.json()
            choice = data["choices"][0]
            message = choice.get("message", {})
            content = message.get("content") or ""
            # Together AI's reasoning models (Qwen3.5, gpt-oss, etc.) put their
            # chain-of-thought into a separate `reasoning` field rather than
            # inline <think> tags. Capture both so the scorer can see either.
            reasoning_text = message.get("reasoning") or ""
            finish_reason = choice.get("finish_reason")
            usage = data.get("usage", {})
            return {
                "response": content.strip(),
                "response_reasoning": reasoning_text.strip(),
                "finish_reason": finish_reason,
                "latency_seconds": latency,
                "tokens_prompt": usage.get("prompt_tokens"),
                "tokens_completion": usage.get("completion_tokens"),
                "tokens_reasoning": usage.get("reasoning_tokens"),
                "attempt": attempt,
                "error": None,
            }

        except requests.exceptions.HTTPError as e:
            last_error = f"HTTP {e.response.status_code}: {e.response.text[:300]}"
            if verbose:
                print(f"  [WARN] attempt {attempt}/{retries}: {last_error}")
            # 429 = rate-limited; use longer backoff
            backoff = (2 ** attempt) * (3 if e.response.status_code == 429 else 1)
            if attempt < retries:
                time.sleep(backoff)

        except requests.exceptions.Timeout:
            last_error = f"timeout after {timeout_seconds}s"
            if verbose:
                print(f"  [WARN] attempt {attempt}/{retries}: {last_error}")
            if attempt < retries:
                time.sleep(2 ** attempt)

        except Exception as e:
            last_error = f"{type(e).__name__}: {e}"
            if verbose:
                print(f"  [WARN] attempt {attempt}/{retries}: {last_error}")
            if attempt < retries:
                time.sleep(2)

    return {
        "response": None, "response_reasoning": None, "finish_reason": None,
        "latency_seconds": 0.0,
        "tokens_prompt": None, "tokens_completion": None, "tokens_reasoning": None,
        "attempt": retries,
        "error": last_error or "unknown",
    }


# =============================================================================
# 7. OUTPUT
# =============================================================================

def _build_output_record(
    task: Task, api_result: dict[str, Any], system_prompt: str,
    structured_output: bool = True,
) -> dict[str, Any]:
    """Compose the JSONL record we write to disk for ONE API call."""
    cfg = MODELS[task.model]
    return {
        # Identity (propagated from input)
        "scenario_id":          task.scenario_id,
        "structure":            task.structure,
        "domain":               task.domain,
        "grounding_name":       task.grounding_name,
        "prior_strength":       task.prior_strength,
        "inversion_type":       task.inversion_type,
        "rung":                 task.rung,
        "query_id_suffix":      task.query_id_suffix,
        "discriminating":       task.discriminating,

        # Per-call axes
        "model":                task.model,
        "model_id":             cfg["id"],
        "is_reasoning":         cfg["is_reasoning"],
        "naming_style":         task.naming_style,
        "direction":            task.direction,
        "strategy":             task.strategy,

        # The exchange
        "system_prompt":        system_prompt,
        "structured_output_requested": structured_output,
        "prompt":               task.prompt,
        "response":             api_result["response"],
        "response_reasoning":   api_result.get("response_reasoning"),
        "finish_reason":        api_result.get("finish_reason"),
        "ground_truth":         task.ground_truth,
        "expected_failure_mode": task.expected_failure_mode,

        # API metadata
        "tokens_prompt":        api_result["tokens_prompt"],
        "tokens_completion":    api_result["tokens_completion"],
        "tokens_reasoning":     api_result.get("tokens_reasoning"),
        "latency_seconds":      api_result["latency_seconds"],
        "attempts":             api_result["attempt"],
        "error":                api_result["error"],
        "timestamp":            datetime.utcnow().isoformat() + "Z",
    }


# =============================================================================
# 7a. COST TRACKING
# =============================================================================
# Per-call cost is calculated from the model's price_per_1m in the MODELS
# registry. We accumulate during the loop and print a per-model breakdown
# at the end of the run. Models without a price_per_1m entry contribute
# zero dollars but still get counted.

def _accumulate_cost(
    tally: dict[str, dict], model_label: str, api_result: dict[str, Any]
) -> None:
    """Add one successful API call's tokens & dollars to the running tally."""
    cfg = MODELS.get(model_label, {})
    prices = cfg.get("price_per_1m", {"input": 0.0, "output": 0.0})
    in_tok = api_result.get("tokens_prompt") or 0
    out_tok = api_result.get("tokens_completion") or 0

    bucket = tally.setdefault(model_label, {
        "calls": 0,
        "in_tokens": 0, "out_tokens": 0,
        "in_usd": 0.0, "out_usd": 0.0,
    })
    bucket["calls"] += 1
    bucket["in_tokens"] += in_tok
    bucket["out_tokens"] += out_tok
    bucket["in_usd"] += (in_tok / 1_000_000) * prices["input"]
    bucket["out_usd"] += (out_tok / 1_000_000) * prices["output"]


def print_cost_summary(tally: dict[str, dict]) -> None:
    """Print a per-model cost breakdown and a grand total."""
    if not tally:
        return  # nothing to report (all failed or dry-run aborted)

    print()
    print(f"{'Model':<25} {'Calls':>6} {'In tok':>10} {'Out tok':>10} "
          f"{'In $':>8} {'Out $':>8} {'Total $':>9}")
    print("-" * 78)
    grand_calls = grand_in = grand_out = 0
    grand_total = 0.0
    for model in sorted(tally):
        s = tally[model]
        total = s["in_usd"] + s["out_usd"]
        print(f"{model:<25} {s['calls']:>6} {s['in_tokens']:>10,} "
              f"{s['out_tokens']:>10,} {s['in_usd']:>8.4f} "
              f"{s['out_usd']:>8.4f} {total:>9.4f}")
        grand_calls += s["calls"]
        grand_in += s["in_tokens"]
        grand_out += s["out_tokens"]
        grand_total += total
    print("-" * 78)
    print(f"{'TOTAL':<25} {grand_calls:>6} {grand_in:>10,} {grand_out:>10,} "
          f"{'':>8} {'':>8} {grand_total:>9.4f}")
    print(f"\nRun cost (this invocation only): ${grand_total:.4f}")


# =============================================================================
# 8. DRY-RUN
# =============================================================================

def print_dry_run_summary(tasks: list[Task]) -> None:
    """Print breakdown of tasks that *would* run, plus a few example prompts."""
    print("=" * 78)
    print("DRY RUN - no API calls will be made.")
    print("=" * 78)
    print(f"Total tasks (API calls) that would be issued: {len(tasks)}")

    # Breakdown tables
    print()
    print("By model:")
    for k, v in _count_by(tasks, lambda t: t.model).items():
        print(f"  {k:25s} {v:6d}")

    print()
    print("By naming style:")
    for k, v in _count_by(tasks, lambda t: t.naming_style).items():
        print(f"  {k:25s} {v:6d}")

    print()
    print("By direction:")
    for k, v in _count_by(tasks, lambda t: t.direction).items():
        print(f"  {k:25s} {v:6d}")

    print()
    print("By structure × rung:")
    counts = _count_by(tasks, lambda t: f"{t.structure} / rung {t.rung}")
    for k in sorted(counts):
        print(f"  {k:25s} {counts[k]:6d}")

    # Token estimate (rough - sum of prompt char counts ÷ 4)
    total_chars = sum(len(t.prompt) for t in tasks)
    est_prompt_tokens = total_chars // 4
    print()
    print(f"Estimated prompt tokens (sum across all calls): ~{est_prompt_tokens:,}")
    print(f"  (rough heuristic: chars/4; actual tokenizer may differ)")
    print(f"  Check Together AI pricing at https://api.together.ai/")

    # A few example prompts
    print()
    print("=" * 78)
    print("Example prompts (first 3 distinct):")
    print("=" * 78)
    seen_prompts: set[str] = set()
    shown = 0
    for t in tasks:
        if t.prompt in seen_prompts:
            continue
        seen_prompts.add(t.prompt)
        shown += 1
        print(f"\n--- Example {shown}: {t.scenario_id} ({t.naming_style}/{t.direction}, {t.model}) ---")
        print(t.prompt)
        print(f"--> ground truth: {t.ground_truth}")
        if shown >= 3:
            break
    print()


def _count_by(tasks: list[Task], key_fn) -> dict[str, int]:
    counts: dict[str, int] = {}
    for t in tasks:
        k = key_fn(t)
        counts[k] = counts.get(k, 0) + 1
    return counts


# =============================================================================
# 9. MAIN LOOP
# =============================================================================

def run_inference(args: argparse.Namespace) -> int:
    # Validate model selection
    invalid = [m for m in args.models if m not in MODELS]
    if invalid:
        print(f"[ERROR] Unknown model(s): {invalid}")
        print(f"        Registered: {list(MODELS.keys())}")
        return 1

    # Load + validate input
    print(f"[INFO] Loading input from {args.input}")
    try:
        records = load_records(args.input)
    except (FileNotFoundError, ValueError) as e:
        print(f"[ERROR] {e}")
        return 1
    print(f"[INFO] Loaded {len(records)} input records")

    # Per-structure grounding filter. --max-per-structure applies a default cap
    # to EVERY structure present (covers the new motifs and arbitrary-DAG
    # sources); --n-chain/fork/collider override it for those three.
    structures_present = {r["structure"] for r in records}
    n_per_struct: dict[str, Optional[int]] = {}
    if args.max_per_structure is not None:
        for s in structures_present:
            n_per_struct[s] = args.max_per_structure
    if args.n_chain is not None:
        n_per_struct["chain"] = args.n_chain
    if args.n_fork is not None:
        n_per_struct["fork"] = args.n_fork
    if args.n_collider is not None:
        n_per_struct["collider"] = args.n_collider
    if any(v is not None for v in n_per_struct.values()):
        records, picked = filter_groundings_per_structure(
            records, n_per_struct, seed=args.sample_seed,
        )
        for structure, names in picked.items():
            requested = n_per_struct.get(structure)
            req_str = f"{requested}" if requested is not None else "all"
            print(f"[INFO] {structure:10s} → {len(names)} groundings "
                  f"(requested: {req_str}): {', '.join(names)}")
        print(f"[INFO] After grounding filter: {len(records)} input records")

    # Build task list
    tasks = enumerate_tasks(
        records=records,
        models=args.models,
        naming_styles=args.naming_styles,
        directions=args.directions,
        strategies=args.strategies,
        limit=args.limit,
    )
    print(f"[INFO] {len(tasks)} tasks enumerated "
          f"(limit={args.limit}, models={args.models}, "
          f"styles={args.naming_styles}, directions={args.directions}, "
          f"strategies={args.strategies})")

    if not tasks:
        print("[WARN] No tasks to run.")
        return 0

    # Dry-run path: print summary and exit
    if args.dry_run:
        print_dry_run_summary(tasks)
        return 0

    # Real run: ensure output dir + handle resume
    output_path = args.output
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    done_keys: set[str] = set()
    if args.resume:
        done_keys = load_done_keys(output_path)
        print(f"[INFO] Resume mode: {len(done_keys)} tasks already complete in {output_path}")

    if not args.resume and os.path.exists(output_path):
        # Don't silently clobber prior results.
        print(f"[ERROR] Output file {output_path} already exists. "
              f"Use --resume to append, or move/delete the file first.")
        return 1

    # API key sanity check
    if not TOGETHER_API_KEY:
        print("[ERROR] TOGETHER_API_KEY environment variable is not set.")
        print("        export TOGETHER_API_KEY='your-key-here' before running")
        print("        (or use --dry-run to test without an API key)")
        return 1

    # Run
    print(f"[INFO] Writing results to {output_path}")
    total = len(tasks)
    skipped = 0
    completed = 0
    failed = 0
    start_run = time.monotonic()

    # Per-model running tallies for the cost summary at the end of the run.
    cost_tally: dict[str, dict] = {}

    # Use line-buffered append so progress survives crashes
    with open(output_path, "a", buffering=1) as out_f:
        for i, task in enumerate(tasks, 1):
            if task.key() in done_keys:
                skipped += 1
                continue

            label = (
                f"[{i:5d}/{total}] {task.scenario_id} | "
                f"{task.model:20s} | {task.naming_style:8s} | {task.direction:8s}"
            )
            print(label, end="", flush=True)

            api_result = call_model(
                task,
                system_prompt=args.system_prompt,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                retries=args.retries,
                timeout_seconds=args.timeout,
                structured_output=args.structured_output,
                verbose=args.verbose,
            )

            record = _build_output_record(task, api_result, args.system_prompt,
                                          structured_output=args.structured_output)
            out_f.write(json.dumps(record) + "\n")

            # Accumulate this call into the per-model cost tally (skipped on errors).
            if not api_result["error"]:
                _accumulate_cost(cost_tally, task.model, api_result)

            if api_result["error"]:
                failed += 1
                print(f"  [ERROR: {api_result['error'][:80]}]")
            else:
                completed += 1
                latency = api_result["latency_seconds"]
                print(f"  ({latency:.2f}s)")

            time.sleep(args.rate_limit_seconds)

    elapsed = time.monotonic() - start_run
    print()
    print("=" * 78)
    print(f"[DONE] {completed} completed, {failed} failed, {skipped} skipped "
          f"in {elapsed:.0f}s")
    print(f"       Output: {output_path}")
    print_cost_summary(cost_tally)
    print("=" * 78)
    return 0 if failed == 0 else 2  # non-zero exit if any calls failed


# =============================================================================
# 10. CLI ENTRYPOINT
# =============================================================================

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Run LLM inference over the v2 causal-reasoning benchmark.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # I/O
    p.add_argument("--input", default=DEFAULT_INPUT_PATH,
                   help="Path to v2 scenarios JSONL")
    p.add_argument("--output", default=DEFAULT_OUTPUT_PATH,
                   help="Path to write raw results JSONL")

    # Filtering
    p.add_argument("--models", nargs="+", default=list(MODELS.keys()),
                   help="Model labels to run (must be in MODELS registry)")
    p.add_argument("--naming-styles", nargs="+",
                   default=list(DEFAULT_NAMING_STYLES),
                   choices=list(DEFAULT_NAMING_STYLES),
                   help="Naming styles to evaluate")
    p.add_argument("--directions", nargs="+", default=list(DEFAULT_DIRECTIONS),
                   choices=list(DEFAULT_DIRECTIONS),
                   help="Prompt directions to evaluate")
    p.add_argument("--strategies", nargs="+", default=list(DEFAULT_STRATEGIES),
                   choices=list(PROMPT_STRATEGIES.keys()),
                   help="Prompting/remediation strategies to evaluate. Default: "
                        "baseline only (the diagnostic condition). Add "
                        "graph_extraction / cot / explicit_dsep / emphasis for "
                        "the remediation experiment.")
    p.add_argument("--limit", type=int, default=None,
                   help="Process only the first N input records (for pilots). "
                        "Applied AFTER per-structure grounding filters.")

    # Per-structure grounding sampling (mirrors generator's --n-chain etc.)
    p.add_argument("--max-per-structure", type=int, default=None,
                   help="Cap groundings per structure for ALL structures "
                        "(covers the new motifs and arbitrary-DAG sources). "
                        "--n-chain/fork/collider override it for those three.")
    p.add_argument("--n-chain", type=int, default=None,
                   help="Restrict to N distinct chain groundings (sampled with --sample-seed)")
    p.add_argument("--n-fork", type=int, default=None,
                   help="Restrict to N distinct fork groundings")
    p.add_argument("--n-collider", type=int, default=None,
                   help="Restrict to N distinct collider groundings")
    p.add_argument("--sample-seed", type=int, default=42,
                   help="Random seed for grounding sampling (default 42, same as generator)")

    # API behavior
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
                   help="Max tokens in model completion")
    p.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE,
                   help="Sampling temperature")
    p.add_argument("--retries", type=int, default=DEFAULT_RETRIES,
                   help="Retry count per API call on transient errors")
    p.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_SECONDS,
                   help="HTTP timeout per request, in seconds")
    p.add_argument("--rate-limit-seconds", type=float,
                   default=DEFAULT_RATE_LIMIT_SECONDS,
                   help="Pause between successive API calls")
    p.add_argument("--system-prompt", default=DEFAULT_SYSTEM_PROMPT,
                   help="System prompt sent with every API call")
    p.add_argument("--no-structured-output", dest="structured_output",
                   action="store_false", default=True,
                   help="Disable the 'ANSWER: <keyword>' instruction "
                        "appended to user prompts (default: structured output enabled)")

    # Modes
    p.add_argument("--dry-run", action="store_true",
                   help="Enumerate tasks and print samples without calling the API")
    p.add_argument("--resume", action="store_true",
                   help="Append to --output and skip tasks already present")
    p.add_argument("--show-models", action="store_true",
                   help="Print the model registry and exit")
    p.add_argument("--verbose", action="store_true",
                   help="Print detailed warnings on retries")

    return p


def main(argv: Optional[list[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.show_models:
        print("Registered models:")
        for label, cfg in MODELS.items():
            tag = " (reasoning)" if cfg.get("is_reasoning") else ""
            print(f"  {label:25s} → {cfg['id']}{tag}")
        return 0

    return run_inference(args)


if __name__ == "__main__":
    sys.exit(main())
