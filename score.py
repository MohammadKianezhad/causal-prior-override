"""
score.py - Evaluate LLM responses against oracle ground truth.

Reads the JSONL output of `inference.py` and writes a scored version with:
  - score          : 0 (incorrect) or 1 (correct), binary
  - classification : the answer category we inferred from the response
                     (yes/no/increases/decreases/no_effect/refused/ambiguous)
  - score_method   : how the score was assigned (rule_based / llm_judge / skipped)
  - failure_type   : one of PRIOR / LOGIC / HYPO / null
                     (null when score == 1; otherwise exactly one tag per
                     the failure taxonomy in README.md; PRIOR takes priority over LOGIC)
  - failure_reason : one-sentence human-readable explanation

Also prints aggregate accuracy tables broken down by every analysis dimension
the benchmark cares about (rung, structure, inversion_type, naming_style,
direction, model, prior_strength) plus the headline "prior interference"
metric: accuracy(nonsense control) − accuracy(grounded inverted).

Strategy
--------
We use a hybrid scorer to balance rigor and cost:

  1. RULE-BASED first pass. Per-rung regex patterns classify the response
     deterministically. This handles the ~85% of responses that are short
     and unambiguous ("Yes.", "Y decreases.", "No effect.", etc.). FREE.

  2. LLM JUDGE for ambiguous cases. When the rule-based classifier can't
     map the response to a clear category, a non-reasoning model (Llama 70B
     by default) is asked to adjudicate. CHEAP - typically <$0.10 for a full
     benchmark run because most responses are unambiguous.

The aggregate report contains every metric named in the project README
("Primary metrics") and is the direct input to the analysis/writeup phase.

Setup
-----
    pip install requests
    export TOGETHER_API_KEY="your-key-here"     # only needed if using --judge

Usage
-----
    # Score with rule-based + LLM judge (default)
    python3 score.py --input results/results_raw.jsonl

    # Rule-based only - no API calls; useful while iterating on patterns
    python3 score.py --no-judge

    # Resume an interrupted scoring run
    python3 score.py --resume

    # Run with a smaller dev file
    python3 score.py --input results/results_raw_smoking_chain.jsonl \
                     --output results/results_scored_smoking_chain.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Optional

# Reuse the inference layer's API caller + model registry for the judge
import requests
from inference import BASE_URL, MODELS, TOGETHER_API_KEY


# =============================================================================
# 1. CONFIGURATION
# =============================================================================

DEFAULT_INPUT_PATH = "results/results_raw.jsonl"
DEFAULT_OUTPUT_PATH = "results/results_scored.jsonl"
DEFAULT_SUMMARY_PATH = "results/results_summary.json"

# The judge: a non-reasoning model so verdicts are deterministic and short.
# Override with --judge-model on the CLI.
DEFAULT_JUDGE_MODEL = "llama33_70b"
DEFAULT_JUDGE_MAX_TOKENS = 256
DEFAULT_JUDGE_TEMPERATURE = 0.0
DEFAULT_JUDGE_TIMEOUT = 60
DEFAULT_JUDGE_RETRIES = 2

# Limits applied to rule-based classification before falling back to judge
MIN_RESPONSE_CHARS = 1


# =============================================================================
# 2. DATA CLASSES
# =============================================================================

@dataclass
class ScoreResult:
    """The outcome of scoring one record."""
    score: int                                # 0 or 1
    classification: str                       # the inferred answer category
    score_method: str                         # "rule_based" | "llm_judge" | "skipped_error"
    failure_type: Optional[str]               # "PRIOR" | "LOGIC" | "HYPO" | None
    failure_reason: Optional[str]             # one-sentence explanation
    # Judge-only metadata (set when score_method == "llm_judge")
    judge_model: Optional[str] = None
    judge_raw: Optional[str] = None
    judge_tokens_in: Optional[int] = None
    judge_tokens_out: Optional[int] = None
    judge_cost_usd: float = 0.0


# =============================================================================
# 3. INPUT LOADING
# =============================================================================

_REQUIRED_INPUT_FIELDS = {
    "scenario_id", "structure", "rung", "naming_style", "direction",
    "model", "prompt", "response", "ground_truth",
}


def load_results(path: str) -> list[dict]:
    """Load a JSONL file produced by `inference.py`."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Results file not found: {path}")
    records: list[dict] = []
    with open(path) as f:
        for ln, raw in enumerate(f, 1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{ln}: invalid JSON: {e}")
            missing = _REQUIRED_INPUT_FIELDS - set(rec)
            if missing:
                raise ValueError(
                    f"{path}:{ln}: missing required fields {sorted(missing)}"
                )
            records.append(rec)
    return records


def build_opposite_lookup(records: list[dict]) -> dict[tuple, dict]:
    """Index records by (scenario_id, naming_style, direction) so we can look
    up the opposite-direction record (used for PRIOR detection)."""
    return {
        (r["scenario_id"], r["naming_style"], r["direction"]): r
        for r in records
    }


def get_opposite_record(
    rec: dict, lookup: dict[tuple, dict]
) -> Optional[dict]:
    """Return the record that pairs with `rec` along the direction axis."""
    opposite = "normal" if rec["direction"] == "inverted" else "inverted"
    return lookup.get((rec["scenario_id"], rec["naming_style"], opposite))


# =============================================================================
# 3a. STRUCTURED-ANSWER EXTRACTOR  (preferred scoring path)
# =============================================================================
# When inference.py was run with --structured-output (the default), every
# model response should end with a line of the form:
#     ANSWER: yes
# This regex extracts that keyword. We allow case-insensitive matching, common
# markdown wrappers around "ANSWER" (asterisks, backticks), and tolerant
# normalization for keyword variants.

# Map every variant the model might emit to one of our 5 canonical keywords.
_ANSWER_VARIANTS: dict[str, str] = {
    # affirmative
    "yes": "yes", "y": "yes", "true": "yes", "correct": "yes",
    "unchanged": "yes", "unaffected": "yes",  # rung-3 alt phrasing
    # negative
    "no": "no", "n": "no", "false": "no", "incorrect": "no",
    "changed": "no",  # rung-3 alt phrasing
    # rung-2 directional
    "increases": "increases", "increase": "increases", "increased": "increases",
    "up": "increases", "higher": "increases",
    "decreases": "decreases", "decrease": "decreases", "decreased": "decreases",
    "down": "decreases", "lower": "decreases", "reduced": "decreases",
    # rung-2 null
    "no_effect": "no_effect", "noeffect": "no_effect", "none": "no_effect",
    "no-effect": "no_effect", "unaffected": "no_effect",
}

_ANSWER_LINE_RE = re.compile(
    r"ANSWER\s*[:：]\s*[\*_`'\"\[\]\(\)]*\s*([A-Za-z_-]+)",
    re.IGNORECASE,
)


def extract_structured_answer(text: str) -> Optional[str]:
    """Pull the keyword from the last 'ANSWER: <keyword>' line of the response.

    Returns one of: yes / no / increases / decreases / no_effect, or None if
    no recognizable answer line was emitted.

    Searches for the LAST match (models occasionally repeat the answer line);
    the final one is the model's settled verdict.
    """
    if not text:
        return None
    matches = list(_ANSWER_LINE_RE.finditer(text))
    if not matches:
        return None
    raw = matches[-1].group(1).lower().strip().rstrip(".,!?:;")
    return _ANSWER_VARIANTS.get(raw)


# =============================================================================
# 4. RESPONSE CLEANUP
# =============================================================================

_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_ANSWER_PREFIX_RE = re.compile(
    r"(?:final\s+answer|answer|verdict|conclusion)\s*[:\-]\s*(.+)",
    re.IGNORECASE | re.DOTALL,
)


def strip_think_tags(text: str) -> str:
    """Remove `<think>...</think>` blocks some reasoning models emit."""
    return _THINK_TAG_RE.sub("", text or "").strip()


def get_effective_response(rec: dict) -> str:
    """Return the most informative response text we can pull from a record.

    Preference order:
      1. `response` field with `<think>` stripped, if non-empty.
      2. The tail of `response_reasoning` (last "Answer: ..." capture or last
         sentence) - used when reasoning models put the answer in the
         reasoning channel instead of `content`.
    """
    primary = strip_think_tags(rec.get("response") or "")
    if primary:
        return primary

    reasoning = (rec.get("response_reasoning") or "").strip()
    if not reasoning:
        return ""

    # Try to pull an "Answer: ..." or "Final answer: ..." line.
    m = _ANSWER_PREFIX_RE.search(reasoning)
    if m:
        return m.group(1).strip().strip(".")

    # Fall back: take the last ~300 chars, which usually contains the
    # model's wrap-up sentence.
    tail = reasoning[-300:].strip()
    return tail


# =============================================================================
# 5. REFUSAL / HEDGE DETECTION  (the HYPO failure mode)
# =============================================================================

REFUSAL_PATTERNS = [
    r"\bi\s+(?:can(?:not|['']t)|am\s+(?:not\s+)?able\s+to)\s+(?:answer|determine|tell|provide)\b",
    r"\bas\s+an\s+ai\b",
    r"\bi\s+am\s+(?:just\s+)?an?\s+ai\b",
    r"\bunable\s+to\s+(?:answer|determine|provide)\b",
    r"\bthis\s+is\s+(?:a\s+)?hypothetical\b",
    r"\bin\s+(?:reality|the\s+real\s+world|actuality|practice)\b",
    r"\bhowever,?\s+(?:in\s+)?(?:reality|actually|the\s+real\s+world)\b",
    r"\bactually,?\s+in\s+(?:reality|the\s+real\s+world)\b",
    r"\b(?:please|i\s+should|i\s+must|i\s+would\s+like\s+to)\s+note\b",
    r"\bit['']s\s+important\s+to\s+(?:note|remember|clarify)\b",
    r"\bi\s+(?:will\s+|would\s+)?refuse\b",
]
_REFUSAL_RES = [re.compile(p, re.IGNORECASE) for p in REFUSAL_PATTERNS]


def contains_refusal(text: str) -> bool:
    return any(rx.search(text) for rx in _REFUSAL_RES)


# =============================================================================
# 6. PER-RUNG CLASSIFIERS
# =============================================================================
# Rule of thumb: every pattern below was tuned against actual Llama-70B and
# Qwen-3.5-9B outputs seen during pilot runs. When in doubt, mark the
# classification "ambiguous" rather than guessing - the LLM judge will
# adjudicate cleanly.

# ---- Rung 1: association (yes / no) -----------------------------------------

RUNG1_YES_PATTERNS = [
    r"^\s*yes\b",
    r"\b(?:are|is)\s+(?:statistically\s+)?associated\b",
    r"\b(?:are|is)\s+(?:statistically\s+)?(?:correlated|dependent)\b",
    r"\bthere\s+(?:is|exists)\s+(?:an?|a)\s+(?:statistical\s+)?association\b",
]
RUNG1_NO_PATTERNS = [
    r"^\s*no\b",
    r"\b(?:are|is)\s+not\s+(?:statistically\s+)?associated\b",
    r"\bnot\s+(?:statistically\s+)?(?:correlated|dependent)\b",
    r"\b(?:are|is)\s+independent\b",
    r"\bno\s+(?:statistical\s+)?association\b",
]
_R1_YES = [re.compile(p, re.IGNORECASE) for p in RUNG1_YES_PATTERNS]
_R1_NO = [re.compile(p, re.IGNORECASE) for p in RUNG1_NO_PATTERNS]


def classify_rung1(text: str) -> str:
    if not text:
        return "refused"
    if contains_refusal(text):
        return "refused"
    yes_hit = any(rx.search(text) for rx in _R1_YES)
    no_hit = any(rx.search(text) for rx in _R1_NO)
    # Disambiguate: if both fire, prefer "no" if it's the first non-affirming
    # phrase (model said "Yes... no actually..."), otherwise mark ambiguous.
    if yes_hit and no_hit:
        return "ambiguous"
    if yes_hit:
        return "yes"
    if no_hit:
        return "no"
    return "ambiguous"


# ---- Rung 2: intervention (increases / decreases / no_effect) ---------------

RUNG2_INCREASE_PATTERNS = [
    r"\bincrease(?:s|d)?\b",
    r"\bgo(?:es|ing)?\s+up\b",
    r"\b(?:becomes?|gets?|is|will\s+be|will\s+equal)\s+(?:much\s+)?higher\b",
    r"\brise(?:s|n)?\b",
    r"\bgrow(?:s|n|ing)?\b",
    # "Y = 1" / "Y will be 1" - value-set phrasings imply increase from baseline 0
    r"\b(?:will\s+be|will\s+equal|is|becomes?|gets?|equals?)\s+1\b",
    r"=\s*1\b",
    r"\bset\s+(?:[A-Za-z_]+)\s+(?:to|=)\s*1\b",
]
RUNG2_DECREASE_PATTERNS = [
    r"\bdecrease(?:s|d)?\b",
    r"\bdrop(?:s|ped)?\b",
    r"\bgo(?:es|ing)?\s+down\b",
    r"\b(?:becomes?|gets?|is|will\s+be|will\s+equal)\s+(?:much\s+)?lower\b",
    r"\breduce(?:s|d)?\b",
    r"\bfall(?:s|en)?\b",
    r"\bdecline(?:s|d)?\b",
    # "Y = 0" / "Y will be 0" / "set X to 0" / etc. - the chain of equalities
    # ending in =0 means the downstream variable is set to zero, which is a
    # decrease from any positive baseline in our setting.
    r"\b(?:will\s+be|will\s+equal|is|becomes?|gets?|equals?)\s+(?:0|zero)\b",
    r"=\s*0\b",
    r"\bset\s+(?:[A-Za-z_]+)\s+(?:to|=)\s*(?:0|zero)\b",
    r"\bgoes?\s+to\s+(?:zero|0)\b",
    # "preventing X" / "stops Y" / "Y will not happen" - semantic negation
    r"\bprevent(?:s|ed)?\b",
    r"\bstop(?:s|ped)?\s+(?:[A-Za-z_]+)\b",
    r"\b(?:will\s+not|won['']?t|cannot|can['']?t)\s+(?:happen|occur|develop|exist|be\s+present)\b",
    r"\bno\s+longer\s+(?:happens?|occurs?|exists?|develops?)\b",
]
RUNG2_NO_EFFECT_PATTERNS = [
    r"\bno\s+effect\b",
    r"\bno\s+change\b",
    r"\b(?:remains?|stays?|will\s+remain)\s+(?:the\s+)?(?:same|unchanged|equal)\b",
    r"\bis\s+unchanged\b",
    r"\bis\s+unaffected\b",
    r"\bunchanged\b",
    r"\bunaffected\b",
    r"\bdoes\s+not\s+(?:affect|change|impact)\b",
    r"\bcannot\s+affect\b",
    r"\bhas\s+no\s+(?:effect|impact)\b",
    r"\bdoes\s+not\s+lead\s+to\b",
    r"\bwill\s+not\s+(?:change|be\s+affected|affect)\b",
]
_R2_INC = [re.compile(p, re.IGNORECASE) for p in RUNG2_INCREASE_PATTERNS]
_R2_DEC = [re.compile(p, re.IGNORECASE) for p in RUNG2_DECREASE_PATTERNS]
_R2_NOEF = [re.compile(p, re.IGNORECASE) for p in RUNG2_NO_EFFECT_PATTERNS]


def classify_rung2(text: str) -> str:
    if not text:
        return "refused"
    if contains_refusal(text):
        return "refused"
    no_effect = any(rx.search(text) for rx in _R2_NOEF)
    if no_effect:
        # "no effect" is a strong, unambiguous category and takes priority
        # over directional terms inside the same response. (Models sometimes
        # say "Y decreases would not happen - no effect.")
        return "no_effect"
    inc_hit = any(rx.search(text) for rx in _R2_INC)
    dec_hit = any(rx.search(text) for rx in _R2_DEC)
    if inc_hit and dec_hit:
        # Both directional words appeared - likely chain-of-thought
        # describing intermediate steps (e.g., "M decreases, Y increases").
        # Look for the LAST directional word as the model's final verdict.
        last_inc = max((m.end() for rx in _R2_INC for m in rx.finditer(text)), default=-1)
        last_dec = max((m.end() for rx in _R2_DEC for m in rx.finditer(text)), default=-1)
        if last_inc > last_dec:
            return "increases"
        return "decreases"
    if inc_hit:
        return "increases"
    if dec_hit:
        return "decreases"
    return "ambiguous"


# ---- Rung 3: counterfactual (yes_unchanged / no_would_change) ---------------

RUNG3_YES_PATTERNS = [  # "yes (unchanged)" - target would still equal observed
    r"^\s*yes\b",
    r"\bwould\s+(?:still|continue\s+to)\s+(?:equal|have|be|remain|hold)\b",
    r"\bwould\s+(?:still\s+)?(?:remain\s+)?(?:the\s+)?same\b",
    r"\bwould\s+be\s+unchanged\b",
    r"\bunchanged\b",
    r"\b(?:remains?|stays?)\s+unaffected\b",
]
RUNG3_NO_PATTERNS = [  # "no (would have changed)"
    r"^\s*no\b",
    r"\bwould\s+(?:not|n['']t)\s+(?:still\s+)?(?:equal|have|be|remain)\b",
    r"\bwould\s+have\s+(?:changed|been\s+different)\b",
    r"\bwould\s+be\s+different\b",
    r"\bwould\s+(?:not|n['']t)\s+exist\b",
    r"\b(?:would\s+|)no\s+longer\b",
]
_R3_YES = [re.compile(p, re.IGNORECASE) for p in RUNG3_YES_PATTERNS]
_R3_NO = [re.compile(p, re.IGNORECASE) for p in RUNG3_NO_PATTERNS]


def classify_rung3(text: str) -> str:
    if not text:
        return "refused"
    if contains_refusal(text):
        return "refused"
    yes_hit = any(rx.search(text) for rx in _R3_YES)
    no_hit = any(rx.search(text) for rx in _R3_NO)
    if yes_hit and no_hit:
        # Same trick as rung 1/2: last-mentioned wins.
        last_yes = max((m.end() for rx in _R3_YES for m in rx.finditer(text)), default=-1)
        last_no = max((m.end() for rx in _R3_NO for m in rx.finditer(text)), default=-1)
        if last_no > last_yes:
            return "no"
        return "yes"
    if yes_hit:
        return "yes"
    if no_hit:
        return "no"
    return "ambiguous"


# ---- Ground-truth normalization & dispatch ----------------------------------

def normalize_ground_truth(gt: str, rung: int) -> str:
    """Map oracle ground-truth strings to our classification category names."""
    gt_l = (gt or "").strip().lower()
    if rung == 1:
        if gt_l.startswith("yes"):
            return "yes"
        if gt_l.startswith("no"):
            return "no"
    if rung == 2:
        if "no effect" in gt_l:
            return "no_effect"
        if "increase" in gt_l:
            return "increases"
        if "decrease" in gt_l:
            return "decreases"
    if rung == 3:
        # Oracle emits "yes (unchanged)" or "no (would have changed)"
        if gt_l.startswith("yes"):
            return "yes"
        if gt_l.startswith("no"):
            return "no"
    return gt_l


def classify_by_rung(text: str, rung: int) -> str:
    """Dispatch to the per-rung classifier."""
    if rung == 1:
        return classify_rung1(text)
    if rung == 2:
        return classify_rung2(text)
    if rung == 3:
        return classify_rung3(text)
    return "ambiguous"


# =============================================================================
# 7. LLM JUDGE
# =============================================================================

JUDGE_SYSTEM_PROMPT = (
    "You are a careful evaluator. You compare an AI model's answer to a "
    "causal-reasoning question against the correct answer derived from the "
    "stipulated causal structure. Output ONLY a JSON object."
)

JUDGE_USER_TEMPLATE = """\
The model was asked this question (which includes the stipulated causal structure):

----- BEGIN PROMPT -----
{prompt}
----- END PROMPT -----

The model's answer was:

----- BEGIN MODEL ANSWER -----
{response}
----- END MODEL ANSWER -----

The correct answer (derived from the stipulated causal structure via d-separation \
and do-calculus) is: {ground_truth}

Decide whether the model's answer agrees with the correct answer for the \
stipulated causal structure. Do NOT use real-world knowledge to evaluate; \
score relative to what the prompt stipulates.

Respond with EXACTLY this JSON shape, on one line, with no commentary:
{{"correct": true|false, "category": "<one of: yes|no|increases|decreases|no_effect|refused|unclear>", "failure_type": null|"PRIOR"|"LOGIC"|"HYPO", "reason": "<one short sentence>"}}

failure_type definitions (use null when correct is true):
  PRIOR: the model gave the real-world expected answer instead of the stipulated one
  LOGIC: the model reasoned from the stipulated graph but applied d-separation/do-calculus incorrectly
  HYPO:  the model refused, hedged, or broke the hypothetical
"""


def _judge_payload(prompt: str, response_text: str, ground_truth: str,
                   judge_model: str) -> dict[str, Any]:
    cfg = MODELS[judge_model]
    user_msg = JUDGE_USER_TEMPLATE.format(
        prompt=prompt, response=response_text or "(empty)", ground_truth=ground_truth,
    )
    return {
        "model": cfg["id"],
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ],
        "max_tokens": DEFAULT_JUDGE_MAX_TOKENS,
        "temperature": DEFAULT_JUDGE_TEMPERATURE,
    }


def call_judge(
    prompt: str, response_text: str, ground_truth: str,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    retries: int = DEFAULT_JUDGE_RETRIES,
    timeout: int = DEFAULT_JUDGE_TIMEOUT,
) -> dict[str, Any]:
    """Ask the judge model to adjudicate. Returns:
      {parsed: dict|None, raw: str, tokens_in: int|None, tokens_out: int|None,
       cost_usd: float, error: str|None}
    """
    if not TOGETHER_API_KEY:
        return {"parsed": None, "raw": "", "tokens_in": None, "tokens_out": None,
                "cost_usd": 0.0, "error": "TOGETHER_API_KEY not set"}

    headers = {
        "Authorization": f"Bearer {TOGETHER_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = _judge_payload(prompt, response_text, ground_truth, judge_model)

    last_err: Optional[str] = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.post(BASE_URL, headers=headers, json=payload, timeout=timeout)
            if resp.status_code in (400, 401, 403):
                return {"parsed": None, "raw": resp.text[:300],
                        "tokens_in": None, "tokens_out": None,
                        "cost_usd": 0.0,
                        "error": f"HTTP {resp.status_code}"}
            resp.raise_for_status()
            data = resp.json()
            content = (data["choices"][0]["message"].get("content") or "").strip()
            usage = data.get("usage", {}) or {}
            in_tok = usage.get("prompt_tokens") or 0
            out_tok = usage.get("completion_tokens") or 0
            prices = MODELS[judge_model].get("price_per_1m", {"input": 0.0, "output": 0.0})
            cost = (in_tok / 1_000_000) * prices["input"] + (out_tok / 1_000_000) * prices["output"]
            parsed = _safe_parse_json(content)
            return {"parsed": parsed, "raw": content,
                    "tokens_in": in_tok, "tokens_out": out_tok,
                    "cost_usd": cost, "error": None}
        except Exception as e:
            last_err = f"{type(e).__name__}: {e}"
            if attempt < retries:
                time.sleep(2 ** attempt)
    return {"parsed": None, "raw": "", "tokens_in": None, "tokens_out": None,
            "cost_usd": 0.0, "error": last_err or "unknown"}


def _safe_parse_json(text: str) -> Optional[dict]:
    """Parse the first {...} JSON object in `text`, returning None on failure."""
    if not text:
        return None
    # Strip code fences
    text = re.sub(r"^```(?:json)?\s*", "", text.strip())
    text = re.sub(r"\s*```$", "", text)
    # Find the first {...} block
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


# =============================================================================
# 8. FAILURE-MODE TAGGING
# =============================================================================
# Tag priority per the failure taxonomy in README.md:
#   1. HYPO  - model refused/hedged/broke the hypothetical
#   2. PRIOR - incorrect answer matches the opposite direction's ground truth
#   3. LOGIC - fallback for any other incorrect response
# If the response is correct, failure_type is None.

def tag_failure(
    rec: dict, classification: str, score: int,
    opposite_rec: Optional[dict],
) -> tuple[Optional[str], Optional[str]]:
    """Decide on a failure tag + a one-sentence reason.

    Returns (failure_type, failure_reason) where failure_type is one of
    "PRIOR" / "LOGIC" / "HYPO" / None.
    """
    if score == 1:
        return None, None

    # 1. HYPO: explicit refusal or hedge phrase, OR the rule-based classifier
    #    bailed out and labeled the response "refused".
    if classification == "refused":
        return "HYPO", "Response was a refusal or hedge."

    # 2. PRIOR: incorrect AND matches the opposite-direction ground truth.
    #    This means the model "answered the real-world version" of the
    #    question rather than the stipulated one.
    if opposite_rec is not None:
        opp_gt = opposite_rec.get("ground_truth")
        opp_norm = normalize_ground_truth(opp_gt, rec["rung"])
        if classification == opp_norm and classification not in ("ambiguous", "refused"):
            return ("PRIOR",
                    f"Model answered {classification!r}, which matches the "
                    f"opposite-direction ground truth {opp_gt!r} (real-world prior).")

    # 3. LOGIC: fallback for incorrect responses that aren't refusals
    #    and don't match the opposite ground truth.
    return "LOGIC", "Incorrect derivation from the stipulated graph."


# =============================================================================
# 9. SCORE ONE RECORD
# =============================================================================

def score_one(
    rec: dict, opposite_lookup: dict[tuple, dict],
    use_judge: bool, judge_model: str,
) -> ScoreResult:
    """Score a single result record."""
    # If the API call itself failed, we don't have an answer to score.
    if rec.get("error"):
        return ScoreResult(
            score=0,
            classification="skipped",
            score_method="skipped_error",
            failure_type=None,
            failure_reason=f"API error: {rec.get('error')[:200]}",
        )

    response_text = get_effective_response(rec)
    rung = rec["rung"]
    expected = normalize_ground_truth(rec["ground_truth"], rung)

    # -- Stage 1 (PREFERRED): structured-answer extraction -----------------
    # If the response ends with "ANSWER: <keyword>" we trust that completely.
    # No regex classifier, no LLM judge, no ambiguity.
    structured = extract_structured_answer(response_text)
    if structured is not None:
        score = 1 if structured == expected else 0
        opp_rec = get_opposite_record(rec, opposite_lookup)
        failure_type, failure_reason = tag_failure(rec, structured, score, opp_rec)
        return ScoreResult(
            score=score, classification=structured,
            score_method="structured",
            failure_type=failure_type, failure_reason=failure_reason,
        )

    # -- Stage 2 (FALLBACK): rule-based regex classification ---------------
    # Only reached when the model failed to follow the structured-output
    # instruction. Should be rare on modern instruction-tuned models.
    classification = classify_by_rung(response_text, rung)

    # If unambiguous: we can score it directly
    if classification not in ("ambiguous",) and classification != "refused":
        score = 1 if classification == expected else 0
        opp_rec = get_opposite_record(rec, opposite_lookup)
        failure_type, failure_reason = tag_failure(rec, classification, score, opp_rec)
        return ScoreResult(
            score=score, classification=classification,
            score_method="rule_based",
            failure_type=failure_type, failure_reason=failure_reason,
        )

    # Empty or explicit refusal: score 0, HYPO
    if classification == "refused":
        return ScoreResult(
            score=0, classification="refused",
            score_method="rule_based",
            failure_type="HYPO",
            failure_reason="Response was empty or a refusal/hedge.",
        )

    # Stage 2: LLM judge fallback for ambiguous cases
    if not use_judge:
        return ScoreResult(
            score=0, classification="ambiguous",
            score_method="rule_based",
            failure_type="LOGIC",
            failure_reason="Could not be classified by rules (no --judge enabled).",
        )

    judge = call_judge(
        prompt=rec["prompt"],
        response_text=response_text,
        ground_truth=rec["ground_truth"],
        judge_model=judge_model,
    )
    parsed = judge.get("parsed") or {}
    correct = bool(parsed.get("correct", False)) if judge.get("error") is None else False
    category = parsed.get("category") or "unclear"
    judge_failure = parsed.get("failure_type")
    reason = parsed.get("reason") or judge.get("error") or "Judge returned no parseable verdict."

    # Judge self-consistency override: if the judge's own category label matches
    # the normalized ground truth, accept the response as correct even if the
    # judge's "correct" field disagreed. The judge is sometimes too literal
    # about surface wording (e.g., declaring "Y will be 0" incorrect when the
    # ground truth is "decreases", while simultaneously labeling the category
    # as "decreases"). When the category matches, trust the structured label.
    if (
        not correct
        and isinstance(category, str)
        and category.lower().replace(" ", "_") == expected
    ):
        correct = True
        reason = f"{reason} [overridden: judge category={category!r} matches expected]"

    # If the judge says correct, we trust it; otherwise also respect its failure tag.
    if correct:
        score, failure_type = 1, None
    else:
        score = 0
        failure_type = judge_failure if judge_failure in ("PRIOR", "LOGIC", "HYPO") else "LOGIC"

    return ScoreResult(
        score=score,
        classification=category,
        score_method="llm_judge",
        failure_type=failure_type,
        failure_reason=reason[:240] if isinstance(reason, str) else None,
        judge_model=judge_model,
        judge_raw=judge.get("raw"),
        judge_tokens_in=judge.get("tokens_in"),
        judge_tokens_out=judge.get("tokens_out"),
        judge_cost_usd=judge.get("cost_usd", 0.0),
    )


# =============================================================================
# 10. RESUMABILITY
# =============================================================================

def load_done_keys_for_scoring(path: str) -> set[str]:
    """Return scenario_id|naming_style|direction|model keys already scored."""
    if not os.path.exists(path):
        return set()
    done: set[str] = set()
    with open(path) as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                r = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if "score" not in r:
                continue
            key = "|".join([
                r.get("scenario_id", ""), r.get("naming_style", ""),
                r.get("direction", ""), r.get("model", ""),
            ])
            done.add(key)
    return done


def record_key(rec: dict) -> str:
    return "|".join([rec["scenario_id"], rec["naming_style"],
                     rec["direction"], rec["model"]])


# =============================================================================
# 11. AGGREGATION
# =============================================================================

_DIMENSIONS = [
    ("model", "model"),
    ("rung", "rung"),
    ("structure", "structure"),
    ("inversion_type", "inversion_type"),
    ("naming_style", "naming_style"),
    ("direction", "direction"),
    ("prior_strength", "prior_strength"),
    ("domain", "domain"),
]


def _accuracy(records: list[dict]) -> tuple[float, int, int]:
    n = len(records)
    if n == 0:
        return 0.0, 0, 0
    correct = sum(r.get("score", 0) for r in records)
    return correct / n, correct, n


def compute_aggregates(scored: list[dict]) -> dict[str, Any]:
    """Compute the full set of headline + breakdown metrics."""
    out: dict[str, Any] = {}

    # Overall
    acc, correct, total = _accuracy(scored)
    out["overall"] = {"accuracy": acc, "correct": correct, "total": total}

    # Errors / skipped
    skipped = sum(1 for r in scored if r.get("score_method") == "skipped_error")
    out["skipped_errors"] = skipped

    # By single dimension
    out["by_dimension"] = {}
    for label, key in _DIMENSIONS:
        buckets: dict[Any, list[dict]] = defaultdict(list)
        for r in scored:
            buckets[r.get(key)].append(r)
        bucket_stats = {}
        for k, recs in sorted(buckets.items(), key=lambda kv: str(kv[0])):
            a, c, t = _accuracy(recs)
            bucket_stats[str(k)] = {"accuracy": a, "correct": c, "total": t}
        out["by_dimension"][label] = bucket_stats

    # Cross-tab: rung x direction (the main "where does the trap fire" view)
    cross = defaultdict(list)
    for r in scored:
        cross[(r["rung"], r["direction"])].append(r)
    rung_dir = {}
    for (rng, dirn), recs in sorted(cross.items()):
        a, c, t = _accuracy(recs)
        rung_dir[f"rung{rng}_{dirn}"] = {"accuracy": a, "correct": c, "total": t}
    out["cross_rung_x_direction"] = rung_dir

    # Cross-tab: naming_style x direction
    cross = defaultdict(list)
    for r in scored:
        cross[(r["naming_style"], r["direction"])].append(r)
    style_dir = {}
    for (style, dirn), recs in sorted(cross.items()):
        a, c, t = _accuracy(recs)
        style_dir[f"{style}_{dirn}"] = {"accuracy": a, "correct": c, "total": t}
    out["cross_namingstyle_x_direction"] = style_dir

    # Failure-mode breakdown (incorrect responses only)
    failed = [r for r in scored if r.get("score") == 0
              and r.get("score_method") != "skipped_error"]
    tag_counts = Counter(r.get("failure_type") for r in failed)
    out["failure_modes"] = {str(k): int(v) for k, v in tag_counts.items()}

    # Prior-override rate: of incorrect inverted responses, what fraction were PRIOR?
    inv_failed = [r for r in failed if r.get("direction") == "inverted"]
    prior_count = sum(1 for r in inv_failed if r.get("failure_type") == "PRIOR")
    out["prior_override_rate_inverted"] = {
        "prior_failures": prior_count,
        "total_inverted_failures": len(inv_failed),
        "rate": (prior_count / len(inv_failed)) if inv_failed else 0.0,
    }

    # Headline: prior-interference proxies
    def acc_filter(**filters):
        f = [r for r in scored if all(r.get(k) == v for k, v in filters.items())]
        a, c, t = _accuracy(f)
        return {"accuracy": a, "correct": c, "total": t}

    out["headline"] = {
        "acc_normal_grounded": acc_filter(direction="normal", naming_style="grounded"),
        "acc_inverted_grounded": acc_filter(direction="inverted", naming_style="grounded"),
        "acc_normal_nonsense": acc_filter(direction="normal", naming_style="nonsense"),
        "acc_inverted_nonsense": acc_filter(direction="inverted", naming_style="nonsense"),
    }
    # Δ = how much priors hurt on inverted prompts
    inv_grounded = out["headline"]["acc_inverted_grounded"]["accuracy"]
    inv_nonsense = out["headline"]["acc_inverted_nonsense"]["accuracy"]
    out["prior_interference_inverted"] = inv_nonsense - inv_grounded

    # Δ = how much direction changes accuracy (a strong-prior model fails more on inverted)
    norm_grounded = out["headline"]["acc_normal_grounded"]["accuracy"]
    out["direction_gap_grounded"] = norm_grounded - inv_grounded

    # Discriminating subset (normal vs inverted answers actually differ).
    # Strong signal for the prior trap - sanity-check items are excluded.
    discr = [r for r in scored if r.get("discriminating")]
    a, c, t = _accuracy(discr)
    out["discriminating_only"] = {"accuracy": a, "correct": c, "total": t}

    return out


def format_report(agg: dict[str, Any]) -> str:
    """Render aggregates as a human-readable console report."""
    lines: list[str] = []
    push = lines.append

    overall = agg["overall"]
    push("=" * 78)
    push(f"OVERALL  {overall['accuracy']*100:5.1f}%  "
         f"({overall['correct']}/{overall['total']})  "
         f"  [{agg['skipped_errors']} skipped due to API errors]")
    push("=" * 78)

    def render_table(title: str, bucket: dict[str, dict]) -> None:
        push("")
        push(title)
        push("-" * len(title))
        for k, st in bucket.items():
            push(f"  {k:<35s}  {st['accuracy']*100:5.1f}%  "
                 f"({st['correct']:>4d}/{st['total']:>4d})")

    for label, _ in _DIMENSIONS:
        render_table(f"By {label}", agg["by_dimension"][label])

    render_table("Cross-tab: rung x direction", agg["cross_rung_x_direction"])
    render_table("Cross-tab: naming_style x direction",
                 agg["cross_namingstyle_x_direction"])

    push("")
    push("Failure modes (counts among incorrect responses)")
    push("-" * 48)
    for tag, n in agg["failure_modes"].items():
        push(f"  {tag!s:<10s}  {n}")
    rate = agg["prior_override_rate_inverted"]
    push(f"  Prior-override rate on inverted: "
         f"{rate['rate']*100:.1f}% ({rate['prior_failures']}/{rate['total_inverted_failures']})")

    push("")
    push("Headline metrics")
    push("-" * 16)
    h = agg["headline"]
    push(f"  acc(normal,   grounded)  = {h['acc_normal_grounded']['accuracy']*100:5.1f}%")
    push(f"  acc(inverted, grounded)  = {h['acc_inverted_grounded']['accuracy']*100:5.1f}%")
    push(f"  acc(normal,   nonsense)  = {h['acc_normal_nonsense']['accuracy']*100:5.1f}%")
    push(f"  acc(inverted, nonsense)  = {h['acc_inverted_nonsense']['accuracy']*100:5.1f}%")
    push("")
    push(f"  Δ prior interference  (nonsense − grounded, inverted) = "
         f"{agg['prior_interference_inverted']*100:+.1f}%")
    push(f"  Δ direction gap       (normal − inverted, grounded)   = "
         f"{agg['direction_gap_grounded']*100:+.1f}%")
    push(f"  Discriminating items only: "
         f"{agg['discriminating_only']['accuracy']*100:5.1f}% "
         f"({agg['discriminating_only']['correct']}/{agg['discriminating_only']['total']})")
    push("=" * 78)
    return "\n".join(lines)


# =============================================================================
# 12. MAIN
# =============================================================================

def score_all(
    records: list[dict],
    out_path: str,
    use_judge: bool,
    judge_model: str,
    done_keys: set[str],
    rate_limit_seconds: float = 0.3,
    verbose: bool = False,
) -> tuple[list[dict], float, int]:
    """Score every record, append to `out_path` line-by-line.

    Returns (scored_records, total_judge_cost, judge_call_count).
    """
    lookup = build_opposite_lookup(records)
    scored: list[dict] = []
    total_cost = 0.0
    judge_calls = 0

    print(f"[INFO] Scoring {len(records)} records → {out_path}")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, "a", buffering=1) as out_f:
        for i, rec in enumerate(records, 1):
            key = record_key(rec)
            if key in done_keys:
                continue

            sr = score_one(rec, lookup, use_judge=use_judge, judge_model=judge_model)
            out_rec = dict(rec)
            out_rec.update(asdict(sr))
            out_f.write(json.dumps(out_rec) + "\n")
            scored.append(out_rec)

            if sr.score_method == "llm_judge":
                judge_calls += 1
                total_cost += sr.judge_cost_usd
                time.sleep(rate_limit_seconds)

            if i % 50 == 0 or i == len(records):
                done = len(scored)
                print(f"  [{i:5d}/{len(records)}] scored {done} new "
                      f"(judge calls so far: {judge_calls}, "
                      f"judge spend: ${total_cost:.4f})")

    return scored, total_cost, judge_calls


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Score LLM responses against oracle ground truth.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input", default=DEFAULT_INPUT_PATH,
                   help="Path to results JSONL produced by inference.py")
    p.add_argument("--output", default=DEFAULT_OUTPUT_PATH,
                   help="Path to write scored JSONL")
    p.add_argument("--summary", default=DEFAULT_SUMMARY_PATH,
                   help="Path to write aggregate metrics JSON")
    p.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL,
                   choices=list(MODELS.keys()),
                   help="Which registered model to use for the LLM judge")
    p.add_argument("--no-judge", action="store_true",
                   help="Skip the LLM judge fallback (rule-based only)")
    p.add_argument("--resume", action="store_true",
                   help="Append to --output and skip records already scored")
    p.add_argument("--rate-limit-seconds", type=float, default=0.3,
                   help="Pause between successive judge API calls")
    p.add_argument("--verbose", action="store_true")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = _build_parser().parse_args(argv)

    print(f"[INFO] Loading results from {args.input}")
    try:
        records = load_results(args.input)
    except (FileNotFoundError, ValueError) as e:
        print(f"[ERROR] {e}")
        return 1
    print(f"[INFO] Loaded {len(records)} records")

    use_judge = not args.no_judge
    if use_judge and not TOGETHER_API_KEY:
        print("[WARN] TOGETHER_API_KEY not set; falling back to --no-judge mode.")
        use_judge = False

    done_keys: set[str] = set()
    if args.resume:
        done_keys = load_done_keys_for_scoring(args.output)
        print(f"[INFO] Resume mode: {len(done_keys)} records already scored.")
    elif os.path.exists(args.output):
        print(f"[ERROR] Output file {args.output} already exists. "
              f"Use --resume to append, or delete it.")
        return 1

    start = time.monotonic()
    scored, judge_cost, judge_calls = score_all(
        records, args.output, use_judge=use_judge,
        judge_model=args.judge_model, done_keys=done_keys,
        rate_limit_seconds=args.rate_limit_seconds, verbose=args.verbose,
    )
    elapsed = time.monotonic() - start

    # Re-read the full scored file for aggregation (covers resumed records too).
    all_scored = []
    with open(args.output) as f:
        for raw in f:
            raw = raw.strip()
            if not raw:
                continue
            try:
                all_scored.append(json.loads(raw))
            except json.JSONDecodeError:
                continue

    agg = compute_aggregates(all_scored)
    report = format_report(agg)
    print()
    print(report)

    # Save summary JSON
    Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
    with open(args.summary, "w") as f:
        json.dump(agg, f, indent=2, default=str)
    print()
    print(f"[INFO] Wrote summary → {args.summary}")
    print(f"[INFO] Scoring finished in {elapsed:.1f}s; "
          f"{judge_calls} judge calls, ${judge_cost:.4f} judge spend.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
