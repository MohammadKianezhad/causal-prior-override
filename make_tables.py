"""
make_tables.py - paper-style results tables from scored benchmark results.

Writes `results/tables.md` with the kind of clean, captioned tables a paper's
results section uses. Each table is self-contained and consistently formatted
(model columns, accuracy as %, n shown, bold headers).

Usage:
    python3 make_tables.py
    python3 make_tables.py --input results/results_scored.jsonl --out results/tables.md
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

MODELS = ["llama33_70b", "gpt_oss_120b"]
MODEL_HDR = {"llama33_70b": "Llama-3.3 70B (standard)",
             "gpt_oss_120b": "gpt-oss 120B (reasoning)"}

MOTIF_NAME = {
    "chain": "Chain", "fork": "Fork", "collider": "Collider",
    "confounder": "Confounder", "mediator": "Mediator",
    "instrumental_variable": "Instrumental variable",
    "front_door": "Front-door", "m_bias": "M-bias", "diamond": "Diamond",
}
MOTIF_NODES = {"chain": 3, "fork": 3, "collider": 3, "confounder": 3,
               "mediator": 3, "instrumental_variable": 4, "front_door": 4,
               "m_bias": 5, "diamond": 4}
INV_NAME = {
    "edge_reversal": "Reverse arrow", "edge_deletion": "Delete edge",
    "sign_flip_all": "Flip sign", "topology_swap_chain": "Swap→chain",
    "topology_swap_fork": "Swap→fork", "topology_swap_collider": "Swap→collider",
}


def load(path):
    rs = [json.loads(l) for l in open(path) if l.strip()]
    return [r for r in rs if r.get("score_method") != "skipped_error"]


def acc(rs):
    return 100 * sum(r["score"] for r in rs) / len(rs) if rs else float("nan")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="results/results_scored.jsonl")
    p.add_argument("--out", default="results/tables.md")
    args = p.parse_args()
    recs = load(args.input)
    base = [r for r in recs if r["strategy"] == "baseline"]   # diagnostic condition

    L = []
    def w(s=""): L.append(s)

    w("# Benchmark Results: Tables")
    w("")
    w(f"*{len(recs):,} scored model responses · 2 models · 3 prompting strategies · "
      f"9 causal motifs · 132 groundings. Tables below use the baseline "
      f"(no-intervention) condition unless noted.*")
    w("")

    # -- Table 1: headline accuracy by model ------------------------------
    w("## Table 1. Overall accuracy by model")
    w("")
    w("| Model | Accuracy | n |")
    w("|---|---:|---:|")
    for m in MODELS:
        rs = [r for r in recs if r["model"] == m]
        w(f"| {MODEL_HDR[m]} | {acc(rs):.1f}% | {len(rs):,} |")
    w("")

    # -- Table 2: accuracy by causal motif × model ------------------------
    w("## Table 2. Accuracy by causal structure")
    w("")
    w("Structures ordered by difficulty (standard-model accuracy, ascending).")
    w("")
    w("| Causal structure | Nodes | Llama-3.3 70B | gpt-oss 120B |")
    w("|---|---:|---:|---:|")
    order = sorted(MOTIF_NAME, key=lambda s: acc([r for r in recs
                   if r["model"] == "llama33_70b" and r["structure"] == s]))
    for s in order:
        la = acc([r for r in recs if r["model"] == "llama33_70b" and r["structure"] == s])
        ga = acc([r for r in recs if r["model"] == "gpt_oss_120b" and r["structure"] == s])
        w(f"| {MOTIF_NAME[s]} | {MOTIF_NODES[s]} | {la:.1f}% | {ga:.1f}% |")
    w("")

    # -- Table 3: Pearl rung × model --------------------------------------
    w("## Table 3. Accuracy by Pearl rung")
    w("")
    w("| Rung | Question type | Llama-3.3 70B | gpt-oss 120B |")
    w("|---|---|---:|---:|")
    rung_lbl = {1: "Association (seeing)", 2: "Intervention (doing)",
                3: "Counterfactual (imagining)"}
    for k in (1, 2, 3):
        la = acc([r for r in recs if r["model"] == "llama33_70b" and r["rung"] == k])
        ga = acc([r for r in recs if r["model"] == "gpt_oss_120b" and r["rung"] == k])
        w(f"| {k} | {rung_lbl[k]} | {la:.1f}% | {ga:.1f}% |")
    w("")

    # -- Table 4: prior-override by model (the headline prior-trap result) -
    w("## Table 4. Prior-override on flipped-world prompts")
    w("")
    w("Among incorrect answers on *flipped-world*, real-world-named, baseline "
      "prompts: the share that revert to the real-world (prior) answer.")
    w("")
    w("| Model | Items | Wrong | Prior-overrides | Prior-override rate |")
    w("|---|---:|---:|---:|---:|")
    for m in MODELS:
        sub = [r for r in base if r["model"] == m and r["direction"] == "inverted"
               and r["naming_style"] == "grounded"]
        fails = [r for r in sub if r["score"] == 0]
        prior = sum(1 for r in fails if r.get("failure_type") == "PRIOR")
        rate = 100 * prior / len(fails) if fails else 0.0
        w(f"| {MODEL_HDR[m]} | {len(sub)} | {len(fails)} | {prior} | {rate:.0f}% |")
    w("")

    # -- Table 5: prior-override by inversion type (the novelty axis) ------
    w("## Table 5. Which contradiction triggers prior-override? (Llama-3.3 70B)")
    w("")
    w("Failure breakdown on flipped-world, real-world-named prompts, by the "
      "*type* of contradiction applied. (Inversion types with ≥8 failures.)")
    w("")
    w("| Contradiction type | Wrong | Prior-overrides | Prior-override rate |")
    w("|---|---:|---:|---:|")
    inv_rows = []
    for inv in INV_NAME:
        fails = [r for r in base if r["model"] == "llama33_70b"
                 and r["direction"] == "inverted" and r["naming_style"] == "grounded"
                 and r["inversion_type"] == inv and r["score"] == 0]
        if len(fails) >= 8:
            prior = sum(1 for r in fails if r.get("failure_type") == "PRIOR")
            inv_rows.append((INV_NAME[inv], len(fails), prior, 100 * prior / len(fails)))
    for name, nf, pr, rate in sorted(inv_rows, key=lambda t: -t[3]):
        w(f"| {name} | {nf} | {pr} | {rate:.0f}% |")
    w("")

    # -- Table 6: prior strength × direction (the mechanism) --------------
    w("## Table 6. Flipped-world penalty by prior strength (Llama-3.3 70B)")
    w("")
    w("Accuracy on real-world-named prompts. The penalty (Normal − Flipped) is "
      "positive only when the real-world prior is strong.")
    w("")
    w("| Prior strength | Normal world | Flipped world | Penalty (N − F) |")
    w("|---|---:|---:|---:|")
    g = [r for r in base if r["model"] == "llama33_70b" and r["naming_style"] == "grounded"]
    for ps in ("high", "medium", "low"):
        n = acc([r for r in g if r["prior_strength"] == ps and r["direction"] == "normal"])
        f = acc([r for r in g if r["prior_strength"] == ps and r["direction"] == "inverted"])
        w(f"| {ps.capitalize()} | {n:.1f}% | {f:.1f}% | {n - f:+.1f} pp |")
    w("")

    # -- Table 7: remediation ---------------------------------------------
    w("## Table 7. Effect of prompting strategies (remediation)")
    w("")
    w("Flipped-world accuracy on real-world-named prompts, by prompting "
      "strategy. Δ vs baseline in parentheses.")
    w("")
    w("| Strategy | Llama-3.3 70B | gpt-oss 120B |")
    w("|---|---:|---:|")
    strat_lbl = {"baseline": "Baseline (none)",
                 "graph_extraction": "Graph extraction",
                 "explicit_dsep": "Explicit d-separation"}
    base_acc = {}
    for m in MODELS:
        base_acc[m] = acc([r for r in recs if r["model"] == m and r["strategy"] == "baseline"
                           and r["direction"] == "inverted" and r["naming_style"] == "grounded"])
    for strat in ("baseline", "graph_extraction", "explicit_dsep"):
        cells = []
        for m in MODELS:
            a = acc([r for r in recs if r["model"] == m and r["strategy"] == strat
                     and r["direction"] == "inverted" and r["naming_style"] == "grounded"])
            if strat == "baseline":
                cells.append(f"{a:.1f}%")
            else:
                cells.append(f"{a:.1f}% ({a - base_acc[m]:+.1f})")
        w(f"| {strat_lbl[strat]} | {cells[0]} | {cells[1]} |")
    w("")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(L))
    print(f"[tables] wrote {args.out}")
    print("\n".join(L))


if __name__ == "__main__":
    main()
