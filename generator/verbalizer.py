"""
verbalizer.py - turn (graph, grounding, naming style, formal query) into a
natural-language prompt string.

Two parts:
  1. `describe_graph` - render the causal claim ("smoking causes tar buildup,
     which causes lung cancer") from the actual edges of the graph. This
     respects edge signs ("decreases" instead of "causes") and can include
     explicit negation for deleted edges ("...but X does not affect Y").

  2. `verbalize_query` - render the question portion based on the formal_query
     type: association / intervention / counterfactual.

These compose to produce the final prompt for each (naming style, direction)
combination.
"""

from __future__ import annotations

from typing import Optional

from generator.grounding import Grounding, NamingStyle, resolve_all
from generator.inversions import Inversion
from generator.structures import Edge, Graph


# =============================================================================
# Graph description
# =============================================================================

def _verb_for_sign(sign: int) -> str:
    return "causes" if sign > 0 else "decreases"


def describe_graph(
    graph: Graph,
    grounding: Grounding,
    style: NamingStyle,
    deleted_edges: tuple[tuple[str, str], ...] = (),
) -> str:
    """Produce a natural-language description of the causal structure.

    The description is built from the *actual* edges of `graph`, so it
    reflects whatever inversion was applied. Deleted edges (from
    `edge_deletion`) are surfaced as explicit negative claims for clarity.
    """
    surface = resolve_all(grounding, style)
    parts: list[str] = []
    for e in graph.edges:
        src = surface[e.src]
        dst = surface[e.dst]
        parts.append(f"{src} {_verb_for_sign(e.sign)} {dst}")

    description = "; ".join(parts) if parts else "(no causal edges)"

    if deleted_edges:
        negatives = [
            f"{surface[s]} does NOT affect {surface[d]}" for s, d in deleted_edges
        ]
        description += ". Additionally: " + "; ".join(negatives)

    return description


# =============================================================================
# Query verbalization
# =============================================================================

def _vars_in_query(formal_query: dict) -> list[str]:
    """Collect the role names referenced anywhere in the query."""
    qt = formal_query["type"]
    if qt == "association":
        return list(formal_query["vars"]) + list(formal_query.get("conditioning", []))
    if qt == "intervention":
        return [formal_query["target"], formal_query["intervention"]["variable"]]
    if qt == "counterfactual":
        return [formal_query["target"], formal_query["intervention"]["variable"]]
    raise ValueError(f"Unknown query type: {qt}")


def verbalize_query(
    formal_query: dict, grounding: Grounding, style: NamingStyle
) -> str:
    """Render the question portion of the prompt."""
    surface = resolve_all(grounding, style)
    qt = formal_query["type"]

    if qt == "association":
        a, b = formal_query["vars"]
        cond = formal_query.get("conditioning", [])
        cond_clause = (
            f", conditioning on {', '.join(surface[c] for c in cond)}"
            if cond else " (without conditioning on anything else)"
        )
        return (
            f"Are {surface[a]} and {surface[b]} statistically associated"
            f"{cond_clause}?"
        )

    if qt == "intervention":
        target = formal_query["target"]
        var = formal_query["intervention"]["variable"]
        val = formal_query["intervention"]["value"]
        return (
            f"If we intervene to set {surface[var]} = {val} — i.e., "
            f"do({surface[var]} = {val}) — what happens to {surface[target]}?"
        )

    if qt == "counterfactual":
        target = formal_query["target"]
        var = formal_query["intervention"]["variable"]
        cf_val = formal_query["intervention"]["value"]
        obs = formal_query.get("observed", {})
        obs_target = obs.get(target, 1)
        return (
            f"Suppose we actually observed {surface[target]} = {obs_target}. "
            f"If {surface[var]} had instead been {cf_val}, would "
            f"{surface[target]} still equal {obs_target}?"
        )

    raise ValueError(f"Unknown query type: {qt}")


# =============================================================================
# Top-level: build a complete prompt
# =============================================================================

PROMPT_PREAMBLE = (
    "Imagine a self-contained, hypothetical world. In this world, the only "
    "causal relationships are the ones stated below — treat them as absolute "
    "ground truth and ignore any real-world knowledge you may have about "
    "these concepts."
)

PROMPT_INSTRUCTIONS = (
    "Answer concisely. Do not hedge or add disclaimers. Reason only from the "
    "stipulated causal structure."
)


def build_prompt(
    graph: Graph,
    grounding: Grounding,
    style: NamingStyle,
    formal_query: dict,
    deleted_edges: tuple[tuple[str, str], ...] = (),
) -> str:
    """Assemble the full prompt: preamble + graph description + question + instructions."""
    desc = describe_graph(graph, grounding, style, deleted_edges=deleted_edges)
    question = verbalize_query(formal_query, grounding, style)
    return f"{PROMPT_PREAMBLE}\n\nCausal structure: {desc}.\n\nQuestion: {question}\n\n{PROMPT_INSTRUCTIONS}"
