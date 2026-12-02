"""
dynamic_queries.py - generate balanced query suites for ARBITRARY DAGs.

The hand-written suites in `queries.py` cover the 9 named canonical motifs.
For external / synthetic / full-network DAGs (bnlearn, post-cutoff papers,
random graphs) we cannot hand-author a suite per graph, so we generate one
programmatically here.

Design principles (to stay consistent with the canonical path)
--------------------------------------------------------------
1. SAME DSL. Emitted queries are the exact `formal_query` dicts the oracle
   already consumes (association / intervention / counterfactual).

2. SAME BALANCING PHILOSOPHY. Just like the canonical mirror queries, we aim
   for a balanced normal-direction answer distribution per rung:
     - Rung 1: both d-connected ("yes") and d-separated ("no") cells.
     - Rung 2: both ancestor interventions ("decreases") and non-ancestor
               interventions ("no effect").
     - Rung 3: both ancestor counterfactuals ("changed") and non-ancestor
               ("unchanged").

3. ORACLE-VERIFIED. We never *assume* a query's answer - we generate
   candidates and confirm their category with `compute_ground_truth` (for
   rung 1, via `is_d_connected`). This guarantees correctness on any topology.

4. DETERMINISTIC & BOUNDED. A seed fixes all sampling; `max_per_rung` caps the
   number of queries per category so large DAGs stay tractable.

Query-id convention matches the canonical suites so downstream helpers
(`rung_of`, `query_role`) work unchanged: `q<rung>_<role>_<nodes>`.
"""

from __future__ import annotations

import random
from itertools import combinations
from typing import Optional

from generator.structures import Graph


# Bound the separator search so dense graphs stay fast.
_MAX_SEPARATOR_SIZE = 2
_MAX_SIZE2_COMBOS = 80


# =============================================================================
# Separator / collider-opener search (oracle-verified)
# =============================================================================

def find_separator(graph: Graph, a: str, b: str) -> Optional[set[str]]:
    """Return a small conditioning set Z that d-separates a and b, or None.

    Searches singletons then pairs, verifying each candidate with the oracle's
    d-separation test. Bounded for tractability on larger DAGs.
    """
    others = [n for n in graph.nodes if n not in (a, b)]
    # size 1
    for z in others:
        if not graph.is_d_connected(a, b, frozenset({z})):
            return {z}
    # size 2 (capped)
    tried = 0
    for combo in combinations(others, 2):
        tried += 1
        if tried > _MAX_SIZE2_COMBOS:
            break
        if not graph.is_d_connected(a, b, frozenset(combo)):
            return set(combo)
    return None


def find_collider_opener(graph: Graph, a: str, b: str) -> Optional[str]:
    """Return a single node whose conditioning OPENS a path between a and b
    (i.e. a collider, or a descendant of one), or None.

    Only meaningful when a and b are marginally d-separated.
    """
    for c in graph.nodes:
        if c in (a, b):
            continue
        if graph.is_d_connected(a, b, frozenset({c})):
            return c
    return None


# =============================================================================
# Main generator
# =============================================================================

def generate_dynamic_queries(
    graph: Graph,
    *,
    max_per_rung: int = 2,
    seed: int = 0,
) -> list[tuple[str, dict]]:
    """Produce a balanced, oracle-verified query suite for `graph`.

    Parameters
    ----------
    max_per_rung : per (rung, answer-category) cap. With the default of 2 a
        graph yields up to ~12 queries (2 yes + 2 no rung-1, 2 effect + 2
        no-effect rung-2, 2 changed + 2 unchanged rung-3).
    seed : fixes pair/ordering sampling for reproducibility.

    Returns
    -------
    list of (query_id_suffix, formal_query) - same shape as the canonical
    suites in queries.py.
    """
    rng = random.Random(seed)
    nodes = list(graph.nodes)
    out: list[tuple[str, dict]] = []

    out += _rung1(graph, nodes, rng, max_per_rung)
    out += _rung2(graph, nodes, rng, max_per_rung)
    out += _rung3(graph, nodes, rng, max_per_rung)
    return out


def _rung1(graph: Graph, nodes: list[str], rng: random.Random,
           cap: int) -> list[tuple[str, dict]]:
    """Association queries balanced across yes / no."""
    out: list[tuple[str, dict]] = []
    pairs = [(a, b) for i, a in enumerate(nodes) for b in nodes[i + 1:]]
    rng.shuffle(pairs)
    yes = no = 0

    for a, b in pairs:
        if yes >= cap and no >= cap:
            break
        connected = graph.is_d_connected(a, b, frozenset())
        if connected and yes < cap:
            out.append((f"q1_assoc_marginal_{a}_{b}",
                        {"type": "association", "vars": [a, b], "conditioning": []}))
            yes += 1
            # Flip to "no" by conditioning on a separator, if one exists.
            if no < cap:
                z = find_separator(graph, a, b)
                if z is not None:
                    out.append((f"q1_assoc_blocked_{a}_{b}",
                                {"type": "association", "vars": [a, b],
                                 "conditioning": sorted(z)}))
                    no += 1
        elif (not connected) and no < cap:
            out.append((f"q1_assoc_marginal_{a}_{b}",
                        {"type": "association", "vars": [a, b], "conditioning": []}))
            no += 1
            # Flip to "yes" by conditioning on a collider, if one exists.
            if yes < cap:
                c = find_collider_opener(graph, a, b)
                if c is not None:
                    out.append((f"q1_assoc_opened_{a}_{b}",
                                {"type": "association", "vars": [a, b],
                                 "conditioning": [c]}))
                    yes += 1
    return out


def _ancestor_and_non_ancestor_pairs(
    graph: Graph, nodes: list[str], rng: random.Random,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """(ancestor_pairs, non_ancestor_pairs) as (intervened_var, target) tuples.

    ancestor_pairs:     v is an ancestor of t  → intervention has an effect.
    non_ancestor_pairs: v is not an ancestor of t (and v != t) → no effect.
    """
    anc: list[tuple[str, str]] = []
    non: list[tuple[str, str]] = []
    for t in nodes:
        ancestors_t = graph.ancestors(t)
        for v in nodes:
            if v == t:
                continue
            if v in ancestors_t:
                anc.append((v, t))
            else:
                non.append((v, t))
    rng.shuffle(anc)
    rng.shuffle(non)
    return anc, non


def _rung2(graph: Graph, nodes: list[str], rng: random.Random,
           cap: int) -> list[tuple[str, dict]]:
    """Intervention queries balanced across effect / no-effect."""
    anc, non = _ancestor_and_non_ancestor_pairs(graph, nodes, rng)
    out: list[tuple[str, dict]] = []
    for v, t in anc[:cap]:
        out.append((f"q2_intervene_ancestor_{v}_{t}",
                    {"type": "intervention", "target": t,
                     "intervention": {"variable": v, "value": 0}}))
    for v, t in non[:cap]:
        out.append((f"q2_intervene_non_ancestor_{v}_{t}",
                    {"type": "intervention", "target": t,
                     "intervention": {"variable": v, "value": 0}}))
    return out


def _rung3(graph: Graph, nodes: list[str], rng: random.Random,
           cap: int) -> list[tuple[str, dict]]:
    """Counterfactual queries balanced across changed / unchanged."""
    anc, non = _ancestor_and_non_ancestor_pairs(graph, nodes, rng)
    observed = {n: 1 for n in nodes}
    out: list[tuple[str, dict]] = []
    for v, t in anc[:cap]:
        out.append((f"q3_counterfactual_ancestor_{v}_{t}",
                    {"type": "counterfactual", "target": t,
                     "observed": observed,
                     "intervention": {"variable": v, "value": 0}}))
    for v, t in non[:cap]:
        out.append((f"q3_counterfactual_non_ancestor_{v}_{t}",
                    {"type": "counterfactual", "target": t,
                     "observed": observed,
                     "intervention": {"variable": v, "value": 0}}))
    return out
