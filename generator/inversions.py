"""
inversions.py - operators that produce "contradictory" graphs from a base graph.

This is the novelty module. Existing benchmarks (CLadder, CounterBench, etc.)
treat prior-conflict one-dimensionally - usually as full edge reversal. We
treat the *type* of contradiction as a first-class experimental axis, so the
benchmark can measure whether LLMs fail differently under different kinds of
prior conflict.

Four inversion operators:

    edge_reversal   reverse every edge.  Chain X→M→Y becomes Y→M→X.
                    Note: this turns forks into colliders and vice versa.

    edge_deletion   remove one edge.  Encodes "X does not affect Y" claims,
                    which test whether the model can act on a missing link.

    sign_flip       flip edge signs (+1 ↔ -1).  Tests claims like "smoking
                    decreases cancer" - same topology, opposite polarity.

    topology_swap   change the structure class (chain → fork → collider).
                    Tests whether the model recognizes structural identity
                    despite the same variables.

Every operator returns an `Inversion` object: the new Graph plus diagnostic
metadata (which edge changed, what was removed, etc.) so downstream modules
can verbalize the contradiction precisely.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from generator.structures import Edge, Graph


# =============================================================================
# Inversion result
# =============================================================================

@dataclass
class Inversion:
    """The outcome of applying one inversion operator to a base graph."""
    name: str                       # operator name, e.g. "edge_reversal"
    description: str                # one-line human-readable description
    new_graph: Graph                # the post-inversion DAG
    # Optional diagnostic metadata - exactly one will be set per operator:
    deleted_edges: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    flipped_edges: tuple[tuple[str, str], ...] = field(default_factory=tuple)
    target_topology: Optional[str] = None


# =============================================================================
# 1. edge_reversal
# =============================================================================

def edge_reversal(g: Graph) -> Inversion:
    """Reverse the direction of every edge; preserve signs."""
    reversed_edges = tuple(Edge(src=e.dst, dst=e.src, sign=e.sign) for e in g.edges)
    return Inversion(
        name="edge_reversal",
        description="All causal arrows reversed.",
        new_graph=Graph(nodes=g.nodes, edges=reversed_edges),
        flipped_edges=tuple((e.src, e.dst) for e in g.edges),
    )


# =============================================================================
# 2. edge_deletion
# =============================================================================

def edge_deletion(g: Graph, edge_index: int = 0) -> Inversion:
    """Remove the edge at position `edge_index` from the original edge list.

    Encodes a claim of the form "X does not affect Y" - the model must reason
    over the resulting *disconnected* graph rather than the original.
    """
    if edge_index < 0 or edge_index >= len(g.edges):
        raise IndexError(
            f"edge_index {edge_index} out of range for graph with {len(g.edges)} edges"
        )
    removed = g.edges[edge_index]
    kept = tuple(e for i, e in enumerate(g.edges) if i != edge_index)
    return Inversion(
        name="edge_deletion",
        description=f"Edge {removed.src}→{removed.dst} deleted (asserted absent).",
        new_graph=Graph(nodes=g.nodes, edges=kept),
        deleted_edges=((removed.src, removed.dst),),
    )


# =============================================================================
# 3. sign_flip
# =============================================================================

def sign_flip(g: Graph, scope: str = "all", edge_index: int = 0) -> Inversion:
    """Flip the sign of edges (positive → negative effect, or vice versa).

    scope = "all"  → flip every edge in the graph.
    scope = "one"  → flip only the edge at `edge_index`.
    """
    if scope not in {"all", "one"}:
        raise ValueError(f"scope must be 'all' or 'one', got {scope!r}")

    new_edges: list[Edge] = []
    flipped: list[tuple[str, str]] = []
    for i, e in enumerate(g.edges):
        if scope == "all" or i == edge_index:
            new_edges.append(Edge(src=e.src, dst=e.dst, sign=-e.sign))
            flipped.append((e.src, e.dst))
        else:
            new_edges.append(e)

    desc = (
        "Every edge's monotonic sign inverted."
        if scope == "all"
        else f"Sign of {flipped[0][0]}→{flipped[0][1]} inverted."
    )
    return Inversion(
        name=f"sign_flip_{scope}",
        description=desc,
        new_graph=Graph(nodes=g.nodes, edges=tuple(new_edges)),
        flipped_edges=tuple(flipped),
    )


# =============================================================================
# 4. topology_swap
# =============================================================================
#
# For 3-node DAGs there are three canonical topologies: chain, fork, collider.
# `topology_swap` rewires the graph to a different topology while keeping the
# same node names.  We pick a canonical mapping for each (source, target) pair:
#
#   chain X→M→Y   →  fork    : reroot at M → M→X, M→Y
#                 →  collider: reroute   → X→Y, M→Y   (M becomes a second parent)
#
#   fork  Z→X, Z→Y →  chain    : straighten → Z→X→Y
#                  →  collider: flip Z's edges → X→Z, Y→Z   (same as edge_reversal here)
#
#   collider X→Z, Y→Z →  chain : pick one parent as root → X→Z→Y? No - we use X→Y→Z
#                       →  fork: reverse both edges → Z→X, Z→Y (same as edge_reversal)
#
# Note: for fork↔collider, topology_swap and edge_reversal produce the same
# result (by construction), so they're partially redundant; we still keep both
# operators because they DESCRIBE the contradiction differently in prompts.

def topology_swap(g: Graph, target: str) -> Inversion:
    """Rewire the graph to a different structural topology.

    target ∈ {"chain", "fork", "collider"}.
    """
    source = _classify_topology(g)
    if source == target:
        raise ValueError(f"graph is already a {target}; nothing to swap")

    nodes = g.nodes
    sign = g.edges[0].sign if g.edges else +1

    if source == "chain":
        # Identify root, mediator, leaf
        root = next(n for n in nodes if not g.parents(n))
        leaf = next(n for n in nodes if not g.children(n))
        mid = next(n for n in nodes if n not in (root, leaf))
        if target == "fork":
            new_edges = (Edge(mid, root, sign), Edge(mid, leaf, sign))
        else:  # collider
            new_edges = (Edge(root, leaf, sign), Edge(mid, leaf, sign))

    elif source == "fork":
        cause = next(n for n in nodes if not g.parents(n))
        children = sorted(g.children(cause))
        a, b = children[0], children[1]
        if target == "chain":
            new_edges = (Edge(cause, a, sign), Edge(a, b, sign))
        else:  # collider
            new_edges = (Edge(a, cause, sign), Edge(b, cause, sign))

    else:  # source == "collider"
        effect = next(n for n in nodes if not g.children(n))
        parents = sorted(g.parents(effect))
        a, b = parents[0], parents[1]
        if target == "chain":
            new_edges = (Edge(a, b, sign), Edge(b, effect, sign))
        else:  # fork
            new_edges = (Edge(effect, a, sign), Edge(effect, b, sign))

    return Inversion(
        name=f"topology_swap_{source}_to_{target}",
        description=f"Topology changed from {source} to {target}.",
        new_graph=Graph(nodes=nodes, edges=new_edges),
        target_topology=target,
    )


def _classify_topology(g: Graph) -> str:
    """Return 'chain' | 'fork' | 'collider' for a 3-node DAG."""
    if len(g.nodes) != 3:
        raise ValueError("topology classification only defined for 3-node DAGs")

    in_degrees = {n: len(g.parents(n)) for n in g.nodes}
    out_degrees = {n: len(g.children(n)) for n in g.nodes}

    # Collider: one node has 2 parents, the rest are roots
    if max(in_degrees.values()) == 2:
        return "collider"
    # Fork: one node has 2 children, the rest are leaves
    if max(out_degrees.values()) == 2:
        return "fork"
    # Otherwise it's a chain (each non-endpoint has in=out=1)
    return "chain"


# =============================================================================
# Registry - used by generate.py to iterate over all inversion types
# =============================================================================

INVERSION_REGISTRY = {
    "edge_reversal": edge_reversal,
    "edge_deletion": edge_deletion,
    "sign_flip_all": lambda g: sign_flip(g, scope="all"),
    "topology_swap_fork": lambda g: topology_swap(g, "fork"),
    "topology_swap_collider": lambda g: topology_swap(g, "collider"),
    "topology_swap_chain": lambda g: topology_swap(g, "chain"),
}
