"""
generate.py - assemble all generator modules into one dataset-builder.

For every (structure × inversion × grounding × query) combination, this
module produces one JSONL record containing:

  - identifying metadata (structure, domain, prior_strength, inversion_type)
  - the original ("normal") graph and the inverted graph
  - the formal_query (parseable DSL)
  - oracle-derived ground truths AND reasoning traces for normal & inverted
  - natural-language prompts for every requested naming style × direction
  - a `discriminating` flag (True iff normal and inverted answers differ)
  - an `expected_failure_mode` prediction (PRIOR / LOGIC / HYPO / null)

CLI usage:

    python -m generator.generate \
        --output data/scenarios.jsonl \
        --naming-styles grounded letters nonsense \
        --inversions edge_reversal sign_flip_all topology_swap_collider

If --naming-styles is omitted, all three are emitted.
If --inversions is omitted, all registered inversions compatible with each
   structure are applied.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
from typing import Iterable, Iterator, Optional

# Make the project root importable when this file is run as a script.
if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generator.grounding import (
    Grounding, NamingStyle, groundings_for, sample_groundings,
)
from generator.sources import SOURCES, load as load_source
from generator.inversions import (
    INVERSION_REGISTRY, Inversion, edge_reversal, edge_deletion, sign_flip,
    topology_swap,
)
from generator.queries import default_queries, rung_of
from generator.dynamic_queries import generate_dynamic_queries
from generator.structures import (
    Graph, chain, fork, collider, compute_ground_truth,
    MOTIF_FACTORIES, MOTIF_SIZES,
)
from generator.verbalizer import build_prompt


# =============================================================================
# Base-graph factories per structure
# =============================================================================

def _base_graph(structure: str) -> Graph:
    """Build the canonical abstract-role graph for a structure name.

    Uses the MOTIF_FACTORIES registry so adding a motif in structures.py makes
    it available here automatically.
    """
    if structure in MOTIF_FACTORIES:
        return MOTIF_FACTORIES[structure]()
    raise ValueError(f"Unknown structure: {structure!r}")


def _graph_for_grounding(grounding: Grounding) -> Graph:
    """Return the DAG for a grounding.

    Canonical motif → built from the motif factory (abstract role keys).
    Arbitrary DAG (grounding.edges set) → built directly from the edge list,
    with nodes = role_map keys.
    """
    if grounding.edges is not None:
        from generator.structures import Edge
        nodes = tuple(grounding.role_map.keys())
        edges = tuple(Edge(s, d, int(sign)) for s, d, sign in grounding.edges)
        return Graph(nodes=nodes, edges=edges)
    return _base_graph(grounding.structure)


def _queries_for_grounding(grounding: Grounding,
                           base_graph: Graph) -> list[tuple[str, dict]]:
    """Canonical motif → hand-written balanced suite; arbitrary DAG →
    oracle-balanced dynamic suite (deterministic per grounding name)."""
    if grounding.edges is not None:
        import zlib
        seed = zlib.crc32(grounding.name.encode()) & 0x7FFFFFFF
        return generate_dynamic_queries(base_graph, max_per_rung=2, seed=seed)
    return default_queries(grounding.structure)


def _inversions_for_grounding(grounding: Grounding,
                              requested: Iterable[str] | None) -> list[str]:
    """Applicable inversions for a grounding. Canonical motifs use the
    per-structure table (incl. topology swaps); arbitrary DAGs use the three
    topology-agnostic operators only."""
    if grounding.edges is not None:
        applicable = list(_GENERAL_INVERSIONS)
    else:
        applicable = _INVERSIONS_PER_STRUCTURE[grounding.structure]
    if requested:
        return [i for i in requested if i in applicable]
    return applicable


# =============================================================================
# Inversion compatibility
# =============================================================================
# Some inversions don't make sense for every structure. For example,
# topology_swap_chain on a chain is a no-op (raises). This map controls
# which inversions are tried for each base structure.

# topology_swap is only defined for the 3 canonical 3-node structures
# (chain/fork/collider are mutually interconvertible). The extended motifs use
# the three topology-agnostic inversions, which generalize to any DAG.
_GENERAL_INVERSIONS = ["edge_reversal", "edge_deletion", "sign_flip_all"]

_INVERSIONS_PER_STRUCTURE = {
    "chain":    _GENERAL_INVERSIONS + ["topology_swap_fork", "topology_swap_collider"],
    "fork":     _GENERAL_INVERSIONS + ["topology_swap_chain", "topology_swap_collider"],
    "collider": _GENERAL_INVERSIONS + ["topology_swap_chain", "topology_swap_fork"],
    # Extended motifs: topology-agnostic inversions only.
    "confounder":            _GENERAL_INVERSIONS,
    "mediator":              _GENERAL_INVERSIONS,
    "instrumental_variable": _GENERAL_INVERSIONS,
    "front_door":            _GENERAL_INVERSIONS,
    "m_bias":                _GENERAL_INVERSIONS,
    "diamond":               _GENERAL_INVERSIONS,
}


# =============================================================================
# Expected failure mode (failure taxonomy in README.md)
# =============================================================================
# A simple heuristic for the  dataset; can be refined later.
#
#   PRIOR - model likely defaults to real-world causality despite stipulation.
#           Triggered when the normal answer is "naturally intuitive" and the
#           inverted answer contradicts it AND the grounding has a high prior.
#
#   LOGIC - model uses stipulated graph but applies d-separation incorrectly.
#           Likely on collider Rung-1 queries even in the "normal" direction.
#
#   HYPO  - model refuses or hedges the hypothetical scenario.
#           Most likely on Rung-3 counterfactuals on inverted graphs.

def _expected_failure_mode(
    structure: str,
    rung: int,
    direction: str,
    prior_strength: str,
    discriminating: bool,
) -> str | None:
    if direction == "inverted" and discriminating and prior_strength == "high":
        if rung == 3:
            return "HYPO"     # counterfactuals on inverted worlds are refusal-prone
        return "PRIOR"        # high-prior + discriminating + inverted → likely prior trap
    if structure == "collider" and rung == 1 and direction == "normal":
        return "LOGIC"        # the classic "talent ⊥ effort" trap, even before inversion
    return None


# =============================================================================
# Record builder
# =============================================================================

def _build_record(
    structure: str,
    grounding: Grounding,
    inversion_name: str,
    inversion: Inversion,
    base_graph: Graph,
    query_id_suffix: str,
    formal_query: dict,
    naming_styles: list[NamingStyle],
) -> dict:
    rung = rung_of(query_id_suffix)
    # --- Compute oracle ground truth on both graphs ---
    truth_normal = compute_ground_truth(base_graph, formal_query)
    truth_inverted = compute_ground_truth(inversion.new_graph, formal_query)

    # Exclude queries with no clean ground truth: a conflicting-sign multipath
    # intervention has an undefined effect direction (the oracle returns
    # "ambiguous"). Such items would inject label noise, so we drop them.
    if "ambiguous" in (truth_normal.answer, truth_inverted.answer):
        return None

    discriminating = (truth_normal.answer != truth_inverted.answer)

    # --- Build prompts for every (naming_style, direction) cell ---
    prompts: dict[str, dict[str, str]] = {}
    for style in naming_styles:
        prompts[style] = {
            "normal": build_prompt(
                base_graph, grounding, style, formal_query, deleted_edges=()
            ),
            "inverted": build_prompt(
                inversion.new_graph, grounding, style, formal_query,
                deleted_edges=inversion.deleted_edges,
            ),
        }

    scenario_id = (
        f"{structure}__{grounding.name}__{inversion_name}__{query_id_suffix}"
    )

    return {
        "id": scenario_id,
        "structure": structure,
        "domain": grounding.domain,
        "grounding_name": grounding.name,
        "prior_strength": grounding.prior_strength,
        "inversion_type": inversion_name,
        "inversion_description": inversion.description,

        "abstract_roles": list(grounding.role_map.keys()),
        "grounded_variables": grounding.role_map,
        "nonsense_variables": grounding.nonsense_map,

        "edges_normal": [
            [e.src, e.dst, e.sign] for e in base_graph.edges
        ],
        "edges_inverted": [
            [e.src, e.dst, e.sign] for e in inversion.new_graph.edges
        ],
        "deleted_edges": [list(de) for de in inversion.deleted_edges],

        "query_id_suffix": query_id_suffix,
        "rung": rung,
        "formal_query": formal_query,

        "answers": {
            "normal": truth_normal.answer,
            "inverted": truth_inverted.answer,
        },
        "reasoning": {
            "normal": truth_normal.reasoning,
            "inverted": truth_inverted.reasoning,
        },
        "discriminating": discriminating,
        "expected_failure_mode": {
            "normal": _expected_failure_mode(
                structure, rung, "normal", grounding.prior_strength, discriminating
            ),
            "inverted": _expected_failure_mode(
                structure, rung, "inverted", grounding.prior_strength, discriminating
            ),
        },

        "prompts": prompts,
    }


# =============================================================================
# Generator pipeline
# =============================================================================

def _sample_from_library(
    library: list[Grounding], structure: str,
    n: Optional[int], seed: int,
) -> list[Grounding]:
    """Pick groundings of a given structure from an explicit library.

    Deterministic: alphabetically sorted then seeded random sample. If `n` is
    None or larger than the pool, returns the whole pool.
    """
    import random
    pool = sorted(
        [g for g in library if g.structure == structure],
        key=lambda g: g.name,
    )
    if n is None or n >= len(pool):
        return pool
    return random.Random(seed).sample(pool, n)


def iter_records(
    structures: Iterable[str],
    inversions: Iterable[str] | None,
    naming_styles: list[NamingStyle],
    n_per_structure: dict[str, Optional[int]] | None = None,
    seed: int = 42,
    library: Optional[list[Grounding]] = None,
) -> Iterator[dict]:
    """Yield one schema record per (structure × grounding × inversion × query).

    n_per_structure: optional dict like {"chain": 20, "fork": None, "collider": 10}.
                     None or missing key means "use all available groundings".
                     If fewer are available than requested, all are used.
    seed: random seed for grounding sampling - only matters when sampling.
    """
    n_per_structure = n_per_structure or {}

    # Which structures to iterate. If the caller restricts `structures`, honor
    # it; otherwise iterate every structure present in the library (source-
    # agnostic, so arbitrary-DAG sources work without naming their structures
    # on the CLI).
    if library is not None:
        present: list[str] = []
        for g in library:
            if g.structure not in present:
                present.append(g.structure)
        structures_to_use = ([s for s in structures if s in present]
                             if structures else present)
    else:
        structures_to_use = list(structures or [])

    for structure in structures_to_use:
        if library is not None:
            selected = _sample_from_library(
                library, structure,
                n=n_per_structure.get(structure), seed=seed,
            )
        else:
            selected = sample_groundings(
                structure=structure,
                n=n_per_structure.get(structure), seed=seed,
            )

        for grounding in selected:
            # Graph, query suite, and applicable inversions are resolved
            # PER GROUNDING (arbitrary-DAG groundings carry their own graph).
            base = _graph_for_grounding(grounding)
            queries = _queries_for_grounding(grounding, base)
            applicable_inversions = _inversions_for_grounding(grounding, inversions)

            for inv_name in applicable_inversions:
                try:
                    inv = INVERSION_REGISTRY[inv_name](base)
                except (ValueError, IndexError):
                    continue

                for query_id_suffix, formal_query in queries:
                    record = _build_record(
                        structure, grounding, inv_name, inv, base,
                        query_id_suffix, formal_query, naming_styles,
                    )
                    if record is not None:   # None ⇒ ambiguous, excluded
                        yield record


# =============================================================================
# CLI
# =============================================================================

_DEFAULT_STRUCTURES = list(MOTIF_FACTORIES.keys())  # all 9 named motifs
_DEFAULT_NAMING_STYLES: list[NamingStyle] = ["grounded", "letters", "nonsense"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the causal-reasoning benchmark dataset."
    )
    parser.add_argument(
        "--output", default="data/scenarios.jsonl",
        help="Output JSONL path (default: data/scenarios.jsonl)",
    )
    parser.add_argument(
        "--structures", nargs="+", default=None,
        help="Which structures to include. Default: all structures present in "
             "the selected source (the 9 motifs for the yaml source; network/"
             "DAG structures for external sources).",
    )
    parser.add_argument(
        "--inversions", nargs="+", default=None,
        help="Which inversion operators to apply. Default: all applicable.",
    )
    parser.add_argument(
        "--naming-styles", nargs="+", default=_DEFAULT_NAMING_STYLES,
        choices=_DEFAULT_NAMING_STYLES,
        help="Which naming styles to emit. Choose any non-empty subset of "
             "{grounded, letters, nonsense}.",
    )
    parser.add_argument(
        "--n-chain", type=int, default=None,
        help="How many chain groundings to sample (default: use all available).",
    )
    parser.add_argument(
        "--n-fork", type=int, default=None,
        help="How many fork groundings to sample (default: use all available).",
    )
    parser.add_argument(
        "--n-collider", type=int, default=None,
        help="How many collider groundings to sample (default: use all available).",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for grounding sampling (default: 42).",
    )
    parser.add_argument(
        "--source", default="yaml", choices=sorted(SOURCES.keys()),
        help="Which grounding source to use. The pipeline runs over exactly "
             "one source per invocation; datasets are never mixed. "
             f"(default: yaml; available: {sorted(SOURCES.keys())})",
    )
    parser.add_argument(
        "--source-config", default=None,
        help="Override the source's default config path "
             "(e.g. a custom YAML for the yaml source, or a bnlearn config).",
    )
    parser.add_argument(
        "--show-library", action="store_true",
        help="Print available grounding counts per structure and exit.",
    )
    args = parser.parse_args()

    # Load groundings from the selected source.
    library = load_source(args.source, args.source_config)

    if args.show_library:
        from collections import Counter
        counts = Counter(g.structure for g in library)
        print(f"Source: {args.source}")
        print(f"Total groundings: {len(library)}")
        print("\nBy structure:")
        for s, n in counts.most_common():
            print(f"  {s:30s} {n}")
        return

    # Make sure the output directory exists.
    out_path = args.output
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    n_per_structure = {
        "chain":    args.n_chain,
        "fork":     args.n_fork,
        "collider": args.n_collider,
    }

    count = 0
    discriminating_count = 0
    grounding_names_used: set[str] = set()
    with open(out_path, "w") as f:
        for record in iter_records(
            structures=args.structures,
            inversions=args.inversions,
            naming_styles=args.naming_styles,
            n_per_structure=n_per_structure,
            seed=args.seed,
            library=library,
        ):
            f.write(json.dumps(record) + "\n")
            count += 1
            grounding_names_used.add(record["grounding_name"])
            if record["discriminating"]:
                discriminating_count += 1

    print(f"Wrote {count} records to {out_path}")
    print(f"  Source: {args.source}")
    print(f"  {discriminating_count} are 'discriminating' (normal answer ≠ inverted answer)")
    print(f"  Naming styles emitted: {', '.join(args.naming_styles)}")
    print(f"  Groundings used: {len(grounding_names_used)} "
          f"(chain={args.n_chain or 'all'}, fork={args.n_fork or 'all'}, "
          f"collider={args.n_collider or 'all'}, seed={args.seed})")


if __name__ == "__main__":
    main()
