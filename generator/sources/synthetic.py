"""
synthetic.py - random-DAG source (Tier 4): the ZERO-PRIOR baseline.

Generates random directed acyclic graphs over abstract variable names (v1, v2,
...) at configurable sizes and edge densities, emitting each as an arbitrary-
DAG grounding (→ dynamic query generator).

Scientific role
---------------
The synthetic tier carries NO real-world causal priors at all - the variables
are meaningless tokens. It is the calibration baseline: the prior-interference
effect (direction × naming-style) should be ~0 here, because there is no prior
to interfere. Contrasting this against Tier-1's grounded effect is what lets us
attribute that effect to priors rather than to task difficulty or answer-type
asymmetry. It also probes pure structural causal reasoning on topologies that
are NOT the named textbook motifs.

Config
------
Default location: `data/sources/synthetic.yaml`. Schema:

    seed: 42
    sizes:
      - {size: 3,  count: 10, density: 0.5}
      - {size: 5,  count: 10, density: 0.4}
      - {size: 7,  count: 8,  density: 0.3}
      - {size: 10, count: 5,  density: 0.25}

    size     : number of nodes
    count    : how many random DAGs of this size to generate
    density  : probability of each extra forward edge (beyond the spine that
               guarantees weak connectivity)
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Optional

import yaml

from generator.grounding import Grounding, _build_nonsense_map

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = _PROJECT_ROOT / "data" / "sources" / "synthetic.yaml"


# =============================================================================
# Random DAG generation
# =============================================================================

def random_dag(n: int, density: float, rng: random.Random) -> tuple[list[str], list[list]]:
    """Generate a weakly-connected random DAG over n nodes.

    Acyclicity is guaranteed by only adding edges forward in a fixed
    topological order (v1 < v2 < ... < vn). Weak connectivity is guaranteed by
    giving every non-root node at least one parent ("spine"); `density` adds
    extra forward edges on top.

    Returns (nodes, edges) where edges is [[src, dst, sign], ...].
    """
    nodes = [f"v{i + 1}" for i in range(n)]
    edges: list[list] = []
    for j in range(1, n):
        # Spine edge: one random earlier node → vj (ensures connectivity).
        parent = rng.randrange(0, j)
        edges.append([nodes[parent], nodes[j], 1])
        # Extra forward edges for richer structure.
        for i in range(j):
            if i == parent:
                continue
            if rng.random() < density:
                edges.append([nodes[i], nodes[j], 1])
    return nodes, edges


# =============================================================================
# Entry point
# =============================================================================

def load_groundings(config_path: Optional[str] = None) -> list[Grounding]:
    """Read the synthetic-source config and return arbitrary-DAG Groundings."""
    cfg_path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not cfg_path.exists():
        print(f"[synthetic] config not found at {cfg_path}; returning empty.")
        return []

    with open(cfg_path) as f:
        cfg = yaml.safe_load(f) or {}

    base_seed = int(cfg.get("seed", 42))
    sizes: list[dict] = cfg.get("sizes") or []

    out: list[Grounding] = []
    per_size_idx: dict[int, int] = {}

    for tgt in sizes:
        size = int(tgt["size"])
        count = int(tgt["count"])
        density = float(tgt.get("density", 0.3))
        # Deterministic per-(size) stream so runs reproduce.
        rng = random.Random(base_seed * 1000 + size)
        for k in range(count):
            nodes, edges = random_dag(size, density, rng)
            idx = per_size_idx.get(size, 0)
            per_size_idx[size] = idx + 1
            role_map = {n: n for n in nodes}          # abstract surface = node id
            nonsense_map = _build_nonsense_map(nodes, idx)
            out.append(Grounding(
                name=f"synthetic__dag{size}__{k:03d}",
                structure=f"dag_{size}",              # size-labeled → size_class
                domain="synthetic",
                prior_strength="none",                # the whole point: no prior
                role_map=role_map,
                nonsense_map=nonsense_map,
                notes=f"synthetic:density={density}",
                edges=edges,
            ))
    return out
