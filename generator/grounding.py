"""
grounding.py - load the grounding library from YAML and provide
sampling utilities.

A "grounding" maps abstract structural roles (X, M, Y / Z, X, Y / X, Y, Z) to
concrete words. Each grounding carries a domain tag and a prior-strength
estimate so we can analyze model behavior conditional on the prior.

The grounding library now lives in an external YAML file at
`data/groundings.yaml` so it can be curated independently of the code.

A "naming style" controls *how* the grounding appears in the prompt:

    grounded   →  the real concept name      ("smoking")
    letters    →  the abstract role letter    ("X")
    nonsense   →  a made-up token             ("zorp")
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Literal, Optional

import yaml

NamingStyle = Literal["grounded", "letters", "nonsense"]
Structure = Literal["chain", "fork", "collider"]
PriorStrength = Literal["high", "medium", "low"]


# =============================================================================
# Grounding dataclass
# =============================================================================

@dataclass
class Grounding:
    """A mapping from abstract roles to a concrete vocabulary.

    Two flavors:
      - Canonical motif (the default): `structure` names one of the 9 motifs;
        the graph is built by the motif factory with role keys (X/M/Y, ...),
        and a hand-written balanced query suite is used.
      - Arbitrary DAG (`edges` is set): for external / synthetic / full-network
        groundings. The graph is built directly from `edges`, and a balanced
        query suite is generated dynamically (generator/dynamic_queries.py).
        For these, `role_map` keys are the graph's own node names.
    """
    name: str
    structure: Structure
    domain: str
    prior_strength: PriorStrength
    role_map: dict[str, str]       # {"X": "smoking", "M": "tar_buildup", "Y": "lung_cancer"}
    nonsense_map: dict[str, str]   # filled in deterministically at load time
    notes: Optional[str] = None
    # Set only for arbitrary-DAG groundings: list of [src, dst, sign] over the
    # node names that appear as keys in role_map. None ⇒ canonical motif.
    edges: Optional[list[list]] = None


# =============================================================================
# Nonsense token pool
# =============================================================================
# We keep a pool of 3-token nonsense triples and assign them deterministically
# by position within each structure. The pool is sized larger than the library
# so a single structure can have many distinct nonsense groundings.

NONSENSE_TRIPLES_3: list[tuple[str, str, str]] = [
    ("zorp", "quib", "frell"),
    ("blix", "mero", "plop"),
    ("snurk", "dax", "vex"),
    ("glim", "trib", "fonk"),
    ("dren", "ploy", "varn"),
    ("twix", "klop", "jurn"),
    ("wend", "barg", "miln"),
    ("vorp", "lask", "thrim"),
    ("krell", "munt", "ploxy"),
    ("flarn", "drib", "yoke"),
    ("zog", "perk", "tilm"),
    ("brim", "flox", "snail"),
    ("morn", "wisk", "qual"),
    ("tarn", "blop", "vex2"),
    ("drix", "yorn", "klat"),
    ("plib", "morv", "flask"),
    ("strel", "bonk", "wim"),
    ("garr", "phix", "snol"),
    ("vrim", "tock", "loon"),
    ("brell", "jox", "wend2"),
    ("trax", "milv", "ploxe"),
    ("snog", "purl", "blink"),
    ("vorl", "tisk", "merg"),
    ("plib2", "norl", "kresh"),
    ("yorth", "dwev", "blat"),
    ("crux", "tink", "fop"),
    ("brog", "lath", "snux"),
    ("zilm", "varp", "dronk"),
    ("plox", "merv", "snerk"),
    ("falk", "tron", "wisp"),
    ("blark", "merg2", "phon"),
    ("klorn", "vesp", "trib2"),
    ("snoot", "barv", "fline"),
]


def nonsense_for(index: int) -> tuple[str, str, str]:
    """Return a deterministic 3-token nonsense triple, indexed cyclically."""
    return NONSENSE_TRIPLES_3[index % len(NONSENSE_TRIPLES_3)]


def _build_nonsense_map(role_keys: list[str], index: int) -> dict[str, str]:
    """Assign a distinct nonsense token to every role key.

    For ≤3 roles, uses the index-th nonsense triple directly. For motifs with
    more roles (IV, front-door, M-bias, diamond), extends the triple with
    suffixed tokens so each role still gets a unique word.
    """
    triple = list(nonsense_for(index))
    tokens = list(triple)
    while len(tokens) < len(role_keys):
        # e.g. zorp → zorp4, zorp5, ... - deterministic and collision-free
        tokens.append(f"{triple[0]}{len(tokens)}")
    return {key: tokens[i] for i, key in enumerate(role_keys)}


# =============================================================================
# YAML loading
# =============================================================================

_DEFAULT_YAML_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "data",
    "groundings.yaml",
)


# Canonical role-key set for each named motif. Mirrors the factory signatures
# in structures.py. Adding a motif here + there is all that's needed to make it
# loadable from YAML.
MOTIF_ROLE_KEYS: dict[str, set[str]] = {
    "chain":                 {"X", "M", "Y"},
    "fork":                  {"Z", "X", "Y"},
    "collider":              {"X", "Y", "Z"},
    "confounder":            {"Z", "X", "Y"},
    "mediator":              {"X", "M", "Y"},
    "instrumental_variable": {"Z", "X", "Y", "U"},
    "front_door":            {"X", "M", "Y", "U"},
    "m_bias":                {"X", "Y", "M", "U1", "U2"},
    "diamond":               {"X", "A", "B", "Y"},
}


def _validate_raw(raw: dict, idx: int) -> None:
    """Cheap structural validation; raises on missing/wrong fields."""
    required = {"name", "structure", "domain", "prior_strength", "roles"}
    missing = required - set(raw)
    if missing:
        raise ValueError(f"Grounding #{idx} missing fields: {sorted(missing)}")
    if raw["prior_strength"] not in ("high", "medium", "low"):
        raise ValueError(
            f"Grounding {raw['name']!r}: invalid prior_strength {raw['prior_strength']!r}"
        )

    if raw.get("edges") is not None:
        # Arbitrary-DAG grounding: role keys are the graph's own node names;
        # every edge endpoint must be a declared node. Structure is a free
        # label (e.g. a network name), not restricted to the motif canon.
        node_keys = set(raw["roles"].keys())
        for e in raw["edges"]:
            if len(e) < 2 or e[0] not in node_keys or e[1] not in node_keys:
                raise ValueError(
                    f"Grounding {raw['name']!r}: edge {e!r} references a node "
                    f"not in roles {sorted(node_keys)}"
                )
        return

    # Canonical motif: structure must be known and roles must match its keys.
    if raw["structure"] not in MOTIF_ROLE_KEYS:
        raise ValueError(
            f"Grounding {raw['name']!r}: invalid structure {raw['structure']!r}. "
            f"Known: {sorted(MOTIF_ROLE_KEYS)}"
        )
    expected_keys = MOTIF_ROLE_KEYS[raw["structure"]]
    if set(raw["roles"].keys()) != expected_keys:
        raise ValueError(
            f"Grounding {raw['name']!r}: roles must be {sorted(expected_keys)}, "
            f"got {sorted(raw['roles'].keys())}"
        )


def load_groundings(path: Optional[str] = None) -> list[Grounding]:
    """Load and validate all groundings from a YAML file.

    Returns a list of Grounding objects with nonsense_map deterministically
    assigned per-structure (i.e., the N-th chain grounding always gets the
    N-th nonsense triple, independent of run-time options).
    """
    yaml_path = path or _DEFAULT_YAML_PATH
    if not os.path.exists(yaml_path):
        raise FileNotFoundError(f"Groundings YAML not found at: {yaml_path}")

    with open(yaml_path, "r") as f:
        data = yaml.safe_load(f)

    if not isinstance(data, dict) or "groundings" not in data:
        raise ValueError(
            f"YAML at {yaml_path} must contain a top-level 'groundings:' key."
        )

    raw_entries = data["groundings"]
    if not isinstance(raw_entries, list):
        raise ValueError("'groundings' must be a list of entries.")

    names_seen: set[str] = set()
    library: list[Grounding] = []
    per_structure_idx: dict[str, int] = {}

    for i, raw in enumerate(raw_entries):
        _validate_raw(raw, i)
        if raw["name"] in names_seen:
            raise ValueError(f"Duplicate grounding name: {raw['name']!r}")
        names_seen.add(raw["name"])

        s = raw["structure"]
        idx = per_structure_idx.get(s, 0)
        per_structure_idx[s] = idx + 1

        # Deterministic nonsense assignment: N-th grounding of a structure gets
        # the N-th nonsense triple. Motifs with >3 roles get the triple extended
        # with suffixed tokens so every role has a distinct nonsense word.
        role_keys = list(raw["roles"].keys())
        nonsense_map = _build_nonsense_map(role_keys, idx)

        library.append(Grounding(
            name=raw["name"],
            structure=s,
            domain=raw["domain"],
            prior_strength=raw["prior_strength"],
            role_map=raw["roles"],
            nonsense_map=nonsense_map,
            notes=raw.get("notes"),
            edges=raw.get("edges"),
        ))

    return library


# =============================================================================
# Public access + sampling
# =============================================================================
# Loaded once at import time. Callers can also rebuild with a different path
# or sample subsets via the helpers below.

GROUNDING_LIBRARY: list[Grounding] = load_groundings()


def groundings_for(structure: Structure) -> list[Grounding]:
    """All groundings whose abstract structure matches `structure`."""
    return [g for g in GROUNDING_LIBRARY if g.structure == structure]


def sample_groundings(
    structure: Structure,
    n: Optional[int],
    seed: int,
) -> list[Grounding]:
    """Return up to `n` groundings of the given structure.

    If n is None or n >= len(pool), the whole pool is returned (in YAML order).
    Otherwise, `n` are picked with a seeded random sample so runs are
    reproducible.
    """
    pool = groundings_for(structure)
    if n is None or n >= len(pool):
        return pool
    rng = random.Random(seed)
    # Use sorted by name first so the seed produces a stable result across
    # YAML reorderings.
    pool_sorted = sorted(pool, key=lambda g: g.name)
    return rng.sample(pool_sorted, n)


def library_summary() -> dict[str, int]:
    """Return {structure: count} of available groundings (all motifs)."""
    from collections import Counter
    return dict(Counter(g.structure for g in GROUNDING_LIBRARY))


# =============================================================================
# Naming-style resolver
# =============================================================================

def resolve_name(role: str, grounding: Grounding, style: NamingStyle) -> str:
    """Return the surface form of `role` under the chosen naming style."""
    if style == "grounded":
        # Convert snake_case to a human-readable phrase ("tar_buildup" → "tar buildup")
        return grounding.role_map[role].replace("_", " ")
    if style == "letters":
        return role
    if style == "nonsense":
        return grounding.nonsense_map[role]
    raise ValueError(f"Unknown naming style: {style!r}")


def resolve_all(grounding: Grounding, style: NamingStyle) -> dict[str, str]:
    """Return the full role→surface-form map for a given naming style."""
    return {role: resolve_name(role, grounding, style) for role in grounding.role_map}
