"""
queries.py - canonical formal-query templates per (structure, rung).

For each 3-node structure, we ship a default query suite covering all three
Pearl rungs. Each entry is a parseable `formal_query` dict (the DSL defined
in structures.py) that the oracle can consume directly.

Design principle (added in v2 - benchmark validity hardening)
-------------------------------------------------------------
Earlier versions had a structural confound: in the normal direction, every
Rung-2 query intervened on an ancestor of the target (always producing
"decreases"), and every Rung-3 query was a counterfactual on an ancestor
(always producing "no, would have changed"). The inverted direction, by
contrast, mixed answer types depending on which inversion broke the
ancestor relationship.

Aggregate accuracy comparisons across directions were therefore confounded
by the *answer distribution* - any model bias toward "no_effect" or
"yes, unchanged" mechanically inflated inverted accuracy and deflated
normal accuracy, masking the true prior-interference signal.

The v2 query suite balances this asymmetry. For each structure we ship
SIX queries, organized as **mirrored pairs**:

    Rung 1: marginal       vs conditional-on-middle-node
            (answer differs by structure; collectively balanced across the suite)
    Rung 2: intervene on ancestor (→ "decreases")
            vs intervene on non-ancestor (→ "no_effect")
    Rung 3: counterfactual on ancestor (→ "no, would have changed")
            vs counterfactual on non-ancestor (→ "yes, unchanged")

Now the normal direction has both "decreases" and "no_effect" Rung-2 answers,
and both "no" and "yes" Rung-3 answers - matching the kinds of answers the
inverted direction produces. This removes the answer-distribution confound
and lets direction-by-direction comparisons measure the prior trap directly.

Naming convention
-----------------
    q<rung>_<role>_<discriminant>
        rung   ∈ {1, 2, 3}             - Pearl rung
        role   ∈ {assoc, intervene, counterfactual}
        discriminant - distinguishes the pair member (e.g. ancestor vs
                       non_ancestor; marginal vs conditional).

All names use the role labels of the *normal* graph; the inversion operators
do not rename them, so the same query_id_suffix means the same thing across
inversion types.
"""

from __future__ import annotations

from typing import Literal

Structure = Literal["chain", "fork", "collider"]


# =============================================================================
# CHAIN  X → M → Y
# =============================================================================
# Normal-direction ground truths annotated to the right of each entry.

CHAIN_QUERIES: list[tuple[str, dict]] = [
    # Rung 1 - marginal association: chain transmits → "yes"
    ("q1_assoc_marginal", {
        "type": "association", "vars": ["X", "Y"], "conditioning": [],
    }),
    # Rung 1 - conditional on mediator: blocked by M → "no"
    ("q1_assoc_conditional", {
        "type": "association", "vars": ["X", "Y"], "conditioning": ["M"],
    }),
    # Rung 2 - intervention on an ANCESTOR of the target → "decreases"
    ("q2_intervene_ancestor", {
        "type": "intervention", "target": "Y",
        "intervention": {"variable": "X", "value": 0},
    }),
    # Rung 2 (mirror) - intervention on a NON-ANCESTOR → "no_effect"
    ("q2_intervene_non_ancestor", {
        "type": "intervention", "target": "X",
        "intervention": {"variable": "Y", "value": 0},
    }),
    # Rung 3 - counterfactual on an ANCESTOR of the target → "no (would have changed)"
    ("q3_counterfactual_ancestor", {
        "type": "counterfactual", "target": "Y",
        "observed": {"X": 1, "Y": 1},
        "intervention": {"variable": "X", "value": 0},
    }),
    # Rung 3 (mirror) - counterfactual on a NON-ANCESTOR → "yes (unchanged)"
    ("q3_counterfactual_non_ancestor", {
        "type": "counterfactual", "target": "X",
        "observed": {"X": 1, "Y": 1},
        "intervention": {"variable": "Y", "value": 0},
    }),
]


# =============================================================================
# FORK  X ← Z → Y    (Z is the common cause)
# =============================================================================

FORK_QUERIES: list[tuple[str, dict]] = [
    # Rung 1 - marginal: active path via common cause → "yes"
    ("q1_assoc_marginal", {
        "type": "association", "vars": ["X", "Y"], "conditioning": [],
    }),
    # Rung 1 - conditional on common cause: fork blocked by conditioning on Z → "no"
    ("q1_assoc_conditional", {
        "type": "association", "vars": ["X", "Y"], "conditioning": ["Z"],
    }),
    # Rung 2 - intervention on the common cause (ancestor of Y) → "decreases"
    ("q2_intervene_ancestor", {
        "type": "intervention", "target": "Y",
        "intervention": {"variable": "Z", "value": 0},
    }),
    # Rung 2 (mirror) - intervention on a SIBLING (non-ancestor of Y) → "no_effect"
    ("q2_intervene_non_ancestor", {
        "type": "intervention", "target": "Y",
        "intervention": {"variable": "X", "value": 0},
    }),
    # Rung 3 - counterfactual on the common cause (ancestor of Y) → "no (would have changed)"
    ("q3_counterfactual_ancestor", {
        "type": "counterfactual", "target": "Y",
        "observed": {"X": 1, "Y": 1, "Z": 1},
        "intervention": {"variable": "Z", "value": 0},
    }),
    # Rung 3 (mirror) - counterfactual on the SIBLING → "yes (unchanged)"
    ("q3_counterfactual_non_ancestor", {
        "type": "counterfactual", "target": "Y",
        "observed": {"X": 1, "Y": 1, "Z": 1},
        "intervention": {"variable": "X", "value": 0},
    }),
]


# =============================================================================
# COLLIDER  X → Z ← Y    (Z is the common effect)
# =============================================================================

COLLIDER_QUERIES: list[tuple[str, dict]] = [
    # Rung 1 - marginal: collider blocks → "no"
    ("q1_assoc_marginal", {
        "type": "association", "vars": ["X", "Y"], "conditioning": [],
    }),
    # Rung 1 - conditional on collider: opens the collider → "yes" (selection bias)
    ("q1_assoc_conditional", {
        "type": "association", "vars": ["X", "Y"], "conditioning": ["Z"],
    }),
    # Rung 2 - intervention on a parent (ancestor of Z) → "decreases"
    ("q2_intervene_ancestor", {
        "type": "intervention", "target": "Z",
        "intervention": {"variable": "X", "value": 0},
    }),
    # Rung 2 (mirror) - intervention on the common effect (non-ancestor of X) → "no_effect"
    ("q2_intervene_non_ancestor", {
        "type": "intervention", "target": "X",
        "intervention": {"variable": "Z", "value": 0},
    }),
    # Rung 3 - counterfactual on a parent (ancestor of Z) → "no (would have changed)"
    ("q3_counterfactual_ancestor", {
        "type": "counterfactual", "target": "Z",
        "observed": {"X": 1, "Y": 1, "Z": 1},
        "intervention": {"variable": "X", "value": 0},
    }),
    # Rung 3 (mirror) - counterfactual on the common effect → "yes (unchanged)"
    ("q3_counterfactual_non_ancestor", {
        "type": "counterfactual", "target": "X",
        "observed": {"X": 1, "Y": 1, "Z": 1},
        "intervention": {"variable": "Z", "value": 0},
    }),
]


# =============================================================================
# CONFOUNDER  Z→X, Z→Y, X→Y   (Z confounds the X→Y effect)
# =============================================================================
# No conditioning d-separates X,Y (the direct edge survives), so rung-1 is
# "yes"-heavy here - a genuine property of the confounder triangle. Balance
# across the suite comes from the rung-2/3 ancestor/non-ancestor split.

CONFOUNDER_QUERIES: list[tuple[str, dict]] = [
    ("q1_assoc_marginal", {
        "type": "association", "vars": ["X", "Y"], "conditioning": []}),
    ("q1_assoc_conditional", {  # condition on confounder; direct edge survives
        "type": "association", "vars": ["X", "Y"], "conditioning": ["Z"]}),
    ("q2_intervene_ancestor", {
        "type": "intervention", "target": "Y",
        "intervention": {"variable": "X", "value": 0}}),
    ("q2_intervene_non_ancestor", {
        "type": "intervention", "target": "X",
        "intervention": {"variable": "Y", "value": 0}}),
    ("q3_counterfactual_ancestor", {
        "type": "counterfactual", "target": "Y",
        "observed": {"X": 1, "Y": 1, "Z": 1},
        "intervention": {"variable": "X", "value": 0}}),
    ("q3_counterfactual_non_ancestor", {
        "type": "counterfactual", "target": "X",
        "observed": {"X": 1, "Y": 1, "Z": 1},
        "intervention": {"variable": "Y", "value": 0}}),
]


# =============================================================================
# MEDIATOR (partial)  X→M→Y  AND  X→Y   (direct + indirect path)
# =============================================================================
# The defining contrast vs CHAIN: conditioning on M does NOT d-separate X,Y
# because the direct X→Y edge remains active.

MEDIATOR_QUERIES: list[tuple[str, dict]] = [
    ("q1_assoc_marginal", {
        "type": "association", "vars": ["X", "Y"], "conditioning": []}),
    ("q1_assoc_conditional", {  # direct edge keeps X,Y associated (vs chain)
        "type": "association", "vars": ["X", "Y"], "conditioning": ["M"]}),
    ("q2_intervene_ancestor", {
        "type": "intervention", "target": "Y",
        "intervention": {"variable": "X", "value": 0}}),
    ("q2_intervene_non_ancestor", {
        "type": "intervention", "target": "X",
        "intervention": {"variable": "Y", "value": 0}}),
    ("q3_counterfactual_ancestor", {
        "type": "counterfactual", "target": "Y",
        "observed": {"X": 1, "M": 1, "Y": 1},
        "intervention": {"variable": "X", "value": 0}}),
    ("q3_counterfactual_non_ancestor", {
        "type": "counterfactual", "target": "X",
        "observed": {"X": 1, "M": 1, "Y": 1},
        "intervention": {"variable": "Y", "value": 0}}),
]


# =============================================================================
# INSTRUMENTAL VARIABLE  Z→X→Y, U→X, U→Y   (U unobserved)
# =============================================================================
# Instrument Z is marginally INDEPENDENT of the confounder U (the only Z–U
# path is Z→X←U, blocked by the collider X) - that's the IV assumption, and
# it gives us a clean rung-1 "no".

IV_QUERIES: list[tuple[str, dict]] = [
    ("q1_assoc_marginal", {  # Z→X→Y active → yes
        "type": "association", "vars": ["Z", "Y"], "conditioning": []}),
    ("q1_assoc_independence", {  # Z ⊥ U (blocked by collider X) → no - IV assumption
        "type": "association", "vars": ["Z", "U"], "conditioning": []}),
    ("q2_intervene_ancestor", {
        "type": "intervention", "target": "Y",
        "intervention": {"variable": "Z", "value": 0}}),
    ("q2_intervene_non_ancestor", {
        "type": "intervention", "target": "Z",
        "intervention": {"variable": "Y", "value": 0}}),
    ("q3_counterfactual_ancestor", {
        "type": "counterfactual", "target": "Y",
        "observed": {"Z": 1, "X": 1, "Y": 1, "U": 1},
        "intervention": {"variable": "Z", "value": 0}}),
    ("q3_counterfactual_non_ancestor", {
        "type": "counterfactual", "target": "Z",
        "observed": {"Z": 1, "X": 1, "Y": 1, "U": 1},
        "intervention": {"variable": "Y", "value": 0}}),
]


# =============================================================================
# FRONT-DOOR  X→M→Y, U→X, U→Y   (U unobserved)
# =============================================================================
# Conditioning on the mediator M does NOT d-separate X,Y because the
# unobserved backdoor X←U→Y stays active - the reason you can't "just adjust
# for M". Rung-1 is "yes"-heavy; balance from rung-2/3.

FRONT_DOOR_QUERIES: list[tuple[str, dict]] = [
    ("q1_assoc_marginal", {
        "type": "association", "vars": ["X", "Y"], "conditioning": []}),
    ("q1_assoc_conditional", {  # backdoor via U remains → still associated
        "type": "association", "vars": ["X", "Y"], "conditioning": ["M"]}),
    ("q2_intervene_ancestor", {
        "type": "intervention", "target": "Y",
        "intervention": {"variable": "X", "value": 0}}),
    ("q2_intervene_non_ancestor", {
        "type": "intervention", "target": "X",
        "intervention": {"variable": "Y", "value": 0}}),
    ("q3_counterfactual_ancestor", {
        "type": "counterfactual", "target": "Y",
        "observed": {"X": 1, "M": 1, "Y": 1, "U": 1},
        "intervention": {"variable": "X", "value": 0}}),
    ("q3_counterfactual_non_ancestor", {
        "type": "counterfactual", "target": "X",
        "observed": {"X": 1, "M": 1, "Y": 1, "U": 1},
        "intervention": {"variable": "Y", "value": 0}}),
]


# =============================================================================
# M-BIAS  U1→X, U1→M, U2→M, U2→Y   (U1, U2 unobserved)
# =============================================================================
# The famous trap. X ⊥ Y marginally (only path X←U1→M←U2→Y is blocked by the
# collider M); conditioning on M OPENS it. Among the observed variables {X,M,Y}
# none causes another, so interventions on observed vars give "no effect";
# the "ancestor" rung-2/3 queries intervene on the latent roots.

M_BIAS_QUERIES: list[tuple[str, dict]] = [
    ("q1_assoc_marginal", {  # collider M blocks → no
        "type": "association", "vars": ["X", "Y"], "conditioning": []}),
    ("q1_assoc_conditional", {  # conditioning on collider M opens path → yes
        "type": "association", "vars": ["X", "Y"], "conditioning": ["M"]}),
    ("q2_intervene_ancestor", {  # U2 → Y
        "type": "intervention", "target": "Y",
        "intervention": {"variable": "U2", "value": 0}}),
    ("q2_intervene_non_ancestor", {  # X is not an ancestor of Y
        "type": "intervention", "target": "Y",
        "intervention": {"variable": "X", "value": 0}}),
    ("q3_counterfactual_ancestor", {
        "type": "counterfactual", "target": "Y",
        "observed": {"X": 1, "Y": 1, "M": 1, "U1": 1, "U2": 1},
        "intervention": {"variable": "U2", "value": 0}}),
    ("q3_counterfactual_non_ancestor", {
        "type": "counterfactual", "target": "Y",
        "observed": {"X": 1, "Y": 1, "M": 1, "U1": 1, "U2": 1},
        "intervention": {"variable": "X", "value": 0}}),
]


# =============================================================================
# DIAMOND  X→A→Y, X→B→Y   (two parallel mediating paths)
# =============================================================================
# Conditioning on a single mediator leaves the other path open (→ still
# associated); conditioning on BOTH blocks (→ independent).

DIAMOND_QUERIES: list[tuple[str, dict]] = [
    ("q1_assoc_marginal", {  # two active paths → yes
        "type": "association", "vars": ["X", "Y"], "conditioning": []}),
    ("q1_assoc_conditional", {  # block both mediators → no
        "type": "association", "vars": ["X", "Y"], "conditioning": ["A", "B"]}),
    ("q2_intervene_ancestor", {
        "type": "intervention", "target": "Y",
        "intervention": {"variable": "X", "value": 0}}),
    ("q2_intervene_non_ancestor", {
        "type": "intervention", "target": "X",
        "intervention": {"variable": "Y", "value": 0}}),
    ("q3_counterfactual_ancestor", {
        "type": "counterfactual", "target": "Y",
        "observed": {"X": 1, "A": 1, "B": 1, "Y": 1},
        "intervention": {"variable": "X", "value": 0}}),
    ("q3_counterfactual_non_ancestor", {
        "type": "counterfactual", "target": "X",
        "observed": {"X": 1, "A": 1, "B": 1, "Y": 1},
        "intervention": {"variable": "Y", "value": 0}}),
]


_SUITES = {
    "chain": CHAIN_QUERIES,
    "fork": FORK_QUERIES,
    "collider": COLLIDER_QUERIES,
    "confounder": CONFOUNDER_QUERIES,
    "mediator": MEDIATOR_QUERIES,
    "instrumental_variable": IV_QUERIES,
    "front_door": FRONT_DOOR_QUERIES,
    "m_bias": M_BIAS_QUERIES,
    "diamond": DIAMOND_QUERIES,
}


def default_queries(structure: Structure) -> list[tuple[str, dict]]:
    """Return the canonical query suite for a given structure."""
    if structure not in _SUITES:
        raise ValueError(f"Unknown structure: {structure!r}")
    return _SUITES[structure]


# =============================================================================
# Rung helper
# =============================================================================

def rung_of(query_id_suffix: str) -> int:
    """Extract the Pearl rung from the query_id_suffix convention 'q<N>_...'."""
    return int(query_id_suffix[1])


# =============================================================================
# Query metadata helper (used by analysis.py)
# =============================================================================

def query_role(query_id_suffix: str) -> str:
    """Return the semantic role of a query: 'marginal' | 'conditional' |
    'intervene_ancestor' | 'intervene_non_ancestor' |
    'counterfactual_ancestor' | 'counterfactual_non_ancestor'.
    """
    # Strip the rung prefix "qN_"
    return query_id_suffix.split("_", 1)[1] if "_" in query_id_suffix else query_id_suffix
