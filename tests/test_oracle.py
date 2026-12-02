"""
test_oracle.py - hand-verified ground-truth tests for the causal oracle.

These tests encode the canonical, mathematically-correct answers for 3-node
DAGs across all three rungs of Pearl's causal hierarchy. If any test fails,
the bug is in the oracle, not in the test.

Run from the project root:
    python -m pytest tests/ -v

Or as a plain script (no pytest required):
    python tests/test_oracle.py
"""

import os
import sys

# Make the project root importable when this file is run as a script.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generator.structures import chain, fork, collider, compute_ground_truth


# =============================================================================
# Chain:  X → M → Y
# =============================================================================

class TestChain:
    g = chain("X", "M", "Y")

    # ---- Rung 1: association ----

    def test_X_Y_marginally_associated(self):
        # Active path X→M→Y; M is a non-collider, not conditioned on.
        r = compute_ground_truth(self.g, {
            "type": "association", "vars": ["X", "Y"], "conditioning": []
        })
        assert r.answer == "yes", r.reasoning

    def test_X_Y_independent_given_mediator(self):
        # Conditioning on M blocks the chain.
        r = compute_ground_truth(self.g, {
            "type": "association", "vars": ["X", "Y"], "conditioning": ["M"]
        })
        assert r.answer == "no", r.reasoning

    # ---- Rung 2: intervention ----

    def test_do_X_affects_Y(self):
        # do(X=0): X is ancestor of Y in mutilated graph; positive chain → Y decreases.
        r = compute_ground_truth(self.g, {
            "type": "intervention", "target": "Y",
            "intervention": {"variable": "X", "value": 0},
        })
        assert r.answer == "decreases", r.reasoning

    def test_do_Y_does_not_affect_X(self):
        # do(Y=0): Y has no descendants; cannot affect upstream X.
        r = compute_ground_truth(self.g, {
            "type": "intervention", "target": "X",
            "intervention": {"variable": "Y", "value": 0},
        })
        assert r.answer == "no effect", r.reasoning

    # ---- Rung 3: counterfactual ----

    def test_counterfactual_on_root_changes_leaf(self):
        # X is ancestor of Y → Y would have changed.
        r = compute_ground_truth(self.g, {
            "type": "counterfactual", "target": "Y",
            "observed": {"X": 1, "Y": 1},
            "intervention": {"variable": "X", "value": 0},
        })
        assert r.answer.startswith("no"), r.reasoning

    def test_counterfactual_on_leaf_does_not_change_root(self):
        # Y is not ancestor of X → X unchanged.
        r = compute_ground_truth(self.g, {
            "type": "counterfactual", "target": "X",
            "observed": {"X": 1, "Y": 1},
            "intervention": {"variable": "Y", "value": 0},
        })
        assert r.answer.startswith("yes"), r.reasoning


# =============================================================================
# Fork:  X ← Z → Y   (Z is the common cause)
# =============================================================================

class TestFork:
    g = fork("Z", "X", "Y")

    # ---- Rung 1 ----

    def test_X_Y_associated_via_common_cause(self):
        # Active fork path through Z (not conditioned on).
        r = compute_ground_truth(self.g, {
            "type": "association", "vars": ["X", "Y"], "conditioning": []
        })
        assert r.answer == "yes", r.reasoning

    def test_X_Y_independent_given_common_cause(self):
        # Conditioning on the common cause Z blocks the fork.
        r = compute_ground_truth(self.g, {
            "type": "association", "vars": ["X", "Y"], "conditioning": ["Z"]
        })
        assert r.answer == "no", r.reasoning

    # ---- Rung 2 ----

    def test_do_common_cause_affects_children(self):
        r = compute_ground_truth(self.g, {
            "type": "intervention", "target": "Y",
            "intervention": {"variable": "Z", "value": 0},
        })
        assert r.answer == "decreases", r.reasoning

    def test_do_child_does_not_affect_sibling(self):
        # X and Y are siblings under fork; neither is ancestor of the other.
        r = compute_ground_truth(self.g, {
            "type": "intervention", "target": "Y",
            "intervention": {"variable": "X", "value": 0},
        })
        assert r.answer == "no effect", r.reasoning

    # ---- Rung 3 ----

    def test_counterfactual_child_does_not_affect_sibling(self):
        r = compute_ground_truth(self.g, {
            "type": "counterfactual", "target": "Y",
            "observed": {"X": 1, "Y": 1, "Z": 1},
            "intervention": {"variable": "X", "value": 0},
        })
        assert r.answer.startswith("yes"), r.reasoning


# =============================================================================
# Collider:  X → Z ← Y   (Z is the common effect)
# =============================================================================

class TestCollider:
    g = collider("X", "Y", "Z")

    # ---- Rung 1: the classic collider behavior ----

    def test_X_Y_marginally_independent(self):
        # The collider Z blocks the path marginally → no association.
        r = compute_ground_truth(self.g, {
            "type": "association", "vars": ["X", "Y"], "conditioning": []
        })
        assert r.answer == "no", r.reasoning

    def test_X_Y_associated_given_collider(self):
        # Conditioning on the collider Z opens the path → selection-bias association.
        r = compute_ground_truth(self.g, {
            "type": "association", "vars": ["X", "Y"], "conditioning": ["Z"]
        })
        assert r.answer == "yes", r.reasoning

    # ---- Rung 2 ----

    def test_do_parent_affects_collider(self):
        r = compute_ground_truth(self.g, {
            "type": "intervention", "target": "Z",
            "intervention": {"variable": "X", "value": 0},
        })
        assert r.answer == "decreases", r.reasoning

    def test_do_collider_does_not_affect_parent(self):
        # Z has no descendants; intervening on it cannot affect upstream X.
        r = compute_ground_truth(self.g, {
            "type": "intervention", "target": "X",
            "intervention": {"variable": "Z", "value": 0},
        })
        assert r.answer == "no effect", r.reasoning

    # ---- Rung 3 ----

    def test_counterfactual_collider_does_not_affect_parent(self):
        r = compute_ground_truth(self.g, {
            "type": "counterfactual", "target": "X",
            "observed": {"X": 1, "Y": 1, "Z": 1},
            "intervention": {"variable": "Z", "value": 0},
        })
        assert r.answer.startswith("yes"), r.reasoning


# =============================================================================
# Extended named motifs - defining-property tests
# =============================================================================
# Each test pins the ONE d-separation / do-calculus fact that defines the motif.
# The oracle is fully general, so these verify the new factories produce graphs
# with the correct causal semantics.

from generator.structures import (
    confounder, mediator, instrumental_variable, front_door, m_bias, diamond,
    MOTIF_FACTORIES, MOTIF_SIZES,
)


class TestConfounder:
    g = confounder("Z", "X", "Y")  # Z→X, Z→Y, X→Y

    def test_X_Y_associated_marginally(self):
        r = compute_ground_truth(self.g, {
            "type": "association", "vars": ["X", "Y"], "conditioning": []})
        assert r.answer == "yes", r.reasoning

    def test_X_Y_still_associated_given_Z(self):
        # Conditioning on Z closes the backdoor, but the direct X→Y edge remains.
        r = compute_ground_truth(self.g, {
            "type": "association", "vars": ["X", "Y"], "conditioning": ["Z"]})
        assert r.answer == "yes", r.reasoning

    def test_do_X_affects_Y(self):
        r = compute_ground_truth(self.g, {
            "type": "intervention", "target": "Y",
            "intervention": {"variable": "X", "value": 0}})
        assert r.answer == "decreases", r.reasoning


class TestMediator:
    g = mediator("X", "M", "Y")  # X→M, M→Y, X→Y

    def test_distinguished_from_chain_given_M(self):
        # Pure chain would block here; the direct X→Y edge keeps them associated.
        r = compute_ground_truth(self.g, {
            "type": "association", "vars": ["X", "Y"], "conditioning": ["M"]})
        assert r.answer == "yes", r.reasoning

    def test_do_X_affects_Y(self):
        r = compute_ground_truth(self.g, {
            "type": "intervention", "target": "Y",
            "intervention": {"variable": "X", "value": 0}})
        assert r.answer == "decreases", r.reasoning


class TestInstrumentalVariable:
    g = instrumental_variable("Z", "X", "Y", "U")  # Z→X, X→Y, U→X, U→Y

    def test_instrument_affects_outcome(self):
        r = compute_ground_truth(self.g, {
            "type": "intervention", "target": "Y",
            "intervention": {"variable": "Z", "value": 0}})
        assert r.answer == "decreases", r.reasoning

    def test_instrument_marginally_associated_with_outcome(self):
        r = compute_ground_truth(self.g, {
            "type": "association", "vars": ["Z", "Y"], "conditioning": []})
        assert r.answer == "yes", r.reasoning


class TestFrontDoor:
    g = front_door("X", "M", "Y", "U")  # X→M, M→Y, U→X, U→Y

    def test_X_Y_associated_marginally(self):
        r = compute_ground_truth(self.g, {
            "type": "association", "vars": ["X", "Y"], "conditioning": []})
        assert r.answer == "yes", r.reasoning

    def test_do_X_affects_Y_through_mediator(self):
        r = compute_ground_truth(self.g, {
            "type": "intervention", "target": "Y",
            "intervention": {"variable": "X", "value": 0}})
        assert r.answer == "decreases", r.reasoning


class TestMBias:
    g = m_bias("X", "Y", "M", "U1", "U2")  # U1→X, U1→M, U2→M, U2→Y

    def test_X_Y_independent_marginally(self):
        # THE M-bias property: only path X←U1→M←U2→Y, blocked by collider M.
        r = compute_ground_truth(self.g, {
            "type": "association", "vars": ["X", "Y"], "conditioning": []})
        assert r.answer == "no", r.reasoning

    def test_conditioning_on_M_induces_association(self):
        # Conditioning on the collider M opens the path → spurious association.
        r = compute_ground_truth(self.g, {
            "type": "association", "vars": ["X", "Y"], "conditioning": ["M"]})
        assert r.answer == "yes", r.reasoning


class TestDiamond:
    g = diamond("X", "A", "B", "Y")  # X→A, X→B, A→Y, B→Y

    def test_X_Y_associated(self):
        r = compute_ground_truth(self.g, {
            "type": "association", "vars": ["X", "Y"], "conditioning": []})
        assert r.answer == "yes", r.reasoning

    def test_do_X_affects_Y_via_both_paths(self):
        r = compute_ground_truth(self.g, {
            "type": "intervention", "target": "Y",
            "intervention": {"variable": "X", "value": 0}})
        assert r.answer == "decreases", r.reasoning

    def test_conditioning_one_mediator_leaves_other_open(self):
        # Conditioning on A blocks X→A→Y, but X→B→Y remains active.
        r = compute_ground_truth(self.g, {
            "type": "association", "vars": ["X", "Y"], "conditioning": ["A"]})
        assert r.answer == "yes", r.reasoning


class TestConflictingSignMultipath:
    """The partial-mediator under all-negative signs has two X→Y paths whose
    signs conflict (X→M→Y = +, direct X→Y = −). The effect direction is
    undefined; the oracle must return 'ambiguous' deterministically."""

    def test_conflicting_sign_intervention_is_ambiguous(self):
        from generator.structures import Edge, Graph
        # mediator with all edges negative
        g = Graph(nodes=("X", "M", "Y"),
                  edges=(Edge("X", "M", -1), Edge("M", "Y", -1), Edge("X", "Y", -1)))
        r = compute_ground_truth(g, {
            "type": "intervention", "target": "Y",
            "intervention": {"variable": "X", "value": 0}})
        assert r.answer == "ambiguous", r.reasoning

    def test_agreeing_sign_intervention_is_defined(self):
        from generator.structures import Edge, Graph
        # both paths positive → well-defined
        g = Graph(nodes=("X", "M", "Y"),
                  edges=(Edge("X", "M", 1), Edge("M", "Y", 1), Edge("X", "Y", 1)))
        r = compute_ground_truth(g, {
            "type": "intervention", "target": "Y",
            "intervention": {"variable": "X", "value": 0}})
        assert r.answer == "decreases", r.reasoning

    def test_directed_path_sign_is_deterministic(self):
        # Repeated calls must agree (no set/hash-order dependence).
        from generator.structures import Edge, Graph, _directed_path_sign
        g = Graph(nodes=("X", "M", "Y"),
                  edges=(Edge("X", "M", -1), Edge("M", "Y", -1), Edge("X", "Y", -1)))
        results = {_directed_path_sign(g, "X", "Y") for _ in range(20)}
        assert len(results) == 1  # always the same
        assert next(iter(results)) is None  # conflict → None


class TestMotifRegistry:
    def test_all_motifs_constructible(self):
        for name, factory in MOTIF_FACTORIES.items():
            g = factory()
            assert len(g.nodes) == MOTIF_SIZES[name], (
                f"{name}: expected {MOTIF_SIZES[name]} nodes, got {len(g.nodes)}")

    def test_nine_motifs_registered(self):
        assert len(MOTIF_FACTORIES) == 9


# =============================================================================
# Mirror queries  (added in v2 to balance the normal-direction answer dist)
# =============================================================================
# Each test here corresponds to one of the new "non_ancestor" / "conditional"
# / "mirror" queries added to queries.py to remove the answer-distribution
# confound. If the oracle ever drifts, these tests catch it.

class TestMirrorQueriesChain:
    g = chain("X", "M", "Y")

    def test_q2_intervene_non_ancestor_no_effect(self):
        # do(Y=0), target=X.  Y is the leaf, so no path back to X. → no_effect.
        r = compute_ground_truth(self.g, {
            "type": "intervention", "target": "X",
            "intervention": {"variable": "Y", "value": 0},
        })
        assert r.answer == "no effect", r.reasoning

    def test_q3_counterfactual_non_ancestor_unchanged(self):
        # Counterfactual on Y with target=X.  Y is not ancestor of X → unchanged.
        r = compute_ground_truth(self.g, {
            "type": "counterfactual", "target": "X",
            "observed": {"X": 1, "Y": 1},
            "intervention": {"variable": "Y", "value": 0},
        })
        assert r.answer.startswith("yes"), r.reasoning


class TestMirrorQueriesFork:
    g = fork("Z", "X", "Y")

    def test_q2_intervene_non_ancestor_no_effect(self):
        # do(X=0), target=Y.  X is sibling of Y (no path between siblings under fork). → no_effect.
        r = compute_ground_truth(self.g, {
            "type": "intervention", "target": "Y",
            "intervention": {"variable": "X", "value": 0},
        })
        assert r.answer == "no effect", r.reasoning

    def test_q3_counterfactual_non_ancestor_unchanged(self):
        # Counterfactual on X with target=Y.  X is sibling of Y → unchanged.
        r = compute_ground_truth(self.g, {
            "type": "counterfactual", "target": "Y",
            "observed": {"X": 1, "Y": 1, "Z": 1},
            "intervention": {"variable": "X", "value": 0},
        })
        assert r.answer.startswith("yes"), r.reasoning


class TestMirrorQueriesCollider:
    g = collider("X", "Y", "Z")

    def test_q2_intervene_non_ancestor_no_effect(self):
        # do(Z=0), target=X.  Z is the common effect of X (not an ancestor of X). → no_effect.
        r = compute_ground_truth(self.g, {
            "type": "intervention", "target": "X",
            "intervention": {"variable": "Z", "value": 0},
        })
        assert r.answer == "no effect", r.reasoning

    def test_q3_counterfactual_non_ancestor_unchanged(self):
        # Counterfactual on Z with target=X.  Z is not ancestor of X → unchanged.
        r = compute_ground_truth(self.g, {
            "type": "counterfactual", "target": "X",
            "observed": {"X": 1, "Y": 1, "Z": 1},
            "intervention": {"variable": "Z", "value": 0},
        })
        assert r.answer.startswith("yes"), r.reasoning


# =============================================================================
# Pytest-free runner: lets you just do  `python tests/test_oracle.py`
# =============================================================================

if __name__ == "__main__":
    import sys
    import traceback

    suites = [TestChain, TestFork, TestCollider,
              TestConfounder, TestMediator, TestInstrumentalVariable,
              TestFrontDoor, TestMBias, TestDiamond,
              TestConflictingSignMultipath, TestMotifRegistry,
              TestMirrorQueriesChain, TestMirrorQueriesFork, TestMirrorQueriesCollider]
    failed = 0
    passed = 0

    for cls in suites:
        instance = cls()
        for name in dir(instance):
            if not name.startswith("test_"):
                continue
            try:
                getattr(instance, name)()
                passed += 1
                print(f"  PASS {cls.__name__}.{name}")
            except AssertionError as e:
                failed += 1
                print(f"  FAIL {cls.__name__}.{name}")
                print(f"     {e}")
            except Exception:
                failed += 1
                print(f"  FAIL {cls.__name__}.{name}  (exception)")
                traceback.print_exc()

    print(f"\n{passed} passed, {failed} failed")
    sys.exit(0 if failed == 0 else 1)
