"""
test_inversions.py - verify that each inversion operator produces the
expected post-inversion graph, and that the oracle still gives correct
ground truth on the inverted graph.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generator.structures import chain, fork, collider, compute_ground_truth
from generator.inversions import (
    edge_reversal, edge_deletion, sign_flip, topology_swap, _classify_topology
)


# ---------------------------------------------------------------------------
# edge_reversal
# ---------------------------------------------------------------------------

class TestEdgeReversal:
    def test_chain_reversed_is_still_chain(self):
        # X→M→Y reversed = Y→M→X (still a chain in opposite direction)
        g = chain("X", "M", "Y")
        inv = edge_reversal(g)
        assert _classify_topology(inv.new_graph) == "chain"
        # X is now the leaf, Y is now the root
        assert inv.new_graph.parents("X") == {"M"}
        assert inv.new_graph.parents("Y") == set()

    def test_fork_reversed_becomes_collider(self):
        # Z→X, Z→Y reversed = X→Z, Y→Z (a collider)
        g = fork("Z", "X", "Y")
        inv = edge_reversal(g)
        assert _classify_topology(inv.new_graph) == "collider"

    def test_collider_reversed_becomes_fork(self):
        # X→Z, Y→Z reversed = Z→X, Z→Y (a fork)
        g = collider("X", "Y", "Z")
        inv = edge_reversal(g)
        assert _classify_topology(inv.new_graph) == "fork"

    def test_oracle_on_reversed_chain(self):
        # In reversed chain (Y→M→X), do(X=0) should now have NO effect on Y
        # (whereas in the original it caused Y to decrease).
        g = chain("X", "M", "Y")
        inv = edge_reversal(g)
        r = compute_ground_truth(inv.new_graph, {
            "type": "intervention", "target": "Y",
            "intervention": {"variable": "X", "value": 0},
        })
        assert r.answer == "no effect", r.reasoning


# ---------------------------------------------------------------------------
# edge_deletion
# ---------------------------------------------------------------------------

class TestEdgeDeletion:
    def test_deletes_specified_edge(self):
        g = chain("X", "M", "Y")
        inv = edge_deletion(g, edge_index=0)  # remove X→M
        assert ("X", "M") in inv.deleted_edges
        assert inv.new_graph.parents("M") == set()
        assert inv.new_graph.children("M") == {"Y"}

    def test_oracle_on_disconnected_chain(self):
        # If we delete X→M, then X and Y become independent (no path).
        g = chain("X", "M", "Y")
        inv = edge_deletion(g, edge_index=0)
        r = compute_ground_truth(inv.new_graph, {
            "type": "association", "vars": ["X", "Y"], "conditioning": []
        })
        assert r.answer == "no", r.reasoning


# ---------------------------------------------------------------------------
# sign_flip
# ---------------------------------------------------------------------------

class TestSignFlip:
    def test_flip_all_changes_intervention_direction(self):
        # Positive chain: do(X=0) → Y decreases.
        # All-flipped chain: do(X=0) → Y increases (each edge contributes -1).
        g = chain("X", "M", "Y")
        inv = sign_flip(g, scope="all")
        r = compute_ground_truth(inv.new_graph, {
            "type": "intervention", "target": "Y",
            "intervention": {"variable": "X", "value": 0},
        })
        # Two negative edges → net sign positive again. do(X=0) on positive net
        # → Y decreases. So sign_flip_all on a 2-edge chain actually preserves
        # the sign. This is correct behavior; document it as a "self-cancelling"
        # case worth knowing about for the experimental design.
        assert r.answer == "decreases", r.reasoning

    def test_flip_one_changes_intervention_direction(self):
        # Flip a single edge: net sign becomes negative → do(X=0) → Y increases.
        g = chain("X", "M", "Y")
        inv = sign_flip(g, scope="one", edge_index=0)
        r = compute_ground_truth(inv.new_graph, {
            "type": "intervention", "target": "Y",
            "intervention": {"variable": "X", "value": 0},
        })
        assert r.answer == "increases", r.reasoning


# ---------------------------------------------------------------------------
# topology_swap
# ---------------------------------------------------------------------------

class TestTopologySwap:
    def test_chain_to_fork(self):
        g = chain("X", "M", "Y")
        inv = topology_swap(g, "fork")
        assert _classify_topology(inv.new_graph) == "fork"

    def test_chain_to_collider(self):
        g = chain("X", "M", "Y")
        inv = topology_swap(g, "collider")
        assert _classify_topology(inv.new_graph) == "collider"

    def test_fork_to_chain(self):
        g = fork("Z", "X", "Y")
        inv = topology_swap(g, "chain")
        assert _classify_topology(inv.new_graph) == "chain"

    def test_oracle_on_swapped_topology(self):
        # Chain X→M→Y swapped to collider: X→Y, M→Y. So X and M now become
        # marginally independent (the collider Y blocks the path).
        g = chain("X", "M", "Y")
        inv = topology_swap(g, "collider")
        r = compute_ground_truth(inv.new_graph, {
            "type": "association", "vars": ["X", "M"], "conditioning": []
        })
        assert r.answer == "no", r.reasoning


# ---------------------------------------------------------------------------
# Script runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import traceback
    failed = 0
    passed = 0
    for cls in [TestEdgeReversal, TestEdgeDeletion, TestSignFlip, TestTopologySwap]:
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
                print(f"  FAIL {cls.__name__}.{name}\n     {e}")
            except Exception:
                failed += 1
                print(f"  FAIL {cls.__name__}.{name}  (exception)")
                traceback.print_exc()
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(0 if failed == 0 else 1)
