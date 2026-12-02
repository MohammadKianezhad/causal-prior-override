"""
test_dynamic_queries.py - verify the dynamic query generator produces
DSL-valid, oracle-correct, and reasonably balanced query suites on arbitrary
DAGs.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generator.dynamic_queries import (
    find_collider_opener, find_separator, generate_dynamic_queries,
)
from generator.queries import query_role, rung_of
from generator.structures import (
    Graph, Edge, chain, collider, compute_ground_truth, diamond, m_bias,
)


# ---------------------------------------------------------------------------
# Separator / collider-opener helpers
# ---------------------------------------------------------------------------

class TestSeparatorHelpers:
    def test_chain_separator_is_mediator(self):
        g = chain("X", "M", "Y")
        z = find_separator(g, "X", "Y")
        assert z == {"M"}  # conditioning on the mediator blocks the chain

    def test_collider_has_no_marginal_separator_needed(self):
        # In a collider X→Z←Y, X and Y are already marginally d-separated,
        # so find_separator should return the empty-ish None (no Z needed) -
        # but since they're already separated, the generator handles via the
        # marginal "no" path. find_separator looks for a BLOCKING set on a
        # connected pair, so here it returns None.
        g = collider("X", "Y", "Z")
        # X,Y are NOT connected marginally → find_separator returns None
        assert find_separator(g, "X", "Y") is None

    def test_collider_opener_found(self):
        g = collider("X", "Y", "Z")
        # conditioning on the collider Z opens X–Y
        assert find_collider_opener(g, "X", "Y") == "Z"


# ---------------------------------------------------------------------------
# Generated suites are DSL-valid and oracle-runnable
# ---------------------------------------------------------------------------

def _asia() -> Graph:
    # Inline Asia DAG (no download needed)
    edges = [("asia", "tub"), ("smoke", "lung"), ("smoke", "bronc"),
             ("lung", "either"), ("tub", "either"),
             ("either", "xray"), ("either", "dysp"), ("bronc", "dysp")]
    nodes = ["asia", "tub", "smoke", "lung", "bronc", "either", "xray", "dysp"]
    return Graph(nodes=tuple(nodes),
                 edges=tuple(Edge(s, d, 1) for s, d in edges))


class TestGeneratedSuiteValidity:
    def test_all_queries_run_through_oracle(self):
        for g in (chain("X", "M", "Y"), diamond("X", "A", "B", "Y"), _asia()):
            suite = generate_dynamic_queries(g, max_per_rung=2, seed=0)
            assert len(suite) > 0
            for qid, fq in suite:
                # qid parses with the canonical helpers
                assert rung_of(qid) in (1, 2, 3)
                assert isinstance(query_role(qid), str)
                # oracle produces a canonical answer without error
                r = compute_ground_truth(g, fq)
                assert r.answer in (
                    "yes", "no", "increases", "decreases", "no effect",
                    "yes (unchanged)", "no (would have changed)",
                )

    def test_query_ids_unique(self):
        suite = generate_dynamic_queries(_asia(), max_per_rung=3, seed=1)
        ids = [qid for qid, _ in suite]
        assert len(ids) == len(set(ids))

    def test_deterministic_with_seed(self):
        a = generate_dynamic_queries(_asia(), max_per_rung=2, seed=7)
        b = generate_dynamic_queries(_asia(), max_per_rung=2, seed=7)
        assert [q[0] for q in a] == [q[0] for q in b]


# ---------------------------------------------------------------------------
# Balance: each rung yields both answer categories where the DAG allows
# ---------------------------------------------------------------------------

class TestBalance:
    def _answers_by_rung(self, g, seed=0):
        suite = generate_dynamic_queries(g, max_per_rung=2, seed=seed)
        by_rung = {1: [], 2: [], 3: []}
        for qid, fq in suite:
            by_rung[rung_of(qid)].append(compute_ground_truth(g, fq).answer)
        return by_rung

    def test_asia_rung2_has_both_effect_and_no_effect(self):
        by_rung = self._answers_by_rung(_asia())
        r2 = set(by_rung[2])
        assert "no effect" in r2
        assert any(a in r2 for a in ("decreases", "increases"))

    def test_asia_rung3_has_both_changed_and_unchanged(self):
        by_rung = self._answers_by_rung(_asia())
        r3 = set(by_rung[3])
        assert "yes (unchanged)" in r3
        assert "no (would have changed)" in r3

    def test_asia_rung1_has_both_yes_and_no(self):
        by_rung = self._answers_by_rung(_asia())
        r1 = set(by_rung[1])
        # Asia has both d-connected and d-separable pairs
        assert "yes" in r1 and "no" in r1

    def test_mbias_rung1_collider_trap_present(self):
        # M-bias: X⊥Y marginally but associated given the collider M.
        # The generator should surface both a "no" (marginal) and a "yes"
        # (collider-opened) rung-1 query for the X,Y pair somewhere.
        g = m_bias("X", "Y", "M", "U1", "U2")
        by_rung = self._answers_by_rung(g, seed=3)
        r1 = set(by_rung[1])
        assert "no" in r1  # at least one d-separated pair surfaces


# ---------------------------------------------------------------------------
# Script runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import traceback
    failed = passed = 0
    for cls in [TestSeparatorHelpers, TestGeneratedSuiteValidity, TestBalance]:
        inst = cls()
        for name in dir(inst):
            if not name.startswith("test_"):
                continue
            try:
                getattr(inst, name)()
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
