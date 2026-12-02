"""
test_sources.py - tests for the pluggable grounding-source layer.

Covers:
  - The dispatcher (`sources.load`)
  - YAML source (delegates to grounding.load_groundings)
  - bnlearn source: .bif parser, sub-structure enumerators, end-to-end load

The bnlearn tests use an inline Asia fixture so they don't require any
network downloads.
"""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generator.grounding import Grounding
from generator.sources import SOURCES, available_sources, load
from generator.sources import bnlearn as bnlearn_src
from generator.sources import yaml_source


# ---------------------------------------------------------------------------
# Inline Asia .bif fixture - no download needed
# ---------------------------------------------------------------------------

ASIA_BIF = """
network unknown { }
variable asia { type discrete [ 2 ] { yes, no }; }
variable tub { type discrete [ 2 ] { yes, no }; }
variable smoke { type discrete [ 2 ] { yes, no }; }
variable lung { type discrete [ 2 ] { yes, no }; }
variable bronc { type discrete [ 2 ] { yes, no }; }
variable either { type discrete [ 2 ] { yes, no }; }
variable xray { type discrete [ 2 ] { yes, no }; }
variable dysp { type discrete [ 2 ] { yes, no }; }

probability ( asia ) { table 0.01, 0.99; }
probability ( tub | asia ) { (yes) 0.05, 0.95; (no) 0.01, 0.99; }
probability ( smoke ) { table 0.5, 0.5; }
probability ( lung | smoke ) { (yes) 0.1, 0.9; (no) 0.01, 0.99; }
probability ( bronc | smoke ) { (yes) 0.6, 0.4; (no) 0.3, 0.7; }
probability ( either | lung, tub ) { (yes, yes) 1, 0; (yes, no) 1, 0; (no, yes) 1, 0; (no, no) 0, 1; }
probability ( xray | either ) { (yes) 0.98, 0.02; (no) 0.05, 0.95; }
probability ( dysp | bronc, either ) { (yes, yes) 0.9, 0.1; (yes, no) 0.7, 0.3; (no, yes) 0.8, 0.2; (no, no) 0.1, 0.9; }
"""


def _write_asia_bif(dir: Path) -> Path:
    p = dir / "asia.bif"
    p.write_text(ASIA_BIF)
    return p


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

class TestDispatcher:
    def test_yaml_and_bnlearn_registered(self):
        assert "yaml" in available_sources()
        assert "bnlearn" in available_sources()

    def test_unknown_source_raises(self):
        try:
            load("definitely_not_a_source")
        except ValueError as e:
            assert "Unknown source" in str(e)
            return
        assert False, "expected ValueError"


# ---------------------------------------------------------------------------
# YAML source
# ---------------------------------------------------------------------------

class TestYamlSource:
    def test_load_returns_groundings(self):
        # Uses the project's real groundings.yaml
        groundings = yaml_source.load_groundings()
        assert len(groundings) > 0
        assert all(isinstance(g, Grounding) for g in groundings)

    def test_via_dispatcher(self):
        groundings = load("yaml")
        assert len(groundings) > 0


# ---------------------------------------------------------------------------
# bnlearn - .bif parser
# ---------------------------------------------------------------------------

class TestBnlearnParser:
    def test_parse_asia(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write_asia_bif(Path(td))
            g = bnlearn_src.parse_bif(p)
        assert set(g.nodes) == {
            "asia", "tub", "smoke", "lung", "bronc", "either", "xray", "dysp",
        }
        assert g._edge_exists("smoke", "lung")
        assert g._edge_exists("lung", "either")
        assert not g._edge_exists("lung", "smoke")


# ---------------------------------------------------------------------------
# bnlearn - extractors
# ---------------------------------------------------------------------------

class TestBnlearnExtractors:
    def _asia_graph(self):
        with tempfile.TemporaryDirectory() as td:
            p = _write_asia_bif(Path(td))
            return bnlearn_src.parse_bif(p)

    def test_enumerate_chains_size3(self):
        chains = bnlearn_src.enumerate_chains(self._asia_graph(), 3)
        names = {tuple(c[k] for k in ("X", "M", "Y")) for c in chains}
        assert ("smoke", "lung", "either") in names
        assert ("asia", "tub", "either") in names

    def test_enumerate_chains_size4_uses_M_suffixes(self):
        chains = bnlearn_src.enumerate_chains(self._asia_graph(), 4)
        # Check key set of a size-4 chain
        c = chains[0]
        assert set(c.keys()) == {"X", "M1", "M2", "Y"}

    def test_forks(self):
        forks = bnlearn_src.enumerate_forks(self._asia_graph())
        triples = {(f["Z"], frozenset({f["X"], f["Y"]})) for f in forks}
        assert ("smoke", frozenset({"lung", "bronc"})) in triples

    def test_colliders(self):
        colliders = bnlearn_src.enumerate_colliders(self._asia_graph())
        triples = {(c["Z"], frozenset({c["X"], c["Y"]})) for c in colliders}
        assert ("either", frozenset({"lung", "tub"})) in triples


# ---------------------------------------------------------------------------
# bnlearn - load_groundings end-to-end
# ---------------------------------------------------------------------------

class TestBnlearnLoadGroundings:
    def test_missing_config_returns_empty(self):
        result = bnlearn_src.load_groundings("/nonexistent/path.yaml")
        assert result == []

    def test_load_with_fixture_full_and_subgraphs(self):
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "external" / "bnlearn"
            data_dir.mkdir(parents=True)
            _write_asia_bif(data_dir)

            cfg = Path(td) / "cfg.yaml"
            cfg.write_text(f"""\
data_dir: {data_dir}
networks: [asia]
emit_dags:
  full_network:
    enabled: true
    max_nodes: 25
  induced_subgraphs:
    - {{size: 3, max_per_network: 4, max_total: 10}}
    - {{size: 5, max_per_network: 2, max_total: 6}}
""")
            groundings = bnlearn_src.load_groundings(str(cfg))

        # One full DAG (8 nodes ≤ 25) + several subgraphs
        assert len(groundings) >= 2
        full = [g for g in groundings if "full" in (g.notes or "")]
        subs = [g for g in groundings if ":sub" in (g.notes or "")]
        assert len(full) == 1          # Asia whole network
        assert full[0].structure == "dag_8"
        assert len(subs) >= 1
        # Every grounding is an arbitrary-DAG grounding (edges set, node-name roles)
        for g in groundings:
            assert isinstance(g, Grounding)
            assert g.edges is not None and len(g.edges) > 0
            assert g.domain == "clinical"
            assert "bnlearn__asia" in g.name
            # role_map keys are real node names; every edge endpoint is a node
            keys = set(g.role_map.keys())
            for src, dst, _sign in g.edges:
                assert src in keys and dst in keys
        # Names unique
        names = [g.name for g in groundings]
        assert len(names) == len(set(names))

    def test_connected_subgraphs_are_connected(self):
        from generator.structures import Graph, Edge
        dag = Graph(
            nodes=("a", "b", "c", "d", "e"),
            edges=(Edge("a", "b", 1), Edge("b", "c", 1), Edge("c", "d", 1),
                   Edge("d", "e", 1)))
        import random
        subs = bnlearn_src.enumerate_connected_subgraphs(dag, 3, 10, random.Random(0))
        # every returned subgraph induces at least 2 edges (connected path of 3)
        for sub in subs:
            ie = bnlearn_src.induced_edges(dag, sub)
            assert len(ie) >= 2


# ---------------------------------------------------------------------------
# synthetic source (Tier 4)
# ---------------------------------------------------------------------------

from generator.sources import synthetic as synthetic_src
from generator.structures import Graph, Edge, compute_ground_truth


class TestSyntheticSource:
    def test_random_dag_is_acyclic_and_connected(self):
        import random
        nodes, edges = synthetic_src.random_dag(6, 0.4, random.Random(0))
        assert len(nodes) == 6
        # Forward-only edges (vi -> vj with i<j) guarantee acyclicity
        for s, d, _sign in edges:
            assert int(s[1:]) < int(d[1:])
        # Every non-root node has at least one parent (weak connectivity)
        have_parent = {d for _s, d, _ in edges}
        assert all(n in have_parent for n in nodes[1:])

    def test_random_dag_deterministic(self):
        import random
        a = synthetic_src.random_dag(7, 0.3, random.Random(5))
        b = synthetic_src.random_dag(7, 0.3, random.Random(5))
        assert a == b

    def test_load_groundings_from_config(self):
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            f.write("seed: 1\nsizes:\n"
                    "  - {size: 3, count: 4, density: 0.5}\n"
                    "  - {size: 5, count: 3, density: 0.4}\n")
            cfg = f.name
        try:
            gs = synthetic_src.load_groundings(cfg)
        finally:
            os.unlink(cfg)
        assert len(gs) == 7
        for g in gs:
            assert g.edges is not None and len(g.edges) > 0
            assert g.domain == "synthetic"
            assert g.prior_strength == "none"
            # every edge endpoint is a declared node
            keys = set(g.role_map.keys())
            for s, d, _ in g.edges:
                assert s in keys and d in keys
        # names unique
        assert len({g.name for g in gs}) == len(gs)

    def test_generated_dag_runs_through_oracle(self):
        # build one DAG and confirm the oracle handles it
        import random
        nodes, edges = synthetic_src.random_dag(5, 0.4, random.Random(2))
        g = Graph(nodes=tuple(nodes), edges=tuple(Edge(s, d, sg) for s, d, sg in edges))
        r = compute_ground_truth(
            g, {"type": "association", "vars": [nodes[0], nodes[-1]], "conditioning": []})
        assert r.answer in ("yes", "no")


# ---------------------------------------------------------------------------
# Script runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import traceback
    failed = passed = 0
    for cls in [TestDispatcher, TestYamlSource, TestBnlearnParser,
                TestBnlearnExtractors, TestBnlearnLoadGroundings,
                TestSyntheticSource]:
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
