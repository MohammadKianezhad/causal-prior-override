"""
test_groundings.py - integrity checks on the YAML grounding library.

These tests guard against common authoring mistakes when humans curate
the YAML by hand: missing fields, wrong role keys, duplicate names,
inconsistent structure tags.

Run from project root:  python tests/test_groundings.py
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from generator.grounding import (
    GROUNDING_LIBRARY, groundings_for, sample_groundings, library_summary,
)


# ---------------------------------------------------------------------------
# YAML integrity
# ---------------------------------------------------------------------------

class TestLibraryShape:

    def test_library_is_nonempty(self):
        assert len(GROUNDING_LIBRARY) > 0, "no groundings loaded from YAML"

    def test_all_structures_have_groundings(self):
        summary = library_summary()
        # The three canonical motifs must always be present.
        for s in ("chain", "fork", "collider"):
            assert summary.get(s, 0) > 0, f"no groundings for structure {s}"

    def test_names_are_unique(self):
        names = [g.name for g in GROUNDING_LIBRARY]
        assert len(names) == len(set(names)), "duplicate grounding names"

    def test_role_keys_match_structure(self):
        # Source of truth is the canonical role-key map in grounding.py.
        from generator.grounding import MOTIF_ROLE_KEYS
        for g in GROUNDING_LIBRARY:
            assert set(g.role_map.keys()) == MOTIF_ROLE_KEYS[g.structure], (
                f"{g.name}: roles {sorted(g.role_map.keys())} "
                f"don't match {g.structure}"
            )

    def test_nonsense_map_keys_match_role_map(self):
        for g in GROUNDING_LIBRARY:
            assert set(g.nonsense_map.keys()) == set(g.role_map.keys()), (
                f"{g.name}: nonsense_map keys don't match role_map keys"
            )

    def test_prior_strength_values(self):
        for g in GROUNDING_LIBRARY:
            assert g.prior_strength in ("high", "medium", "low"), (
                f"{g.name}: invalid prior_strength {g.prior_strength!r}"
            )


# ---------------------------------------------------------------------------
# Sampling reproducibility
# ---------------------------------------------------------------------------

class TestSampling:

    def test_full_pool_returned_when_n_is_none(self):
        full = groundings_for("chain")
        sampled = sample_groundings("chain", n=None, seed=0)
        assert {g.name for g in full} == {g.name for g in sampled}

    def test_sampling_respects_n(self):
        sampled = sample_groundings("chain", n=5, seed=0)
        assert len(sampled) == 5
        assert all(g.structure == "chain" for g in sampled)

    def test_sampling_is_deterministic_for_same_seed(self):
        a = sample_groundings("fork", n=3, seed=123)
        b = sample_groundings("fork", n=3, seed=123)
        assert [g.name for g in a] == [g.name for g in b]

    def test_sampling_differs_for_different_seeds(self):
        a = sample_groundings("chain", n=5, seed=1)
        b = sample_groundings("chain", n=5, seed=999)
        # With 30+ chain groundings, two 5-samples should almost surely differ.
        assert [g.name for g in a] != [g.name for g in b]

    def test_n_larger_than_pool_returns_full_pool(self):
        full = groundings_for("collider")
        huge = sample_groundings("collider", n=10_000, seed=0)
        assert {g.name for g in full} == {g.name for g in huge}


# ---------------------------------------------------------------------------
# Script runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import traceback
    failed = 0
    passed = 0
    for cls in [TestLibraryShape, TestSampling]:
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
