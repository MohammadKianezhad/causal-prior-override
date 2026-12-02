"""
test_analysis.py - unit tests for the analysis layer.

The regression itself (statsmodels) is exercised end-to-end by running
`python3 analysis.py` on a real scored file. Here we cover the deterministic
helpers - ground-truth normalization, accuracy tables, marginal bootstrapping,
McNemar pairing - that don't require a live regression fit.
"""

import json
import os
import sys
import tempfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import analysis


def _toy_records() -> list[dict]:
    """A small, deterministic dataset that covers the codepaths."""
    base = {
        "structure": "chain", "inversion_type": "edge_reversal",
        "prior_strength": "high", "domain": "clinical", "discriminating": True,
        "model": "llama33_70b", "query_id_suffix": "q2_intervene_ancestor",
    }
    rows = []
    # Two paired scenarios across naming_style × direction with mixed outcomes
    for sid in ["s1", "s2"]:
        for style in ["grounded", "letters", "nonsense"]:
            for dirn in ["normal", "inverted"]:
                rows.append({
                    **base, "scenario_id": sid,
                    "naming_style": style, "direction": dirn,
                    "rung": 2, "ground_truth": "decreases" if dirn == "normal" else "no effect",
                    # Score pattern: grounded fails more on inverted (PRIOR pattern)
                    "score": 1 if (style != "grounded" or dirn == "normal") else 0,
                })
    return rows


# ---------------------------------------------------------------------------
# Loading + normalization
# ---------------------------------------------------------------------------

class TestLoading:
    def test_load_and_derive_columns(self):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            for r in _toy_records():
                f.write(json.dumps(r) + "\n")
            path = f.name
        try:
            df = analysis.load_scored(path)
            assert "gt_category" in df.columns
            assert "query_role" in df.columns
            # Rung-2 "decreases" should normalize correctly
            r2_dec = df[df["ground_truth"] == "decreases"]
            assert all(r2_dec["gt_category"] == "decreases")
            r2_ne = df[df["ground_truth"] == "no effect"]
            assert all(r2_ne["gt_category"] == "no_effect")
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# Accuracy table builder
# ---------------------------------------------------------------------------

class TestAccuracyTable:
    def test_accuracy_table_by_one_column(self):
        df = pd.DataFrame(_toy_records())
        tbl = analysis.accuracy_table(df, ["naming_style"])
        # 4 rows per (style × scenario × direction) → 4 records per style
        groundeds = tbl[tbl["naming_style"] == "grounded"]
        assert len(groundeds) == 1
        # grounded scored 0 on inverted (2 records) and 1 on normal (2 records) → 2/4
        assert groundeds["correct"].iloc[0] == 2
        assert groundeds["total"].iloc[0] == 4
        assert groundeds["accuracy"].iloc[0] == 0.5

    def test_accuracy_table_by_two_columns(self):
        df = pd.DataFrame(_toy_records())
        tbl = analysis.accuracy_table(df, ["naming_style", "direction"])
        # 6 cells total
        assert len(tbl) == 6
        grounded_inv = tbl[(tbl["naming_style"] == "grounded") &
                           (tbl["direction"] == "inverted")]
        assert grounded_inv["correct"].iloc[0] == 0  # grounded inverted all wrong
        nonsense_norm = tbl[(tbl["naming_style"] == "nonsense") &
                            (tbl["direction"] == "normal")]
        assert nonsense_norm["correct"].iloc[0] == 2  # nonsense normal all right


# ---------------------------------------------------------------------------
# Descriptive summary
# ---------------------------------------------------------------------------

class TestDescriptive:
    def test_descriptive_contains_expected_dimensions(self):
        df = pd.DataFrame(_toy_records())
        df["gt_category"] = df.apply(analysis._normalize_gt, axis=1)
        df["query_role"] = df["query_id_suffix"].apply(
            lambda s: s.split("_", 1)[1] if "_" in s else s
        )
        desc = analysis.descriptive_summary(df)
        assert "overall" in desc
        assert "by_naming_style" in desc
        assert "by_direction" in desc
        assert "by_direction__naming_style" in desc
        # Overall accuracy: only the 2 grounded-inverted records fail (one per scenario),
        # so 10/12 correct.
        assert round(desc["overall"]["accuracy"], 3) == round(10 / 12, 3)


# ---------------------------------------------------------------------------
# Bootstrap CI
# ---------------------------------------------------------------------------

class TestBootstrap:
    def test_bootstrap_ci_widths_make_sense(self):
        df = pd.DataFrame({"score": [1, 1, 1, 1, 0, 0, 0, 0]})  # 50% accurate, n=8
        mean, lo, hi = analysis.bootstrap_accuracy_ci(df, n_reps=500, seed=0)
        assert abs(mean - 0.5) < 1e-9
        assert lo < mean < hi
        # CI should be wider than 0 with n=8
        assert (hi - lo) > 0.1

    def test_bootstrap_handles_empty(self):
        df = pd.DataFrame({"score": []})
        mean, lo, hi = analysis.bootstrap_accuracy_ci(df)
        assert mean == lo == hi == 0.0


# ---------------------------------------------------------------------------
# McNemar pairing
# ---------------------------------------------------------------------------

class TestMcNemar:
    def test_paired_test_returns_expected_keys(self):
        df = pd.DataFrame(_toy_records())
        result = analysis.mcnemar_paired(df)
        assert "n_paired_scenarios" in result
        assert "b_normal_right_inverted_wrong" in result
        assert "c_normal_wrong_inverted_right" in result
        assert "p_value_exact" in result
        # In our toy data: grounded shows normal-right/inverted-wrong (2 pairs each scenario)
        # letters and nonsense show neither asymmetry → b=2, c=0
        assert result["b_normal_right_inverted_wrong"] == 2  # grounded × 2 scenarios
        assert result["c_normal_wrong_inverted_right"] == 0


# ---------------------------------------------------------------------------
# Script runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import traceback
    failed = 0
    passed = 0
    for cls in [TestLoading, TestAccuracyTable, TestDescriptive,
                TestBootstrap, TestMcNemar]:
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
