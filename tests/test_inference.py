"""
test_inference.py - tests for the inference pipeline that don't require
an API key or network access.

We cover:
  - Schema validation on input records
  - Task enumeration (correct counts, correct filtering)
  - Resumability logic (done-key parsing)
  - Output record shape

API-calling code is exercised manually with `--dry-run`; we don't mock the
requests layer here because Together AI's response shape is the source of
truth and re-implementing it as a mock would be more brittle than useful.
"""

import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import inference


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def _minimal_record(id_: str = "chain__test__edge_reversal__q1") -> dict:
    """Build a v2-schema input record with the smallest valid fields."""
    return {
        "id": id_,
        "structure": "chain",
        "domain": "clinical",
        "grounding_name": "test_chain",
        "prior_strength": "high",
        "inversion_type": "edge_reversal",
        "rung": 1,
        "query_id_suffix": "q1_assoc_marginal",
        "discriminating": True,
        "answers": {"normal": "yes", "inverted": "no"},
        "expected_failure_mode": {"normal": None, "inverted": "PRIOR"},
        "prompts": {
            "grounded":  {"normal": "G_NORMAL", "inverted": "G_INVERTED"},
            "letters":   {"normal": "L_NORMAL", "inverted": "L_INVERTED"},
            "nonsense":  {"normal": "N_NORMAL", "inverted": "N_INVERTED"},
        },
    }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

class TestValidation:
    def test_valid_record_passes(self):
        rec = _minimal_record()
        # should not raise
        inference._validate_input_record(rec, "test", 1)

    def test_missing_required_field_raises(self):
        rec = _minimal_record()
        del rec["prompts"]
        try:
            inference._validate_input_record(rec, "test", 1)
        except ValueError as e:
            assert "prompts" in str(e)
            return
        assert False, "expected ValueError"

    def test_prompts_must_be_dict(self):
        rec = _minimal_record()
        rec["prompts"] = "not a dict"
        try:
            inference._validate_input_record(rec, "test", 1)
        except ValueError as e:
            assert "prompts" in str(e)
            return
        assert False, "expected ValueError"


# ---------------------------------------------------------------------------
# Task enumeration
# ---------------------------------------------------------------------------

class TestEnumeration:
    def test_full_cross_product(self):
        recs = [_minimal_record()]
        tasks = inference.enumerate_tasks(
            recs,
            models=list(inference.MODELS.keys()),
            naming_styles=["grounded", "letters", "nonsense"],
            directions=["normal", "inverted"],
        )
        # 1 record × N models × 3 styles × 2 directions
        assert len(tasks) == len(inference.MODELS) * 3 * 2

    def test_filter_by_models(self):
        recs = [_minimal_record()]
        tasks = inference.enumerate_tasks(
            recs,
            models=[next(iter(inference.MODELS))],
            naming_styles=["grounded"],
            directions=["normal"],
        )
        assert len(tasks) == 1
        assert tasks[0].model == next(iter(inference.MODELS))
        assert tasks[0].naming_style == "grounded"
        assert tasks[0].direction == "normal"
        assert tasks[0].prompt == "G_NORMAL"
        assert tasks[0].ground_truth == "yes"
        assert tasks[0].strategy == "baseline"  # default

    def test_strategies_multiply_tasks(self):
        recs = [_minimal_record()]
        tasks = inference.enumerate_tasks(
            recs, models=[next(iter(inference.MODELS))],
            naming_styles=["grounded"], directions=["normal"],
            strategies=["baseline", "graph_extraction", "cot"],
        )
        assert len(tasks) == 3
        assert {t.strategy for t in tasks} == {"baseline", "graph_extraction", "cot"}

    def test_strategy_keys_are_unique(self):
        recs = [_minimal_record()]
        tasks = inference.enumerate_tasks(
            recs, models=[next(iter(inference.MODELS))],
            naming_styles=["grounded"], directions=["normal"],
            strategies=["baseline", "cot"],
        )
        keys = [t.key() for t in tasks]
        assert len(keys) == len(set(keys))  # strategy differentiates the key

    def test_limit_caps_input_records(self):
        recs = [_minimal_record(f"r{i}") for i in range(10)]
        tasks = inference.enumerate_tasks(
            recs, models=[next(iter(inference.MODELS))], naming_styles=["grounded"],
            directions=["normal"], limit=3,
        )
        assert len(tasks) == 3
        ids = {t.scenario_id for t in tasks}
        assert ids == {"r0", "r1", "r2"}

    def test_task_keys_are_unique(self):
        recs = [_minimal_record(f"r{i}") for i in range(5)]
        tasks = inference.enumerate_tasks(
            recs, models=list(inference.MODELS.keys()),
            naming_styles=["grounded", "letters"], directions=["normal", "inverted"],
        )
        keys = [t.key() for t in tasks]
        assert len(keys) == len(set(keys)), "task keys should be unique"

    def test_ground_truth_propagates_correctly(self):
        recs = [_minimal_record()]
        tasks = inference.enumerate_tasks(
            recs, models=[next(iter(inference.MODELS))], naming_styles=["grounded"],
            directions=["normal", "inverted"],
        )
        gt = {t.direction: t.ground_truth for t in tasks}
        assert gt["normal"] == "yes"
        assert gt["inverted"] == "no"


# ---------------------------------------------------------------------------
# Per-structure grounding filter
# ---------------------------------------------------------------------------

def _records_for_filter_tests() -> list[dict]:
    """Synthesize records spanning multiple groundings and structures."""
    recs: list[dict] = []
    for structure, groundings in [
        ("chain", ["chain_a", "chain_b", "chain_c", "chain_d", "chain_e"]),
        ("fork", ["fork_a", "fork_b", "fork_c"]),
        ("collider", ["collider_a", "collider_b"]),
    ]:
        for g in groundings:
            r = _minimal_record(f"{structure}__{g}__inv__q1")
            r["structure"] = structure
            r["grounding_name"] = g
            recs.append(r)
    return recs


class TestGroundingFilter:
    def test_no_filter_returns_all_records(self):
        recs = _records_for_filter_tests()
        out, picked = inference.filter_groundings_per_structure(
            recs, {"chain": None, "fork": None, "collider": None}, seed=42,
        )
        assert len(out) == len(recs)
        assert len(picked["chain"]) == 5
        assert len(picked["fork"]) == 3
        assert len(picked["collider"]) == 2

    def test_filter_picks_n_groundings(self):
        recs = _records_for_filter_tests()
        out, picked = inference.filter_groundings_per_structure(
            recs, {"chain": 2, "fork": 1, "collider": 2}, seed=42,
        )
        assert len(picked["chain"]) == 2
        assert len(picked["fork"]) == 1
        assert len(picked["collider"]) == 2
        # All output records must come from selected groundings
        selected = set(picked["chain"]) | set(picked["fork"]) | set(picked["collider"])
        for r in out:
            assert r["grounding_name"] in selected

    def test_filter_is_deterministic_with_seed(self):
        recs = _records_for_filter_tests()
        a, _ = inference.filter_groundings_per_structure(
            recs, {"chain": 2}, seed=123,
        )
        b, _ = inference.filter_groundings_per_structure(
            recs, {"chain": 2}, seed=123,
        )
        assert [r["grounding_name"] for r in a] == [r["grounding_name"] for r in b]

    def test_filter_changes_with_different_seed(self):
        recs = _records_for_filter_tests()
        a, _ = inference.filter_groundings_per_structure(
            recs, {"chain": 2}, seed=1,
        )
        b, _ = inference.filter_groundings_per_structure(
            recs, {"chain": 2}, seed=999,
        )
        # With 5 chain groundings and pick-2, the two seeds should usually differ
        assert {r["grounding_name"] for r in a} != {r["grounding_name"] for r in b}

    def test_filter_oversize_n_returns_all(self):
        recs = _records_for_filter_tests()
        _, picked = inference.filter_groundings_per_structure(
            recs, {"fork": 10}, seed=0,
        )
        assert len(picked["fork"]) == 3  # only 3 exist; all kept


# ---------------------------------------------------------------------------
# Resumability
# ---------------------------------------------------------------------------

class TestResumability:
    def test_load_done_keys_empty_when_missing(self):
        assert inference.load_done_keys("/tmp/nonexistent_file.jsonl") == set()

    def test_load_done_keys_skips_error_records(self):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
            # Two successful, one error
            f.write(json.dumps({
                "scenario_id": "s1", "model": next(iter(inference.MODELS)),
                "naming_style": "grounded", "direction": "normal",
                "error": None,
            }) + "\n")
            f.write(json.dumps({
                "scenario_id": "s2", "model": next(iter(inference.MODELS)),
                "naming_style": "grounded", "direction": "normal",
                "error": "HTTP 500",
            }) + "\n")
            f.write(json.dumps({
                "scenario_id": "s3", "model": next(iter(inference.MODELS)),
                "naming_style": "letters", "direction": "inverted",
                "error": None,
            }) + "\n")
            path = f.name
        try:
            done = inference.load_done_keys(path)
            mdl = next(iter(inference.MODELS))
            # records lack a 'strategy' field → load_done_keys defaults to baseline
            assert f"s1|{mdl}|grounded|normal|baseline" in done
            assert f"s2|{mdl}|grounded|normal|baseline" not in done  # error → re-try
            assert f"s3|{mdl}|letters|inverted|baseline" in done
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# Output record shape
# ---------------------------------------------------------------------------

class TestOutputRecord:
    def test_output_record_has_expected_keys(self):
        recs = [_minimal_record()]
        tasks = inference.enumerate_tasks(
            recs, models=[next(iter(inference.MODELS))], naming_styles=["grounded"],
            directions=["normal"],
        )
        api_result = {
            "response": "Yes.", "response_reasoning": "thinking...",
            "finish_reason": "stop", "latency_seconds": 1.2,
            "tokens_prompt": 100, "tokens_completion": 5, "tokens_reasoning": 30,
            "attempt": 1, "error": None,
        }
        rec = inference._build_output_record(tasks[0], api_result, "sys")
        expected_keys = {
            "scenario_id", "structure", "domain", "grounding_name", "prior_strength",
            "inversion_type", "rung", "query_id_suffix", "discriminating",
            "model", "model_id", "is_reasoning", "naming_style", "direction",
            "strategy",
            "system_prompt", "structured_output_requested",
            "prompt", "response", "response_reasoning",
            "finish_reason", "ground_truth", "expected_failure_mode",
            "tokens_prompt", "tokens_completion", "tokens_reasoning",
            "latency_seconds", "attempts", "error", "timestamp",
        }
        assert set(rec.keys()) == expected_keys

    def test_error_propagates_into_output(self):
        recs = [_minimal_record()]
        tasks = inference.enumerate_tasks(
            recs, models=[next(iter(inference.MODELS))], naming_styles=["grounded"],
            directions=["normal"],
        )
        api_result = {
            "response": None, "response_reasoning": None,
            "finish_reason": None, "latency_seconds": 0.0,
            "tokens_prompt": None, "tokens_completion": None, "tokens_reasoning": None,
            "attempt": 3, "error": "HTTP 500",
        }
        rec = inference._build_output_record(tasks[0], api_result, "sys")
        assert rec["error"] == "HTTP 500"
        assert rec["response"] is None


# ---------------------------------------------------------------------------
# Prompting / remediation strategies
# ---------------------------------------------------------------------------

class TestStrategies:
    def _task(self, strategy):
        recs = [_minimal_record()]
        return inference.enumerate_tasks(
            recs, models=[next(iter(inference.MODELS))],
            naming_styles=["grounded"], directions=["normal"],
            strategies=[strategy])[0]

    def test_baseline_payload_is_plain(self):
        t = self._task("baseline")
        payload = inference._build_payload(t, "SYS", 100, 0.0, structured_output=False)
        # baseline adds nothing before the prompt
        assert payload["messages"][1]["content"] == "G_NORMAL"
        assert payload["messages"][0]["content"] == "SYS"

    def test_graph_extraction_prepends_instruction(self):
        t = self._task("graph_extraction")
        payload = inference._build_payload(t, "SYS", 100, 0.0, structured_output=False)
        user = payload["messages"][1]["content"]
        assert "directed edges" in user.lower()
        assert user.endswith("G_NORMAL")

    def test_emphasis_augments_system_prompt(self):
        t = self._task("emphasis")
        payload = inference._build_payload(t, "SYS", 100, 0.0, structured_output=False)
        assert "contradict" in payload["messages"][0]["content"].lower()

    def test_all_registered_strategies_build(self):
        for name in inference.PROMPT_STRATEGIES:
            t = self._task(name)
            payload = inference._build_payload(t, "SYS", 100, 0.0)
            assert payload["messages"][1]["content"].endswith(
                inference.STRUCTURED_OUTPUT_INSTRUCTION)


# ---------------------------------------------------------------------------
# Script runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import traceback
    failed = 0
    passed = 0
    for cls in [TestValidation, TestEnumeration, TestGroundingFilter,
                TestResumability, TestOutputRecord, TestStrategies]:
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
