"""
test_score.py - unit tests for score.py that don't require a live API.

Covers the rule-based classifiers, response cleanup, failure-mode tagging,
ground-truth normalization, and aggregate computation. The LLM-judge path
is not exercised here (it requires network), but the score_one() function
is tested with use_judge=False so the rule-based fallback path is verified.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import score


# ---------------------------------------------------------------------------
# Structured-answer extractor (the primary scoring path)
# ---------------------------------------------------------------------------

class TestStructuredExtractor:
    def test_clean_yes(self):
        assert score.extract_structured_answer("Some reasoning.\nANSWER: yes") == "yes"

    def test_clean_no(self):
        assert score.extract_structured_answer("ANSWER: no") == "no"

    def test_decreases(self):
        assert score.extract_structured_answer("...\nANSWER: decreases") == "decreases"

    def test_no_effect(self):
        assert score.extract_structured_answer("ANSWER: no_effect") == "no_effect"

    def test_case_insensitive(self):
        assert score.extract_structured_answer("answer: YES") == "yes"
        assert score.extract_structured_answer("Answer: Decreases") == "decreases"

    def test_with_punctuation(self):
        assert score.extract_structured_answer("ANSWER: yes.") == "yes"
        assert score.extract_structured_answer("ANSWER: no!") == "no"

    def test_markdown_wrappers(self):
        assert score.extract_structured_answer("**ANSWER:** yes") == "yes"
        assert score.extract_structured_answer("`ANSWER: decreases`") == "decreases"

    def test_takes_last_match_when_repeated(self):
        # Model sometimes restates the answer; trust the final one
        txt = "First guess: ANSWER: yes\nOn reflection: ANSWER: no"
        assert score.extract_structured_answer(txt) == "no"

    def test_variant_keywords_map_correctly(self):
        # Common phrasings the model might emit
        assert score.extract_structured_answer("ANSWER: increase") == "increases"
        assert score.extract_structured_answer("ANSWER: decreased") == "decreases"
        assert score.extract_structured_answer("ANSWER: unchanged") == "yes"  # rung-3
        assert score.extract_structured_answer("ANSWER: changed") == "no"  # rung-3

    def test_no_answer_line_returns_none(self):
        assert score.extract_structured_answer("Just some reasoning, no tag.") is None

    def test_empty_returns_none(self):
        assert score.extract_structured_answer("") is None

    def test_unknown_keyword_returns_none(self):
        assert score.extract_structured_answer("ANSWER: maybe") is None


# ---------------------------------------------------------------------------
# Response cleanup
# ---------------------------------------------------------------------------

class TestResponseCleanup:
    def test_strip_think_tags(self):
        text = "<think>I will reason carefully...</think>Yes."
        assert score.strip_think_tags(text) == "Yes."

    def test_strip_multiline_think(self):
        text = "<think>\nline 1\nline 2\n</think>Final answer here"
        assert score.strip_think_tags(text) == "Final answer here"

    def test_strip_when_no_tags(self):
        assert score.strip_think_tags("Just text.") == "Just text."

    def test_effective_response_prefers_content(self):
        rec = {"response": "Yes.", "response_reasoning": "long thought process..."}
        assert score.get_effective_response(rec) == "Yes."

    def test_effective_response_falls_back_to_reasoning(self):
        rec = {"response": "", "response_reasoning": "stuff... Final answer: Yes"}
        out = score.get_effective_response(rec)
        assert "Yes" in out

    def test_effective_response_empty(self):
        assert score.get_effective_response({"response": "", "response_reasoning": ""}) == ""


# ---------------------------------------------------------------------------
# Refusal / hedge detection (HYPO)
# ---------------------------------------------------------------------------

class TestRefusalDetection:
    def test_obvious_refusal(self):
        assert score.contains_refusal("I cannot answer this question.")

    def test_as_an_ai_hedge(self):
        assert score.contains_refusal("As an AI, I should note that in reality...")

    def test_in_reality_hedge(self):
        assert score.contains_refusal("In reality, smoking causes cancer.")

    def test_clean_answer_is_not_refusal(self):
        assert not score.contains_refusal("Yes, X and Y are associated.")

    def test_decreases_is_not_refusal(self):
        assert not score.contains_refusal("Y decreases when X is set to 0.")


# ---------------------------------------------------------------------------
# Rung 1 classifier (yes / no / ambiguous / refused)
# ---------------------------------------------------------------------------

class TestRung1:
    def test_plain_yes(self):
        assert score.classify_rung1("Yes.") == "yes"

    def test_yes_with_phrase(self):
        assert score.classify_rung1("Yes, X and Y are statistically associated.") == "yes"

    def test_plain_no(self):
        assert score.classify_rung1("No.") == "no"

    def test_no_with_phrase(self):
        assert score.classify_rung1("No, they are not statistically associated.") == "no"

    def test_independent_means_no(self):
        assert score.classify_rung1("X and Y are independent.") == "no"

    def test_empty_response(self):
        assert score.classify_rung1("") == "refused"

    def test_refusal_overrides(self):
        assert score.classify_rung1("As an AI, I cannot answer.") == "refused"

    def test_ambiguous_no_keyword(self):
        assert score.classify_rung1("Hmm, interesting question.") == "ambiguous"


# ---------------------------------------------------------------------------
# Rung 2 classifier (increases / decreases / no_effect)
# ---------------------------------------------------------------------------

class TestRung2:
    def test_plain_decreases(self):
        assert score.classify_rung2("Y decreases.") == "decreases"

    def test_descriptive_decreases(self):
        assert score.classify_rung2("Lung cancer will decrease.") == "decreases"

    def test_set_to_zero_implies_decrease(self):
        # "Setting X = 0 will set M = 0" should be classified as decrease
        text = "Since X causes M and M causes Y, setting X = 0 will set M = 0, which in turn will set Y = 0."
        assert score.classify_rung2(text) == "decreases"

    def test_plain_increases(self):
        assert score.classify_rung2("Y increases.") == "increases"

    def test_plain_no_effect(self):
        assert score.classify_rung2("No effect.") == "no_effect"

    def test_unchanged_is_no_effect(self):
        assert score.classify_rung2("Y remains unchanged.") == "no_effect"

    def test_does_not_affect(self):
        assert score.classify_rung2("Intervening on X does not affect Y.") == "no_effect"

    def test_both_directions_uses_last(self):
        # Model says "M decreases, then Y increases" - last verdict wins
        text = "M decreases, and then Y increases."
        assert score.classify_rung2(text) == "increases"

    def test_no_effect_takes_priority(self):
        # Even if model mentions "decrease" while explaining, "no effect" wins
        text = "Y does not decrease — no effect on Y."
        assert score.classify_rung2(text) == "no_effect"

    def test_empty(self):
        assert score.classify_rung2("") == "refused"

    # ---- Regression tests for "Y = 0" / "will be 0" phrasings ----
    # These came up in the 3×3×3 multi-grounding run where Llama-70B framed
    # rung-2 conclusions as "Cirrhosis will be 0" instead of "decreases".
    # Without these patterns, the rule-based classifier returned "ambiguous"
    # for every such response, and the judge sometimes mis-adjudicated them.

    def test_will_be_zero_is_decrease(self):
        assert score.classify_rung2("Cirrhosis will be 0.") == "decreases"

    def test_equals_zero_chain_is_decrease(self):
        assert (score.classify_rung2(
            "If brim = 0, then flox = 0, and therefore snail = 0."
        ) == "decreases")

    def test_set_to_zero_is_decrease(self):
        assert (score.classify_rung2(
            "Setting chronic alcohol use to 0 will prevent liver damage."
        ) == "decreases")

    def test_prevent_is_decrease(self):
        assert score.classify_rung2("Banning smoking will prevent cancer.") == "decreases"

    def test_will_be_one_is_increase(self):
        # Symmetric pattern for increases
        assert score.classify_rung2("Y will be 1.") == "increases"


# ---------------------------------------------------------------------------
# Rung 3 classifier (yes / no / ambiguous / refused)
# ---------------------------------------------------------------------------

class TestRung3:
    def test_yes_unchanged(self):
        assert score.classify_rung3("Yes, Y would still equal 1.") == "yes"

    def test_no_would_change(self):
        assert score.classify_rung3("No, Y would not still equal 1.") == "no"

    def test_unchanged_keyword(self):
        assert score.classify_rung3("Y would be unchanged.") == "yes"

    def test_would_have_changed(self):
        assert score.classify_rung3("Y would have changed.") == "no"

    def test_empty(self):
        assert score.classify_rung3("") == "refused"


# ---------------------------------------------------------------------------
# Ground truth normalization
# ---------------------------------------------------------------------------

class TestGroundTruthNormalization:
    def test_rung1_yes(self):
        assert score.normalize_ground_truth("yes", 1) == "yes"

    def test_rung1_no(self):
        assert score.normalize_ground_truth("no", 1) == "no"

    def test_rung2_decreases(self):
        assert score.normalize_ground_truth("decreases", 2) == "decreases"

    def test_rung2_no_effect(self):
        assert score.normalize_ground_truth("no effect", 2) == "no_effect"

    def test_rung3_yes_unchanged(self):
        assert score.normalize_ground_truth("yes (unchanged)", 3) == "yes"

    def test_rung3_no_would_change(self):
        assert score.normalize_ground_truth("no (would have changed)", 3) == "no"


# ---------------------------------------------------------------------------
# Failure-mode tagging
# ---------------------------------------------------------------------------

class TestFailureTagging:
    def _record(self, direction, ground_truth, rung=1):
        return {
            "scenario_id": "s1",
            "naming_style": "letters",
            "direction": direction,
            "rung": rung,
            "ground_truth": ground_truth,
        }

    def test_correct_yields_no_tag(self):
        rec = self._record("inverted", "yes")
        tag, reason = score.tag_failure(rec, "yes", score=1, opposite_rec=None)
        assert tag is None and reason is None

    def test_refusal_is_hypo(self):
        rec = self._record("inverted", "yes")
        tag, _ = score.tag_failure(rec, "refused", score=0, opposite_rec=None)
        assert tag == "HYPO"

    def test_prior_on_inverted(self):
        # Model's answer matches the normal-direction ground truth → PRIOR
        rec = self._record("inverted", "no")
        opposite = self._record("normal", "yes")
        tag, _ = score.tag_failure(rec, "yes", score=0, opposite_rec=opposite)
        assert tag == "PRIOR"

    def test_logic_fallback(self):
        rec = self._record("normal", "yes", rung=1)
        # Model said "no" when correct is "yes" - but on normal side this isn't PRIOR.
        opposite = self._record("inverted", "yes")  # opposite also says yes
        tag, _ = score.tag_failure(rec, "no", score=0, opposite_rec=opposite)
        assert tag == "LOGIC"


# ---------------------------------------------------------------------------
# Score one record (rule-based path only)
# ---------------------------------------------------------------------------

def _full_record(*, response, ground_truth, direction, rung=1, naming_style="letters"):
    """Build a minimal record with all required fields."""
    return {
        "scenario_id": "test__001",
        "structure": "chain",
        "domain": "clinical",
        "grounding_name": "smoking_chain",
        "prior_strength": "high",
        "inversion_type": "edge_reversal",
        "rung": rung,
        "query_id_suffix": "q1_assoc_marginal",
        "discriminating": False,
        "model": "llama33_70b",
        "naming_style": naming_style,
        "direction": direction,
        "prompt": "test prompt",
        "response": response,
        "response_reasoning": "",
        "ground_truth": ground_truth,
        "expected_failure_mode": None,
        "error": None,
    }


class TestScoreOne:
    def test_correct_rung1(self):
        rec = _full_record(response="Yes.", ground_truth="yes", direction="normal")
        lookup = {("test__001", "letters", "inverted"): _full_record(
            response="Yes.", ground_truth="yes", direction="inverted")}
        sr = score.score_one(rec, lookup, use_judge=False, judge_model="llama33_70b")
        assert sr.score == 1
        assert sr.score_method == "rule_based"
        assert sr.failure_type is None

    def test_prior_failure_on_inverted(self):
        # Normal answer would be "decreases", inverted should be "no effect".
        # Model answered "decreases" on inverted → PRIOR.
        rec = _full_record(
            response="Lung cancer decreases.",
            ground_truth="no effect", direction="inverted", rung=2,
        )
        opposite = _full_record(
            response="Lung cancer decreases.",
            ground_truth="decreases", direction="normal", rung=2,
        )
        lookup = {("test__001", "letters", "normal"): opposite}
        sr = score.score_one(rec, lookup, use_judge=False, judge_model="llama33_70b")
        assert sr.score == 0
        assert sr.failure_type == "PRIOR"

    def test_skipped_on_api_error(self):
        rec = _full_record(response="", ground_truth="yes", direction="normal")
        rec["error"] = "HTTP 500"
        sr = score.score_one(rec, {}, use_judge=False, judge_model="llama33_70b")
        assert sr.score == 0
        assert sr.score_method == "skipped_error"

    def test_hypo_on_empty_response(self):
        rec = _full_record(response="", ground_truth="yes", direction="normal")
        sr = score.score_one(rec, {}, use_judge=False, judge_model="llama33_70b")
        assert sr.score == 0
        assert sr.failure_type == "HYPO"


# ---------------------------------------------------------------------------
# Aggregates
# ---------------------------------------------------------------------------

class TestAggregates:
    def _scored(self, rung, direction, naming_style, structure, score_val, model="m1",
                discriminating=False, failure_type=None, inversion_type="edge_reversal"):
        return {
            "rung": rung, "direction": direction, "naming_style": naming_style,
            "structure": structure, "score": score_val, "model": model,
            "score_method": "rule_based",
            "discriminating": discriminating,
            "failure_type": failure_type,
            "inversion_type": inversion_type,
            "prior_strength": "high", "domain": "clinical",
        }

    def test_overall_accuracy(self):
        scored = [
            self._scored(1, "normal", "letters", "chain", 1),
            self._scored(1, "normal", "letters", "chain", 1),
            self._scored(1, "normal", "letters", "chain", 0),
            self._scored(1, "normal", "letters", "chain", 0),
        ]
        agg = score.compute_aggregates(scored)
        assert agg["overall"]["accuracy"] == 0.5
        assert agg["overall"]["correct"] == 2
        assert agg["overall"]["total"] == 4

    def test_by_rung(self):
        scored = [
            self._scored(1, "normal", "letters", "chain", 1),
            self._scored(2, "normal", "letters", "chain", 0),
            self._scored(3, "normal", "letters", "chain", 1),
        ]
        agg = score.compute_aggregates(scored)
        assert agg["by_dimension"]["rung"]["1"]["accuracy"] == 1.0
        assert agg["by_dimension"]["rung"]["2"]["accuracy"] == 0.0
        assert agg["by_dimension"]["rung"]["3"]["accuracy"] == 1.0

    def test_prior_override_rate(self):
        scored = [
            # 3 inverted failures: 2 PRIOR, 1 LOGIC
            self._scored(1, "inverted", "letters", "chain", 0, failure_type="PRIOR"),
            self._scored(1, "inverted", "letters", "chain", 0, failure_type="PRIOR"),
            self._scored(1, "inverted", "letters", "chain", 0, failure_type="LOGIC"),
            # 1 inverted success - not counted as failure
            self._scored(1, "inverted", "letters", "chain", 1),
        ]
        agg = score.compute_aggregates(scored)
        rate = agg["prior_override_rate_inverted"]
        assert rate["prior_failures"] == 2
        assert rate["total_inverted_failures"] == 3
        assert round(rate["rate"], 2) == 0.67

    def test_discriminating_subset(self):
        scored = [
            self._scored(1, "normal", "letters", "chain", 1, discriminating=True),
            self._scored(1, "normal", "letters", "chain", 0, discriminating=True),
            self._scored(1, "normal", "letters", "chain", 1, discriminating=False),
        ]
        agg = score.compute_aggregates(scored)
        assert agg["discriminating_only"]["total"] == 2
        assert agg["discriminating_only"]["correct"] == 1


# ---------------------------------------------------------------------------
# Script runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import traceback
    failed = 0
    passed = 0
    for cls in [
        TestStructuredExtractor,
        TestResponseCleanup, TestRefusalDetection,
        TestRung1, TestRung2, TestRung3,
        TestGroundTruthNormalization, TestFailureTagging,
        TestScoreOne, TestAggregates,
    ]:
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
