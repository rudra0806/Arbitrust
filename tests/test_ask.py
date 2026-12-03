"""
tests/test_ask.py
-----------------
Tests for the three failure mode fixes in gateway/ask.py:
  1. Multi-entity ranking calculator (try_ranking_calculator)
  2. Numeric hallucination grounding check (is_grounded & ask escalation)
  3. False agreement on open-ended non-numeric answers (extract_candidate_answer)
"""

import sys
import os
from unittest.mock import MagicMock, patch
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from gateway.ask import (
    ask,
    try_ranking_calculator,
    try_percentage_calculator,
    try_unit_conversion_calculator,
    is_grounded,
    extract_numbers,
    extract_candidate_answer,
    LocalModelSampled,
)


# ---------------------------------------------------------------------------
# FAILURE MODE 1: Multi-entity ranking / comparison calculator
# ---------------------------------------------------------------------------

class TestRankingCalculator:
    def test_reproduction_1_age_ranking(self):
        """Sam (34), Priya (29), Tom (41), Lily (37) from youngest to oldest -> Priya, Sam, Lily, Tom."""
        prompt = "Sam is 34 years old, Priya is 29, Tom is 41, and Lily is 37. List these four people from youngest to oldest."
        result = try_ranking_calculator(prompt)
        assert result == "Priya, Sam, Lily, Tom"

    def test_reproduction_2_race_winner(self):
        """Alex 12.4s, Beth 11.9s, Carl 13.1s, Dana 12.0s. Who finished first? -> Beth (lowest time)."""
        prompt = "Four runners finished a race with times: Alex 12.4 seconds, Beth 11.9 seconds, Carl 13.1 seconds, Dana 12.0 seconds. Who finished first?"
        result = try_ranking_calculator(prompt)
        assert result == "Beth"

    def test_reproduction_3_city_population(self):
        """CityA (2.3M), CityB (1.8M), CityC (3.1M) from largest to smallest -> CityC, CityA, CityB."""
        prompt = "Rank these cities by population from largest to smallest: CityA has 2.3 million, CityB has 1.8 million, CityC has 3.1 million."
        result = try_ranking_calculator(prompt)
        assert result == "CityC, CityA, CityB"

    def test_returns_none_for_non_ranking_prompt(self):
        """Prompts without ranking intent or ambiguous direction return None to let normal flow handle them."""
        prompt = "Alice has 5 apples and Bob has 3 apples. How many apples do they have in total?"
        assert try_ranking_calculator(prompt) is None

    def test_returns_none_for_single_entity(self):
        """Prompts with fewer than 2 entities return None."""
        prompt = "Sam is 34 years old. Is he older than 30?"
        assert try_ranking_calculator(prompt) is None

    def test_ask_integration_bypasses_llm(self):
        """When ranking calculator matches, ask() returns calculator source without calling local/API models."""
        prompt = "Sam is 34 years old, Priya is 29, Tom is 41, and Lily is 37. List these four people from youngest to oldest."
        res = ask(prompt, verbose=False)
        assert res["source"] == "calculator"
        assert res["answer"] == "Priya, Sam, Lily, Tom"
        assert res["samples_agreed"] is None


# ---------------------------------------------------------------------------
# FAILURE MODE 2: Numeric hallucination grounding check
# ---------------------------------------------------------------------------

class TestNumericGrounding:
    def test_bank_account_reproduction_is_ungrounded(self):
        """Replies introducing 1000, 2000 when prompt only has $50, $80, $25, $10 are marked ungrounded."""
        prompt = "A bank account starts at $50. A withdrawal of $80 is made, then a deposit of $25, then another withdrawal of $10. What is the final balance?"
        reply = (
            "Suppose the bank account starts with 1000. A withdrawal of 2000 is made, "
            "then another deposit, ending with 1000. The balance is unchanged."
        )
        assert is_grounded(prompt, reply) is False

    def test_single_derived_answer_remains_grounded(self):
        """A normal calculation producing 1 new final answer number is grounded."""
        prompt = "What is 17 times 23?"
        reply = "17 * 23 = 391. Therefore the answer is 391."
        assert is_grounded(prompt, reply) is True

    def test_bank_account_escalates_to_api(self):
        """When local samples hallucinate ungrounded numbers, ask() forces escalation to API."""
        prompt = "A bank account starts at $50. A withdrawal of $80 is made, then a deposit of $25, then another withdrawal of $10. What is the final balance?"
        hallucinated_text = "Assume balance is 1000. After 2000 withdrawn and 1000 deposited, balance is unchanged."

        with patch("gateway.ask.LocalModelSampled") as mock_local_cls, patch("gateway.ask.APIModel") as mock_api_cls:
            mock_local = MagicMock()
            mock_local.side_effect = lambda p: {"text": hallucinated_text}
            mock_local_cls.return_value = mock_local

            mock_api = MagicMock()
            mock_api.side_effect = lambda p: {"text": "-$15"}
            mock_api_cls.return_value = mock_api

            res = ask(prompt, verbose=False)

            # Must escalate to API because all 3 local samples are ungrounded
            assert res["source"] == "api"
            assert res["samples_agreed"] is False
            assert res["answer"] == "-$15"
            mock_api.assert_called_once_with(prompt)


# ---------------------------------------------------------------------------
# FAILURE MODE 3: Open-ended non-numeric answers & candidate extraction
# ---------------------------------------------------------------------------

class TestCandidateExtractionAndAgreement:
    def test_numbered_list_does_not_extract_trailing_number(self):
        """A numbered list does not extract its own trailing index (e.g. '3')."""
        prompt = "Give me three ideas for a birthday gift for a 10-year-old who likes dinosaurs."
        reply = "Here are 3 ideas:\n1. Dinosaur excavation kit\n2. T-rex action figure\n3. Prehistoric puzzle"
        cand = extract_candidate_answer(reply, prompt)
        assert cand != "3"
        # Should return full normalized text
        assert "dinosaur excavation kit" in cand

    def test_numbered_sequential_math_extracts_candidate(self):
        r"""Sequential numbered math steps ending in a concluding phrase extract the final answer."""
        prompt = "A bank account starts at $50. A withdrawal of $80 is made, then a deposit of $25, then another withdrawal of $10. What is the final balance?"
        reply = (
            "1. Start with $50.\n"
            "2. Withdraw $80, balance -$30.\n"
            "3. Deposit $25, balance -$5.\n"
            r"4. Withdraw $10. Therefore \boxed{-15}."
        )
        assert extract_candidate_answer(reply, prompt) == "-15"

    def test_open_ended_email_does_not_extract_signoff_word(self):
        """An email without concluding phrase does not extract the sign-off word."""
        prompt = "Write a short, friendly email asking a colleague to reschedule a meeting."
        reply = "Hi Mark,\nCould we reschedule our meeting to Friday afternoon?\nThanks,\nAlice"
        cand = extract_candidate_answer(reply, prompt)
        assert cand != "alice"
        assert cand != "thanks"
        assert "could we reschedule" in cand

    def test_verified_math_boxed_still_matches(self):
        r"""Mathematical answers with \boxed{...} extract the boxed candidate."""
        prompt = "What is 40 + 4?"
        reply = r"After solving, we get \boxed{44}."
        assert extract_candidate_answer(reply, prompt) == "44"

    def test_verified_math_equals_still_matches(self):
        """Mathematical answers with '=' extract the answer after equals."""
        prompt = "What is 17 times 23?"
        reply = "17 * 23 = 391"
        assert extract_candidate_answer(reply, prompt) == "391"

    def test_verified_math_concluding_phrases_match(self):
        """Explicit concluding phrases ('the answer is', 'therefore', etc.) extract the answer."""
        prompt_math = "What is 17 times 23?"
        assert extract_candidate_answer("Therefore, the answer is 44.", "What is 40 + 4?") == "44"
        assert extract_candidate_answer("The total is 391.", prompt_math) == "391"
        assert extract_candidate_answer("So, 44.", "What is 40 + 4?") == "44"
        assert extract_candidate_answer("Thus 44.", "What is 40 + 4?") == "44"

    def test_restated_prompt_number_twelve_endings_differ_and_thursday_pair_matches(self):
        """Restated input number '12' is not extracted as candidate; answer words after it are used."""
        prompt = "If today is Wednesday, what day is it 12 days from now?"
        e1 = "Therefore, 12 days from today, which is Wednesday, will be a Sunday."
        e2 = "Therefore, 12 days from Wednesday is a Monday."
        e3 = "Therefore, 12 days from now would be Thursday."
        e3_dup = "Therefore, 12 days from now would be Thursday."

        c1 = extract_candidate_answer(e1, prompt)
        c2 = extract_candidate_answer(e2, prompt)
        c3 = extract_candidate_answer(e3, prompt)
        c3_dup = extract_candidate_answer(e3_dup, prompt)

        assert c1 == "sunday"
        assert c2 == "monday"
        assert c3 == "thursday"
        assert len({c1, c2, c3}) == 3
        # Thursday / Thursday pair matches
        assert c3 == c3_dup == "thursday"

    def test_restated_prompt_number_fifteen_endings_differ(self):
        """Restated input number '15' is not extracted as candidate; answer words after it are used."""
        prompt = "If today is Thursday, what day is it 15 days from now?"
        e1 = "Therefore, 15 days from now will also be a Friday."
        e2 = "So, 15 days from today, which is Friday, is Saturday."
        e3 = "Therefore, 15 days from now is a Sunday."

        c1 = extract_candidate_answer(e1, prompt)
        c2 = extract_candidate_answer(e2, prompt)
        c3 = extract_candidate_answer(e3, prompt)

        assert c1 == "friday"
        assert c2 == "saturday"
        assert c3 == "sunday"
        assert len({c1, c2, c3}) == 3

    def test_three_boxed_negative_fifteen_replies_agree(self):
        """Three step-by-step sequential math replies ending in boxed answer still agree."""
        prompt = "A bank account starts at $50. A withdrawal of $80 is made, then a deposit of $25, then another withdrawal of $10. What is the final balance?"
        r1 = r"1. Balance 50. 2. Withdraw 80. Therefore \boxed{-15}."
        r2 = r"Step 1: 50 - 80 = -30. Step 2: -30 + 25 = -5. Step 3: -5 - 10 = -15. Final answer: \boxed{-15}."
        r3 = r"After calculation, therefore \boxed{-15}."

        c1 = extract_candidate_answer(r1, prompt)
        c2 = extract_candidate_answer(r2, prompt)
        c3 = extract_candidate_answer(r3, prompt)

        assert c1 == "-15"
        assert c2 == "-15"
        assert c3 == "-15"
        assert c1 == c2 == c3

    def test_real_answer_matching_input_number_is_kept(self):
        """A real answer that equals an input number is kept if in boxed, follows 'the answer is', or is final token."""
        prompt = "Alice has 10 apples. She gives 0 to Bob. How many apples does Alice have?"
        assert extract_candidate_answer("The answer is 10.", prompt) == "10"
        assert extract_candidate_answer(r"Therefore \boxed{10}", prompt) == "10"
        assert extract_candidate_answer("Therefore, Alice has 10.", prompt) == "10"

    def test_dinosaur_gift_ideas_escalate_to_api(self):
        """Different open-ended list responses disagree on full text and escalate to API."""
        prompt = "Give me three ideas for a birthday gift for a 10-year-old who likes dinosaurs."
        replies = [
            {"text": "1. Dinosaur Lego\n2. T-Rex model\n3. Fossil dig kit"},
            {"text": "1. Dinosaur book\n2. Museum tickets\n3. Dino pajamas"},
            {"text": "1. Remote control raptor\n2. Dinosaur puzzle\n3. Wall poster"},
        ]

        with patch("gateway.ask.LocalModelSampled") as mock_local_cls, patch("gateway.ask.APIModel") as mock_api_cls:
            mock_local = MagicMock()
            mock_local.side_effect = replies
            mock_local_cls.return_value = mock_local

            mock_api = MagicMock()
            mock_api.side_effect = lambda p: {"text": "API gift suggestions"}
            mock_api_cls.return_value = mock_api

            res = ask(prompt, verbose=False)

            assert res["source"] == "api"
            assert res["samples_agreed"] is False
            assert res["answer"] == "API gift suggestions"

    def test_reschedule_email_escalates_to_api(self):
        """Different open-ended emails disagree on full text and escalate to API."""
        prompt = "Write a short, friendly email asking a colleague to reschedule a meeting."
        replies = [
            {"text": "Hi Bob,\nCould we move our chat to Friday?\nBest, Alice"},
            {"text": "Hello Bob,\nWould it be possible to reschedule our meeting?\nThanks, Alice"},
            {"text": "Hey Bob,\nLet's postpone our sync to next week.\nRegards, Alice"},
        ]

        with patch("gateway.ask.LocalModelSampled") as mock_local_cls, patch("gateway.ask.APIModel") as mock_api_cls:
            mock_local = MagicMock()
            mock_local.side_effect = replies
            mock_local_cls.return_value = mock_local

            mock_api = MagicMock()
            mock_api.side_effect = lambda p: {"text": "API written email"}
            mock_api_cls.return_value = mock_api

            res = ask(prompt, verbose=False)

            assert res["source"] == "api"
            assert res["samples_agreed"] is False
            assert res["answer"] == "API written email"

    def test_identical_math_samples_still_agree_locally(self):
        """Identical short math replies still agree and return free local answer."""
        prompt = "What is 17 * 23?"
        replies = [
            {"text": "17 * 23 = 391"},
            {"text": "The answer is 391."},
            {"text": r"Therefore \boxed{391}"},
        ]

        with patch("gateway.ask.LocalModelSampled") as mock_local_cls, patch("gateway.ask.APIModel") as mock_api_cls:
            mock_local = MagicMock()
            mock_local.side_effect = replies
            mock_local_cls.return_value = mock_local

            mock_api = MagicMock()
            mock_api_cls.return_value = mock_api

            res = ask(prompt, verbose=False)

            assert res["source"] == "local"
            assert res["samples_agreed"] is True
            mock_api.assert_not_called()


# ---------------------------------------------------------------------------
# TEMPERATURE OVERRIDE: LocalModelSampled testing
# ---------------------------------------------------------------------------

class TestLocalModelSampled:
    def test_local_model_sampled_temperature_point_seven(self):
        """Verifies that LocalModelSampled sends temperature: 0.7 in request options."""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "message": {"content": "Sampled reply"},
            "done": True,
            "done_reason": "stop",
            "prompt_eval_count": 15,
            "eval_count": 42,
        }

        with patch("gateway.ask._post_with_retry", return_value=mock_response) as mock_post:
            model = LocalModelSampled()
            result = model("test prompt")

        assert result["text"] == "Sampled reply"
        assert result["tokens_in"] == 15
        assert result["tokens_out"] == 42
        assert result["truncated"] is False

        mock_post.assert_called_once()
        call_kwargs = mock_post.call_args.kwargs
        call_args = mock_post.call_args.args
        payload = call_kwargs.get("payload", call_args[2] if len(call_args) > 2 else None)
        assert payload is not None
        assert payload["options"]["temperature"] == 0.7


class TestAnswerMatchingSharedModule:
    def test_direct_imports_and_single_source_of_truth(self):
        """Confirm answer matching functions can be directly imported from gateway.answer_matching."""
        from gateway.answer_matching import (
            extract_candidate_answer as ec,
            is_grounded as ig,
            extract_numbers as en,
        )
        import gateway.ask as ga
        assert ec is ga.extract_candidate_answer
        assert ig is ga.is_grounded
        assert en is ga.extract_numbers



class TestTwoWayFallback:
    def test_local_down_goes_straight_to_api(self):
        prompt = "What is the capital of Japan?"
        with patch("gateway.ask.LocalModelSampled") as mock_local_cls, patch("gateway.ask.APIModel") as mock_api_cls:
            mock_local = MagicMock()
            mock_local.side_effect = RuntimeError("Connection refused")
            mock_local_cls.return_value = mock_local

            mock_api = MagicMock()
            mock_api.return_value = {"text": "Tokyo"}
            mock_api_cls.return_value = mock_api

            res = ask(prompt, verbose=False, log=False)
            assert res["source"] == "api"
            assert res["answer"] == "Tokyo"
            assert mock_local.call_count == 1
            mock_api.assert_called_once_with(prompt)

    def test_both_local_and_api_down_returns_error(self):
        prompt = "What is the capital of Japan?"
        with patch("gateway.ask.LocalModelSampled") as mock_local_cls, patch("gateway.ask.APIModel") as mock_api_cls:
            mock_local = MagicMock()
            mock_local.side_effect = RuntimeError("Ollama timeout")
            mock_local_cls.return_value = mock_local

            mock_api = MagicMock()
            mock_api.side_effect = RuntimeError("API down")
            mock_api_cls.return_value = mock_api

            res = ask(prompt, verbose=False, log=False)
            assert res["source"] == "error"
            assert "API down" in res["answer"]


def test_api_model_init_failure_falls_back_cleanly(monkeypatch):
    from gateway import ask as ask_mod

    def fake_local(prompt, **kwargs):
        return {"text": "Paris", "latency_s": 0.01, "tokens_in": 5, "tokens_out": 1, "est_cost_usd": 0.0, "truncated": False}

    def broken_api_init():
        raise RuntimeError("bad api init")

    monkeypatch.setattr(ask_mod, "LocalModelSampled", lambda: fake_local)
    monkeypatch.setattr(ask_mod, "APIModel", broken_api_init)

    res = ask_mod.ask("What is the capital of France?", verbose=False, log=False)
    assert res["source"] in ("local", "unverified")
    assert "Paris" in res["answer"]


class TestExactQuestionCache:
    def test_cache_hit_skips_local_and_api_for_normalized_question(self):
        replies = [
            {"text": "17 * 23 = 391"},
            {"text": "The answer is 391."},
            {"text": r"Therefore \boxed{391}"},
        ]

        with patch("gateway.ask.LocalModelSampled") as mock_local_cls, patch("gateway.ask.APIModel") as mock_api_cls:
            mock_local = MagicMock(side_effect=replies)
            mock_local_cls.return_value = mock_local
            mock_api = MagicMock()
            mock_api_cls.return_value = mock_api

            first = ask("What is 17 * 23?", verbose=False)
            assert first["source"] == "local"
            assert first["cached"] is False
            assert mock_local.call_count == 3

            second = ask("  what   is 17 * 23? \n", verbose=False)
            assert second["answer"] == first["answer"]
            assert second["source"] == "local"
            assert second["samples_agreed"] is True
            assert second["cached"] is True
            assert mock_local.call_count == 3
            mock_api.assert_not_called()

    def test_cache_hit_for_verified_api_answer(self):
        disagreeing = [
            {"text": "Draft A"},
            {"text": "Draft B"},
            {"text": "Draft C"},
        ]

        with patch("gateway.ask.LocalModelSampled") as mock_local_cls, patch("gateway.ask.APIModel") as mock_api_cls:
            mock_local = MagicMock(side_effect=disagreeing)
            mock_local_cls.return_value = mock_local
            mock_api = MagicMock(return_value={"text": "Verified API draft", "est_cost_usd": 0.002})
            mock_api_cls.return_value = mock_api

            first = ask("Write a haiku about rain", verbose=False)
            assert first["source"] == "api"
            assert first["cached"] is False
            assert mock_api.call_count == 1

            second = ask("write a haiku   about rain", verbose=False)
            assert second["answer"] == "Verified API draft"
            assert second["source"] == "api"
            assert second["cached"] is True
            assert mock_local.call_count == 3
            assert mock_api.call_count == 1

    def test_cache_miss_on_different_question_and_unverified_not_cached(self):
        with patch("gateway.ask.LocalModelSampled") as mock_local_cls, patch("gateway.ask.APIModel") as mock_api_cls:
            mock_local = MagicMock(
                side_effect=[
                    {"text": "One"}, {"text": "Two"}, {"text": "Three"},
                    {"text": "10 + 1 = 11"}, {"text": "The answer is 11."}, {"text": "11"},
                    {"text": "Alpha"}, {"text": "Beta"}, {"text": "Gamma"},
                ]
            )
            mock_local_cls.return_value = mock_local
            mock_api = MagicMock(side_effect=RuntimeError("API down"))
            mock_api_cls.return_value = mock_api

            # Unverified fallback must NOT be cached
            unverified = ask("Unverified question", verbose=False, log=False)
            assert unverified["source"] == "unverified"
            assert unverified["cached"] is False

            # Different question misses cache
            miss = ask("What is 10 + 1?", verbose=False, log=False)
            assert miss["source"] == "local"
            assert miss["cached"] is False

            # Repeating the unverified question still invokes models (not cached)
            retry = ask("Unverified question", verbose=False, log=False)
            assert retry["source"] == "unverified"
            assert retry["cached"] is False
            assert mock_local.call_count == 9
            assert mock_api.call_count == 2

    def test_clear_history_and_reset_endpoint_clear_cache(self):
        from gateway.request_log import clear_history
        from gateway.server import reset_history_endpoint

        with patch("gateway.ask.LocalModelSampled") as mock_local_cls, patch("gateway.ask.APIModel") as mock_api_cls:
            mock_local = MagicMock(side_effect=[
                {"text": "2 + 2 = 4"}, {"text": "The answer is 4."}, {"text": "4"},
                {"text": "2 + 2 = 4"}, {"text": "The answer is 4."}, {"text": "4"},
                {"text": "2 + 2 = 4"}, {"text": "The answer is 4."}, {"text": "4"},
            ])
            mock_local_cls.return_value = mock_local
            mock_api_cls.return_value = MagicMock()

            first = ask("What is 2 + 2?", verbose=False)
            assert first["cached"] is False
            assert mock_local.call_count == 3

            hit = ask("What is 2 + 2?", verbose=False)
            assert hit["cached"] is True
            assert mock_local.call_count == 3

            deleted = clear_history()
            assert deleted == 2

            after_clear = ask("What is 2 + 2?", verbose=False)
            assert after_clear["cached"] is False
            assert mock_local.call_count == 6

            reset_payload = reset_history_endpoint()
            assert reset_payload["deleted"] == 1

            after_reset_endpoint = ask("What is 2 + 2?", verbose=False)
            assert after_reset_endpoint["cached"] is False
            assert mock_local.call_count == 9


class TestConfidenceMetadata:
    def test_calculator_confidence_is_one(self):
        res = ask("If today is Monday, what day is it 3 days from now?", verbose=False, log=False)
        assert res["source"] == "calculator"
        assert res["agreed_count"] is None
        assert res["total_samples"] is None
        assert res["confidence"] == 1.0

        cached_res = ask("if today is monday, what day is it 3 days from now?", verbose=False, log=False)
        assert cached_res["cached"] is True
        assert cached_res["agreed_count"] is None
        assert cached_res["total_samples"] is None
        assert cached_res["confidence"] == 1.0

    def test_local_consensus_confidence_full_and_partial_and_cached(self):
        from gateway.server import AskRequest, ask_endpoint

        # 3/3 agreement -> 1.0, preserved on cache hit and API response
        with patch("gateway.ask.LocalModelSampled") as mock_local_cls:
            mock_local_cls.return_value = MagicMock(
                side_effect=[
                    {"text": "17 * 23 = 391"},
                    {"text": "The answer is 391."},
                    {"text": r"Therefore \boxed{391}"},
                ]
            )
            res = ask("What is 17 * 23?", verbose=False, log=False)
            assert res["source"] == "local"
            assert res["agreed_count"] == 3
            assert res["total_samples"] == 3
            assert res["confidence"] == 1.0

            cached_api_resp = ask_endpoint(AskRequest(prompt="what is 17 * 23?"))
            assert cached_api_resp.source == "local"
            assert cached_api_resp.agreed_count == 3
            assert cached_api_resp.total_samples == 3
            assert cached_api_resp.confidence == 1.0

        # 2/3 grounded agreement (1 ungrounded discarded) -> 2/3
        with patch("gateway.ask.LocalModelSampled") as mock_local_cls:
            mock_local_cls.return_value = MagicMock(
                side_effect=[
                    {"text": "50 + 25 = 75"},
                    {"text": "The answer is 75."},
                    {"text": "Assume 1000 and 2000, so 3000."},
                ]
            )
            partial = ask("What is 50 + 25?", verbose=False, log=False)
            assert partial["source"] == "local"
            assert partial["agreed_count"] == 2
            assert partial["total_samples"] == 3
            assert partial["confidence"] == pytest.approx(2 / 3, abs=1e-4)

    def test_escalated_and_unverified_confidence(self):
        disagreeing = [
            {"text": "Option A"},
            {"text": "Option B"},
            {"text": "Option C"},
        ]

        with patch("gateway.ask.LocalModelSampled") as mock_local_cls, patch("gateway.ask.APIModel") as mock_api_cls:
            mock_local_cls.return_value = MagicMock(side_effect=disagreeing)
            mock_api_cls.return_value = MagicMock(return_value={"text": "API choice"})

            escalated = ask("Pick a creative name", verbose=False, log=False)
            assert escalated["source"] == "api"
            assert escalated["agreed_count"] == 1
            assert escalated["total_samples"] == 3
            assert escalated["confidence"] == pytest.approx(1 / 3, abs=1e-4)

        with patch("gateway.ask.LocalModelSampled") as mock_local_cls, patch("gateway.ask.APIModel") as mock_api_cls:
            mock_local_cls.return_value = MagicMock(side_effect=disagreeing)
            mock_api_cls.return_value = MagicMock(side_effect=RuntimeError("API down"))

            unverified = ask("Pick another creative name", verbose=False, log=False)
            assert unverified["source"] == "unverified"
            assert unverified["agreed_count"] == 1
            assert unverified["total_samples"] == 3
            assert unverified["confidence"] == pytest.approx(1 / 3, abs=1e-4)

        with patch("gateway.ask.LocalModelSampled") as mock_local_cls, patch("gateway.ask.APIModel") as mock_api_cls:
            mock_local_cls.return_value = MagicMock(side_effect=RuntimeError("Local down"))
            mock_api_cls.return_value = MagicMock(return_value={"text": "Direct API"})

            direct_api = ask("What is the capital of Peru?", verbose=False, log=False)
            assert direct_api["source"] == "api"
            assert direct_api["agreed_count"] == 0
            assert direct_api["total_samples"] == 0
            assert direct_api["confidence"] == 0.0


class TestPercentageAndUnitConversionCalculators:
    def test_percentage_and_discount_calculations(self):
        assert try_percentage_calculator("What is 15% of 200?") == "30"
        assert try_percentage_calculator("What is 15% of $200?") == "$30"
        assert try_percentage_calculator("Increase 200 by 15%") == "230"
        assert try_percentage_calculator("What is 100 decreased by 35%?") == "65"
        assert try_percentage_calculator("A jacket costs $80 and is 25% off. What is the final price?") == "$60"
        assert try_percentage_calculator("How much do you save with a 25% discount on $80?") == "$20"
        assert try_percentage_calculator("50 is what percent of 200?") == "25%"
        assert try_percentage_calculator("What is the percentage increase from 80 to 100?") == "25%"
        assert try_percentage_calculator("What is the percentage decrease from 100 to 75?") == "25%"
        # Ambiguous / multi-step falls back to None
        assert try_percentage_calculator("If a $100 item is 20% off and then 10% tax is added?") is None
        assert try_percentage_calculator("What is 25% of 80 plus 10?") is None

    def test_unit_conversion_calculations(self):
        assert try_unit_conversion_calculator("Convert 5 km to meters") == "5000 meters"
        assert try_unit_conversion_calculator("What is 10 inches in cm?") == "25.4 cm"
        assert try_unit_conversion_calculator("How many grams in 2.5 kg?") == "2500 grams"
        assert try_unit_conversion_calculator("Convert 100°C to Fahrenheit") == "212 °F"
        assert try_unit_conversion_calculator("32 degrees Fahrenheit in Celsius") == "0 °C"
        assert try_unit_conversion_calculator("Convert 100 C to Kelvin") == "373.15 K"
        assert try_unit_conversion_calculator("How many seconds are in 1.5 hours?") == "5400 seconds"
        assert try_unit_conversion_calculator("Convert 60 mph to km/h") == "96.56064 km/h"
        # Incompatible or non-conversion prompts return None
        assert try_unit_conversion_calculator("Convert 5 meters to kilograms") is None
        assert try_unit_conversion_calculator("5 miles in 2 hours") is None

    def test_ask_routes_percentage_and_unit_conversion_with_confidence_and_cache(self):
        with patch("gateway.ask.LocalModelSampled") as mock_local_cls, patch("gateway.ask.APIModel") as mock_api_cls:
            pct_res = ask("A shirt costs $80 and is 25% off. What is the final price?", verbose=False)
            assert pct_res["source"] == "calculator"
            assert pct_res["answer"] == "$60"
            assert pct_res["confidence"] == 1.0
            assert pct_res["cached"] is False

            pct_cached = ask("a shirt costs $80 and is 25% off. what is the final price?", verbose=False)
            assert pct_cached["source"] == "calculator"
            assert pct_cached["answer"] == "$60"
            assert pct_cached["confidence"] == 1.0
            assert pct_cached["cached"] is True

            unit_res = ask("Convert 100°C to Fahrenheit", verbose=False)
            assert unit_res["source"] == "calculator"
            assert unit_res["answer"] == "212 °F"
            assert unit_res["confidence"] == 1.0
            assert unit_res["cached"] is False

            unit_cached = ask("convert 100°c to fahrenheit", verbose=False)
            assert unit_cached["source"] == "calculator"
            assert unit_cached["answer"] == "212 °F"
            assert unit_cached["confidence"] == 1.0
            assert unit_cached["cached"] is True

            mock_local_cls.assert_not_called()
            mock_api_cls.assert_not_called()
