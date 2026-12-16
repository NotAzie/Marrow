"""Contract tests for research/. One TestCase per module; contracts/research/."""

import importlib.util
import unittest

from marrow.tests import support

HAS_PYPDF = importlib.util.find_spec("pypdf") is not None
HAS_STATISTICS = (
    importlib.util.find_spec("numpy") is not None
    and importlib.util.find_spec("scipy") is not None
)
HAS_BANDITS = importlib.util.find_spec("mabwiser") is not None


@unittest.skipUnless(HAS_STATISTICS, "install requirements-statistics.txt for this study")
class TestInformationGainSelectionStudy(unittest.TestCase):
    def test_exact_four_observation_null_has_no_max_statistic_evidence(self):
        from itertools import combinations
        import numpy as np
        from marrow.research.information_gain_selection_study import (
            _max_mutual_information,
            _permutation_pvalue,
        )

        partitions = [
            frozenset(group)
            for group in combinations(range(4), 2)
            if 0 in group
        ]
        features = np.array([
            [int(index in group) for group in partitions]
            for index in range(4)
        ])
        for positive_indices in combinations(range(4), 2):
            labels = np.array([
                int(index in positive_indices) for index in range(4)
            ])
            with self.subTest(positive_indices=positive_indices):
                self.assertAlmostEqual(
                    float(_max_mutual_information(features, labels)),
                    1.0,
                )
                self.assertEqual(
                    _permutation_pvalue(
                        features,
                        labels,
                        seed=positive_indices[0],
                        n_resamples=np.inf,
                    ),
                    1.0,
                )

    def test_monte_carlo_permutation_results_are_seed_reproducible(self):
        import numpy as np
        from marrow.research.information_gain_selection_study import (
            _permutation_pvalue,
        )

        features = np.random.default_rng(42).integers(
            0, 2, size=(50, 8), dtype=np.int8,
        )
        labels = np.random.default_rng(43).integers(0, 2, size=50, dtype=np.int8)

        first = _permutation_pvalue(features, labels, seed=44, n_resamples=99)
        second = _permutation_pvalue(features, labels, seed=44, n_resamples=99)

        self.assertEqual(first, second)
        self.assertGreaterEqual(first, 0.0)
        self.assertLessEqual(first, 1.0)

    def test_vectorized_statistic_matches_scalar_permutation_scores(self):
        from itertools import permutations
        import numpy as np
        from marrow.research.information_gain_selection_study import (
            _max_mutual_information,
        )

        features = np.array([
            [0, 0, 1], [1, 0, 0], [1, 1, 0],
            [0, 1, 1], [1, 0, 1], [0, 1, 0],
        ])
        label_permutations = np.array(list(permutations([0, 0, 0, 1, 1, 1])))
        batch_scores = _max_mutual_information(
            features,
            label_permutations,
            axis=-1,
        )
        scalar_scores = np.array([
            _max_mutual_information(features, labels)
            for labels in label_permutations
        ])

        np.testing.assert_allclose(batch_scores, scalar_scores)

    def test_confirmatory_study_requires_frozen_pilot_thresholds(self):
        from marrow.research.information_gain_selection_study import (
            run_confirmatory,
        )

        for thresholds in (None, {}, {"null_rate_limit": True}):
            with self.subTest(thresholds=thresholds):
                with self.assertRaisesRegex(ValueError, "frozen pilot thresholds"):
                    run_confirmatory(thresholds)

        complete_thresholds = {
            "null_rate_limit": 0.1,
            "signal_power_floor": 0.5,
            "brier_improvement_delta": 0.01,
        }
        for key, invalid in (
            ("null_rate_limit", True),
            ("signal_power_floor", 10**1000),
            ("brier_improvement_delta", 1.1),
        ):
            with self.subTest(key=key, invalid=repr(invalid)):
                thresholds = dict(complete_thresholds)
                thresholds[key] = invalid
                with self.assertRaisesRegex(ValueError, key):
                    run_confirmatory(thresholds)


@unittest.skipUnless(HAS_STATISTICS, "install requirements-statistics.txt for this study")
class TestPermutationDependenceStudy(unittest.TestCase):
    def test_null_generators_are_reproducible_and_have_expected_shapes(self):
        import numpy as np
        from marrow.research.permutation_dependence_study import (
            FEATURE_COUNT,
            SAMPLE_SIZE,
            _generate_null_data,
        )

        for dependent in (False, True):
            with self.subTest(dependent=dependent):
                first = _generate_null_data(81, dependent)
                second = _generate_null_data(81, dependent)
                np.testing.assert_array_equal(first[0], second[0])
                np.testing.assert_array_equal(first[1], second[1])
                self.assertEqual(first[0].shape, (SAMPLE_SIZE, FEATURE_COUNT))
                self.assertEqual(first[1].shape, (SAMPLE_SIZE,))
                self.assertTrue(np.isin(first[0], (0, 1)).all())
                self.assertTrue(np.isin(first[1], (0, 1)).all())

    def test_small_pilot_reproduces_recorded_fixed_seed_rates(self):
        from marrow.research.permutation_dependence_study import run_study

        result = run_study("pilot")

        self.assertEqual(result["cases"]["iid_null"]["rejections"], 11)
        self.assertEqual(
            result["cases"]["independent_markov_null"]["rejections"],
            82,
        )
        self.assertFalse(result["production_change_recommended"])
        self.assertIn("synthetic", result["limits"])

    def test_unknown_phase_is_rejected(self):
        from marrow.research.permutation_dependence_study import run_study

        with self.assertRaisesRegex(ValueError, "phase"):
            run_study("unregistered")


@unittest.skipUnless(HAS_BANDITS, "install requirements-bandits.txt for this study")
class TestVerifiedUcbBanditStudy(unittest.TestCase):
    def test_environment_is_reproducible_and_reverses_the_best_arm(self):
        import numpy as np
        from marrow.research.verified_ucb_bandit_study import (
            _environment,
        )

        first = _environment(91, "reversal_arm_dependent_feedback")
        second = _environment(91, "reversal_arm_dependent_feedback")
        for actual, repeated in zip(first, second):
            np.testing.assert_array_equal(actual, repeated)
        self.assertNotEqual(
            int(np.argmax(first[0][0])),
            int(np.argmax(first[0][-1])),
        )

    def test_policies_are_reproducible_and_accept_unobserved_feedback(self):
        import numpy as np
        from marrow.research.verified_ucb_bandit_study import (
            ARM_COUNT,
            HORIZON,
            POLICIES,
            _environment,
            _run_policy,
        )

        means, rewards, observed = _environment(92, "stationary_full_feedback")
        missing = np.zeros((HORIZON, ARM_COUNT), dtype=bool)
        for policy in POLICIES:
            with self.subTest(policy=policy):
                first = _run_policy(policy, means, rewards, observed, 123)
                repeated = _run_policy(policy, means, rewards, observed, 123)
                self.assertEqual(first, repeated)
                self.assertTrue(all(fraction > 0 for fraction in first["pull_fractions"]))
                unmeasured = _run_policy(policy, means, rewards, missing, 123)
                self.assertEqual(unmeasured["feedback_coverage"], 0.0)
                self.assertTrue(np.isfinite(unmeasured["expected_regret"]))

    def test_unknown_study_phase_is_rejected(self):
        from marrow.research.verified_ucb_bandit_study import run_study

        with self.assertRaisesRegex(ValueError, "phase"):
            run_study("unregistered")

class TestCalibrationStudy(unittest.TestCase):
    def test_population_error_is_zero_for_calibrated_forecasts(self):
        from marrow.research.calibration_study import _population_error

        self.assertAlmostEqual(
            _population_error("uniform", lambda probability: probability),
            0.0,
            places=12,
        )

    def test_clustered_samples_share_forecast_probability_per_group(self):
        import random
        from marrow.research.calibration_study import (
            _forecast,
            _sample,
        )

        rows = _sample(
            random.Random(7),
            10,
            "uniform",
            "clustered_5",
            lambda probability: _forecast(probability, "overconfident"),
        )
        self.assertEqual(len(rows), 10)
        self.assertEqual(len({row[0] for row in rows[:5]}), 1)
        self.assertEqual(len({row[0] for row in rows[5:]}), 1)
        self.assertNotEqual(rows[0][0], rows[5][0])

    def test_equal_frequency_estimator_uses_rank_bins(self):
        from marrow.research.calibration_study import _ece

        rows = [(0.1, 0), (0.2, 0), (0.3, 1), (0.9, 1)]
        self.assertAlmostEqual(_ece(rows, 2), 0.125)
        self.assertAlmostEqual(_ece(rows, 2, equal_frequency=True), 0.275)

    def test_confirmatory_run_requires_frozen_threshold(self):
        from marrow.research.calibration_study import run_study

        with self.assertRaisesRegex(ValueError, "requires the frozen pilot threshold"):
            run_study("confirmatory")


@unittest.skipUnless(HAS_PYPDF, "pypdf is not installed; run the suite with .venv/bin/python")
class TestExtract(unittest.TestCase):
    def test_text_from_the_pdf_fixture(self):
        from marrow.research.extract import text
        self.assertIn("Marrow conformance fixture.", text(support.minimal_pdf_bytes()))

    def test_claims_are_traceable_to_the_text(self):
        from marrow.research.extract import claims, text
        body = text(support.minimal_pdf_bytes())
        self.assertTrue(claims(body))
        for claim in claims(body):
            start, end = claim["span"]
            self.assertEqual(body[start:end], claim["statement"])

    def test_non_pdf_bytes_are_rejected(self):
        from marrow.research.extract import text
        with self.assertRaises(ValueError):
            text(b"not a pdf at all")

    def test_truncated_pdf_is_a_value_error(self):
        from marrow.research.extract import text
        with self.assertRaises(ValueError):
            text(support.minimal_pdf_bytes()[:120])

    def test_claims_keep_order_and_drop_noise(self):
        from marrow.research.extract import claims
        body = "Drives decay over time. Safety matters more. ok\n\n7"
        found = claims(body)
        self.assertEqual([c["statement"] for c in found],
                         ["Drives decay over time.", "Safety matters more."])
        self.assertEqual([c["span"][0] for c in found], sorted(c["span"][0] for c in found))
        self.assertTrue(all(c["source"] is None for c in found))

    def test_claims_drop_unterminated_title_and_author_fragments(self):
        from marrow.research.extract import claims
        body = (
            "Tracking Any Point with Agentic Visual Reasoning\n"
            "Xuweiyi Chen and Linzhan Mou\n"
            "We present a method that improves tracking accuracy."
        )
        found = claims(body)
        self.assertEqual(
            [claim["statement"] for claim in found],
            ["We present a method that improves tracking accuracy."],
        )

    def test_empty_text_yields_no_claims(self):
        from marrow.research.extract import claims
        self.assertEqual(claims(""), [])
        self.assertEqual(claims("   \n\t "), [])


class TestBeliefs(unittest.TestCase):
    def test_fact_revision_uses_stored_independent_resolution_ledger(self):
        from marrow.research import beliefs
        from marrow.tests import support

        with support.isolated_store():
            fact_id = beliefs.assert_(support.make_claim("Claim."), "source-a", 0.8)
            beliefs.resolve(
                fact_id,
                True,
                "review-a",
                support.make_state(),
            )
            report = beliefs.revision_for_fact(fact_id)

        self.assertEqual(report["fact_id"], fact_id)
        self.assertEqual(report["resolution_sources"], ["review-a"])
        self.assertEqual(report["positives"], 1)
        self.assertEqual(report["negatives"], 0)
        self.assertGreater(report["posterior_mean"], report["original_confidence"])

    def test_beta_revision_is_measureable_and_never_mutates_inputs(self):
        from marrow.research import beliefs

        report = beliefs.revision(0.8, [True, True, False], prior_weight=2.0)

        self.assertEqual(report["status"], "measured")
        self.assertEqual(report["positives"], 2)
        self.assertEqual(report["negatives"], 1)
        self.assertEqual(report["posterior_alpha"], 3.6)
        self.assertEqual(report["posterior_beta"], 1.4)
        self.assertAlmostEqual(report["posterior_mean"], 3.6 / 5.0)
        self.assertIn("does not establish evaluator truth", report["limit"])

    def test_beta_revision_requires_boolean_outcomes(self):
        from marrow.research import beliefs

        with self.assertRaisesRegex(ValueError, "outcomes"):
            beliefs.revision(0.5, "not-a-list")
        with self.assertRaisesRegex(ValueError, "boolean"):
            beliefs.revision(0.5, [True, 1])
        report = beliefs.revision(0.5, [])
        self.assertEqual(report["status"], "insufficient_data")

    def test_beta_revision_rejects_non_finite_and_unrepresentable_prior_weights(self):
        from marrow.research import beliefs

        for confidence in (float("nan"), float("inf"), float("-inf"), 10**1000):
            with self.subTest(confidence=repr(confidence)):
                with self.assertRaisesRegex(ValueError, "confidence"):
                    beliefs.revision(confidence, [])

        for weight in (float("nan"), float("inf"), float("-inf"), 5e-324, 10**1000):
            with self.subTest(prior_weight=repr(weight)):
                with self.assertRaisesRegex(ValueError, "prior_weight"):
                    beliefs.revision(0.5, [], prior_weight=weight)

    def test_beta_revision_stress_grid_keeps_finite_parameters(self):
        import math
        import sys
        from marrow.research import beliefs

        for confidence in (0.0, 0.1, 0.5, 0.9, 1.0):
            for weight in (1e-10, 1.0, sys.float_info.max):
                for outcomes in ((), (True,), (False, True, False)):
                    with self.subTest(
                        confidence=confidence,
                        prior_weight=weight,
                        outcomes=outcomes,
                    ):
                        report = beliefs.revision(confidence, outcomes, weight)
                        self.assertEqual(report["prior_weight"], weight)
                        self.assertGreater(report["posterior_alpha"], 0.0)
                        self.assertGreater(report["posterior_beta"], 0.0)
                        self.assertTrue(math.isfinite(report["posterior_alpha"]))
                        self.assertTrue(math.isfinite(report["posterior_beta"]))
                        self.assertTrue(math.isfinite(report["posterior_mean"]))
                        self.assertLessEqual(report["posterior_mean"], 1.0)

    def test_explicit_independent_outcomes_measure_confidence_calibration(self):
        from marrow.memory import semantic
        from marrow.research import beliefs

        with support.isolated_store():
            state = support.make_state()
            fact_ids = [
                beliefs.assert_(support.make_claim(f"Claim {index}."), f"claim-source-{index}", confidence)
                for index, confidence in enumerate((0.9, 0.8, 0.4), 1)
            ]
            for fact_id, outcome, source in zip(
                fact_ids, (True, False, True), ("review-a", "review-b", "review-c")
            ):
                beliefs.resolve(fact_id, outcome, source, state)

            report = beliefs.calibration()
            self.assertEqual(report["count"], 3)
            self.assertAlmostEqual(report["brier_score"], (0.01 + 0.64 + 0.36) / 3)
            self.assertAlmostEqual(report["expected_calibration_error"], (0.35 * 2 + 0.6) / 3)
            self.assertEqual(semantic.get(fact_ids[0])["confidence"], 0.9)

    def test_resolution_requires_a_distinct_source_id_and_is_append_only_per_fact(self):
        from marrow.research import beliefs

        with support.isolated_store():
            state = support.make_state()
            fact_id = beliefs.assert_(support.make_claim("Claim."), "claim-source", 0.7)
            for same_source_id in ("claim-source", " claim-source "):
                with self.subTest(source_id=same_source_id):
                    with self.assertRaisesRegex(ValueError, "source id must differ"):
                        beliefs.resolve(fact_id, True, same_source_id, state)
            beliefs.resolve(fact_id, False, "review-source", state)
            with self.assertRaisesRegex(ValueError, "already has"):
                beliefs.resolve(fact_id, True, "second-review", state)

    def test_calibration_resolution_is_checkpointed_and_undoable(self):
        from marrow.hands import rollback
        from marrow.research import beliefs

        with support.isolated_store():
            state = support.make_state()
            fact_id = beliefs.assert_(support.make_claim("Claim."), "claim-source", 0.7)
            resolution = beliefs.resolve(fact_id, True, "review-source", state)
            self.assertEqual(beliefs.calibration()["count"], 1)
            rollback.undo(resolution["checkpoint_id"])
            self.assertEqual(beliefs.calibration()["count"], 0)

    def test_calibration_write_failure_rolls_back_checkpoint_and_staging_residue(self):
        from unittest import mock
        from marrow.hands import checkpoint
        from marrow.research import beliefs

        with support.isolated_store():
            state = support.make_state()
            fact_id = beliefs.assert_(support.make_claim("Claim."), "claim-source", 0.7)
            staging = beliefs._resolution_path().with_name("belief_resolutions.json.partial")

            def leave_staging_then_fail(rows):
                staging.parent.mkdir(parents=True, exist_ok=True)
                staging.write_text('{"partial": true}', encoding="utf-8")
                raise OSError("disk full")

            with mock.patch.object(beliefs, "_save_resolutions", side_effect=leave_staging_then_fail):
                with self.assertRaisesRegex(OSError, "disk full"):
                    beliefs.resolve(fact_id, True, "review-source", state)
            self.assertEqual(beliefs.calibration()["count"], 0)
            self.assertEqual(checkpoint.list(), [])
            self.assertFalse(staging.exists())

    def test_belief_without_a_source_is_invalid(self):
        from marrow.research.beliefs import assert_
        from marrow.memory import semantic
        with support.isolated_store():
            for bad in ("", None):
                with self.subTest(source=bad):
                    with self.assertRaises(ValueError):
                        assert_(support.make_claim(), bad, 0.8)
            self.assertEqual(semantic.query(["drives"], 5), [])

    def test_confidence_outside_unit_range_is_rejected(self):
        from marrow.research.beliefs import assert_
        with support.isolated_store():
            with self.assertRaises(ValueError):
                assert_(support.make_claim(), support.SOURCE_ARXIV, 1.5)
            with self.assertRaises(ValueError):
                assert_(support.make_claim(), support.SOURCE_ARXIV, True)

    def test_contradict_reads_and_does_not_delete(self):
        from marrow.research import beliefs
        from marrow.memory import semantic
        with support.isolated_store():
            beliefs.assert_(support.make_claim("Drives decay."), support.SOURCE_ARXIV, 0.9)
            before = semantic.query(["drives"], 10)
            found = beliefs.contradict(support.make_claim("Drives never decay."))
            self.assertIsInstance(found, list)
            self.assertTrue(found)
            self.assertEqual(found[0]["source"], support.SOURCE_ARXIV)
            self.assertEqual(found[0]["confidence"], 0.9)
            self.assertEqual(semantic.query(["drives"], 10), before)

    def test_stored_belief_is_queryable_with_its_source(self):
        from marrow.research.beliefs import assert_
        from marrow.memory import semantic
        with support.isolated_store():
            belief_id = assert_(support.make_claim("Drives decay exponentially."), support.SOURCE_ARXIV, 0.8)
            stored = semantic.query(["decay"], 5)
            self.assertEqual([fact["id"] for fact in stored], [belief_id])
            self.assertEqual(stored[0]["source"], support.SOURCE_ARXIV)
            self.assertEqual(stored[0]["confidence"], 0.8)

    def test_restating_a_belief_is_not_a_contradiction(self):
        from marrow.research import beliefs
        with support.isolated_store():
            beliefs.assert_(support.make_claim("Drives decay."), support.SOURCE_ARXIV, 0.9)
            self.assertEqual(beliefs.contradict(support.make_claim("Drives decay.")), [])
            self.assertEqual(beliefs.contradict(support.make_claim("Birds migrate south.")), [])

    def test_malformed_claims_are_rejected(self):
        from marrow.research.beliefs import assert_, contradict
        with support.isolated_store():
            for bad in (None, "drives decay", {}, {"statement": ""}):
                with self.subTest(claim=bad):
                    with self.assertRaises(ValueError):
                        assert_(bad, support.SOURCE_ARXIV, 0.5)
                    with self.assertRaises(ValueError):
                        contradict(bad)


class TestSocial(unittest.TestCase):
    def test_social_model_preserves_attribution_limits(self):
        from marrow.research import social
        from marrow.tests import support

        with support.isolated_store():
            report = social.observe(
                "sender-a",
                {"type": "goal_claim", "text": "needs the report"},
                evidence_id="ep-1",
            )
            report = social.attribute_goal(
                "sender-a",
                {"kind": "file_content", "path": "report.txt"},
                evidence_id="ep-1",
            )

            self.assertEqual(report["observations"], 1)
            self.assertEqual(report["attributed_goals"], 1)
            self.assertIn("internal state", report["limit"])
            trust = social.assess_trust(
                "sender-a",
                [
                    {"matched": True, "evidence_id": "claim-1"},
                    {"matched": False, "evidence_id": "claim-2"},
                    {"matched": True, "evidence_id": "claim-3"},
                ],
            )

        self.assertEqual(trust["trust"]["status"], "measured")
        self.assertEqual(trust["trust"]["support"], 3)
        self.assertEqual(trust["trust"]["match_rate"], 0.666667)
        self.assertEqual(
            trust["trust"]["evidence_ids"], ["claim-1", "claim-2", "claim-3"],
        )

    def test_trust_outcomes_require_distinct_source_labels(self):
        from marrow.research import social
        from marrow.tests import support

        with support.isolated_store():
            with self.assertRaisesRegex(ValueError, "evidence_id"):
                social.assess_trust("sender-a", [{"matched": True}])
            with self.assertRaisesRegex(ValueError, "unique"):
                social.assess_trust(
                    "sender-a",
                    [
                        {"matched": True, "evidence_id": "claim-1"},
                        {"matched": False, "evidence_id": " claim-1 "},
                    ],
                )

    def test_unknown_sender_is_explicitly_unknown(self):
        from marrow.research import social
        from marrow.tests import support

        with support.isolated_store():
            report = social.describe("unknown-sender")

        self.assertEqual(report["status"], "unknown")
        self.assertEqual(report["observations"], 0)


class TestExplore(unittest.TestCase):
    def test_real_challenge_keeps_target_and_links_counterevidence_to_new_paper(self):
        from unittest import mock
        from marrow.core.state import State
        from marrow.hands import checkpoint
        from marrow.memory import semantic
        from marrow.research import explore
        from marrow.senses import papers

        pdf = _pdf_with_text(
            "Abstract. Solar panels never increase output in shade. 1 Introduction."
        )
        with support.isolated_store():
            state = State(
                drives={"research": 0.8}, memory_ref="mem:challenge-real",
                self_model={}, goal_queue=[], tick=21, seed=6,
            )
            target_id = semantic.write(
                {"statement": "Solar panels increase output in shade.", "confidence": 0.3},
                "study:target",
            )
            checkpoint_id = checkpoint.save(state)
            with mock.patch("time.sleep"), \
                 mock.patch.object(papers, "search_page", return_value=[support.SOURCE_ARXIV]), \
                 mock.patch.object(papers, "fetch", return_value=pdf):
                report = explore.challenge(
                    target_id, 21, checkpoint_id, ["study:target"]
                )

            retained = semantic.get(target_id)

        self.assertEqual(report["status"], "counterevidence_found")
        self.assertEqual(report["counterevidence"][0]["target_fact_id"], target_id)
        self.assertEqual(report["counterevidence"][0]["source"], support.SOURCE_ARXIV)
        self.assertEqual(retained["statement"], "Solar panels increase output in shade.")
        self.assertEqual(retained["confidence"], 0.3)

    def test_challenge_search_marks_only_target_source_conflicts_as_counterevidence(self):
        from unittest import mock
        from marrow.memory import semantic
        from marrow.research import explore

        with support.isolated_store():
            target_id = semantic.write(
                {"statement": "Solar panels increase output in shade.", "confidence": 0.7},
                "study:target",
            )
            report = {
                "status": "read", "question": "", "source": "study:challenge",
                "claims_seen": 1, "claims": [], "conflict_records": [{
                    "statement": "Solar panels never increase output in shade.",
                    "sources": ["study:target"],
                }], "beliefs_added": 0, "conflicts": 1, "error": None,
                "episode_id": "ep-12",
            }
            with mock.patch.object(explore, "read", return_value=report) as read:
                result = explore.challenge(target_id, 12, "checkpoint-1", ["study:target"])

        self.assertEqual(result["status"], "counterevidence_found")
        self.assertEqual(result["target"]["id"], target_id)
        self.assertEqual(result["counterevidence"][0]["source"], "study:challenge")
        self.assertIn("solar", read.call_args.args[0].lower())
        self.assertNotIn("study:target", result["counterevidence"][0]["source"])

    def test_challenge_reports_search_failure_as_unknown_not_disproof(self):
        from unittest import mock
        from marrow.memory import semantic
        from marrow.research import explore

        with support.isolated_store():
            target_id = semantic.write(
                {"statement": "Solar panels increase output in shade.", "confidence": 0.7},
                "study:target",
            )
            with mock.patch.object(explore, "read", return_value={
                "status": "failed", "question": "solar shade", "source": None,
                "claims_seen": 0, "claims": [], "conflict_records": [],
                "beliefs_added": 0, "conflicts": 0, "error": "network down",
                "episode_id": "ep-13",
            }):
                result = explore.challenge(target_id, 13, "checkpoint-1", ["study:target"])

        self.assertEqual(result["status"], "unreachable")
        self.assertEqual(result["counterevidence"], [])
        self.assertEqual(result["target"]["id"], target_id)

    def test_reader_advances_to_the_next_search_page_after_ten_attempts(self):
        from unittest import mock
        from marrow.core.state import State
        from marrow.hands import checkpoint
        from marrow.memory import episodic
        from marrow.research import explore
        from marrow.senses import papers

        topic = '"intrinsic motivation"'
        first_page = [f"2401.{index:05d}v1" for index in range(10)]
        next_source = "2611.13113v1"
        pdf = _pdf_with_text(
            "Abstract. We show that intrinsic motivation guides learning. 1 Introduction."
        )
        with support.isolated_store():
            state = State(
                drives={"curiosity": 0.8}, memory_ref="mem:research-pages",
                self_model={}, goal_queue=[], tick=10, seed=7,
            )
            checkpoint_id = checkpoint.save(state)
            for index, source in enumerate(first_page):
                episodic.append({
                    "t": index, "kind": "research",
                    "body": {"question": topic, "status": "read", "source": source},
                })
            with mock.patch("time.sleep"), \
                 mock.patch.object(
                     papers, "search_page",
                     side_effect=lambda question, start: first_page if start == 0 else [next_source],
                 ) as search_page, \
                 mock.patch.object(papers, "fetch", return_value=pdf):
                report = explore.read(topic, 10, checkpoint_id, first_page)
            self.assertEqual(report["status"], "read")
            self.assertEqual(report["source"], next_source)
            self.assertEqual([call.args[1] for call in search_page.call_args_list], [0, 10])

    def test_research_topics_use_exact_concepts(self):
        from marrow.research.explore import TOPICS
        self.assertEqual(
            TOPICS,
            (
                '"intrinsic motivation"',
                '"continual learning"',
                '"open-ended learning"',
                '"active inference"',
            ),
        )

    def test_research_discards_layout_fragments_and_keeps_a_proposition(self):
        from unittest import mock
        from marrow.core.state import State
        from marrow.hands import checkpoint
        from marrow.memory import semantic
        from marrow.research import explore
        from marrow.senses import papers

        pdf = _pdf_with_text(
            "AGENT TRACKING STUDY. Abstract. "
            "Authors: Xuweiyi Chen.\n"
            "point localization and visibility prediction.\n"
            "We show that AGENTAP improves point localization accuracy. 1 Introduction."
        )
        with support.isolated_store():
            state = State(
                drives={"curiosity": 0.8}, memory_ref="mem:research-quality",
                self_model={}, goal_queue=[], tick=1, seed=7,
            )
            checkpoint_id = checkpoint.save(state)
            with mock.patch("time.sleep"), \
                 mock.patch.object(papers, "search_page", return_value=[support.SOURCE_ARXIV]), \
                 mock.patch.object(papers, "fetch", return_value=pdf):
                report = explore.read("agent tracking", 1, checkpoint_id)
            facts = semantic.query(["agentap", "localization"], 10)
            self.assertEqual(report["beliefs_added"], 1)
            self.assertEqual(report["claims"][0]["source"], support.SOURCE_ARXIV)
            self.assertEqual(report["conflict_records"], [])
            self.assertEqual(
                [fact["statement"] for fact in facts],
                ["We show that AGENTAP improves point localization accuracy."],
            )

    def test_research_stores_abstract_claims_not_later_body_sentences(self):
        from unittest import mock
        from marrow.core.state import State
        from marrow.hands import checkpoint
        from marrow.memory import semantic
        from marrow.research import explore
        from marrow.senses import papers

        abstract = (
            "We present a persistent agent that organizes its memories and goals. "
            "Our evaluation shows that the agent improves its predictions over time. "
            "The system stores each finding with a traceable source for later review."
        )
        pdf = _pdf_with_text(
            "Persistent Agents. Authors: A. Researcher. Abstract. " + abstract +
            " 1 Introduction. We demonstrate that unrelated body text enters the paper."
        )
        with support.isolated_store():
            state = State(
                drives={"curiosity": 0.8}, memory_ref="mem:research-abstract",
                self_model={}, goal_queue=[], tick=2, seed=7,
            )
            checkpoint_id = checkpoint.save(state)
            with mock.patch("time.sleep"), \
                 mock.patch.object(papers, "search_page", return_value=[support.SOURCE_ARXIV]), \
                 mock.patch.object(papers, "fetch", return_value=pdf):
                explore.read("persistent agents", 2, checkpoint_id)
            facts = semantic.query(["agent", "memories", "predictions", "source"], 20)
            statements = [fact["statement"] for fact in facts]
            self.assertTrue(any("persistent agent" in item.lower() for item in statements))
            self.assertEqual(semantic.query(["unrelated", "body", "text"], 20), [])

    def test_curiosity_research_extracts_and_keeps_sourced_claims_under_checkpoint(self):
        from unittest import mock
        from marrow.core.state import State
        from marrow.hands import checkpoint
        from marrow.memory import episodic, semantic
        from marrow.research import explore
        from marrow.senses import papers

        with support.isolated_store():
            state = State(
                drives={"curiosity": 0.8, "energy": 0.3, "safety": 0.2},
                memory_ref="mem:research",
                self_model={},
                goal_queue=[],
                tick=1,
                seed=7,
            )
            checkpoint_id = checkpoint.save(state)
            with mock.patch("time.sleep"), \
                 mock.patch.object(papers, "search_page", return_value=[support.SOURCE_ARXIV]), \
                 mock.patch.object(
                     papers, "fetch",
                     return_value=_pdf_with_text(
                         "Abstract. We show that Marrow is a conformance fixture. 1 Introduction."
                     ),
                 ):
                report = explore.read(
                    "intrinsic motivation", 1, checkpoint_id, known_sources=[]
                )

            self.assertEqual(report["status"], "read")
            self.assertEqual(report["source"], support.SOURCE_ARXIV)
            self.assertGreater(report["beliefs_added"], 0)
            facts = semantic.query(["marrow", "conformance"], 10)
            self.assertTrue(facts)
            self.assertEqual(facts[0]["source"], support.SOURCE_ARXIV)
            self.assertEqual(episodic.tail(1)[0]["kind"], "research")

    def test_research_rejects_a_source_claim_that_conflicts_with_memory(self):
        from unittest import mock
        from marrow.core.state import State
        from marrow.hands import checkpoint
        from marrow.memory import semantic
        from marrow.research import explore
        from marrow.senses import papers

        with support.isolated_store():
            state = State(
                drives={"curiosity": 0.8, "energy": 0.3, "safety": 0.2},
                memory_ref="mem:research",
                self_model={},
                goal_queue=[],
                tick=1,
                seed=7,
            )
            checkpoint_id = checkpoint.save(state)
            semantic.write(
                {"statement": "Marrow is not a conformance fixture.", "confidence": 0.7},
                "user:prior",
            )
            with mock.patch("time.sleep"), \
                 mock.patch.object(papers, "search_page", return_value=[support.SOURCE_ARXIV]), \
                 mock.patch.object(
                     papers, "fetch",
                     return_value=_pdf_with_text(
                         "Abstract. We show that Marrow is a conformance fixture. 1 Introduction."
                     ),
                 ):
                report = explore.read(
                    "intrinsic motivation", 1, checkpoint_id, known_sources=[]
                )

            self.assertEqual(report["beliefs_added"], 0)
            self.assertGreater(report["conflicts"], 0)
            self.assertTrue(report["conflict_records"][0]["sources"])
            self.assertEqual(len(semantic.query(["marrow"], 10)), 1)


def _pdf_with_text(text):
    """Build a minimal one-page PDF for real pypdf extraction tests."""
    stream = f"BT /F1 12 Tf 40 160 Td ({text.replace(chr(10), ') Tj T* (')}) Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 500 250] /Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        f"<< /Length {len(stream.encode('ascii'))} >>\nstream\n{stream}\nendstream".encode("ascii"),
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, body in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{number} 0 obj\n".encode("ascii"))
        output.extend(body + b"\nendobj\n")
    xref = len(output)
    output.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii")
    )
    return bytes(output)


if __name__ == "__main__":
    unittest.main()
