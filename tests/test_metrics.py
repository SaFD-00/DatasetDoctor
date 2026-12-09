"""Outcome and aggregation regression tests for the proposal's invariants."""

from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

from annotrepair.metrics import (
    aggregate_results,
    cluster_bootstrap_interval,
    evaluate_outcome,
    paired_comparison,
)


def ann(identifier, box, label="cat"):
    return {"id": identifier, "label": label, "bbox": box}


def fixture(initial=None, final=None, gt=None, episode="ep1", source="sourceA", domain="indoor", group=None):
    correct = [ann("g1", [0, 0, 10, 10]), ann("g2", [30, 0, 10, 10]), ann("g3", [60, 0, 10, 10], "remote")]
    if gt is None:
        gt = correct
    if initial is None:
        initial = [ann("a1", [0, 0, 10, 10]), ann("a2", [80, 80, 10, 10]), ann("a3", [70, 70, 10, 10], "dog")]
    if final is None:
        final = [dict(a, id=f"p{i}") for i, a in enumerate(gt)]
    config = {
        "bbox_format": "xywh_pixel",
        "scale": {"id": "fixture", "images_per_episode": 1},
        "matching": {"iou_threshold": 0.75, "aux_iou_thresholds": [0.5, 0.9], "diagnostic_min_iou": 0.1},
    }
    public_input = {"episode_id": episode, "image": {"id": f"image_{episode}", "width": 100, "height": 100}, "categories": ["cat", "dog", "remote"], "state": {"annotations": initial}}
    reference = {"episode_id": episode, "image_id": f"image_{episode}", "scope": {"complete": True, "ignore_policy": "none", "review_status": "synthetic_by_construction"},
                 "metadata": {"source_dataset": source, "domain": domain, "original_group": group or f"{source}:{episode}"},
                 "state": {"annotations": gt}}
    prediction = {"episode_id": episode, "image_id": f"image_{episode}", "final_revision": 1, "state": {"annotations": final}, "termination": "finished"}
    return config, public_input, reference, prediction


def failure_row(arguments, episode_success=False):
    """A coordinator/evaluation failure row as cli._failure builds it from the reference preflight."""
    scored = evaluate_outcome(*arguments)
    return {"episode_id": scored["episode_id"], "image_id": scored["image_id"], "scale_id": scored["scale_id"],
            "source_dataset": scored["source_dataset"], "domain": scored["domain"],
            "original_group": scored["original_group"], "initial": scored["outcome"]["initial"],
            "config_fingerprint": "frozen-v1", "episode_success": episode_success, "ranking_eligible": False,
            "outcome": None, "process": {"valid_trajectory": False, "finished": False,
                                         "within_budget": False, "errors": ["ValueError: replay mismatch"]},
            "resources": {}}


def complete_result(arguments, *, changed=True, ranking=True):
    result = evaluate_outcome(*arguments)
    result.update({
        "process": {"valid_trajectory": True, "semantic_changed": changed, "finished": True, "within_budget": True},
        "resources": {"wall_time_s": 1.0, "tool_calls": 6, "input_tokens": None, "output_tokens": None, "peak_vram_mb": None},
        "episode_success": result["outcome"]["final_state_correct"],
        "ranking_eligible": ranking,
        "config_fingerprint": "frozen-v1",
    })
    return result


class OutcomeTests(unittest.TestCase):
    def test_proposal_three_object_arithmetic(self):
        result = evaluate_outcome(*fixture())["outcome"]
        self.assertEqual(result["initial"], {"tp": 1, "fp": 2, "fn": 2, "q": 1 / 3})
        self.assertEqual(result["final"], {"tp": 3, "fp": 0, "fn": 0, "q": 1.0})
        self.assertAlmostEqual(result["delta_q"], 2 / 3)
        self.assertEqual(result["initial_unmatched_gt_recovery"], {"numerator": 2, "denominator": 2, "rate": 1.0})
        self.assertEqual(result["clean_content_preservation"]["numerator"], result["initial"]["tp"])

    def test_renaming_reordering_and_repair_representation_invariant(self):
        original = fixture()
        expected = evaluate_outcome(*original)
        renamed = deepcopy(original)
        for document in renamed[1:]:
            document["state"]["annotations"].reverse()
            for i, a in enumerate(document["state"]["annotations"]):
                a["id"] = f"arbitrary_{i}"
        # Pure outcome never examines action history or predicted revision.
        renamed[3]["final_revision"] = 8
        self.assertEqual(evaluate_outcome(*renamed), expected)

    def test_generation_log_file_is_not_read(self):
        arguments = fixture()
        expected = evaluate_outcome(*arguments)
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "generation_log.json"
            log.write_text(json.dumps({"seed": 1, "operations": ["delete", "class"]}))
            self.assertEqual(evaluate_outcome(*arguments), expected)
            log.write_text(json.dumps({"seed": 999, "operations": ["bbox"]}))
            self.assertEqual(evaluate_outcome(*arguments), expected)
            log.unlink()
            self.assertEqual(evaluate_outcome(*arguments), expected)

    def test_valid_box_refinement_can_damage_exact_preservation(self):
        before = [ann("a", [0, 0, 10, 10])]
        after = [ann("p", [0, 0, 9, 10])]
        result = evaluate_outcome(*fixture(initial=before, final=after, gt=before))["outcome"]
        self.assertTrue(result["final_state_correct"])
        self.assertEqual(result["initial_correct_object_retention"]["rate"], 1)
        self.assertEqual(result["new_fn"], 0)
        self.assertEqual(result["clean_content_preservation"]["rate"], 0)
        self.assertFalse(result["clean_episode_preserved"])

    def test_deleting_normal_content_creates_new_fn(self):
        arguments = fixture()
        arguments[3]["state"]["annotations"] = arguments[3]["state"]["annotations"][1:]
        result = evaluate_outcome(*arguments)["outcome"]
        self.assertEqual(result["new_fn"], 1)
        self.assertEqual(result["initial_correct_object_retention"]["rate"], 0)
        self.assertEqual(result["clean_content_preservation"]["rate"], 0)
        self.assertEqual(result["initial_unmatched_gt_recovery"]["rate"], 1)

    def test_preserved_duplicate_still_fails_final_correctness(self):
        arguments = fixture()
        arguments[3]["state"]["annotations"].append(ann("dup", [0, 0, 10, 10]))
        result = evaluate_outcome(*arguments)["outcome"]
        self.assertEqual(result["clean_content_preservation"]["numerator"], result["initial"]["tp"])
        self.assertEqual(result["final"]["fp"], 1)
        self.assertFalse(result["final_state_correct"])

    def test_identical_gt_instances_are_exchangeable_counts(self):
        gt = [ann("g1", [0, 0, 10, 10]), ann("g2", [0, 0, 10, 10])]
        initial = [ann("a", [0, 0, 10, 10])]
        final = [ann("replacement", [0, 0, 10, 10])]
        result = evaluate_outcome(*fixture(initial=initial, final=final, gt=gt))["outcome"]
        self.assertEqual(result["initial_correct_object_retention"]["numerator"], 1)
        self.assertEqual(result["initial_unmatched_gt_recovery"]["numerator"], 0)
        final.append(ann("second", [0, 0, 10, 10]))
        result = evaluate_outcome(*fixture(initial=initial, final=final, gt=gt))["outcome"]
        self.assertEqual(result["initial_unmatched_gt_recovery"]["numerator"], 1)
        self.assertEqual(result["clean_content_preservation"]["numerator"], result["initial"]["tp"])

    def test_empty_and_no_protected_content_denominators(self):
        result = evaluate_outcome(*fixture(initial=[], final=[], gt=[]))["outcome"]
        self.assertEqual(result["initial"]["q"], 1)
        self.assertEqual(result["final"]["q"], 1)
        self.assertIsNone(result["clean_content_preservation"]["rate"])
        self.assertEqual(result["clean_content_preservation"]["denominator"], 0)
        self.assertIsNone(result["initial_unmatched_gt_recovery"]["rate"])
        self.assertEqual(result["clean_content_preservation"]["numerator"], result["initial"]["tp"])
        self.assertTrue(result["clean_episode_preserved"])

    def test_invalid_and_cross_image_predictions_fail_closed(self):
        for mutation in ("wrong_binding", "nan", "outside", "duplicate_id", "unknown_class", "extra_confidence", "second_image", "boolean_box"):
            arguments = deepcopy(fixture())
            prediction = arguments[3]
            if mutation == "wrong_binding":
                prediction["image_id"] = "other_image"
            elif mutation == "nan":
                prediction["state"]["annotations"][0]["bbox"][0] = float("nan")
            elif mutation == "outside":
                prediction["state"]["annotations"][0]["bbox"][0] = 95
            elif mutation == "duplicate_id":
                prediction["state"]["annotations"][1]["id"] = prediction["state"]["annotations"][0]["id"]
            elif mutation == "unknown_class":
                prediction["state"]["annotations"][0]["label"] = "kitten"
            elif mutation == "extra_confidence":
                prediction["state"]["annotations"][0]["confidence"] = 0
            elif mutation == "second_image":
                arguments[1]["images"] = [arguments[1]["image"]]
            else:
                prediction["state"]["annotations"][0]["bbox"][0] = False
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                evaluate_outcome(*arguments)

    def test_perfect_repair_of_sub_threshold_box_is_preserved(self):
        # Refining an initial TP to the reference preserves its matched IoU.
        gt = [ann("g1", [10, 10, 40, 40]), ann("g2", [50, 50, 30, 30])]
        initial = [ann("a1", [13, 12, 40, 40])]  # g2 deleted, g1 jittered (IoU ~0.78)
        perfect = [ann("p1", [10, 10, 40, 40]), ann("p2", [50, 50, 30, 30])]
        partial = [ann("a1", [13, 12, 40, 40]), ann("p2", [50, 50, 30, 30])]
        repaired = evaluate_outcome(*fixture(initial=initial, final=perfect, gt=gt))["outcome"]
        kept = evaluate_outcome(*fixture(initial=initial, final=partial, gt=gt))["outcome"]
        self.assertGreater(repaired["initial"]["tp"], 0)
        self.assertTrue(repaired["final_state_correct"])
        self.assertEqual(repaired["clean_content_preservation"]["rate"], 1)
        self.assertTrue(kept["final_state_correct"])
        self.assertGreater(repaired["auxiliary"]["0.90"]["final"]["q"], kept["auxiliary"]["0.90"]["final"]["q"])
        # Partial improvement also counts as not made worse.
        better = [ann("b1", [11, 11, 40, 40]), ann("p2", [50, 50, 30, 30])]
        self.assertEqual(evaluate_outcome(*fixture(initial=initial, final=better, gt=gt))["outcome"]["clean_content_preservation"]["rate"], 1)

    def test_making_an_initial_tp_worse_is_damage_even_above_threshold(self):
        gt = [ann("g1", [10, 10, 40, 40]), ann("g2", [50, 50, 30, 30])]
        initial = [ann("a1", [11, 11, 40, 40])]
        worse = [ann("w1", [13, 12, 40, 40]), ann("p2", [50, 50, 30, 30])]
        result = evaluate_outcome(*fixture(initial=initial, final=worse, gt=gt))["outcome"]
        self.assertTrue(result["final_state_correct"])
        self.assertEqual(result["new_fn"], 0)
        self.assertEqual(result["clean_content_preservation"]["rate"], 0)

    def test_clean_episode_preservation_diagnoses_exact_multiset(self):
        # This diagnostic distinguishes exact content preservation from a valid refinement.
        gt = [ann("g1", [10, 10, 40, 40])]
        initial = [ann("a1", [11, 11, 40, 40])]
        repaired = evaluate_outcome(*fixture(initial=initial, final=[ann("p", [10, 10, 40, 40])], gt=gt))["outcome"]
        self.assertTrue(repaired["initial_clean"])
        self.assertEqual(repaired["clean_content_preservation"]["rate"], 1)
        self.assertFalse(repaired["clean_episode_preserved"])
        unchanged = evaluate_outcome(*fixture(initial=initial, final=[ann("x", [11, 11, 40, 40])], gt=gt))["outcome"]
        self.assertTrue(unchanged["clean_episode_preserved"])

    def test_metadata_has_one_explicit_schema(self):
        # Review repro SC-08: missing/misplaced metadata silently became "unknown"/None.
        arguments = fixture()
        result = evaluate_outcome(*arguments)
        self.assertEqual((result["source_dataset"], result["domain"], result["original_group"]), ("sourceA", "indoor", "sourceA:ep1"))
        mutations = {
            "no metadata": lambda r: r.pop("metadata"),
            "top-level source only": lambda r: (r.pop("metadata"), r.__setitem__("source_dataset", "COCO2017")),
            "typo key": lambda r: r.__setitem__("metadata", {"source": "COCO2017", "domain": "d", "original_group": "g"}),
            "missing group": lambda r: r["metadata"].pop("original_group"),
            "non-string domain": lambda r: r["metadata"].__setitem__("domain", 3),
        }
        for name, mutate in mutations.items():
            broken = deepcopy(arguments)
            mutate(broken[2])
            with self.subTest(name), self.assertRaises(ValueError):
                evaluate_outcome(*broken)

    def test_unreviewed_completeness_and_undefined_ignore_rejected(self):
        for scope in ({"complete": False, "ignore_policy": "none"}, {"complete": True, "ignore_policy": "crowd"}):
            arguments = deepcopy(fixture())
            arguments[2]["scope"] = scope
            with self.assertRaises(ValueError):
                evaluate_outcome(*arguments)


class AggregationTests(unittest.TestCase):
    def test_micro_sums_counts_only_after_per_image_matching(self):
        # Correct objects are on the other image. A globally pooled matcher would
        # incorrectly call these two episodes perfect.
        one = fixture(initial=[], final=[ann("p", [0, 0, 10, 10], "dog")], gt=[ann("g", [0, 0, 10, 10], "cat")], episode="one")
        two = fixture(initial=[], final=[ann("p", [0, 0, 10, 10], "cat")], gt=[ann("g", [0, 0, 10, 10], "dog")], episode="two")
        summary = aggregate_results([complete_result(one), complete_result(two)])
        self.assertEqual(summary["micro"]["final"], {"tp": 0, "fp": 2, "fn": 2, "q": 0.0})

    def test_source_macro_gives_each_source_equal_weight(self):
        rows = [complete_result(fixture(episode=f"a{i}", source="A")) for i in range(3)]
        args = fixture(episode="b", source="B")
        args[3]["state"]["annotations"] = []
        rows.append(complete_result(args))
        summary = aggregate_results(rows)
        self.assertEqual(summary["source_macro_final_q"], 0.5)
        self.assertEqual(summary["episode_macro"]["final_q"], 0.75)

    def test_success_requires_correct_state_execution_finish_and_budget(self):
        row = complete_result(fixture())
        self.assertEqual(aggregate_results([row])["episode_success_rate"], 1)
        incorrect = deepcopy(row)
        incorrect["outcome"]["final_state_correct"] = False
        self.assertEqual(aggregate_results([incorrect])["episode_success_rate"], 0)
        for field in ("valid_trajectory", "finished", "within_budget"):
            failed = deepcopy(row)
            failed["process"][field] = False
            self.assertEqual(aggregate_results([failed])["episode_success_rate"], 0)
        self.assertNotIn("rechecked_rate", aggregate_results([row]))
        self.assertNotIn("changed_episode_recheck", aggregate_results([row]))

    def test_invalid_submission_cannot_improve_rank(self):
        row = complete_result(fixture())
        for mutation in ("ineligible", "bad_trajectory", "missing_outcome"):
            candidate = deepcopy(row)
            if mutation == "ineligible":
                candidate["ranking_eligible"] = False
            elif mutation == "bad_trajectory":
                candidate["process"]["valid_trajectory"] = False
            else:
                candidate["initial"] = candidate.pop("outcome")["initial"]  # as a failure row carries it
            result = aggregate_results([candidate])
            self.assertFalse(result["ranking_eligible"])
            self.assertIsNone(result["ranking"]["sort_key"])

    def test_forged_perfect_prediction_cannot_contribute_quality(self):
        legitimate_args = fixture(episode="legitimate")
        # A valid no-op has the proposal's initial quality of 1/3.
        legitimate_args[3]["state"] = deepcopy(legitimate_args[1]["state"])
        legitimate = complete_result(legitimate_args, changed=False)
        forged = complete_result(fixture(episode="forged"))
        self.assertEqual(forged["outcome"]["final"]["q"], 1)
        forged["process"]["valid_trajectory"] = False
        # Even a self-reported success flag cannot rehabilitate an invalid log.
        forged["episode_success"] = True
        summary = aggregate_results([legitimate, forged])
        self.assertEqual(summary["num_episodes"], 2)
        self.assertEqual(summary["valid_outcome_episodes"], 1)
        self.assertEqual(summary["invalid_outcome_episodes"], 0)
        self.assertEqual(summary["untrusted_outcome_episodes"], 1)
        self.assertEqual(summary["excluded_outcome_episodes"], 1)
        self.assertEqual(summary["episode_macro"]["final_q"], 1 / 3)
        self.assertEqual(summary["micro"]["final"], {"tp": 1, "fp": 2, "fn": 2, "q": 1 / 3})
        self.assertEqual(summary["source_macro_final_q"], 1 / 3)
        self.assertEqual(summary["episode_success_rate"], 0)
        self.assertFalse(summary["ranking_eligible"])
        # A successful legitimate row plus the failed forged row remains 1/2,
        # both globally and within its source; the failure is never dropped.
        legitimate = complete_result(fixture(episode="legitimate"))
        summary = aggregate_results([legitimate, forged])
        self.assertEqual(summary["episode_success_rate"], 0.5)
        self.assertEqual(summary["by_source"]["sourceA"]["episodes"], 2)
        self.assertEqual(summary["by_source"]["sourceA"]["episode_success_rate"], 0.5)

    def test_all_untrusted_or_missing_outcomes_have_no_quality_or_sort_key(self):
        forged = complete_result(fixture(episode="forged"))
        forged["process"]["valid_trajectory"] = False
        missing = complete_result(fixture(episode="missing"))
        missing["initial"] = missing["outcome"]["initial"]
        missing["outcome"] = None
        missing["process"]["valid_trajectory"] = False
        summary = aggregate_results([forged, missing])
        self.assertEqual(summary["invalid_outcome_episodes"], 1)
        self.assertEqual(summary["untrusted_outcome_episodes"], 1)
        self.assertEqual(summary["valid_outcome_episodes"], 0)
        self.assertIsNone(summary["episode_macro"]["final_q"])
        self.assertIsNone(summary["micro"]["final"]["q"])
        self.assertIsNone(summary["source_macro_final_q"])
        self.assertIsNone(summary["ranking"]["sort_key"])
        self.assertEqual(summary["episode_success_rate"], 0)
        json.dumps(summary, allow_nan=False)

    def test_timeout_count_uses_terminal_reason_without_double_counting(self):
        rows = [complete_result(fixture(episode=f"episode{i}")) for i in range(5)]
        rows[0]["termination"] = "timeout"
        rows[0]["process"].update(termination="timeout", finished=False, within_budget=False)
        rows[1]["process"].update(termination="timeout", finished=False, within_budget=False)
        # Call-budget exhaustion and an ordinary agent failure are not wall-time
        # timeouts, even though neither is a successful finished episode.
        rows[2]["termination"] = "budget_exceeded"
        rows[2]["process"].update(termination="budget_exceeded", finished=False, within_budget=False)
        rows[3]["process"].update(termination="agent_error", finished=False)
        # Only the reasons the Runner records count; any other string is not a timeout.
        rows[4]["process"].update(termination="wall_time_exceeded", finished=False, within_budget=False)
        summary = aggregate_results(rows)
        self.assertEqual(summary["timeout_episodes"], 2)
        self.assertEqual(summary["episode_success_rate"], 0)
        self.assertEqual(summary["valid_outcome_episodes"], 5)
        self.assertEqual(summary["episode_macro"]["final_q"], 1)

    def test_frozen_manifest_fingerprint_and_duplicate_episodes(self):
        row = complete_result(fixture())
        good = aggregate_results([row], expected_episode_ids=["ep1"], expected_config_fingerprint="frozen-v1")
        self.assertTrue(good["ranking_eligible"])
        missing = aggregate_results([row], expected_episode_ids=["ep1", "ep2"])
        self.assertFalse(missing["ranking_eligible"])
        self.assertEqual(missing["missing_episode_ids"], ["ep2"])
        mismatch = aggregate_results([row], expected_config_fingerprint="other-profile")
        self.assertFalse(mismatch["ranking_eligible"])
        self.assertEqual(good["duplicate_episode_ids"], [])
        duplicate = aggregate_results([row, deepcopy(row)])
        self.assertFalse(duplicate["ranking_eligible"])
        self.assertEqual(duplicate["duplicate_episode_ids"], ["ep1"])
        self.assertIn("duplicate episode IDs", duplicate["ineligibility_reasons"])
        # A row carrying a trial key is still the same episode: there is no multi-trial concept.
        trial = deepcopy(row)
        trial["trial_id"] = 1
        self.assertFalse(aggregate_results([row, trial])["ranking_eligible"])

    def test_failure_rows_stay_in_their_source(self):
        # Review repro SC-02: a failure row without source metadata was filed under
        # "unknown", so source A reported Success 1.0 instead of 1/2.
        bad = [ann("a1", [0, 0, 10, 10])]
        gt = [ann("g1", [0, 0, 10, 10]), ann("g2", [50, 50, 10, 10])]
        solved = complete_result(fixture(initial=bad, gt=gt, episode="a1", source="A"))
        failed = failure_row(fixture(initial=bad, gt=gt, episode="a2", source="A"))
        other = complete_result(fixture(initial=bad, gt=gt, episode="b1", source="B"))
        summary = aggregate_results([solved, failed, other])
        self.assertEqual(sorted(summary["by_source"]), ["A", "B"])
        self.assertEqual(summary["by_source"]["A"]["episodes"], 2)
        self.assertEqual(summary["by_source"]["A"]["episode_success_rate"], 0.5)
        self.assertEqual(summary["by_source"]["A"]["all_episodes_final_q"], 0.5)
        for field in ("source_dataset", "domain", "original_group", "initial"):
            broken = deepcopy(failed)
            del broken[field]
            with self.subTest(field), self.assertRaises(ValueError):
                aggregate_results([solved, broken])

    def test_all_episodes_view_scores_failures_as_zero(self):
        # Review repro SC-03: a baseline failing exactly on hard episodes looked
        # better in trusted-only Q (1.000) than an honest no-op (0.833).
        gt = [ann("g1", [0, 0, 10, 10]), ann("g2", [50, 50, 10, 10])]
        bad = [ann("a1", [0, 0, 10, 10])]
        easy = [complete_result(fixture(initial=bad, gt=gt, episode=f"e{i}")) for i in range(5)]
        hard_x = []
        for i in range(5):
            row = complete_result(fixture(initial=bad, final=[], gt=gt, episode=f"h{i}"))
            row["process"]["valid_trajectory"] = False  # untrusted -> scored Q=0
            hard_x.append(row)
        hard_y = [complete_result(fixture(initial=bad, final=bad, gt=gt, episode=f"h{i}"), changed=False) for i in range(5)]
        x, y = aggregate_results(easy + hard_x), aggregate_results(easy + hard_y)
        self.assertEqual(x["episode_macro"]["final_q"], 1.0)  # trusted-only view is unchanged
        self.assertEqual(x["trusted_fraction"], 0.5)
        self.assertEqual(y["trusted_fraction"], 1.0)
        self.assertEqual(x["all_episodes"]["episode_macro"]["final_q"], 0.5)
        self.assertAlmostEqual(y["all_episodes"]["episode_macro"]["final_q"], (5 + 5 * 2 / 3) / 10)
        self.assertLess(x["all_episodes"]["episode_macro"]["final_q"], y["all_episodes"]["episode_macro"]["final_q"])
        self.assertAlmostEqual(x["all_episodes"]["episode_macro"]["delta_q"], (5 * (1 - 2 / 3) + 5 * (0 - 2 / 3)) / 10)
        self.assertEqual(x["all_episodes"]["micro"]["final"], {"tp": 10, "fp": 0, "fn": 10, "q": 2 / 3})
        self.assertEqual(x["all_episodes"]["source_macro_final_q"], 0.5)
        self.assertLess(x["all_episodes"]["micro"]["final"]["q"], y["all_episodes"]["micro"]["final"]["q"])

    def test_strata_auxiliary_and_diagnostic_totals(self):
        # Review repro SC-04: B0 earns Success on clean episodes for free; the
        # summary must separate them and expose aux/diagnostic aggregates.
        gt = [ann("g1", [0, 0, 10, 10]), ann("g2", [50, 50, 10, 10])]
        clean = [dict(a, id=f"c{j}") for j, a in enumerate(gt)]
        bad = [ann("a1", [0, 0, 10, 10])]
        rows = [complete_result(fixture(initial=clean, final=clean, gt=gt, episode=f"clean{i}", domain="indoor"), changed=False) for i in range(1)]
        rows += [complete_result(fixture(initial=bad, final=bad, gt=gt, episode=f"bad{i}", domain="street"), changed=False) for i in range(3)]
        summary = aggregate_results(rows)
        self.assertEqual(summary["episode_success_rate"], 0.25)
        strata = summary["strata"]
        self.assertEqual((strata["initially_clean"]["episodes"], strata["initially_clean"]["episode_success_rate"]), (1, 1.0))
        self.assertEqual((strata["initially_corrupted"]["episodes"], strata["initially_corrupted"]["episode_success_rate"]), (3, 0.0))
        self.assertEqual(strata["initially_corrupted"]["delta_q"], 0)
        self.assertEqual(sorted(strata["by_domain"]), ["indoor", "street"])
        self.assertEqual(strata["by_domain"]["street"]["final_q"], 2 / 3)
        self.assertEqual(sorted(summary["auxiliary"]), ["0.50", "0.90"])
        self.assertEqual(summary["auxiliary"]["0.50"]["micro"]["final"], {"tp": 5, "fp": 0, "fn": 3, "q": 10 / 13})
        self.assertEqual(summary["auxiliary"]["0.90"]["episode_macro"]["final_q"], summary["episode_macro"]["final_q"])
        self.assertEqual(summary["diagnostics"]["initial"]["missing_annotation"], 3)
        self.assertEqual(summary["diagnostics"]["final"]["missing_annotation"], 3)
        self.assertEqual(sum(summary["diagnostics"]["final"].values()), 3)

    def test_group_bootstrap_interval_is_seeded_and_resamples_groups(self):
        rows = []
        for group in range(6):
            for variant in range(2):  # two dependent variants per original image
                args = fixture(episode=f"g{group}v{variant}", group=f"image{group}")
                if group % 2:
                    args[3]["state"]["annotations"] = []
                rows.append(complete_result(args))
        first, second = aggregate_results(rows), aggregate_results(deepcopy(rows))
        self.assertEqual(first["bootstrap"], second["bootstrap"])
        bootstrap = first["bootstrap"]
        self.assertEqual((bootstrap["unit"], bootstrap["groups"], bootstrap["resamples"]), ("original_group", 6, 2000))
        interval = bootstrap["episode_success_rate"]
        self.assertLessEqual(interval["low"], first["episode_success_rate"])
        self.assertGreaterEqual(interval["high"], first["episode_success_rate"])
        self.assertLess(interval["low"], interval["high"])
        for name in ("episode_macro_final_q", "all_episodes_macro_final_q", "all_episodes_macro_delta_q"):
            self.assertIsNotNone(bootstrap[name], name)
        # A constant statistic has a degenerate interval; no defined value gives None.
        self.assertEqual(cluster_bootstrap_interval(["a", "b"], [1.0, 1.0]), {"low": 1.0, "high": 1.0, "undefined_resamples": 0})
        self.assertIsNone(cluster_bootstrap_interval(["a"], [None]))
        self.assertIsNone(cluster_bootstrap_interval([], []))

    def test_paired_comparison_differences_and_validation(self):
        gt = [ann("g1", [0, 0, 10, 10]), ann("g2", [50, 50, 10, 10])]
        bad = [ann("a1", [0, 0, 10, 10])]
        noop = [complete_result(fixture(initial=bad, final=bad, gt=gt, episode=f"e{i}"), changed=False) for i in range(4)]
        repaired = [complete_result(fixture(initial=bad, gt=gt, episode=f"e{i}")) for i in range(3)]
        repaired.append(failure_row(fixture(initial=bad, gt=gt, episode="e3")))
        result = paired_comparison(noop, repaired)
        self.assertEqual((result["episodes"], result["groups"], result["direction"]), (4, 4, "B minus A"))
        self.assertAlmostEqual(result["all_episodes_final_q"]["difference"], (3 * (1 - 2 / 3) + (0 - 2 / 3)) / 4)
        self.assertEqual(result["episode_success"]["difference"], 0.75)
        self.assertEqual((result["episode_success"]["b_better_episodes"], result["episode_success"]["a_better_episodes"]), (3, 0))
        self.assertEqual(result["trusted_fraction"], {"a": 1.0, "b": 0.75})
        ci = result["episode_success"]["ci"]
        self.assertLessEqual(ci["low"], 0.75)
        self.assertGreaterEqual(ci["high"], 0.75)
        with self.assertRaises(ValueError):
            paired_comparison(noop, repaired[:3])
        regrouped = deepcopy(repaired)
        regrouped[0]["original_group"] = "elsewhere"
        with self.assertRaises(ValueError):
            paired_comparison(noop, regrouped)
        with self.assertRaises(ValueError):
            paired_comparison(noop, noop + [noop[0]])

    def test_no_records_are_null_and_resources_have_no_cost(self):
        empty = aggregate_results([])
        self.assertIsNone(empty["micro"]["final"]["q"])
        self.assertIsNone(empty["episode_success_rate"])
        self.assertFalse(empty["ranking_eligible"])
        result = aggregate_results([complete_result(fixture())])
        self.assertEqual(sorted(result["resources"]),
                         ["input_tokens", "output_tokens", "peak_vram_mb", "tool_calls", "wall_time_s"])
        json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
