"""Op-level evaluation: per-operation verdicts, call validity and harm repair from real trajectories."""

from __future__ import annotations

import copy
from pathlib import Path
import tempfile
import unittest

from PIL import Image

from annotrepair.environment import EpisodeEnvironment
from annotrepair.evaluation import evaluate_episode
from annotrepair.metrics import (
    aggregate_results,
    cluster_bootstrap_interval,
    evaluate_operations,
    operation_columns,
)
from annotrepair.schemas import DEFAULT_CONFIG


def ann(identifier, label, box):
    return {"id": identifier, "label": label, "bbox": box}


# Reference: two cats and a dog.  Initial state: a1, a2 correct; a3 is the dog
# labelled "cat" (FP + FN); a4 is a spurious cat (FP).  Initial TP=2, FP=2, FN=1.
REFERENCE = [ann("g1", "cat", [0, 0, 20, 20]), ann("g2", "cat", [40, 0, 20, 20]), ann("g3", "dog", [80, 0, 20, 20])]
INITIAL = [ann("a1", "cat", [0, 0, 20, 20]), ann("a2", "cat", [40, 0, 20, 20]),
           ann("a3", "cat", [80, 0, 20, 20]), ann("a4", "cat", [120, 50, 20, 20])]


class OperationTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "assets").mkdir()
        Image.new("RGB", (200, 100), "white").save(self.root / "assets" / "test.png")
        self.config = copy.deepcopy(DEFAULT_CONFIG)
        self.count = 0

    def tearDown(self):
        self.temp.cleanup()

    def documents(self, initial=None, reference=None):
        public = {"episode_id": "ep", "task": "Audit one image.",
                  "image": {"id": "im", "file": "assets/test.png", "width": 200, "height": 100},
                  "categories": ["cat", "dog"], "documents": {},
                  "state": {"annotations": copy.deepcopy(INITIAL if initial is None else initial)}}
        gt = {"episode_id": "ep", "image_id": "im",
              "scope": {"complete": True, "ignore_policy": "none", "review_status": "synthetic_by_construction"},
              "metadata": {"source_dataset": "fixture", "domain": "indoor", "original_group": "g:ep"},
              "state": {"annotations": copy.deepcopy(REFERENCE if reference is None else reference)}}
        return public, gt

    def episode(self, steps, *, initial=None, reference=None):
        """Run ``steps`` (lists of operations, "revert", or raw invalid actions) and evaluate the episode."""
        public, gt = self.documents(initial, reference)
        self.count += 1
        env = EpisodeEnvironment(public, self.config, self.root, self.root / f"run{self.count}")
        for step in steps:
            if step == "revert":
                self.ok(env, "revert", revision=env.revision - 1)
            elif isinstance(step, dict):
                env.deliver(env.observe())
                self.assertEqual(env.call(step)["status"], "error")
            else:
                for operation in step:
                    kind = operation["op"]
                    if kind == "add_annotation":
                        self.ok(env, "create_annotation", label=operation["label"], bbox=operation["bbox"])
                    elif kind == "delete_annotation":
                        self.ok(env, "delete_annotation", annotation_id=operation["annotation_id"])
                    else:
                        self.ok(env, "edit_annotation", annotation_id=operation["annotation_id"], **operation["set"])
        self.ok(env, "finish")
        exported = env.export()
        result = evaluate_episode(self.config, public, gt, exported["prediction"], exported["trajectory"],
                                  run_dir=env.output_dir, asset_root=self.root)
        self.assertTrue(result["process"]["valid_trajectory"], result["process"]["errors"])
        return result

    def ok(self, env, tool, **arguments):
        env.deliver(env.observe())
        result = env.call({"tool": tool, "arguments": arguments})
        self.assertEqual(result["status"], "ok", result)
        return result

    @staticmethod
    def verdicts(operations):
        return [(op["kind"], op["verdict"], op["delta_e"]) for op in operations["ops"]]

    def test_correct_delete_is_beneficial(self):
        ops = self.episode([[{"op": "delete_annotation", "annotation_id": "a4"}]])["operations"]
        self.assertEqual(self.verdicts(ops), [("delete", "beneficial", -1)])
        self.assertEqual(ops["wrong_deletion"], {"numerator": 0, "denominator": 1, "rate": 0.0})
        self.assertEqual(ops["error_correction"]["rate"], 1.0)
        self.assertEqual(ops["harm_left_at_final"]["denominator"], 0)
        self.assertIsNone(ops["harm_repaired"])

    def test_wrong_delete_is_harmful_and_left_at_final(self):
        ops = self.episode([[{"op": "delete_annotation", "annotation_id": "a1"}]])["operations"]
        self.assertEqual(self.verdicts(ops), [("delete", "harmful", 1)])
        self.assertEqual(ops["wrong_deletion"]["rate"], 1.0)
        self.assertEqual(ops["harmful_deletions_per_initial_tp"], {"numerator": 1, "denominator": 2, "rate": 0.5})
        self.assertEqual(ops["harm_left_at_final"], {"numerator": 1, "denominator": 1, "rate": 1.0})
        self.assertIs(ops["harm_repaired"], False)

    def test_each_edit_is_scored_against_its_previous_state(self):
        ops = self.episode([[{"op": "delete_annotation", "annotation_id": "a4"},
                             {"op": "delete_annotation", "annotation_id": "a1"}]])["operations"]
        self.assertEqual(self.verdicts(ops), [("delete", "beneficial", -1), ("delete", "harmful", 1)])
        self.assertEqual(ops["wrong_deletion"]["rate"], 0.5)
        self.assertEqual(ops["error_correction"]["rate"], 0.5)

    def test_nudge_rebox_of_a_matched_box_is_harmful_by_the_preservation_rule(self):
        # IoU 380/420 = 0.905: still matched, but worse than the initial exact box.
        ops = self.episode([[{"op": "update_annotation", "annotation_id": "a1", "set": {"bbox": [1, 0, 20, 20]}}]])["operations"]
        self.assertEqual(self.verdicts(ops), [("rebox", "harmful", 0)])
        self.assertEqual(ops["wrong_modification"], {"numerator": 1, "denominator": 1, "rate": 1.0})
        self.assertIs(ops["ops"][0]["left_at_final"], True)

    def test_rebox_that_tightens_a_box_is_neutral_and_a_later_fix_repairs_a_nudge(self):
        ops = self.episode([[{"op": "update_annotation", "annotation_id": "a1", "set": {"bbox": [1, 0, 20, 20]}}],
                            [{"op": "update_annotation", "annotation_id": "a1", "set": {"bbox": [0, 0, 20, 20]}}]])["operations"]
        self.assertEqual(self.verdicts(ops), [("rebox", "harmful", 0), ("rebox", "neutral", 0)])
        self.assertEqual(ops["harm_left_at_final"]["numerator"], 0)
        self.assertIs(ops["harm_repaired"], True)

    def test_relabel_verdicts(self):
        ops = self.episode([[{"op": "update_annotation", "annotation_id": "a3", "set": {"label": "dog"}},
                             {"op": "update_annotation", "annotation_id": "a2", "set": {"label": "dog"}},
                             {"op": "update_annotation", "annotation_id": "a4", "set": {"label": "dog", "bbox": [120, 40, 20, 20]}}]])["operations"]
        self.assertEqual(self.verdicts(ops), [("relabel", "beneficial", -2), ("relabel", "harmful", 2),
                                              ("relabel+rebox", "neutral", 0)])
        self.assertEqual(ops["wrong_modification"], {"numerator": 1, "denominator": 3, "rate": 1 / 3})
        self.assertEqual(ops["counts"]["relabel"], {"beneficial": 1, "neutral": 0, "harmful": 1})

    def test_revert_repairs_a_harmful_patch_and_counts_as_an_operation(self):
        ops = self.episode([[{"op": "delete_annotation", "annotation_id": "a1"}], "revert"])["operations"]
        self.assertEqual(self.verdicts(ops), [("delete", "harmful", 1), ("revert", "beneficial", -1)])
        self.assertEqual(ops["counts"]["revert"], {"beneficial": 1, "neutral": 0, "harmful": 0})
        self.assertEqual(ops["error_correction"], {"numerator": 1, "denominator": 2, "rate": 0.5})
        self.assertEqual(ops["harm_left_at_final"], {"numerator": 0, "denominator": 1, "rate": 0.0})
        self.assertIs(ops["harm_repaired"], True)

    def test_reverting_a_good_patch_is_harmful_and_left_until_redone(self):
        good = [{"op": "delete_annotation", "annotation_id": "a4"}]
        ops = self.episode([good, "revert"])["operations"]
        self.assertEqual(self.verdicts(ops), [("delete", "beneficial", -1), ("revert", "harmful", 1)])
        self.assertIs(ops["ops"][1]["left_at_final"], True)
        redone = self.episode([good, "revert", good])["operations"]
        self.assertIs(redone["ops"][1]["left_at_final"], False)
        self.assertIs(redone["harm_repaired"], True)

    def test_later_patch_repairs_a_wrong_delete_but_a_harmful_add_is_left(self):
        ops = self.episode([[{"op": "delete_annotation", "annotation_id": "a1"}],
                            [{"op": "add_annotation", "label": "cat", "bbox": [0, 0, 20, 19]}],
                            [{"op": "add_annotation", "label": "dog", "bbox": [150, 0, 20, 20]}]])["operations"]
        self.assertEqual(self.verdicts(ops), [("delete", "harmful", 1), ("add", "beneficial", -1), ("add", "harmful", 1)])
        self.assertEqual([op["left_at_final"] for op in ops["ops"]], [False, None, True])
        self.assertEqual(ops["harm_left_at_final"]["rate"], 0.5)
        self.assertIs(ops["harm_repaired"], False)

    def test_invalid_calls_are_counted_by_error_code(self):
        ops = self.episode([{"tool": "no_such_tool", "arguments": {}},
                            {"tool": "revert", "arguments": {"revision": 0}},
                            [{"op": "delete_annotation", "annotation_id": "a4"}]])["operations"]
        self.assertEqual(ops["error_codes"], {"INVALID_ARGUMENT": 1, "UNKNOWN_TOOL": 1})
        # Two invalid calls + delete_annotation + finish.
        self.assertEqual(ops["invalid_action"], {"numerator": 2, "denominator": 4, "rate": 2 / 4})
        self.assertEqual(ops["applied_ops"], 1)

    def test_applied_edits_are_classified_and_rejected_edits_are_not(self):
        rejected = {"tool": "edit_annotation", "arguments": {"annotation_id": "a1", "label": "bird"}}
        result = self.episode([rejected, [{"op": "update_annotation", "annotation_id": "a3", "set": {"label": "dog"}},
                                          {"op": "delete_annotation", "annotation_id": "a4"}]])
        ops = result["operations"]
        self.assertEqual(ops["error_codes"], {"INVALID_EDIT": 1})
        self.assertEqual(self.verdicts(ops), [("relabel", "beneficial", -2), ("delete", "beneficial", -1)])
        self.assertEqual([(op["revision"], op["annotation_id"]) for op in ops["ops"]], [(1, "a3"), (2, "a4")])
        self.assertEqual(ops["applied_ops"], 2)
        columns = operation_columns(ops)
        self.assertEqual((columns["applied_ops"], columns["beneficial_ops"], columns["invalid_calls"]), (2, 2, 1))
        self.assertEqual(next(iter(columns)), "applied_ops")

    def test_renaming_ids_and_reordering_input_or_reference_leave_metrics_unchanged(self):
        steps = [[{"op": "delete_annotation", "annotation_id": "a4"}, {"op": "delete_annotation", "annotation_id": "a1"}],
                 [{"op": "update_annotation", "annotation_id": "a3", "set": {"label": "dog"}},
                  {"op": "update_annotation", "annotation_id": "a2", "set": {"bbox": [41, 0, 20, 20]}}],
                 [{"op": "add_annotation", "label": "cat", "bbox": [0, 1, 20, 20]}], "revert"]
        expected = self.episode(steps)["operations"]
        rename = {"a1": "zz", "a2": "b0", "a3": "q7", "a4": "n_0001"}
        renamed_initial = [dict(a, id=rename[a["id"]]) for a in reversed(INITIAL)]
        renamed_steps = [step if step == "revert" else
                         [dict(op, annotation_id=rename[op["annotation_id"]]) if "annotation_id" in op else op for op in step]
                         for step in steps]
        actual = self.episode(renamed_steps, initial=renamed_initial, reference=list(reversed(REFERENCE)))["operations"]
        strip = lambda ops: {**ops, "ops": [{k: v for k, v in op.items() if k != "annotation_id"} for op in ops["ops"]]}
        self.assertEqual(strip(actual), strip(expected))
        self.assertEqual(expected["applied_ops"], 6)

    def test_revert_to_earlier_revision_keeps_discarded_attempt_metrics(self):
        public, gt = self.documents()
        env = EpisodeEnvironment(public, self.config, self.root, self.root / "branch")
        self.ok(env, "delete_annotation", annotation_id="a1")
        self.ok(env, "delete_annotation", annotation_id="a2")
        self.ok(env, "revert", revision=0)
        self.ok(env, "delete_annotation", annotation_id="a4")
        self.ok(env, "finish")
        exported = env.export()
        result = evaluate_episode(self.config, public, gt, exported["prediction"], exported["trajectory"],
                                  run_dir=env.output_dir, asset_root=self.root)
        self.assertTrue(result["process"]["valid_trajectory"], result["process"]["errors"])
        ops = result["operations"]
        self.assertEqual(self.verdicts(ops), [("delete", "harmful", 1), ("delete", "harmful", 1),
                                            ("revert", "beneficial", -2), ("delete", "beneficial", -1)])
        self.assertEqual([op["revision"] for op in ops["ops"]], [1, 2, 0, 1])
        self.assertEqual(ops["tool_calls"], 5)
        self.assertTrue(ops["harm_repaired"])

    def test_new_ids_after_revert_do_not_alias_discarded_creations(self):
        public, gt = self.documents()
        env = EpisodeEnvironment(public, self.config, self.root, self.root / "identities")
        first = self.ok(env, "create_annotation", label="cat", bbox=[160, 0, 20, 20])
        self.ok(env, "revert", revision=0)
        second = self.ok(env, "create_annotation", label="cat", bbox=[160, 0, 20, 20])
        self.assertNotEqual(first["data"]["applied_operations"][0]["annotation_id"],
                            second["data"]["applied_operations"][0]["annotation_id"])
        self.ok(env, "finish")
        exported = env.export()
        ops = evaluate_operations(self.config, public, gt, exported["trajectory"])
        self.assertEqual([op["left_at_final"] for op in ops["ops"]], [False, None, True])
        self.assertEqual(ops["harm_left_at_final"]["rate"], 0.5)

    def test_untrusted_trajectory_has_no_operation_metrics(self):
        public, gt = self.documents()
        env = EpisodeEnvironment(public, self.config, self.root, self.root / "forged")
        self.ok(env, "finish")
        exported = env.export()
        forged = copy.deepcopy(exported["prediction"])
        forged["state"]["annotations"] = forged["state"]["annotations"][:3]
        result = evaluate_episode(self.config, public, gt, forged, exported["trajectory"],
                                  run_dir=env.output_dir, asset_root=self.root)
        self.assertFalse(result["process"]["valid_trajectory"])
        self.assertIsNone(result["operations"])
        self.assertEqual(operation_columns(None), dict.fromkeys(operation_columns(evaluate_operations(
            self.config, public, gt, exported["trajectory"]))))

    def test_aggregate_reports_micro_rates_strata_and_group_bootstrap(self):
        harmed = self.episode([[{"op": "delete_annotation", "annotation_id": "a1"},
                                {"op": "delete_annotation", "annotation_id": "a4"}]])
        good = self.episode([[{"op": "delete_annotation", "annotation_id": "a4"}],
                             [{"op": "delete_annotation", "annotation_id": "a2"}], "revert"])
        clean = self.episode([[{"op": "delete_annotation", "annotation_id": "c1"}]], initial=[
            ann("c1", "cat", [0, 0, 20, 20]), ann("c2", "cat", [40, 0, 20, 20]), ann("c3", "dog", [80, 0, 20, 20])])
        rows = []
        for index, row in enumerate((harmed, good, clean)):
            row = copy.deepcopy(row)
            row.update(episode_id=f"ep{index}", original_group=f"group{index}", ranking_eligible=False)
            rows.append(row)
        untrusted = copy.deepcopy(rows[0])
        untrusted.update(episode_id="ep3", original_group="group3")
        untrusted["process"] = {**untrusted["process"], "valid_trajectory": False}
        summary = aggregate_results(rows + [untrusted])["operations"]
        everything = summary["all"]
        self.assertEqual(everything["episodes"], 3)
        self.assertEqual(everything["counts"]["delete"], {"beneficial": 2, "neutral": 0, "harmful": 3})
        self.assertEqual(everything["counts"]["revert"], {"beneficial": 1, "neutral": 0, "harmful": 0})
        self.assertEqual(everything["wrong_deletion"]["numerator"], 3)
        self.assertEqual(everything["wrong_deletion"]["denominator"], 5)
        self.assertEqual(everything["error_correction"]["rate"], 3 / 6)
        self.assertEqual(everything["harmful_deletions_per_initial_tp"]["denominator"], 2 + 2 + 3)
        self.assertEqual({k: everything["harm_repair"][k] for k in ("numerator", "denominator")},
                         {"numerator": 1, "denominator": 3})
        ci = everything["wrong_deletion"]["ci"]
        self.assertLessEqual(ci["low"], 3 / 5)
        self.assertGreaterEqual(ci["high"], 3 / 5)
        self.assertEqual(summary["initially_clean"]["episodes"], 1)
        self.assertEqual(summary["initially_clean"]["wrong_deletion"]["rate"], 1.0)
        self.assertEqual(summary["initially_corrupted"]["applied_ops"], 5)

    def test_weighted_bootstrap_is_the_ratio_of_sums(self):
        # One group per resample: every resample reproduces that group's micro rate.
        interval = cluster_bootstrap_interval(["g", "g"], [1.0, 0.0], weights=[1, 3])
        self.assertEqual((interval["low"], interval["high"]), (0.25, 0.25))
        self.assertEqual(cluster_bootstrap_interval(["g", "g"], [1.0, 0.0])["low"], 0.5)


if __name__ == "__main__":
    unittest.main()
