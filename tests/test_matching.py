"""Matching tests target fairness bugs rather than implementation details."""

from copy import deepcopy
from itertools import permutations
import random
import unittest

from annotrepair.matching import (
    IOU_EPSILON,
    bbox_iou,
    discrepancy_diagnostics,
    match_annotations,
    meets_iou_threshold,
    semantic_key,
    semantic_multiset,
)


def ann(identifier, box, label="cat"):
    return {"id": identifier, "label": label, "bbox": box}


class MatchingTests(unittest.TestCase):
    def test_cardinality_beats_a_greedy_high_iou_pair(self):
        gt = [ann("g1", [0, 0, 10, 10]), ann("g2", [4, 0, 10, 10])]
        pred = [ann("p1", [1, 0, 10, 10]), ann("p2", [0, 0, 6, 10])]
        result = match_annotations(pred, gt, 0.5)
        self.assertEqual(result["tp"], 2)
        pairs = {(p["prediction_index"], p["reference_index"]) for p in result["matches"]}
        self.assertEqual(pairs, {(0, 1), (1, 0)})

    def test_total_iou_breaks_equal_cardinality(self):
        gt = [ann("g1", [0, 0, 10, 10]), ann("g2", [4, 0, 10, 10])]
        pred = [ann("p1", [1, 0, 10, 10]), ann("p2", [3, 0, 10, 10])]
        result = match_annotations(pred, gt, 0.5)
        self.assertEqual({(p["prediction_index"], p["reference_index"]) for p in result["matches"]}, {(0, 0), (1, 1)})
        self.assertAlmostEqual(sum(p["iou"] for p in result["matches"]), 18 / 11)

    def test_id_and_order_independent_even_with_duplicates(self):
        gt = [ann("gA", [0, 0, 10, 10]), ann("gB", [0, 0, 10, 10]), ann("gC", [4, 0, 10, 10])]
        pred = [ann("pA", [1, 0, 10, 10]), ann("pB", [0, 0, 10, 10]), ann("pC", [4, 0, 10, 10])]

        def semantic_pairs(ps, gs):
            result = match_annotations(ps, gs, 0.5)
            return sorted((semantic_key(ps[p["prediction_index"]]), semantic_key(gs[p["reference_index"]]), p["iou"]) for p in result["matches"])

        expected = semantic_pairs(pred, gt)
        for ps in permutations(pred):
            for gs in permutations(gt):
                renamed = deepcopy(list(ps))
                for i, record in enumerate(renamed):
                    record["id"] = f"renamed{i}"
                self.assertEqual(semantic_pairs(renamed, gs), expected)

    def test_threshold_is_inclusive(self):
        gt = [ann("g", [0, 0, 7, 4])]
        pred = [ann("p", [1, 0, 7, 4])]
        self.assertEqual(bbox_iou(pred[0]["bbox"], gt[0]["bbox"]), 0.75)
        self.assertEqual(match_annotations(pred, gt, 0.75)["tp"], 1)
        # Thresholds within the documented epsilon are indistinguishable; beyond it they are not.
        self.assertEqual(match_annotations(pred, gt, 0.75 + IOU_EPSILON / 2)["tp"], 1)
        self.assertEqual(match_annotations(pred, gt, 0.75 + 2 * IOU_EPSILON)["tp"], 0)

    def test_decimal_coordinates_at_exact_threshold_are_inclusive(self):
        # Exact IoU is (22.47-3.21)/(22.47+3.21) = 3/4, but float arithmetic gives 0.7499999999999998.
        a, b = [4.31, 0.0, 22.47, 199.44], [7.52, 0.0, 22.47, 199.44]
        self.assertLess(bbox_iou(a, b), 0.75)
        self.assertTrue(meets_iou_threshold(bbox_iou(a, b), 0.75))
        self.assertFalse(meets_iou_threshold(0.75 - 2 * IOU_EPSILON, 0.75))
        self.assertEqual(match_annotations([ann("p", a)], [ann("g", b)], 0.75)["tp"], 1)
        # Diagnostics use the same rule: the cross-class pair is a class discrepancy.
        pred, gt = [ann("p", a, "dog")], [ann("g", b)]
        diagnostic = discrepancy_diagnostics(pred, gt, match_annotations(pred, gt, 0.75), 0.75)
        self.assertEqual(diagnostic["counts"]["class_discrepancy"], 1)

    def test_exact_iou_tie_follows_canonical_order(self):
        # One GT, two symmetric predictions with equal IoU 9/11: the canonically
        # first (smaller x) prediction wins regardless of order or unrelated boxes.
        gt = [ann("g", [5, 0, 10, 10])]
        left, right = ann("pL", [4, 0, 10, 10]), ann("pR", [6, 0, 10, 10])
        far = ann("far", [80, 80, 5, 5], "dog")
        for predictions in ([left, right], [right, left], [right, far, left], [far, right, left]):
            result = match_annotations(predictions, gt)
            self.assertEqual([predictions[m["prediction_index"]]["bbox"] for m in result["matches"]], [[4, 0, 10, 10]])
        # One prediction tied between two GTs takes the canonically first GT.
        pred = [ann("p", [50, 50, 10, 10])]
        gts = [ann("g2", [51, 50, 10, 10]), ann("g1", [49, 50, 10, 10])]
        self.assertEqual(match_annotations(pred, gts)["matches"][0]["reference_index"], 1)

    def test_tie_choice_is_independent_of_unrelated_boxes(self):
        # Review repro (tie_flip.py case B): deleting only unrelated non-overlapping
        # FPs flipped the GT chosen by a tied prediction in ~17% of trials.
        rng = random.Random(1)
        for _ in range(400):
            x, w = rng.randint(40, 60), rng.randint(10, 20)
            p = ann("p", [x, 50, w, w])
            g1, g2 = ann("g1", [x - 1, 50, w, w]), ann("g2", [x + 1, 50, w, w])

            def far():
                while True:
                    b = [rng.randint(0, 180), rng.randint(0, 180), rng.randint(3, 15), rng.randint(3, 15)]
                    if b[1] + b[3] <= 50 or b[1] >= 50 + w + 1 or b[0] + b[2] <= x - 1 or b[0] >= x + w + 1:
                        return b

            extra_p = [ann(f"fp{k}", far(), rng.choice(["cat", "dog"])) for k in range(rng.randint(0, 3))]
            extra_g = [ann(f"fg{k}", far(), rng.choice(["cat", "dog"])) for k in range(rng.randint(0, 3))]
            shared = [far() for _ in range(rng.randint(0, 3))]
            gts = [g1, g2] + extra_g + [ann(f"tg{k}", b) for k, b in enumerate(shared)]
            base = [p] + [ann(f"tp{k}", b) for k, b in enumerate(shared)]

            def chosen(predictions):
                result = match_annotations(predictions, gts)
                return [semantic_key(gts[m["reference_index"]]) for m in result["matches"]
                        if predictions[m["prediction_index"]]["id"] == "p"]

            self.assertEqual(chosen(base + extra_p), chosen(base))
            self.assertEqual(chosen(base), [semantic_key(g1)])

    def test_tied_total_iou_across_pairs_is_canonical(self):
        # Two distinct predictions, each symmetric between two GTs, give two
        # matchings with exactly equal total IoU.  The canonically first
        # prediction (h=19) takes the canonically first GT (x=0) in every order.
        gt = [ann("g1", [0, 0, 20, 20]), ann("g2", [2, 0, 20, 20])]
        pred = [ann("tall", [1, 0, 20, 20]), ann("short", [1, 0, 20, 19])]
        for ps in permutations(pred):
            for gs in permutations(gt):
                result = match_annotations(list(ps), list(gs))
                pairs = sorted((ps[m["prediction_index"]]["id"], gs[m["reference_index"]]["id"]) for m in result["matches"])
                self.assertEqual(pairs, [("short", "g1"), ("tall", "g2")])

    def test_duplicate_prediction_is_an_fp(self):
        gt = [ann("g", [0, 0, 10, 10])]
        pred = [ann("p1", [0, 0, 10, 10]), ann("p2", [0, 0, 10, 10])]
        result = match_annotations(pred, gt)
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 0))
        self.assertEqual(result["q"], 2 / 3)
        self.assertEqual(len(semantic_multiset(pred)), 1)
        self.assertEqual(sum(semantic_multiset(pred).values()), 2)
        diagnostic = discrepancy_diagnostics(pred, gt, result)
        self.assertEqual(diagnostic["counts"]["duplicate_prediction"], 1)

    def test_class_and_far_box_change_does_not_get_partial_credit(self):
        gt = [ann("shared_id", [0, 0, 10, 10])]
        pred = [ann("shared_id", [70, 70, 10, 10], "dog")]
        result = match_annotations(pred, gt)
        self.assertEqual((result["tp"], result["fp"], result["fn"], result["q"]), (0, 1, 1, 0.0))
        diagnostic = discrepancy_diagnostics(pred, gt, result)
        self.assertEqual(diagnostic["counts"]["unsupported_extra_annotation"], 1)
        self.assertEqual(diagnostic["counts"]["missing_annotation"], 1)
        self.assertFalse(diagnostic["pairs"])

    def test_diagnostics_pair_once_and_do_not_change_fp_fn(self):
        gt = [ann("g1", [0, 0, 11, 10]), ann("g2", [30, 0, 11, 10]), ann("g3", [60, 0, 11, 10])]
        pred = [ann("p1", [0, 0, 11, 10], "dog"), ann("p2", [39, 0, 11, 10]), ann("p3", [69, 0, 11, 10], "dog")]
        result = match_annotations(pred, gt)
        diagnostic = discrepancy_diagnostics(pred, gt, result)
        self.assertEqual(diagnostic["raw_fp"], 3)
        self.assertEqual(diagnostic["raw_fn"], 3)
        self.assertEqual(diagnostic["counts"]["class_discrepancy"], 1)
        self.assertEqual(diagnostic["counts"]["localization_discrepancy"], 1)
        self.assertEqual(diagnostic["counts"]["joint_discrepancy"], 1)
        self.assertEqual(sum(diagnostic["counts"].values()), 3)
        self.assertEqual(result["q"], 0)

    def test_empty_conventions(self):
        self.assertEqual(match_annotations([], [])["q"], 1)
        self.assertEqual(match_annotations([], [ann("g", [0, 0, 1, 1])])["q"], 0)
        self.assertEqual(match_annotations([ann("p", [0, 0, 1, 1])], [])["q"], 0)

    def test_invalid_boxes_and_boolean_threshold_rejected(self):
        for box in ([0, 0, 0, 1], [-1, 0, 1, 1], [0, 0, float("nan"), 1], [0, 0, True, 1]):
            with self.subTest(box=box), self.assertRaises(ValueError):
                match_annotations([ann("a", box)], [])
        with self.assertRaises(ValueError):
            match_annotations([], [], True)


if __name__ == "__main__":
    unittest.main()
