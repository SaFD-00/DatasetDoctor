"""ID-independent, one-image object matching for AnnotRepair-Bench.

The primary objective is the number of valid matches; total IoU is only the
secondary objective.  Remaining exact ties are resolved by canonical
``(label, x, y, w, h)`` order, so the result is independent of annotation
identifiers, input order and unrelated boxes.  Identical semantic records remain
a multiset: they are never deduplicated.
"""

from __future__ import annotations

from collections import Counter
import math
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

Annotation = Mapping[str, Any]
SemanticKey = tuple[str, float, float, float, float]

# Absolute IoU tolerance.  IoUs computed from decimal coordinates (for example
# COCO's two-decimal boxes) can land one ulp below an exact threshold such as
# 3/4; values within this distance are treated as float noise.  Thresholds
# closer than this to each other are therefore indistinguishable, and total IoU
# is compared at this resolution.
IOU_EPSILON = 1e-9
_IOU_UNITS = 10**9  # 1 / IOU_EPSILON as an exact integer
DIAGNOSTIC_KINDS = (
    "class_discrepancy",
    "localization_discrepancy",
    "joint_discrepancy",
    "duplicate_prediction",
    "unsupported_extra_annotation",
    "missing_annotation",
)


def semantic_key(annotation: Annotation) -> SemanticKey:
    """Return exact stored class/box content; IDs and scores are not semantics."""
    return (annotation["label"], *map(float, annotation["bbox"]))


def semantic_multiset(annotations: Iterable[Annotation]) -> Counter[SemanticKey]:
    """Count records without collapsing duplicate boxes."""
    return Counter(semantic_key(annotation) for annotation in annotations)


def _finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _valid_box(box: Any) -> bool:
    return (
        isinstance(box, (list, tuple))
        and len(box) == 4
        and all(_finite_number(value) for value in box)
        and box[0] >= 0
        and box[1] >= 0
        and box[2] > 0
        and box[3] > 0
    )


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    """IoU of finite, positive-area, original-pixel ``xywh`` boxes.

    No ``+1`` is used: boxes denote continuous half-open pixel extents.  Invalid
    boxes are errors, rather than silently clipped or assigned a convenient IoU.
    Upper image bounds are checked by the evaluator, which knows the image size.
    """
    if not _valid_box(a) or not _valid_box(b):
        raise ValueError("IoU requires finite, positive-area xywh boxes")
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1 = min(a[0] + a[2], b[0] + b[2])
    y1 = min(a[1] + a[3], b[1] + b[3])
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    # Inputs have valid finite components, but extreme components may overflow
    # products; rejecting them is safer than returning NaN scores.
    union = a[2] * a[3] + b[2] * b[3] - intersection
    if not math.isfinite(union) or union <= 0:
        raise ValueError("box area is not representable as a finite number")
    return float(intersection / union)


def meets_iou_threshold(iou: float, threshold: float) -> bool:
    """Inclusive ``iou >= threshold`` test, tolerant to ``IOU_EPSILON`` of float error.

    Every threshold decision (matching, diagnostics, dataset QA) must use this
    helper so that the same pair is never judged differently by two components.
    """
    return iou >= threshold - IOU_EPSILON


def _best_assignment(gain: np.ndarray, rows: list[int], columns: list[int]) -> tuple[int, dict[int, int]]:
    """Exact maximum-total-``gain`` matching between ``rows`` and ``columns``.

    ``gain`` holds nonnegative integers (0 = no edge) small enough that float64
    sums are exact, so SciPy's assignment is exactly optimal.  The returned total
    is recomputed with Python integers for exact comparisons.
    """
    if not rows or not columns:
        return 0, {}
    sub = gain[np.ix_(rows, columns)]
    weights = np.zeros((len(rows), len(columns) + len(rows)), dtype=np.float64)
    weights[:, : len(columns)] = sub  # dummy columns let every row stay unmatched
    chosen_rows, chosen_columns = linear_sum_assignment(weights, maximize=True)
    assignment = {
        rows[i]: columns[j]
        for i, j in zip(chosen_rows.tolist(), chosen_columns.tolist())
        if j < len(columns) and sub[i, j] > 0
    }
    return sum(int(gain[r, c]) for r, c in assignment.items()), assignment


def _canonical_assignment(gain: np.ndarray, valid: np.ndarray) -> dict[int, int]:
    """Optimal matching with exact ties resolved in canonical row/column order.

    Rows and columns are indexed in canonical semantic order.  Rows are fixed one
    at a time: each takes the earliest valid column (else stays unmatched) that
    still admits an optimal completion.  Because the choice for a row depends
    only on optimal completions, boxes without overlap paths to it cannot change
    it.  Extra solves occur only when a row has an earlier optimal alternative.
    """
    n, m = valid.shape
    total, assignment = _best_assignment(gain, list(range(n)), list(range(m)))
    fixed_total, used = 0, set()
    for row in range(n):
        current = assignment.get(row)
        for column in np.flatnonzero(valid[row]).tolist():
            if current is not None and column >= current:
                break
            if column in used:
                continue
            rest_columns = [c for c in range(m) if c not in used and c != column]
            rest_total, rest = _best_assignment(gain, list(range(row + 1, n)), rest_columns)
            if fixed_total + int(gain[row, column]) + rest_total == total:
                assignment = {r: c for r, c in assignment.items() if r < row}
                assignment.update(rest)
                assignment[row] = current = column
                break
        if current is not None:
            used.add(current)
            fixed_total += int(gain[row, current])
    return assignment


def quality(tp: int, fp: int, fn: int) -> float:
    """Annotation-set F1, with an empty prediction and empty GT defined as 1."""
    denominator = 2 * tp + fp + fn
    return 2 * tp / denominator if denominator else 1.0


def match_annotations(
    predictions: Sequence[Annotation],
    references: Sequence[Annotation],
    iou_threshold: float = 0.75,
    class_aware: bool = True,
) -> dict[str, Any]:
    """Find a maximum-cardinality, then maximum-total-IoU matching.

    Returns original list indices so callers can inspect unmatched records.
    Annotation IDs, confidence, generation history, and previous matches are not
    read.  Candidate rows/columns are first sorted by ``(label,x,y,w,h)``.  Exact
    duplicates are exchangeable; their original indices have no semantic meaning.

    A pair is valid when ``meets_iou_threshold(IoU, iou_threshold)``.  Its integer
    weight is ``K + round(IoU / IOU_EPSILON)`` with ``K = min(n,m) / IOU_EPSILON
    + 1``: one additional valid match always beats every possible total-IoU gain
    from a lower cardinality.  Integer weights keep the optimum exact.  Among
    optimal matchings, predictions in canonical order take the canonically first
    reference that still allows an optimal completion (see
    ``_canonical_assignment``), so exact ties never depend on unrelated boxes.
    """
    if not _finite_number(iou_threshold) or not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must be a finite number in (0, 1]")
    if type(class_aware) is not bool:
        raise ValueError("class_aware must be a boolean")
    for annotation in [*predictions, *references]:
        if not isinstance(annotation, Mapping) or not isinstance(annotation.get("label"), str):
            raise ValueError("annotations require a string label")
        if not _valid_box(annotation.get("bbox")):
            raise ValueError("annotations require finite positive-area xywh boxes")

    n, m = len(predictions), len(references)
    pred_order = sorted(range(n), key=lambda i: semantic_key(predictions[i]))
    ref_order = sorted(range(m), key=lambda i: semantic_key(references[i]))
    matches: list[dict[str, Any]] = []
    if n and m:
        overlaps = np.zeros((n, m), dtype=np.float64)
        valid = np.zeros((n, m), dtype=np.bool_)
        for row, pi in enumerate(pred_order):
            for column, gi in enumerate(ref_order):
                if class_aware and predictions[pi]["label"] != references[gi]["label"]:
                    continue
                overlap = bbox_iou(predictions[pi]["bbox"], references[gi]["bbox"])
                overlaps[row, column] = overlap
                valid[row, column] = meets_iou_threshold(overlap, iou_threshold)

        bonus = min(n, m) * _IOU_UNITS + 1
        if (n + m) * (bonus + _IOU_UNITS) >= 2**53:
            raise ValueError(f"too many annotations for exact matching (n={n}, m={m})")
        units = np.rint(overlaps * _IOU_UNITS).astype(np.int64)
        gain = np.where(valid, bonus + units, 0).astype(np.int64)
        for row, column in sorted(_canonical_assignment(gain, valid).items()):
            matches.append({
                "prediction_index": pred_order[row],
                "reference_index": ref_order[column],
                "iou": float(overlaps[row, column]),
            })

    matched_pred = {pair["prediction_index"] for pair in matches}
    matched_ref = {pair["reference_index"] for pair in matches}
    tp = len(matches)
    return {
        "matches": matches,
        "unmatched_predictions": [i for i in pred_order if i not in matched_pred],
        "unmatched_references": [i for i in ref_order if i not in matched_ref],
        "tp": tp,
        "fp": n - tp,
        "fn": m - tp,
        "q": quality(tp, n - tp, m - tp),
    }


def discrepancy_diagnostics(
    predictions: Sequence[Annotation],
    references: Sequence[Annotation],
    primary: Mapping[str, Any],
    iou_threshold: float = 0.75,
    diagnostic_min_iou: float = 0.10,
) -> dict[str, Any]:
    """Describe observed FP/FN without inferring injected events or altering Q.

    First match remaining FP/FN at beta without a class condition.  Next classify
    remaining FP as duplicates or unsupported extras.  Each residual record occurs
    in at most one diagnostic, although raw FP/FN counts remain unchanged.
    """
    if not _finite_number(diagnostic_min_iou) or not 0 < diagnostic_min_iou <= iou_threshold:
        raise ValueError("diagnostic_min_iou must lie in (0, iou_threshold]")
    fp_indices = list(primary["unmatched_predictions"])
    fn_indices = list(primary["unmatched_references"])
    residual_predictions = [predictions[i] for i in fp_indices]
    residual_references = [references[i] for i in fn_indices]
    secondary = match_annotations(
        residual_predictions, residual_references, diagnostic_min_iou, class_aware=False
    )
    counts = dict.fromkeys(DIAGNOSTIC_KINDS, 0)

    def content(annotation: Annotation) -> dict[str, Any]:
        return {"label": annotation["label"], "bbox": list(map(float, annotation["bbox"]))}

    pairs = []
    for pair in secondary["matches"]:
        pred = residual_predictions[pair["prediction_index"]]
        ref = residual_references[pair["reference_index"]]
        overlap = pair["iou"]
        same_class = pred["label"] == ref["label"]
        if not same_class and meets_iou_threshold(overlap, iou_threshold):
            kind = "class_discrepancy"
        elif same_class:
            # A same-class residual pair above the primary threshold would form
            # an augmenting edge, contradicting maximum-cardinality matching.
            if meets_iou_threshold(overlap, iou_threshold):
                raise ValueError("primary matching is not maximum-cardinality")
            kind = "localization_discrepancy"
        else:
            kind = "joint_discrepancy"
        counts[kind] += 1
        pairs.append({"kind": kind, "prediction": content(pred), "reference": content(ref), "iou": overlap})

    matched_gt = [references[pair["reference_index"]] for pair in primary["matches"]]
    extra_predictions = []
    for index in secondary["unmatched_predictions"]:
        pred = residual_predictions[index]
        duplicate = any(
            pred["label"] == ref["label"] and meets_iou_threshold(bbox_iou(pred["bbox"], ref["bbox"]), iou_threshold)
            for ref in matched_gt
        )
        kind = "duplicate_prediction" if duplicate else "unsupported_extra_annotation"
        counts[kind] += 1
        extra_predictions.append({"kind": kind, "prediction": content(pred)})
    missing = [content(residual_references[i]) for i in secondary["unmatched_references"]]
    counts["missing_annotation"] = len(missing)
    return {
        "counts": counts,
        "pairs": pairs,
        "extra_predictions": extra_predictions,
        "missing_references": missing,
        "raw_fp": primary["fp"],
        "raw_fn": primary["fn"],
        "note": "Observed diagnostics; not injection-event counts or additional score penalties.",
    }
