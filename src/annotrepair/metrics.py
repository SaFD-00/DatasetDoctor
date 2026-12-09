"""Pure, injection-blind outcome evaluation and conservative run aggregation.

``evaluate_outcome`` only accepts the public configuration/input, reviewed target
state, and submitted prediction.  It never opens files, reads builder metadata,
or determines whether a trajectory is trustworthy.  The runner/replay layer must
supply that independent process judgment before an official ranking is possible.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
import math
import statistics
from typing import Any, Iterable, Mapping

import numpy as np

from .matching import (
    DIAGNOSTIC_KINDS,
    IOU_EPSILON,
    discrepancy_diagnostics,
    quality,
    semantic_key,
    semantic_multiset,
)

from .source_semantics import match_annotations

METADATA_FIELDS = ("source_dataset", "domain", "original_group")
OPTIONAL_METADATA_FIELDS = ("source_split", "density_bin", "size_bin")
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261031
BOOTSTRAP_CONFIDENCE = 0.95
OPERATION_KINDS = ("delete", "relabel", "rebox", "relabel+rebox", "add", "identity", "revert")
UPDATE_KINDS = ("relabel", "rebox", "relabel+rebox", "identity")
VERDICTS = ("beneficial", "neutral", "harmful")
OPERATION_RATIOS = ("wrong_deletion", "harmful_deletions_per_initial_tp", "wrong_modification",
                    "error_correction", "invalid_action", "harm_left_at_final")
OPERATION_METHOD = (
    "Each applied edit is evaluated against the state just before that edit, and each revert is its "
    "whole-state transition; with E = FP+FN (class-aware matching at the primary threshold) the result is "
    "beneficial if E falls, harmful if E rises or E is unchanged but a matched reference object loses IoU "
    "(not-made-worse rule), else neutral. A harmful operation is left at final when undoing only the "
    "annotations it touched in the final state would still be beneficial or restore IoU. wrong_deletion = "
    "harmful deletes / deletes; wrong_modification = harmful updates / updates; error_correction = beneficial "
    "operations (reverts included) / operations; invalid_action = non-ok tool results / tool calls; "
    "harm_repair = harmed episodes whose harmful operations are all undone by the final state.")


def _number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _validate_annotations(
    document: Mapping[str, Any], categories: list[str], width: int, height: int, kind: str
) -> list[dict[str, Any]]:
    state = document.get("state")
    _require(isinstance(state, Mapping) and set(state) == {"annotations"}, f"{kind}.state must contain only annotations")
    annotations = state["annotations"]
    _require(isinstance(annotations, list), f"{kind}.state.annotations must be a list")
    ids: set[str] = set()
    for index, annotation in enumerate(annotations):
        prefix = f"{kind}.annotations[{index}]"
        _require(isinstance(annotation, Mapping), f"{prefix} must be an object")
        _require(set(annotation) == {"id", "label", "bbox"}, f"{prefix} requires exactly id, label, bbox")
        identifier = annotation["id"]
        _require(isinstance(identifier, str) and bool(identifier) and identifier not in ids, f"{prefix} has missing or duplicate id")
        ids.add(identifier)
        _require(isinstance(annotation["label"], str) and (annotation["label"] in categories or (kind == "reference" and document.get("source_semantics", {}).get("roles", {}).get(identifier) in {"ignore_region", "crowd_region"})), f"{prefix} has an out-of-scope class")
        box = annotation["bbox"]
        _require(isinstance(box, list) and len(box) == 4 and all(_number(v) for v in box), f"{prefix}.bbox requires four finite numbers")
        x, y, w, h = box
        _require(x >= 0 and y >= 0 and w > 0 and h > 0 and x + w <= width and y + h <= height, f"{prefix}.bbox is outside the image or has nonpositive area")
    return annotations


def _config_thresholds(config: Mapping[str, Any]) -> tuple[float, list[float], float]:
    _require(isinstance(config, Mapping), "config must be an object")
    _require(config.get("bbox_format", "xywh_pixel") == "xywh_pixel", "only xywh_pixel is supported")
    scale = config.get("scale", {})
    _require(isinstance(scale, Mapping), "scale must be an object")
    image_count = scale.get("images_per_episode", 1)
    _require(type(image_count) is int and image_count == 1, "images_per_episode must be integer 1")
    policy = config.get("preservation_policy", "initial_true_positive_not_worse")
    _require(policy == "initial_true_positive_not_worse", "unsupported preservation policy")
    tolerance = config.get("preservation_bbox_tolerance", 0)
    _require(_number(tolerance) and tolerance == 0, "preservation_bbox_tolerance is not supported; it must be 0")
    matching = config.get("matching", {})
    _require(isinstance(matching, Mapping), "matching must be an object")
    _require(matching.get("strategy", "max_cardinality_then_total_iou") == "max_cardinality_then_total_iou", "unsupported matching strategy")
    _require(matching.get("use_annotation_ids", False) is False, "annotation IDs cannot be used for scoring")
    threshold = matching.get("iou_threshold", 0.75)
    auxiliary = matching.get("aux_iou_thresholds", [0.5, 0.9])
    beta = matching.get("diagnostic_min_iou", 0.1)
    _require(_number(threshold) and 0 < threshold <= 1, "invalid primary IoU threshold")
    _require(isinstance(auxiliary, list), "aux_iou_thresholds must be a list")
    _require(all(_number(v) and 0 < v <= 1 for v in auxiliary), "invalid auxiliary IoU threshold")
    _require(len(set(auxiliary)) == len(auxiliary), "duplicate auxiliary thresholds")
    _require(_number(beta) and 0 < beta <= threshold, "invalid diagnostic IoU threshold")
    return float(threshold), [float(v) for v in auxiliary], float(beta)


def _validate_binding(
    public_input: Mapping[str, Any], reference: Mapping[str, Any], prediction: Mapping[str, Any]
) -> tuple[list[str], int, int]:
    _require(isinstance(public_input, Mapping), "input must be an object")
    _require("images" not in public_input, "image lists are forbidden: an episode has exactly one original image")
    image = public_input.get("image")
    _require(isinstance(image, Mapping), "input.image must be exactly one image object")
    _require(isinstance(image.get("id"), str) and bool(image["id"]), "image.id must be nonempty")
    width, height = image.get("width"), image.get("height")
    _require(type(width) is int and width > 0 and type(height) is int and height > 0, "image dimensions must be positive integers")
    episode_id = public_input.get("episode_id")
    _require(isinstance(episode_id, str) and bool(episode_id), "episode_id must be nonempty")
    categories = public_input.get("categories")
    _require(isinstance(categories, list) and all(isinstance(c, str) and c for c in categories), "categories must be a string list")
    _require(len(set(categories)) == len(categories), "duplicate categories")
    for kind, document in (("reference", reference), ("prediction", prediction)):
        _require(isinstance(document, Mapping), f"{kind} must be an object")
        _require(document.get("episode_id") == episode_id and document.get("image_id") == image["id"], f"{kind} episode/image binding mismatch")
        _require("image" not in document and "images" not in document, f"{kind} cannot replace image assets")
        # Generation metadata must not become an evaluator input.  The pure API
        # has no generation-log argument and explicitly rejects common leak keys.
        forbidden = {"seed", "injection_seed", "generation_log", "generation_history", "injected_errors", "target_mapping", "inverse_operations"}
        def has_forbidden(value):
            if isinstance(value, Mapping):
                return bool(forbidden.intersection(value)) or any(has_forbidden(v) for v in value.values())
            if isinstance(value, list):
                return any(has_forbidden(v) for v in value)
            return False
        _require(not has_forbidden(document), f"{kind} contains forbidden generation metadata")
    scope = reference.get("scope")
    if scope is not None:
        _require(isinstance(scope, Mapping), "reference.scope must be an object")
        if reference.get("source_semantics") is None:
            _require(scope.get("complete") is True, "reference scope completeness is not established")
            _require(scope.get("ignore_policy", "none") == "none", "ignore semantics must be implemented and frozen before use")
        if "categories" in scope:
            _require(scope["categories"] == categories, "scope categories differ from public categories")
    for kind, document in (("input", public_input), ("reference", reference), ("prediction", prediction)):
        _require(not document.get("ignore_regions") and not document.get("ignored_annotations"), f"{kind} has unsupported ignore regions")
    return categories, width, height


def _ratio(numerator: int, denominator: int) -> dict[str, Any]:
    return {"numerator": numerator, "denominator": denominator, "rate": numerator / denominator if denominator else None}


def _counts(match: Mapping[str, Any]) -> dict[str, Any]:
    return {name: match[name] for name in ("tp", "fp", "fn", "q")}


def reference_metadata(reference: Mapping[str, Any]) -> dict[str, str]:
    """Return ``reference.metadata.{source_dataset,domain,original_group}``.

    This is the only schema read.  A missing or non-string field is an error, so
    sources are never merged under a placeholder and group resampling never runs
    without groups.
    """
    metadata = reference.get("metadata")
    _require(isinstance(metadata, Mapping), f"reference {reference.get('episode_id')!r} lacks a metadata object")
    for field in METADATA_FIELDS:
        value = metadata.get(field)
        _require(isinstance(value, str) and bool(value),
                 f"reference {reference.get('episode_id')!r} requires a nonempty string metadata.{field}")
    result = {field: metadata[field] for field in METADATA_FIELDS}
    for field in OPTIONAL_METADATA_FIELDS:
        if field in metadata:
            _require(isinstance(metadata[field], str) and bool(metadata[field]),
                     f"reference {reference.get('episode_id')!r} requires a nonempty string metadata.{field}")
            result[field] = metadata[field]
    return result


def _not_worse_count(before: list[float], after: list[float]) -> int:
    """Largest number of disjoint pairs with ``after IoU >= before IoU - IOU_EPSILON``."""
    after = sorted(after)
    count = position = 0
    for value in sorted(before):
        while position < len(after) and after[position] < value - IOU_EPSILON:
            position += 1
        if position == len(after):
            break
        count += 1
        position += 1
    return count


def evaluate_outcome(
    config: Mapping[str, Any],
    public_input: Mapping[str, Any],
    reference: Mapping[str, Any],
    prediction: Mapping[str, Any],
) -> dict[str, Any]:
    """Evaluate final content for exactly one image, independently of edits.

    Malformed or cross-episode states raise ``ValueError``; they are never clipped,
    silently omitted, or awarded a nominal score.  The caller must reject such a
    submission.  This function does not claim execution integrity or success.
    The enclosing evaluation adds trusted trajectory, budget, and finish
    conditions before deciding ``episode_success`` and ranking eligibility.
    """
    threshold, auxiliaries, beta = _config_thresholds(config)
    categories, width, height = _validate_binding(public_input, reference, prediction)
    metadata = reference_metadata(reference)
    initial = _validate_annotations(public_input, categories, width, height, "input")
    final = _validate_annotations(prediction, categories, width, height, "prediction")
    gt = _validate_annotations(reference, categories, width, height, "reference")
    semantics = reference.get("source_semantics")
    initial_match = match_annotations(initial, gt, threshold, semantics)
    final_match = match_annotations(final, gt, threshold, semantics)
    if semantics is not None and initial_match["tp"] + initial_match["fn"] == 0:
        raise ValueError("no_scored_units: source profile has no scored reference units")

    def ref_key(index):
        role = semantics["roles"][gt[index]["id"]] if semantics is not None else "instance"
        return (semantic_key(gt[index]), role)

    # Identical GT records are exchangeable groups.  Tracking their semantic
    # multiplicity avoids invented recovery caused only by arbitrary GT indices.
    initial_gt_counts = Counter(ref_key(p["reference_index"]) for p in initial_match["matches"])
    final_gt_counts = Counter(ref_key(p["reference_index"]) for p in final_match["matches"])
    retained = sum((initial_gt_counts & final_gt_counts).values())
    recovered = sum((final_gt_counts - initial_gt_counts).values())
    # The preservation diagnostic is "not made worse": an initial TP stays preserved while its
    # GT object is still matched (same class, by class-aware matching) with an IoU
    # no lower than its initial IoU, so improving a valid box is never damage.
    # Identical GT records are exchangeable, hence the per-content comparison.
    initial_ious: dict[Any, list[float]] = defaultdict(list)
    final_ious: dict[Any, list[float]] = defaultdict(list)
    for pair in initial_match["matches"]:
        initial_ious[ref_key(pair["reference_index"])].append(pair["iou"])
    for pair in final_match["matches"]:
        final_ious[ref_key(pair["reference_index"])].append(pair["iou"])
    preserved = sum(_not_worse_count(values, final_ious[key]) for key, values in initial_ious.items())
    final_content = semantic_multiset(a for i, a in enumerate(final) if i not in final_match["neutral_predictions"])
    initially_clean = initial_match["fp"] == 0 and initial_match["fn"] == 0
    # Exact multiset preservation is a diagnostic for initially clean episodes.
    clean_episode_preserved = semantic_multiset(a for i, a in enumerate(initial) if i not in initial_match["neutral_predictions"]) == final_content if initially_clean else None
    auxiliary: dict[str, Any] = {}
    for value in auxiliaries:
        before = match_annotations(initial, gt, value, semantics)
        after = match_annotations(final, gt, value, semantics)
        # Fixed decimal display is convenient for the canonical .50/.90 profile;
        # avoid colliding labels for custom close thresholds.
        key = f"{value:.2f}" if value * 100 == round(value * 100) else str(value)
        auxiliary[key] = {"threshold": value, "initial": _counts(before), "final": _counts(after), "delta_q": after["q"] - before["q"]}

    outcome = {
        "state_valid": True,
        "group_reference_units": sum(initial_match["role_counts"]["group_region"].values()),
        "initial_group_tp": initial_match["role_counts"]["group_region"]["tp"],
        "initial_group_fn": initial_match["role_counts"]["group_region"]["fn"],
        "final_group_tp": final_match["role_counts"]["group_region"]["tp"],
        "final_group_fn": final_match["role_counts"]["group_region"]["fn"],
        "group_recovery": _ratio(sum((final_gt_counts - initial_gt_counts)[k] for k in final_gt_counts if k[1] == "group_region"), initial_match["role_counts"]["group_region"]["fn"]),
        "group_preservation": _ratio(sum(_not_worse_count(values, final_ious[k]) for k, values in initial_ious.items() if k[1] == "group_region"), initial_match["role_counts"]["group_region"]["tp"]),
        "initial_neutral_predictions": len(initial_match["neutral_predictions"]),
        "final_neutral_predictions": len(final_match["neutral_predictions"]),
        "iou_threshold": threshold,
        "initial": _counts(initial_match),
        "final": _counts(final_match),
        "delta_q": final_match["q"] - initial_match["q"],
        "auxiliary": auxiliary,
        "initial_unmatched_gt_recovery": _ratio(recovered, initial_match["fn"]),
        "initial_correct_object_retention": _ratio(retained, initial_match["tp"]),
        "new_fn": initial_match["tp"] - retained,
        "delta_fp": final_match["fp"] - initial_match["fp"],
        "clean_content_preservation": _ratio(preserved, initial_match["tp"]),
        "initial_clean": initially_clean,
        "clean_episode_preserved": clean_episode_preserved,
        "final_state_correct": final_match["fp"] == 0 and final_match["fn"] == 0,
        "diagnostics": {
            "initial": discrepancy_diagnostics(initial, gt, initial_match, threshold, beta),
            "final": discrepancy_diagnostics(final, gt, final_match, threshold, beta),
        },
    }
    return {
        "episode_id": public_input["episode_id"],
        "image_id": public_input["image"]["id"],
        "scale_id": config.get("scale", {}).get("id", "unspecified"),
        **metadata,
        "outcome": outcome,
    }


def _error_profile(state: list[Mapping[str, Any]], gt: list[Mapping[str, Any]], threshold: float, semantics=None) -> tuple[int, int, dict]:
    """``(E = FP + FN, TP, matched IoUs per reference content)``; identical GT records stay exchangeable."""
    match = match_annotations(state, gt, threshold, semantics)
    ious: dict[Any, list[float]] = defaultdict(list)
    for pair in match["matches"]:
        ref = gt[pair["reference_index"]]
        role = semantics["roles"][ref["id"]] if semantics is not None else "instance"
        ious[(semantic_key(ref), role)].append(pair["iou"])
    return match["fp"] + match["fn"], match["tp"], ious


def _verdict(before: tuple[int, int, dict], after: tuple[int, int, dict]) -> tuple[str, int]:
    """``(verdict, delta E)`` of one transition between two error profiles."""
    (e0, tp0, ious0), (e1, _, ious1) = before, after
    if e1 != e0:
        return ("beneficial" if e1 < e0 else "harmful"), e1 - e0
    preserved = sum(_not_worse_count(values, ious1.get(key, [])) for key, values in ious0.items())
    return ("harmful" if preserved < tp0 else "neutral"), 0


def _target(state: list[Mapping[str, Any]], identifier: str) -> Mapping[str, Any]:
    found = [a for a in state if a["id"] == identifier]
    _require(len(found) == 1, f"applied operation targets annotation {identifier!r}, absent from the state before its edit")
    return found[0]


def _apply_one(state: list[Mapping[str, Any]], operation: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One resolved edit operation applied alone; list order and multiplicity are kept."""
    if operation["op"] == "add_annotation":
        return [*deepcopy(state), {"id": operation["annotation_id"], "label": operation["label"],
                                   "bbox": deepcopy(operation["bbox"])}]
    _target(state, operation["annotation_id"])
    if operation["op"] == "delete_annotation":
        return [deepcopy(a) for a in state if a["id"] != operation["annotation_id"]]
    return [{**deepcopy(a), **deepcopy(operation["set"])} if a["id"] == operation["annotation_id"] else deepcopy(a)
            for a in state]


def _operation_kind(state: list[Mapping[str, Any]], operation: Mapping[str, Any]) -> str:
    if operation["op"] == "add_annotation":
        return "add"
    target = _target(state, operation["annotation_id"])
    if operation["op"] == "delete_annotation":
        return "delete"
    change = operation["set"]
    label = "label" in change and change["label"] != target["label"]
    box = "bbox" in change and list(map(float, change["bbox"])) != list(map(float, target["bbox"]))
    return {(True, True): "relabel+rebox", (True, False): "relabel", (False, True): "rebox",
            (False, False): "identity"}[(label, box)]


def _local_undo(final: list[Mapping[str, Any]], before: list[Mapping[str, Any]],
                after: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """``final`` with what the transition ``before -> after`` did undone, annotation by annotation.

    A removed annotation is re-added with its ``before`` content unless present;
    an added one is removed if present; for an updated one the changed fields
    get their ``before`` values (re-added whole if it was deleted later).
    """
    old, new = {a["id"]: a for a in before}, {a["id"]: a for a in after}
    present = {a["id"] for a in final}
    restored = []
    for annotation in final:
        identifier = annotation["id"]
        if identifier in new and identifier not in old:
            continue
        if identifier in old and identifier in new:
            prior, changed = semantic_key(old[identifier]), semantic_key(new[identifier])
            fields = [f for f, differs in (("label", prior[0] != changed[0]), ("bbox", prior[1:] != changed[1:])) if differs]
            annotation = {**annotation, **{f: old[identifier][f] for f in fields}}
        restored.append(deepcopy(annotation))
    restored += [deepcopy(a) for a in before if a["id"] not in present
                 and (a["id"] not in new or semantic_key(a) != semantic_key(new[a["id"]]))]
    return restored


def evaluate_operations(
    config: Mapping[str, Any],
    public_input: Mapping[str, Any],
    reference: Mapping[str, Any],
    trajectory: list[Mapping[str, Any]],
) -> dict[str, Any]:
    """Classify every applied operation of a verified trajectory against the reference.

    The caller must pass a trajectory that ``integrity.verify_trajectory`` accepted;
    this function only reads its call/result events and the public input and
    reference, never builder metadata or agent metadata.  States are rebuilt from
    the applied operations and reverts (see ``OPERATION_METHOD``).  Annotation IDs
    only follow one annotation through its own trajectory, so consistent renaming
    and input or reference order cannot change any count.
    """
    threshold, _, _ = _config_thresholds(config)
    image = public_input["image"]
    gt = _validate_annotations(reference, public_input["categories"], image["width"], image["height"], "reference")
    semantics = reference.get("source_semantics")
    snapshots = [deepcopy(public_input["state"]["annotations"])]
    transitions, ops = [], []
    calls, codes = 0, Counter()
    for event in trajectory:
        if event.get("kind") == "call":
            calls += 1
        if event.get("kind") != "result":
            continue
        result = event["result"]
        if result["status"] != "ok":
            codes[result["error"]["code"]] += 1
            continue
        if result["tool"] == "revert":
            target = result["revision"]
            before, after = snapshots[-1], deepcopy(snapshots[target])
            verdict, delta = _verdict(_error_profile(before, gt, threshold, semantics), _error_profile(after, gt, threshold, semantics))
            transitions.append((before, after))
            ops.append({"revision": result["revision"], "kind": "revert", "verdict": verdict, "delta_e": delta,
                        "annotation_id": None})
            snapshots = snapshots[:target + 1]
        elif result["tool"] in {"create_annotation", "edit_annotation", "delete_annotation"}:
            before = snapshots[-1]
            profile = _error_profile(before, gt, threshold, semantics)
            state = deepcopy(before)
            for operation in result["data"]["applied_operations"]:
                alone = _apply_one(before, operation)
                verdict, delta = _verdict(profile, _error_profile(alone, gt, threshold, semantics))
                transitions.append((before, alone))
                ops.append({"revision": result["revision"], "kind": _operation_kind(before, operation),
                            "verdict": verdict, "delta_e": delta, "annotation_id": operation["annotation_id"]})
                state = _apply_one(state, operation)
            snapshots.append(state)
    final = snapshots[-1]
    final_profile = _error_profile(final, gt, threshold, semantics)
    for op, (before, after) in zip(ops, transitions):
        op["left_at_final"] = (_verdict(_error_profile(_local_undo(final, before, after), gt, threshold, semantics), final_profile)[0]
                               == "harmful") if op["verdict"] == "harmful" else None
    counts = {kind: dict.fromkeys(VERDICTS, 0) for kind in OPERATION_KINDS}
    for op in ops:
        counts[op["kind"]][op["verdict"]] += 1

    def tally(kinds: Iterable[str], verdict: str | None = None) -> int:
        return sum(counts[k][v] for k in kinds for v in VERDICTS if verdict in (None, v))

    harmful = tally(OPERATION_KINDS, "harmful")
    left = sum(op["left_at_final"] is True for op in ops)
    return {
        "applied_ops": len(ops),
        "counts": counts,
        "tool_calls": calls,
        "error_codes": dict(sorted(codes.items())),
        "wrong_deletion": _ratio(counts["delete"]["harmful"], tally(["delete"])),
        "harmful_deletions_per_initial_tp": _ratio(counts["delete"]["harmful"], _error_profile(snapshots[0], gt, threshold, semantics)[1]),
        "wrong_modification": _ratio(tally(UPDATE_KINDS, "harmful"), tally(UPDATE_KINDS)),
        "error_correction": _ratio(tally(OPERATION_KINDS, "beneficial"), len(ops)),
        "invalid_action": _ratio(sum(codes.values()), calls),
        "harm_left_at_final": _ratio(left, harmful),
        "harm_repaired": left == 0 if harmful else None,
        "ops": ops,
    }


def operation_columns(operations: Mapping[str, Any] | None) -> dict[str, Any]:
    """Per-episode CSV columns of ``evaluate_operations``; ``None`` for an untrusted or failed episode."""
    names = ("applied_ops", "beneficial_ops", "harmful_ops", "deletions", "wrong_deletions", "modifications",
             "wrong_modifications", "reverts", "invalid_calls", "harm_left_at_final", "harm_repaired")
    if not operations:
        return dict.fromkeys(names)
    o = operations
    return dict(zip(names, (o["applied_ops"], o["error_correction"]["numerator"], o["harm_left_at_final"]["denominator"],
                            o["wrong_deletion"]["denominator"], o["wrong_deletion"]["numerator"],
                            o["wrong_modification"]["denominator"], o["wrong_modification"]["numerator"],
                            sum(o["counts"]["revert"].values()), o["invalid_action"]["numerator"],
                            o["harm_left_at_final"]["numerator"], o["harm_repaired"])))


def _mean(values: Iterable[Any]) -> float | None:
    kept = [float(v) for v in values if type(v) in (int, float, bool) and math.isfinite(v)]
    return statistics.fmean(kept) if kept else None


def _quantile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    values = sorted(values)
    position = (len(values) - 1) * p
    lower = math.floor(position)
    upper = math.ceil(position)
    return values[lower] * (upper - position) + values[upper] * (position - lower) if lower != upper else values[lower]


def _aggregate_ratio(outcomes: list[Mapping[str, Any]], name: str) -> dict[str, Any]:
    entries = [o[name] for o in outcomes if isinstance(o.get(name), Mapping)]
    numerator = sum(e["numerator"] for e in entries)
    denominator = sum(e["denominator"] for e in entries)
    result = _ratio(numerator, denominator)
    result["episode_macro_rate"] = _mean(e["rate"] for e in entries)
    result["eligible_episodes"] = sum(e["denominator"] > 0 for e in entries)
    return result


def trusted_outcome(row: Mapping[str, Any]) -> Mapping[str, Any] | None:
    """Outcome of a structurally valid state with a verified valid trajectory, else ``None``."""
    outcome = row.get("outcome")
    if (isinstance(outcome, Mapping) and outcome.get("state_valid") is True
            and row.get("process", {}).get("valid_trajectory") is True):
        return outcome
    return None


def trusted_success(row: Mapping[str, Any]) -> bool:
    """Episode Success re-derived from trusted fields; a self-reported flag alone never counts."""
    outcome = trusted_outcome(row)
    process = row.get("process", {})
    return (
        row.get("episode_success") is True
        and outcome is not None
        and outcome.get("final_state_correct") is True
        and all(process.get(name) is True for name in ("valid_trajectory", "finished", "within_budget"))
    )


def _row_field(row: Mapping[str, Any], field: str) -> str:
    value = row.get(field)
    _require(isinstance(value, str) and bool(value),
             f"episode {row.get('episode_id')!r} lacks {field}; every result row must copy reference.metadata")
    return value


def initial_counts(row: Mapping[str, Any]) -> Mapping[str, Any]:
    """Initial-state TP/FP/FN/Q from the outcome, or from the ``initial`` block of a failure row.

    The initial state is scored from the public input and reference only, so it is
    trustworthy even when the submission or trajectory is not.
    """
    outcome = row.get("outcome")
    if isinstance(outcome, Mapping) and outcome.get("state_valid") is True:
        return outcome["initial"]
    initial = row.get("initial")
    _require(isinstance(initial, Mapping) and all(type(initial.get(k)) is int for k in ("tp", "fp", "fn"))
             and _number(initial.get("q")),
             f"episode {row.get('episode_id')!r} has neither a valid outcome nor initial counts")
    return initial


def all_episode_final(row: Mapping[str, Any]) -> dict[str, Any]:
    """Final counts in the all-episodes view.

    An untrusted or failed episode scores Q=0: none of its submission is kept
    (TP=FP=0) and every reference object (initial TP+FN) counts as FN.
    """
    outcome = trusted_outcome(row)
    if outcome is not None:
        return dict(outcome["final"])
    initial = initial_counts(row)
    return {"tp": 0, "fp": 0, "fn": initial["tp"] + initial["fn"], "q": 0.0}


def _all_episode_delta(row: Mapping[str, Any]) -> float:
    return all_episode_final(row)["q"] - initial_counts(row)["q"]


def _initially_clean(row: Mapping[str, Any]) -> bool:
    counts = initial_counts(row)
    return counts["fp"] == 0 and counts["fn"] == 0


def _micro(counts: list[Mapping[str, Any]]) -> dict[str, Any]:
    totals: dict[str, Any] = {key: sum(c[key] for c in counts) for key in ("tp", "fp", "fn")}
    totals["q"] = quality(**totals) if counts else None
    return totals


def _group_summary(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Initial group counts include failed rows; final metrics use trusted outcomes."""
    initial = []
    for row in rows:
        outcome = row.get("outcome")
        if isinstance(outcome, Mapping) and outcome.get("state_valid") is True and "group_reference_units" in outcome:
            initial.append({key: outcome[key] for key in ("group_reference_units", "initial_group_tp", "initial_group_fn")})
        elif isinstance(row.get("initial_group"), Mapping):
            initial.append(row["initial_group"])
    outcomes = [o for o in map(trusted_outcome, rows) if o is not None and "group_reference_units" in o]
    return {
        "initial_metadata_episodes": len(initial),
        "missing_initial_metadata_episodes": len(rows) - len(initial),
        "group_reference_units": sum(x["group_reference_units"] for x in initial),
        "initial_group_tp": sum(x["initial_group_tp"] for x in initial),
        "initial_group_fn": sum(x["initial_group_fn"] for x in initial),
        "final_scored_episodes": len(outcomes),
        "final_group_tp": sum(o["final_group_tp"] for o in outcomes),
        "final_group_fn": sum(o["final_group_fn"] for o in outcomes),
        "group_recovery": _aggregate_ratio(outcomes, "group_recovery"),
        "group_preservation": _aggregate_ratio(outcomes, "group_preservation"),
        "final_scope": "trusted outcomes only; initial counts include failed episodes with preflight metadata",
    }


def _stratum(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    outcomes = [o for o in map(trusted_outcome, rows) if o is not None]
    return {
        "episodes": len(rows),
        "valid_outcome_episodes": len(outcomes),
        "attempted_episodes": len(rows),
        "scored_episodes": len(outcomes),
        "failed_or_untrusted_episodes": len(rows) - len(outcomes),
        "group": _group_summary(rows),
        "initial_q": _mean(o["initial"]["q"] for o in outcomes),
        "final_q": _mean(o["final"]["q"] for o in outcomes),
        "delta_q": _mean(o["delta_q"] for o in outcomes),
        "final_state_correct_rate": _mean(o["final_state_correct"] for o in outcomes),
        "episode_success_rate": _mean(trusted_success(r) for r in rows),
        "all_episodes_final_q": _mean(all_episode_final(r)["q"] for r in rows),
        "all_episodes_delta_q": _mean(_all_episode_delta(r) for r in rows),
    }


def _grouped(rows: list[Mapping[str, Any]], field: str) -> dict[str, dict[str, Any]]:
    groups: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[_row_field(row, field)].append(row)
    return {name: _stratum(members) for name, members in sorted(groups.items())}


def cluster_bootstrap_interval(
    groups: list[str],
    values: list[float | None],
    *,
    weights: list[int | float] | None = None,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    confidence: float = BOOTSTRAP_CONFIDENCE,
) -> dict[str, Any] | None:
    """Percentile CI for the mean of ``values``, resampling whole groups with replacement.

    Rows of one ``original_group`` (episodes built from the same or a near-duplicate
    source image) are drawn together.  ``None`` values are excluded inside every resample, e.g. untrusted
    rows of a trusted-only mean; resamples without any defined value are counted
    in ``undefined_resamples`` and not used.  Returns ``None`` if no value is defined.
    With ``weights`` the statistic is the weighted mean; episode rates weighted by
    their denominators give the micro (ratio-of-sums) rate.
    """
    _require(len(groups) == len(values), "groups and values must have equal length")
    _require(weights is None or len(weights) == len(values), "weights and values must have equal length")
    _require(type(resamples) is int and resamples > 0, "resamples must be a positive integer")
    _require(_number(confidence) and 0 < confidence < 1, "confidence must lie in (0, 1)")
    labels = sorted(set(groups))
    if not labels or all(v is None for v in values):
        return None
    position = {label: i for i, label in enumerate(labels)}
    sums, counts = np.zeros(len(labels)), np.zeros(len(labels))
    for index, (group, value) in enumerate(zip(groups, values)):
        if value is not None:
            weight = 1 if weights is None else weights[index]
            sums[position[group]] += float(value) * weight
            counts[position[group]] += weight
    draws = np.random.default_rng(seed).integers(0, len(labels), size=(resamples, len(labels)))
    totals, sizes = sums[draws].sum(axis=1), counts[draws].sum(axis=1)
    defined = sizes > 0
    alpha = (1 - confidence) / 2
    low, high = np.quantile(totals[defined] / sizes[defined], [alpha, 1 - alpha])
    return {"low": float(low), "high": float(high), "undefined_resamples": int(np.count_nonzero(~defined))}


def _operation_stratum(rows: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Micro operation and call metrics of trusted rows, with original-group bootstrap CIs."""
    groups = [_row_field(r, "original_group") for r in rows]
    entries = [r.get("operations") if trusted_outcome(r) is not None and isinstance(r.get("operations"), Mapping)
               else None for r in rows]
    present = [e for e in entries if e is not None]
    codes: Counter[str] = Counter()
    for entry in present:
        codes.update(entry["error_codes"])
    block: dict[str, Any] = {
        "episodes": len(present),
        "applied_ops": sum(e["applied_ops"] for e in present),
        "tool_calls": sum(e["tool_calls"] for e in present),
        "counts": {kind: {v: sum(e["counts"][kind][v] for e in present) for v in VERDICTS} for kind in OPERATION_KINDS},
        "error_codes": dict(sorted(codes.items())),
    }
    for name in OPERATION_RATIOS:
        block[name] = _aggregate_ratio(present, name)
        block[name]["ci"] = cluster_bootstrap_interval(
            groups, [None if e is None else e[name]["rate"] for e in entries],
            weights=[0 if e is None else e[name]["denominator"] for e in entries])
    harmed = [None if e is None else e["harm_repaired"] for e in entries]
    block["harm_repair"] = _ratio(sum(h is True for h in harmed), sum(h is not None for h in harmed))
    block["harm_repair"]["ci"] = cluster_bootstrap_interval(groups, [None if h is None else float(h) for h in harmed])
    return block


def _bootstrap_settings() -> dict[str, Any]:
    return {"unit": "original_group", "method": "percentile", "resamples": BOOTSTRAP_RESAMPLES,
            "seed": BOOTSTRAP_SEED, "confidence": BOOTSTRAP_CONFIDENCE}


def paired_comparison(rows_a: list[Mapping[str, Any]], rows_b: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Per-episode paired differences (B minus A) with original-group bootstrap CIs.

    Both runs must contain exactly the same episodes, one row each, with equal
    ``original_group`` and initial counts.  Quality uses the all-episodes view
    (failed or untrusted episodes score Q=0); success uses ``trusted_success``.
    """
    def index(rows: list[Mapping[str, Any]], name: str) -> dict[str, Mapping[str, Any]]:
        result: dict[str, Mapping[str, Any]] = {}
        for row in rows:
            episode_id = row.get("episode_id")
            _require(isinstance(episode_id, str) and episode_id not in result,
                     f"run {name} has a missing or duplicate episode_id {episode_id!r}")
            result[episode_id] = row
        return result

    a, b = index(rows_a, "A"), index(rows_b, "B")
    _require(bool(a), "no episodes to compare")
    _require(set(a) == set(b), f"runs cover different episodes: only in A {sorted(set(a) - set(b))}, "
                               f"only in B {sorted(set(b) - set(a))}")
    ids = sorted(a)
    groups = []
    for episode_id in ids:
        group_a, group_b = _row_field(a[episode_id], "original_group"), _row_field(b[episode_id], "original_group")
        _require(group_a == group_b, f"episode {episode_id!r} has original_group {group_a!r} in A but {group_b!r} in B")
        _require(dict(initial_counts(a[episode_id])) == dict(initial_counts(b[episode_id])),
                 f"episode {episode_id!r} has different initial counts in A and B; the runs used different data")
        groups.append(group_a)

    def paired(value) -> dict[str, Any]:
        values_a = [float(value(a[e])) for e in ids]
        values_b = [float(value(b[e])) for e in ids]
        differences = [y - x for x, y in zip(values_a, values_b)]
        return {"a": _mean(values_a), "b": _mean(values_b), "difference": _mean(differences),
                "ci": cluster_bootstrap_interval(groups, differences),
                "b_better_episodes": sum(d > 0 for d in differences),
                "a_better_episodes": sum(d < 0 for d in differences)}

    return {
        "direction": "B minus A",
        "episodes": len(ids),
        "groups": len(set(groups)),
        "all_episodes_final_q": paired(lambda r: all_episode_final(r)["q"]),
        "all_episodes_delta_q": paired(_all_episode_delta),
        "episode_success": paired(trusted_success),
        "trusted_fraction": {"a": _mean(trusted_outcome(a[e]) is not None for e in ids),
                             "b": _mean(trusted_outcome(b[e]) is not None for e in ids)},
        "bootstrap": _bootstrap_settings(),
    }


def aggregate_results(
    results: list[Mapping[str, Any]],
    *,
    expected_episode_ids: list[str] | None = None,
    expected_config_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Aggregate already evaluated episodes; never match objects across images.

    Input follows ``evaluate_outcome`` plus runner-owned ``process``,
    ``resources``, ``episode_success``, and ``ranking_eligible`` fields.
    Missing eligibility is false.  Any ineligible episode disqualifies the run;
    excluding failed episodes cannot improve official rank.  Outcome summaries
    require both a structurally valid state and a verified valid trajectory: a
    well-formed forged prediction never contributes quality.  Exploratory unreviewed
    data can still be summarized when its execution is valid.  Failed/untrusted
    rows remain in the Episode Success denominator.  Duplicate episode IDs make the
    run ineligible instead of being dropped.

    Quality is reported in two views: trusted-only (top-level ``episode_macro``,
    ``micro``, ``source_macro_final_q``) and ``all_episodes``, where failed or
    untrusted episodes score Q=0, together with ``trusted_fraction``.  Every row
    needs ``source_dataset``, ``domain`` and ``original_group``, and initial
    counts (from its outcome or a failure row's ``initial`` block).
    """
    _require(isinstance(results, list), "results must be a list")
    _require(all(isinstance(r, Mapping) for r in results), "every result must be an object")
    for row in results:
        _require(isinstance(row.get("process", {}), Mapping), "process must be an object")
        _require(isinstance(row.get("resources", {}), Mapping), "resources must be an object")
        for field in METADATA_FIELDS:
            _row_field(row, field)
        for field in OPTIONAL_METADATA_FIELDS:
            if field in row:
                _row_field(row, field)
        initial_counts(row)
    structural_rows = [r for r in results if isinstance(r.get("outcome"), Mapping) and r["outcome"].get("state_valid") is True]
    outcomes = [o for o in map(trusted_outcome, results) if o is not None]
    processes = [r.get("process", {}) for r in results]
    scales = sorted({str(r.get("scale_id", "unspecified")) for r in results})
    duplicate_ids = [eid for eid, count in Counter(r.get("episode_id") for r in results).items() if count > 1]
    reasons = []
    if not results:
        reasons.append("no episodes")
    if len(scales) > 1:
        reasons.append("mixed scale_id values")
    if duplicate_ids:
        reasons.append("duplicate episode IDs")
    if len(structural_rows) != len(results):
        reasons.append("missing or structurally invalid outcome")
    if any(r.get("ranking_eligible") is not True for r in results):
        reasons.append("one or more episodes are not eligible for ranking")
    if any(p.get("valid_trajectory") is not True for p in processes):
        reasons.append("one or more trajectories are invalid or unverified")
    fingerprints = {r.get("config_fingerprint") for r in results if r.get("config_fingerprint") is not None}
    if len(fingerprints) > 1:
        reasons.append("mixed evaluation configuration fingerprints")
    if expected_config_fingerprint is not None and any(r.get("config_fingerprint") != expected_config_fingerprint for r in results):
        reasons.append("evaluation configuration fingerprint mismatch or missing")
    missing_episode_ids: list[str] = []
    unexpected_episode_ids: list[str] = []
    if expected_episode_ids is not None:
        _require(isinstance(expected_episode_ids, list) and all(isinstance(x, str) for x in expected_episode_ids), "expected_episode_ids must be a string list")
        actual_ids = {r.get("episode_id") for r in results}
        missing_episode_ids = sorted(set(expected_episode_ids) - actual_ids)
        unexpected_episode_ids = sorted(actual_ids - set(expected_episode_ids), key=str)
        if missing_episode_ids or unexpected_episode_ids:
            reasons.append("episode set differs from frozen evaluation manifest")
    eligible = not reasons

    initial_totals = _micro([o["initial"] for o in outcomes])
    final_totals = _micro([o["final"] for o in outcomes])
    by_source = _grouped(results, "source_dataset")
    initial_all = [initial_counts(r) for r in results]
    final_all = [all_episode_final(r) for r in results]
    all_episodes = {
        "scoring": "Failed or untrusted episodes score final Q=0 (TP=FP=0; every reference object is FN).",
        "episode_macro": {
            "initial_q": _mean(c["q"] for c in initial_all),
            "final_q": _mean(c["q"] for c in final_all),
            "delta_q": _mean(f["q"] - i["q"] for i, f in zip(initial_all, final_all)),
        },
        "micro": {"initial": _micro(initial_all), "final": _micro(final_all)},
        "source_macro_final_q": _mean(v["all_episodes_final_q"] for v in by_source.values()),
    }
    auxiliary = {}
    for key in sorted({k for o in outcomes for k in o["auxiliary"]}):
        entries = [o["auxiliary"][key] for o in outcomes if key in o["auxiliary"]]
        auxiliary[key] = {
            "threshold": entries[0]["threshold"],
            "valid_outcome_episodes": len(entries),
            "episode_macro": {"initial_q": _mean(e["initial"]["q"] for e in entries),
                              "final_q": _mean(e["final"]["q"] for e in entries),
                              "delta_q": _mean(e["delta_q"] for e in entries)},
            "micro": {"initial": _micro([e["initial"] for e in entries]), "final": _micro([e["final"] for e in entries])},
        }
    diagnostics = {stage: {kind: sum(o["diagnostics"][stage]["counts"][kind] for o in outcomes) for kind in DIAGNOSTIC_KINDS}
                   for stage in ("initial", "final")}
    strata = {
        "initially_clean": _stratum([r for r in results if _initially_clean(r)]),
        "initially_corrupted": _stratum([r for r in results if not _initially_clean(r)]),
        "by_domain": _grouped(results, "domain"),
    }
    strata["by_source_split"] = {
        source: {split: _stratum([r for r in results if r.get("source_dataset") == source and r.get("source_split") == split])
                 for split in sorted({r["source_split"] for r in results if r.get("source_dataset") == source and r.get("source_split")})}
        for source in sorted({r["source_dataset"] for r in results if r.get("source_split")})
    }
    for field in ("density_bin", "size_bin"):
        values = sorted({r[field] for r in results if r.get(field)})
        strata[f"by_{field}"] = {value: _stratum([r for r in results if r.get(field) == value]) for value in values}
    groups = [_row_field(r, "original_group") for r in results]
    trusted_final_q = [o["final"]["q"] if o is not None else None for o in map(trusted_outcome, results)]
    bootstrap = {
        **_bootstrap_settings(),
        "groups": len(set(groups)),
        "episode_success_rate": cluster_bootstrap_interval(groups, [float(trusted_success(r)) for r in results]),
        "episode_macro_final_q": cluster_bootstrap_interval(groups, trusted_final_q),
        "all_episodes_macro_final_q": cluster_bootstrap_interval(groups, [c["q"] for c in final_all]),
        "all_episodes_macro_delta_q": cluster_bootstrap_interval(groups, [_all_episode_delta(r) for r in results]),
    }

    resources = [r.get("resources", {}) for r in results]
    wall_times = [float(r["wall_time_s"]) for r in resources if _number(r.get("wall_time_s")) and r["wall_time_s"] >= 0]
    resource_summary: dict[str, Any] = {
        "wall_time_s": {
            "mean": _mean(wall_times),
            "median": statistics.median(wall_times) if wall_times else None,
            "p90": _quantile(wall_times, 0.9),
            "total": sum(wall_times) if wall_times else None,
            "metered_episodes": len(wall_times),
        }
    }
    for name in ("tool_calls", "input_tokens", "output_tokens"):
        measured = [r[name] for r in resources if _number(r.get(name)) and r[name] >= 0]
        resource_summary[name] = {"total": sum(measured) if measured else None, "mean": _mean(measured), "metered_episodes": len(measured)}
    peaks = [r["peak_vram_mb"] for r in resources if _number(r.get("peak_vram_mb")) and r["peak_vram_mb"] >= 0]
    resource_summary["peak_vram_mb"] = {"max": max(peaks) if peaks else None, "metered_episodes": len(peaks)}
    preservation = _aggregate_ratio(outcomes, "clean_content_preservation")
    damage_rate = 1 - preservation["rate"] if preservation["rate"] is not None else None
    source_macro_q = _mean(value["final_q"] for value in by_source.values())
    success_rate = _mean(trusted_success(r) for r in results)
    clean = [o for o in outcomes if o.get("initial_clean") is True]
    summary = {
        "num_episodes": len(results),
        "valid_outcome_episodes": len(outcomes),
        "trusted_fraction": len(outcomes) / len(results) if results else None,
        "structurally_valid_outcome_episodes": len(structural_rows),
        "invalid_outcome_episodes": len(results) - len(structural_rows),
        "untrusted_outcome_episodes": len(structural_rows) - len(outcomes),
        "excluded_outcome_episodes": len(results) - len(outcomes),
        "outcome_summary_scope": "structurally_valid_states_with_validated_trajectories",
        "valid_trajectory_episodes": sum(p.get("valid_trajectory") is True for p in processes),
        "scale_ids": scales,
        "duplicate_episode_ids": duplicate_ids,
        "ranking_eligible": eligible,
        "ineligibility_reasons": reasons,
        "completeness_checked": expected_episode_ids is not None,
        "missing_episode_ids": missing_episode_ids,
        "unexpected_episode_ids": unexpected_episode_ids,
        "episode_success_rate": success_rate,
        "final_state_correct_rate": _mean(o["final_state_correct"] for o in outcomes),
        "episode_macro": {
            "initial_q": _mean(o["initial"]["q"] for o in outcomes),
            "final_q": _mean(o["final"]["q"] for o in outcomes),
            "delta_q": _mean(o["delta_q"] for o in outcomes),
        },
        "micro": {"initial": initial_totals, "final": final_totals},
        "source_macro_final_q": source_macro_q,
        "by_source": by_source,
        "all_episodes": all_episodes,
        "auxiliary": auxiliary,
        "diagnostics": diagnostics,
        "group": _group_summary(results),
        "strata": strata,
        "bootstrap": bootstrap,
        "initial_unmatched_gt_recovery": _aggregate_ratio(outcomes, "initial_unmatched_gt_recovery"),
        "initial_correct_object_retention": _aggregate_ratio(outcomes, "initial_correct_object_retention"),
        "clean_content_preservation": preservation,
        "clean_content_damage_rate": damage_rate,
        "clean_episode_preservation": {"rate": _mean(o["clean_episode_preserved"] for o in clean), "denominator": len(clean)},
        "new_fn": sum(o["new_fn"] for o in outcomes),
        "operations": {
            "scope": "trusted episodes (valid outcome and verified trajectory)",
            "method": OPERATION_METHOD,
            "all": _operation_stratum(results),
            "initially_clean": _operation_stratum([r for r in results if _initially_clean(r)]),
            "initially_corrupted": _operation_stratum([r for r in results if not _initially_clean(r)]),
        },
        "finished_rate": _mean(p.get("finished") is True for p in processes),
        "within_budget_rate": _mean(p.get("within_budget") is True for p in processes),
        "timeout_episodes": sum(r.get("termination") == "timeout" or r.get("process", {}).get("termination") == "timeout" for r in results),
        "resources": resource_summary,
        "ranking": {
            "policy": "episode_success_then_source_macro_q_then_clean_damage_then_median_time",
            "eligible": eligible,
            # Ascending sort key.  Missing damage is vacuous (no protected content),
            # but remains null in the reported metric. Missing timing cannot win.
            "sort_key": [-success_rate, -source_macro_q, damage_rate or 0.0, resource_summary["wall_time_s"]["median"]]
                if eligible and wall_times and _number(success_rate) and _number(source_macro_q) else None,
        },
        "notes": [
            "Trusted-only outcome summaries exclude structurally invalid or execution-untrusted states; excluded rows remain in Episode Success denominators.",
            "all_episodes scores failed or untrusted episodes Q=0; compare it with the trusted-only view and trusted_fraction.",
            "Only an eligible run may enter an official ranking; exploratory quality requires a validated trajectory.",
            "Matching is performed per episode before TP/FP/FN counts are summed.",
            "Q is annotation-set F1, not AP/mAP; diagnostic names do not identify injected operations.",
            "Confidence intervals resample whole original groups (cluster bootstrap), so episodes from the same or near-duplicate source image are never independent evidence.",
            "Auxiliary-threshold summaries, diagnostics and trusted-only strata use trusted outcomes only; diagnostics are observed, not injected, counts.",
        ],
    }
    return summary
