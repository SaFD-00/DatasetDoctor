"""Dataset construction and source adapters for AnnotRepair-Bench.

This module is used by the *builder*, never by an episode's agent tool service or
the scorer. Generation history (the realized edits) is written under
``builder_private``; a reference contains only its target annotation set, scope and
evaluation strata. Evaluation must not import or read the generation logs. All
geometry is zero-based, original-pixel xywh.

Corruption is assigned after the dataset split is fixed. At the primary IoU
threshold each split targets 12.5% of reference objects as initial true positives.
The COCO500 benchmark requires every split and the total to lie in [10%, 15%].
Public annotations are shuffled and renumbered so IDs and order reveal nothing
about the generated edits.

``build_fixture`` makes a procedural software-test dataset. ``build_coco`` makes the
COCO val2017 benchmark whose references are the unreviewed COCO source labels and
writes a committable checksum manifest that ``verify_dataset`` checks.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import shutil
import statistics
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageDraw

from . import __version__
from .common import digest, load_json
from .matching import IOU_EPSILON, bbox_iou, match_annotations, meets_iou_threshold

TOOLS = ["create_annotation", "edit_annotation", "delete_annotation", "revert", "finish"]
FIXTURE_CATEGORIES = ["circle", "rectangle", "triangle"]
COCO_VAL2017_ANNOTATIONS_SHA256 = "e8c7f7908f1d7278341fae127d0da654f102f11bd7b21d8aeefa635b8c810b6f"
MANIFEST_FORMAT = "annotrepair-dataset-manifest-v1"

# The public annotation-policy document (``policy_1``) of every episode, fixture included. It states the
# agent-facing box contract (full-image normalized xyxy); the stored annotations stay original-pixel xywh.
POLICY_TEXT = (
    "Annotate each visible object belonging to the listed categories exactly once. "
    "All annotation boxes presented to the agent and all boxes emitted by the agent use full-image normalized "
    "xyxy coordinates: [x1, y1, x2, y2], integers from 0 to 1000, origin at the top-left of the full image. "
    "The agent harness converts to and from the dataset's pixel xywh format. "
    "Do not annotate out-of-scope classes. This base profile has no ignore regions."
)

# Coarse analysis domains, in tie-break priority order: when an image has equally
# many labels from several groups, the earliest group wins (scene subjects before
# furniture/context). Images without any listed label are ``daily_life_other``.
DOMAIN_GROUPS = {
    "animals_outdoors": {"bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"},
    "sports_leisure": {"skis", "snowboard", "sports ball", "kite", "baseball bat", "skateboard", "surfboard",
                       "tennis racket"},
    "food_kitchen": {"bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "pizza", "cake", "donut",
                     "fork", "spoon", "knife", "cup"},
    "transport_street": {"bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
                         "stop sign"},
    "home_office": {"chair", "couch", "bed", "dining table", "toilet", "sink", "tv", "laptop", "remote", "keyboard",
                    "book", "clock"},
}
OTHER_DOMAIN = "daily_life_other"
DOMAINS = (*DOMAIN_GROUPS, OTHER_DOMAIN)
DENSITY_BINS = ((2, 4), (5, 8), (9, 15))

# Corruption engine parameters (recorded in builder_private/build_config.json).
TAU = .75  # primary matching threshold of default_benchmark
TARGET_TP_FRACTION = .125
TP_FRACTION_BOUNDS = (.10, .15)
OP_TYPES = ("missing", "class", "localization", "joint", "duplicate", "spurious")
OP_EXPECTED = {"missing": (0, 1), "class": (1, 1), "localization": (1, 1), "joint": (1, 1),
               "duplicate": (1, 0), "spurious": (1, 0)}  # observed (FP, FN) added by one edit at TAU
SAME_SUPERCATEGORY_P = .7
LOCALIZATION_IOU = (.30, .70)  # half-open: IoU(before, after) in [0.30, 0.70)
DUPLICATE_IOU = (.75, .95)  # closed: IoU(source, duplicate) in [0.75, 0.95]
SPURIOUS_MAX_IOU = .10  # spurious boxes have IoU below this with every reference box
MIN_EDITED_SIDE = 16.
EDIT_ATTEMPTS = 30


class RecordRejected(ValueError):
    """A source record that cannot become an episode; builders list it with this reason and continue."""


def _dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode("utf-8")


def default_benchmark(num_episodes: int, scale_id: str = "pilot") -> dict:
    """A public, frozen pilot configuration. No generation seed appears here."""
    return {
        "bbox_format": "xywh_pixel",
        "scale": {"id": scale_id, "num_episodes": num_episodes, "images_per_episode": 1},
        "budget": {"max_tool_calls": 30, "max_wall_time_s": 500},
        "matching": {"iou_threshold": TAU, "aux_iou_thresholds": [.5, .9],
                     "diagnostic_min_iou": .1, "strategy": "max_cardinality_then_total_iou",
                     "use_annotation_ids": False},
        "preservation_policy": "initial_true_positive_not_worse",
        "episode_isolation": True, "external_access": False, "tools": TOOLS,
    }


def _valid_box(box: Any, width: int, height: int) -> bool:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return False
    if any(type(x) not in (int, float) or not math.isfinite(x) for x in box):
        return False
    x, y, w, h = box
    return x >= 0 and y >= 0 and w > 0 and h > 0 and x + w <= width and y + h <= height


def observed_counts(annotations: list[dict], target: list[dict], threshold: float = TAU) -> dict:
    """Independent, history-free generation QA based on maximum-cardinality match.

    This small augmenting-path matcher is intentionally not the leaderboard
    matcher; only cardinality is needed here. Pairs are judged with the scorer's
    ``bbox_iou`` and ``meets_iou_threshold`` so a pair is never valid for QA but
    invalid for scoring (or vice versa).
    """
    edges = [[j for j, g in enumerate(target)
              if p["label"] == g["label"] and meets_iou_threshold(bbox_iou(p["bbox"], g["bbox"]), threshold)]
             for p in annotations]
    gt_to_pred: dict[int, int] = {}

    def augment(i: int, seen: set[int]) -> bool:
        for j in edges[i]:
            if j in seen:
                continue
            seen.add(j)
            if j not in gt_to_pred or augment(gt_to_pred[j], seen):
                gt_to_pred[j] = i
                return True
        return False

    tp = sum(augment(i, set()) for i in range(len(annotations)))
    fp, fn = len(annotations) - tp, len(target) - tp
    denominator = 2 * tp + fp + fn
    return {"tp": tp, "fp": fp, "fn": fn,
            "q": 2 * tp / denominator if denominator else 1.0,
            "observed_clean": fp == 0 and fn == 0}


def qa_problem(state: list[dict], target: list[dict], expected_fp: int, expected_fn: int,
               threshold: float = TAU) -> str | None:
    """Return why ``state`` fails generation QA against ``target``, or ``None``.

    The observed FP/FN must equal the counts expected from the realized edits, and
    every initial TP of the scorer's matching must be an exact copy (IoU 1): a TP
    with IoU in [threshold, 1) would be an edit that is invisible at the primary
    threshold yet counted as protected initial content.
    """
    counts = observed_counts(state, target, threshold)
    if (counts["fp"], counts["fn"]) != (expected_fp, expected_fn):
        return (f"observed FP/FN {counts['fp']}/{counts['fn']} differ from the expected "
                f"{expected_fp}/{expected_fn} at IoU {threshold}")
    for pair in match_annotations(state, target, threshold)["matches"]:
        if not meets_iou_threshold(pair["iou"], 1.0):
            return f"an initial true positive has IoU {pair['iou']:.4f} in [{threshold}, 1)"
    return None


def density_bin(count: int) -> str:
    """Object-count stratum label: ``2-4``, ``5-8``, ``9-15``, or the open ranges outside them."""
    for low, high in DENSITY_BINS:
        if low <= count <= high:
            return f"{low}-{high}"
    return f"0-{DENSITY_BINS[0][0] - 1}" if count < DENSITY_BINS[0][0] else f"{DENSITY_BINS[-1][1] + 1}+"


def _density_order(label: str) -> tuple:
    return (int(label.split("-")[0].rstrip("+")), label)


def _normalise_record(record: dict) -> dict:
    required = {"image_path", "source_dataset", "original_id", "categories", "annotations"}
    missing = required - record.keys()
    if missing:
        raise ValueError(f"Missing record fields: {sorted(missing)}")
    p = Path(record["image_path"]).resolve()
    with Image.open(p) as image:
        image.load()
        width, height = image.size
        rgb = image.convert("RGB")
        pixel_sha = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
        small = rgb.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
        pixels = list(small.get_flattened_data()) if hasattr(small, "get_flattened_data") else list(small.getdata())
        dhash = sum(int(pixels[y * 9 + x] > pixels[y * 9 + x + 1]) << (8 * y + x)
                    for y in range(8) for x in range(8))
    categories = record["categories"]
    if not isinstance(categories, list) or not categories or len(set(categories)) != len(categories):
        raise ValueError("categories must be a nonempty list of unique strings")
    if any(not isinstance(c, str) or not c for c in categories):
        raise ValueError("Every category must be a nonempty string")
    anns = []
    for i, ann in enumerate(record["annotations"]):
        if ann.get("label") not in categories or not _valid_box(ann.get("bbox"), width, height):
            raise RecordRejected(f"Invalid annotation {i} in {record['original_id']}")
        anns.append({"id": f"target_{i:04d}", "label": ann["label"], "bbox": list(ann["bbox"])})
    r = copy.deepcopy(record)
    r.update(image_path=str(p), width=width, height=height, annotations=anns,
             asset_sha256=file_sha256(p), pixel_sha256=pixel_sha, dhash=dhash)
    r["original_id"] = str(r["original_id"])
    r.setdefault("domain", "unspecified")
    r.setdefault("original_group", f"{r['source_dataset']}:{r['original_id']}")
    r.setdefault("review_status", "pending_human_review")
    r.setdefault("complete", False)
    r.setdefault("ignore_policy", "none")
    if type(r["complete"]) is not bool:
        raise ValueError("complete must be a boolean")
    if r["ignore_policy"] != "none":
        raise ValueError("This base profile excludes sources requiring ignore/crowd semantics")
    if r["complete"] and r["review_status"] not in {"human_reviewed", "synthetic_by_construction"}:
        raise ValueError("Completeness requires explicit human review or procedural fixture provenance")
    if r["review_status"] == "human_reviewed":
        if not r.get("reviewer") or not r.get("reviewed_at"):
            raise ValueError("human_reviewed records require reviewer and reviewed_at")
    return r


# ---------------------------------------------------------------------------
# Corruption engine


def _edited_box_problem(box: list, width: int, height: int) -> str | None:
    if not _valid_box(box, width, height):
        return "edited box leaves the image"
    if min(box[2], box[3]) < MIN_EDITED_SIDE:
        return f"edited box side below {MIN_EDITED_SIDE} px"
    return None


def _jitter_box(box: list, low: float, high: float, width: int, height: int,
                rng: random.Random) -> tuple[list | None, str]:
    """Shift, scale or aspect-change ``box`` towards an IoU drawn uniformly from [low, high].

    The closed-form move hits the drawn IoU exactly before rounding to two decimals;
    callers check the realized IoU. Returns ``(box, mode)`` or ``(None, reason)``.
    """
    t = rng.uniform(low, high)
    x, y, w, h = map(float, box)
    mode = rng.choice(("shift", "scale", "aspect"))
    if mode == "shift":
        axes = rng.choice(("x", "y", "xy"))
        if axes == "xy":
            r = 1 - math.sqrt(2 * t / (1 + t))  # IoU = (1-r)^2 / (2 - (1-r)^2)
            dx, dy = r * w, r * h
        elif axes == "x":
            dx, dy = w * (1 - t) / (1 + t), 0.  # IoU = (w-dx) / (w+dx)
        else:
            dx, dy = 0., h * (1 - t) / (1 + t)
        new = [x + rng.choice((-1, 1)) * dx, y + rng.choice((-1, 1)) * dy, w, h]
    elif mode == "scale":
        s = math.sqrt(t) if rng.random() < .5 else 1 / math.sqrt(t)  # centered; IoU = min(s, 1/s)^2
        new = [x + w * (1 - s) / 2, y + h * (1 - s) / 2, w * s, h * s]
    else:
        a = (1 + t) / (2 * t)  # area-preserving; IoU = 1 / (2a - 1)
        nw, nh = (w * a, h / a) if rng.random() < .5 else (w / a, h * a)
        new = [x + (w - nw) / 2, y + (h - nh) / 2, nw, nh]
    new = [round(v, 2) + 0. for v in new]
    problem = _edited_box_problem(new, width, height)
    return (None, problem) if problem else (new, mode)


def _wrong_label(label: str, categories: list[str], supercategories: dict[str, str] | None,
                 rng: random.Random) -> tuple[str, bool | None]:
    """Another in-scope label and whether it shares the supercategory.

    The same supercategory is chosen with probability SAME_SUPERCATEGORY_P when
    both kinds exist; ``None`` means the label has no same-supercategory
    alternative (COCO ``person``). Without a supercategory map all categories
    form one group.
    """
    others = [c for c in categories if c != label]
    if supercategories is None:
        return rng.choice(others), True
    same = [c for c in others if supercategories[c] == supercategories[label]]
    different = [c for c in others if supercategories[c] != supercategories[label]]
    if not same:
        return rng.choice(different), None
    if not different or rng.random() < SAME_SUPERCATEGORY_P:
        return rng.choice(same), True
    return rng.choice(different), False


def _apply_edit(op: str, index: int | None, tag: str, state: list[dict], target: list[dict],
                categories: list[str], supercategories: dict[str, str] | None, width: int, height: int,
                rng: random.Random, *, iou_range: tuple[float, float] | None = None) -> tuple[list[dict] | None, dict | str]:
    """Apply one edit to a copy of ``state``; return ``(state, log entry)`` or ``(None, reason)``."""
    state = copy.deepcopy(state)
    entry: dict[str, Any] = {"op": op}
    if index is not None:
        source = target[index]
        position = next(i for i, a in enumerate(state) if a["tag"] == f"g{index}")
        entry.update(reference_id=f"g_{index + 1:04d}", tag=f"g{index}",
                     before={"label": source["label"], "bbox": list(source["bbox"])})
    if op == "missing":
        state.pop(position)
        return state, entry
    if op in {"class", "joint"}:
        label, same = _wrong_label(source["label"], categories, supercategories, rng)
        state[position]["label"] = label
        entry["same_supercategory"] = same
    if op in {"localization", "joint", "duplicate"}:
        low, high = iou_range or (DUPLICATE_IOU if op == "duplicate" else LOCALIZATION_IOU)
        if low == high == 1.:
            box, mode = list(source["bbox"]), "exact"
        else:
            box, mode = _jitter_box(source["bbox"], low, high, width, height, rng)
        if box is None:
            return None, mode
        overlap = bbox_iou(box, source["bbox"])
        if op == "duplicate":
            if not (meets_iou_threshold(overlap, low) and overlap <= high + IOU_EPSILON):
                return None, f"duplicate IoU {overlap:.4f} outside [{low}, {high}]"
            state.append({"label": source["label"], "bbox": box, "tag": tag})
            entry["tag"] = tag
        else:
            if not meets_iou_threshold(overlap, low) or meets_iou_threshold(overlap, high):
                return None, f"localization IoU {overlap:.4f} outside [{low}, {high})"
            state[position]["bbox"] = box
        entry.update(mode=mode, iou=round(overlap, 4))
    if op == "spurious":
        w, h = rng.choice(target)["bbox"][2:]  # size from this image's reference boxes
        w, h = min(float(w), float(width)), min(float(h), float(height))
        box = [round(rng.uniform(0, width - w), 2) + 0., round(rng.uniform(0, height - h), 2) + 0.,
               round(w, 2), round(h, 2)]
        problem = _edited_box_problem(box, width, height)
        if problem:
            return None, problem
        overlap = max(bbox_iou(box, a["bbox"]) for a in target)
        if overlap >= SPURIOUS_MAX_IOU:
            return None, f"spurious box overlaps a reference box (IoU {overlap:.4f})"
        label = rng.choice(sorted({a["label"] for a in target}))  # a label present in the image
        state.append({"label": label, "bbox": box, "tag": tag})
        entry.update(tag=tag, max_reference_iou=round(overlap, 4))
    edited = state[-1] if op in {"duplicate", "spurious"} else state[position]
    entry["after"] = {"label": edited["label"], "bbox": list(edited["bbox"])}
    return state, entry


def _try_edit(op, index, tag, state, target, categories, supercategories, width, height,
              rng, candidate_qa, expected_fp, expected_fn, *, iou_range=None):
    for attempt in range(1, EDIT_ATTEMPTS + 1):
        candidate, entry = _apply_edit(op, index, tag, state, target, categories, supercategories,
                                       width, height, rng, iou_range=iou_range)
        if candidate is None:
            reason = entry
            continue
        if op in {"class", "localization", "joint"}:
            changed = entry["after"]
            if any(changed["label"] == ref["label"] and
                   meets_iou_threshold(bbox_iou(changed["bbox"], ref["bbox"]), TAU)
                   for ref in target):
                reason = "Edited annotation would match a reference object"
                continue
        reason = candidate_qa(candidate, target, expected_fp, expected_fn)
        if reason is None:
            return candidate, {**entry, "attempts": attempt}
    return None, reason


def corrupt_annotations(target: list[dict], categories: list[str], width: int, height: int,
                        rng: random.Random, *, retained_indices: set[int],
                        supercategories: dict[str, str] | None = None,
                        allowed_ops_by_index: dict[int, set[str]] | None = None,
                        include_extra: bool = True,
                        candidate_qa=None) -> tuple[list[dict], list[dict], list[dict]]:
    """Corrupt all but the assigned reference objects; verify every edit by matching.

    The retained set is chosen across the whole split, not per episode. The four
    FN-producing error types are shuffled uniformly; one additional duplicate or
    spurious annotation is sampled where possible. Empty retained sets are valid.
    Rejected candidate types and their reasons are returned for the build report.
    Altered annotations cannot match any reference, including a different object;
    this prevents latent matches from appearing as later objects are edited.
    """
    n = len(target)
    if not target or any(type(i) is not int or not 0 <= i < n for i in retained_indices):
        raise ValueError("retained_indices must identify objects in a nonempty reference")
    choices = ["missing", "localization"] + (["class", "joint"] if len(categories) > 1 else [])
    indexes = [i for i in range(n) if i not in retained_indices]
    rng.shuffle(indexes)
    # Equal-width cycles avoid random episode-length bias in the base error types.
    operations = []
    while len(operations) < len(indexes):
        cycle = choices[:]
        rng.shuffle(cycle)
        operations.extend(cycle)
    planned = list(zip(operations, indexes))
    # At most one extra per image keeps a constructive repair within the call budget.
    if include_extra and retained_indices and rng.random() < .5:
        planned.append(("duplicate", rng.choice(sorted(retained_indices))))
    elif include_extra and rng.random() < .5:
        planned.append(("spurious", None))
    state = [{"label": a["label"], "bbox": list(a["bbox"]), "tag": f"g{j}"} for j, a in enumerate(target)]
    fp = fn = 0
    edits, rejected = [], []
    for number, (preferred, index) in enumerate(planned, 1):
        alternatives = [op for op in choices if op != preferred]
        rng.shuffle(alternatives)
        candidates = [preferred] + (alternatives if preferred in choices else [])
        if index is not None and preferred in choices and allowed_ops_by_index is not None:
            candidates = [op for op in candidates if op in allowed_ops_by_index.get(index, set(choices))]
            if not candidates:
                raise RecordRejected(f"No permitted corruption operation for target index {index}")
        accepted = False
        for op in candidates:
            expected_fp, expected_fn = fp + OP_EXPECTED[op][0], fn + OP_EXPECTED[op][1]
            candidate, entry = _try_edit(op, index, f"e{number}", state, target, categories, supercategories,
                                         width, height, rng, candidate_qa or qa_problem, expected_fp, expected_fn)
            if candidate is None:
                rejected.append({"op": op, "reference_id": f"g_{index + 1:04d}" if index is not None else None,
                                 "attempts": EDIT_ATTEMPTS, "reason": entry})
                continue
            state, fp, fn = candidate, expected_fp, expected_fn
            edits.append(entry)
            accepted = True
            break
        if not accepted and preferred in choices:
            raise RecordRejected(f"edit {number}/{len(planned)} failed QA for all allowed types: {rejected[-1]['reason']}")
    if observed_counts(state, target)["tp"] != len(retained_indices):
        raise RecordRejected("Retained-object quota does not match actual true positives")
    if len(edits) + 1 > default_benchmark(1)["budget"]["max_tool_calls"]:
        raise RecordRejected(f"{len(edits)} repairs plus finish exceed the tool-call budget")
    return state, edits, rejected


def _publish(state: list[dict], rng: random.Random) -> tuple[list[dict], dict[str, str]]:
    """Shuffle annotations and number them ``a_0001..`` without gaps; return the tag -> ID map."""
    order = list(range(len(state)))
    rng.shuffle(order)
    published = [{"id": f"a_{i:04d}", "label": state[j]["label"], "bbox": list(state[j]["bbox"])}
                 for i, j in enumerate(order, 1)]
    return published, {state[j]["tag"]: f"a_{i:04d}" for i, j in enumerate(order, 1)}


# ---------------------------------------------------------------------------
# Selection and splits


def _allocate(weights: dict, total: int) -> dict:
    """Split ``total`` proportionally to integer ``weights`` (largest remainder, ties in key order)."""
    whole = sum(weights.values())
    if total < 0 or total > 0 and whole == 0:
        raise ValueError(f"Cannot allocate {total} over weights {weights}")
    if whole == 0:
        return dict.fromkeys(weights, 0)
    result = {k: total * w // whole for k, w in weights.items()}
    position = {k: i for i, k in enumerate(weights)}
    order = sorted(weights, key=lambda k: (-(total * weights[k] % whole), position[k]))
    for k in order[:total - sum(result.values())]:
        result[k] += 1
    return result


def _group_ids(records: list[dict], near_duplicate_hamming: int | None) -> list[str]:
    """Opaque split group per record.

    Records join one group when they share an original group, exact pixels, a
    declared ``near_duplicate_group``, or (optionally) dHashes within
    ``near_duplicate_hamming`` bits. dHash is a conservative prefilter, not proof
    that all near duplicates are detected.
    """
    if near_duplicate_hamming is not None and (type(near_duplicate_hamming) is not int
                                              or not 0 <= near_duplicate_hamming <= 64):
        raise ValueError("near_duplicate_hamming must be null or an integer in [0,64]")
    parent = list(range(len(records)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, a in enumerate(records):
        for j, b in enumerate(records[:i]):
            exact = (a["original_group"] == b["original_group"]
                     or a["pixel_sha256"] == b["pixel_sha256"]
                     or (a.get("near_duplicate_group") is not None
                         and a.get("near_duplicate_group") == b.get("near_duplicate_group")))
            close = near_duplicate_hamming is not None and (a["dhash"] ^ b["dhash"]).bit_count() <= near_duplicate_hamming
            if exact or close:
                x, y = find(i), find(j)
                if x != y:
                    parent[max(x, y)] = min(x, y)
    members: dict[int, list[int]] = defaultdict(list)
    for i in range(len(records)):
        members[find(i)].append(i)
    names = {}
    for key, indexes in members.items():
        identity = sorted(f"{records[i]['original_group']}:{records[i]['pixel_sha256']}" for i in indexes)
        names[key] = "grp_" + hashlib.sha256(_canonical(identity)).hexdigest()[:20]
    return [names[find(i)] for i in range(len(records))]


def _assign_splits(cells: list[tuple], groups: list[str], dev_total: int, seed: int) -> list[str]:
    """Exactly ``dev_total`` dev episodes, stratified by cell, never splitting a group.

    Per-cell dev targets follow the cell sizes (largest remainder). Groups go to
    dev in seeded order (multi-member groups first) when all their cells still
    have room; if group constraints leave dev short, remaining test groups that
    fit the shortfall fill it.
    """
    sizes = Counter(cells)
    target = _allocate({c: sizes[c] for c in sorted(sizes)}, dev_total)
    members: dict[str, list[int]] = defaultdict(list)
    for i, group in enumerate(groups):
        members[group].append(i)
    units = [members[g] for g in sorted(members)]
    random.Random(f"{seed}:split").shuffle(units)
    units.sort(key=len, reverse=True)
    split, placed = ["test"] * len(cells), Counter()
    for unit in units:
        need = Counter(cells[i] for i in unit)
        if all(placed[c] + k <= target[c] for c, k in need.items()):
            placed.update(need)
            for i in unit:
                split[i] = "dev"
    shortfall = dev_total - sum(placed.values())
    for unit in units:
        if shortfall and split[unit[0]] == "test" and len(unit) <= shortfall:
            for i in unit:
                split[i] = "dev"
            shortfall -= len(unit)
    if shortfall:
        raise ValueError(f"Cannot place exactly {dev_total} episodes in dev without splitting a "
                         f"near-duplicate group (short by {shortfall})")
    return split


# ---------------------------------------------------------------------------
# Materialization


def _distribution(values: list[float]) -> dict | None:
    if not values:
        return None
    deciles = statistics.quantiles(values, n=10, method="inclusive") if len(values) > 1 else [values[0]] * 9
    return {"n": len(values), "mean": round(statistics.fmean(values), 4),
            "median": round(statistics.median(values), 4), "p10": round(deciles[0], 4),
            "p90": round(deciles[8], 4), "min": round(min(values), 4), "max": round(max(values), 4)}


def _exact_dedupe(state: list[dict]) -> list[dict]:
    """Image-free rule: drop annotations whose label and box exactly repeat an earlier one."""
    seen, kept = set(), []
    for a in state:
        key = (a["label"], tuple(a["bbox"]))
        if key not in seen:
            seen.add(key)
            kept.append(a)
    return kept


def _overlap_dedupe(state: list[dict]) -> list[dict]:
    """Image-free rule: drop annotations with a same-label earlier box at IoU >= TAU."""
    kept: list[dict] = []
    for a in state:
        if not any(k["label"] == a["label"] and meets_iou_threshold(bbox_iou(k["bbox"], a["bbox"]), TAU)
                   for k in kept):
            kept.append(a)
    return kept


def corruption_config() -> dict:
    return {"iou_threshold": TAU, "target_tp_over_gt": TARGET_TP_FRACTION,
            "canonical_tp_over_gt_bounds": list(TP_FRACTION_BOUNDS),
            "base_ops": ["missing", "class", "localization", "joint"],
            "extra_ops": ["duplicate", "spurious"], "same_supercategory_p": SAME_SUPERCATEGORY_P,
            "localization_iou": {"min": LOCALIZATION_IOU[0], "max_exclusive": LOCALIZATION_IOU[1]},
            "duplicate_iou": {"min": DUPLICATE_IOU[0], "max": DUPLICATE_IOU[1]},
            "spurious_max_reference_iou": SPURIOUS_MAX_IOU, "min_edited_side": MIN_EDITED_SIDE,
            "edit_attempts": EDIT_ATTEMPTS, "public_ids": "shuffled, a_0001.. without gaps"}


def _status_note(records: list[dict], clean: int) -> str:
    statuses = {r["review_status"] for r in records}
    sources = ", ".join(sorted({r["source_dataset"] for r in records}))
    if statuses == {"synthetic_by_construction"}:
        base = "Procedural software-test fixture with exact synthetic references; not natural-image performance data."
    elif statuses == {"pending_human_review"}:
        base = (f"References are the unreviewed {sources} source labels (pending_human_review, completeness not "
                "verified): runs need --allow-unreviewed, are scored as exploratory_unreviewed and are never ranked.")
    else:
        base = f"Mixed review statuses {sorted(statuses)}; only complete human_reviewed references can be ranked."
    return (f"{base} {clean} clean episodes keep the reference unchanged; {len(records) - clean} corrupted episodes "
            f"carry generated edits (missing, class, localization, joint, duplicate, spurious), each "
            f"verified to be observable at IoU {TAU}.")


def _materialize(prepared: list[dict], rejects: list[dict], output_dir: str | Path, *, seed: int,
                 dev_episodes: int | None, near_duplicate_hamming: int | None, scale_id: str, force: bool,
                 supercategories: dict[str, str] | None = None, selection: dict | None = None,
                 pinned_episodes: dict[str, dict] | None = None) -> dict:
    """Assign episode order, clean flags and splits to accepted records and write the dataset."""
    if type(seed) is not int:
        raise ValueError(f"seed must be an integer, got {seed!r}")
    if not prepared:
        raise ValueError(f"No record was accepted ({len(rejects)} rejected): {rejects[:5]}")
    n = len(prepared)
    if dev_episodes is None:
        dev_episodes = n - round(n / 4)
    if type(dev_episodes) is not int or not 0 <= dev_episodes <= n:
        raise ValueError(f"dev_episodes must be an integer in [0, {n}], got {dev_episodes!r}")
    if scale_id == "coco500" and (n != 500 or dev_episodes != 100):
        raise ValueError("coco500 requires exactly 500 episodes with 100 dev and 400 test")
    root = Path(output_dir).resolve()
    for r in prepared:
        if Path(r["image_path"]).is_relative_to(root):
            raise ValueError("Source images must be outside the output dataset directory")
        extension = Path(r["image_path"]).suffix.lower()
        if extension not in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
            raise ValueError(f"Unsupported image extension {extension!r} for {r['original_id']}")
    known = ["public", "evaluator_private", "builder_private", "benchmark.json", "dataset_manifest.json"]
    if root.exists() and any(root.iterdir()):
        if not force:
            raise FileExistsError(f"Dataset destination is not empty: {root}")
        for name in known:
            item = root / name
            if item.is_dir():
                shutil.rmtree(item)
            elif item.exists():
                item.unlink()
    root.mkdir(parents=True, exist_ok=True)

    records = sorted(prepared, key=lambda r: (r["source_dataset"], r["original_id"]))
    random.Random(f"{seed}:episode-order").shuffle(records)
    groups = _group_ids(records, near_duplicate_hamming)
    if pinned_episodes is None:
        splits = _assign_splits([(r["domain"], density_bin(len(r["annotations"]))) for r in records], groups, dev_episodes, seed)
    else:
        if set(pinned_episodes) != {r["original_id"] for r in records}:
            raise ValueError("Pinned episode IDs do not match the selected images")
        splits = []
        for i, r in enumerate(records):
            pin = pinned_episodes[r["original_id"]]
            if pin["episode_id"] != f"ep_{i+1:06d}" or pin["image_id"] != f"im_{i+1:06d}":
                raise ValueError(f"Pinned image {r['original_id']} does not preserve episode/image IDs with seed {seed}")
            if pin["split"] not in {"dev", "test"}:
                raise ValueError(f"Invalid pinned split for image {r['original_id']}")
            splits.append(pin["split"])
        if splits.count("dev") != dev_episodes:
            raise ValueError(f"Pinned dev count {splits.count('dev')} differs from requested {dev_episodes}")
        by_group = defaultdict(set)
        for group, split in zip(groups, splits):
            by_group[group].add(split)
        if any(len(x) > 1 for x in by_group.values()):
            raise ValueError("Pinned splits divide a near-duplicate group")

    # Allocate an exact integer TP quota over reference objects, not annotations.
    # Tiny fixtures use the nearest integer even if no integer lies in the band.
    retained = [set() for _ in records]
    target_counts = {}
    for split in sorted(set(splits)):
        objects = [(i, j) for i, r in enumerate(records) if splits[i] == split for j in range(len(r["annotations"]))]
        quota = (len(objects) + 4) // 8
        random.Random(f"{seed}:retained:{split}").shuffle(objects)
        target_counts[split] = quota
        for i, j in objects[:quota]:
            retained[i].add(j)
    for i, r in enumerate(records):
        rng = random.Random(f"{seed}:corrupt:{r['source_dataset']}:{r['original_id']}")
        try:
            r["corrupted_state"], r["edits"], r["rejected_edit_candidates"] = corrupt_annotations(
                r["annotations"], r["categories"], r["width"], r["height"], rng,
                retained_indices=retained[i], supercategories=supercategories)
        except RecordRejected as exc:
            raise RecordRejected(f"image {r['original_id']} (split {splits[i]}): {exc}") from exc
    clean_flags = [not r["edits"] for r in records]
    _dump(root / "benchmark.json", default_benchmark(n, scale_id))

    public_episodes, evaluator_episodes, qa, provenance, rows, outputs = [], [], [], [], [], []
    for i, (r, clean, split, group) in enumerate(zip(records, clean_flags, splits, groups)):
        # The asset name reveals no source file id.
        image_id, episode_id = f"im_{i + 1:06d}", f"ep_{i + 1:06d}"
        asset_relative = f"assets/{image_id}{Path(r['image_path']).suffix.lower()}"
        asset_path = root / "public" / asset_relative
        asset_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(r["image_path"], asset_path)
        target = r["annotations"]
        state, edits = r["corrupted_state"], copy.deepcopy(r["edits"])
        published, ids = _publish(state, random.Random(f"{seed}:publish:{r['source_dataset']}:{r['original_id']}"))
        for entry in edits:
            entry["annotation_id"] = ids.get(entry.pop("tag"))
        expected_fp = sum(OP_EXPECTED[e["op"]][0] for e in edits)
        expected_fn = sum(OP_EXPECTED[e["op"]][1] for e in edits)
        problem = qa_problem(published, target, expected_fp, expected_fn)
        if problem:
            raise AssertionError(f"Published state of {episode_id} ({r['original_id']}) fails QA: {problem}")
        counts = observed_counts(published, target)
        evaluator_counts = match_annotations(published, target, TAU)
        if any(counts[k] != evaluator_counts[k] for k in ("tp", "fp", "fn")):
            raise AssertionError(f"Independent and evaluator matching disagree for {episode_id}")
        retained = sum((Counter((a["label"], tuple(a["bbox"])) for a in target)
                        & Counter((a["label"], tuple(a["bbox"])) for a in published)).values())
        public_input = {
            "episode_id": episode_id,
            "task": "Audit, repair and recheck annotations for this single image without damaging valid content.",
            "image": {"id": image_id, "file": asset_relative, "width": r["width"], "height": r["height"],
                      "metadata": {"document_ids": ["policy_1"]}},
            "categories": r["categories"],
            "documents": {"policy_1": {"kind": "annotation_policy", "text": POLICY_TEXT}},
            "state": {"annotations": published},
        }
        reference = {
            "episode_id": episode_id, "image_id": image_id,
            "input_ref": f"public/episodes/{episode_id}/input.json",
            "state": {"annotations": [{"id": f"g_{j + 1:04d}", "label": a["label"], "bbox": list(a["bbox"])}
                                      for j, a in enumerate(target)]},
            "scope": {"complete": r["complete"], "ignore_policy": "none",
                      "review_status": r["review_status"], "categories": r["categories"]},
            "metadata": {"source_dataset": r["source_dataset"], "domain": r["domain"],
                         "original_group": group, "split": split},
        }
        if r["review_status"] == "human_reviewed":
            reference["scope"].update(reviewer=r["reviewer"], reviewed_at=r["reviewed_at"])
        input_path = root / "public" / "episodes" / episode_id / "input.json"
        ref_path = root / "evaluator_private" / "episodes" / episode_id / "reference.json"
        _dump(input_path, public_input)
        _dump(ref_path, reference)
        _dump(root / "builder_private" / "generation_logs" / f"{episode_id}.json",
              {"episode_id": episode_id, "profile": "clean" if clean else "corrupted", "edits": edits,
               "rejected_edit_candidates": r["rejected_edit_candidates"], "expected": {"fp": expected_fp, "fn": expected_fn}, "observed": counts})
        public_episodes.append({"episode_id": episode_id, "input": input_path.relative_to(root).as_posix(),
                                "split": split})
        evaluator_episodes.append({"episode_id": episode_id, "reference": ref_path.relative_to(root).as_posix(),
                                   **reference["metadata"], "review_status": r["review_status"],
                                   "input_sha256": file_sha256(input_path), "reference_sha256": file_sha256(ref_path),
                                   "asset_sha256": r["asset_sha256"]})
        qa.append({"episode_id": episode_id, **counts, "expected_fp": expected_fp, "expected_fn": expected_fn,
                   "retained_exact_target_records": retained, "target_count": len(target),
                   "input_count": len(published), "min_repair_calls": max(counts["fp"], counts["fn"]),
                   "repair_calls_upper_bound": len(edits)})
        provenance.append({
            "image_id": image_id, "source_dataset": r["source_dataset"], "original_id": r["original_id"],
            "original_group": r["original_group"], "split_group": group, "split": split,
            "asset_sha256": r["asset_sha256"], "pixel_sha256": r["pixel_sha256"],
            "dhash_hex": f"{r['dhash']:016x}", "provenance": r.get("provenance", {}),
            "review_status": r["review_status"],
        })
        heuristics = {name: observed_counts(rule(published), target)["observed_clean"]
                      for name, rule in (("exact_dedupe", _exact_dedupe), ("same_label_overlap_dedupe", _overlap_dedupe))}
        rows.append({"domain": r["domain"], "density": density_bin(len(target)), "split": split, "clean": clean,
                     "edits": edits, "rejected_edit_candidates": r["rejected_edit_candidates"], "q": counts["q"], **heuristics})
        outputs.append({"episode_id": episode_id, "image_id": image_id, "original_id": r["original_id"],
                        "split": split, "input": input_path.relative_to(root).as_posix(),
                        "reference": ref_path.relative_to(root).as_posix(),
                        "asset": f"public/{asset_relative}"})
    split_metrics = {}
    for split in sorted(set(splits)):
        selected = [q for q, item in zip(qa, public_episodes) if item["split"] == split]
        gt = sum(q["target_count"] for q in selected)
        tp = sum(q["tp"] for q in selected)
        inputs = sum(q["input_count"] for q in selected)
        if tp != target_counts[split]:
            raise AssertionError(f"Split {split} TP {tp} differs from allocated quota {target_counts[split]}")
        split_metrics[split] = {"tp": tp, "gt": gt, "input": inputs, "tp_over_gt": tp / gt,
                                "tp_over_input": tp / inputs if inputs else None}
    total_gt = sum(x["gt"] for x in split_metrics.values())
    total_tp = sum(x["tp"] for x in split_metrics.values())
    total_input = sum(x["input"] for x in split_metrics.values())
    split_metrics["all"] = {"tp": total_tp, "gt": total_gt, "input": total_input,
                            "tp_over_gt": total_tp / total_gt,
                            "tp_over_input": total_tp / total_input if total_input else None}
    if scale_id == "coco500":
        for split, metrics in split_metrics.items():
            if not TP_FRACTION_BOUNDS[0] <= metrics["tp_over_gt"] <= TP_FRACTION_BOUNDS[1]:
                raise ValueError(f"{split} TP/GT {metrics['tp_over_gt']:.6f} is outside {TP_FRACTION_BOUNDS}")
    clean_total = sum(clean_flags)
    _dump(root / "public" / "episodes.json", {"episodes": public_episodes})
    _dump(root / "evaluator_private" / "episodes.json", {"episodes": evaluator_episodes})
    _dump(root / "builder_private" / "build_config.json", {
        "seed": seed, "dev_episodes": dev_episodes,
        "near_duplicate_hamming": near_duplicate_hamming, "scale_id": scale_id,
        "split": "pinned or dev/test stratified by domain and density, near-duplicate groups kept together",
        "corruption": corruption_config(), "source_filter": selection["filter"] if selection else None,
    })
    _dump(root / "builder_private" / "provenance.json", {"images": provenance})
    _dump(root / "builder_private" / "observed_qa.json", {"episodes": qa})
    report = _build_report(rows, rejects, selection)
    report["initial_object_metrics"] = split_metrics
    report["repair_calls"] = {"max_min_repair_calls": max(q["min_repair_calls"] for q in qa),
                              "max_constructive_repairs": max(q["repair_calls_upper_bound"] for q in qa),
                              "episodes_over_budget_with_finish": sum(q["min_repair_calls"] + 1 > default_benchmark(n)["budget"]["max_tool_calls"] for q in qa)}
    _dump(root / "builder_private" / "build_report.json", report)
    manifest = {
        "dataset_id": scale_id, "images": n, "episodes": n, "images_per_episode": 1,
        "sources": dict(Counter(r["source_dataset"] for r in records)),
        "review_status_counts": dict(Counter(r["review_status"] for r in records)),
        "official_natural_image_benchmark_ready": all(r["review_status"] == "human_reviewed" and r["complete"]
                                                     and r["source_dataset"] != "procedural_shapes" for r in records),
        "split_counts": dict(Counter(splits)),
        "clean_episodes": clean_total, "corrupted_episodes": n - clean_total,
        "rejected_records": len(rejects),
        "group_count": len(set(groups)),
        "observed_clean_episodes": sum(x["observed_clean"] for x in qa),
        "initial_object_metrics": split_metrics,
        "annotation_format": "0-indexed original-image pixel xywh",
        "status_note": _status_note(records, clean_total),
    }
    _dump(root / "dataset_manifest.json", manifest)
    return {"dataset_manifest": manifest, "report": report, "episodes": outputs, "records": records}


def _build_report(rows: list[dict], rejects: list[dict], selection: dict | None) -> dict:
    corrupted = [r for r in rows if not r["clean"]]
    edits = [e for r in corrupted for e in r["edits"]]
    class_edits = [e for e in edits if e["op"] in {"class", "joint"}]
    table: dict[str, dict] = {}
    for r in sorted(rows, key=lambda r: r["domain"]):
        cell = table.setdefault(r["domain"], {s: {"clean": 0, "corrupted": 0} for s in ("dev", "test")})
        cell[r["split"]]["clean" if r["clean"] else "corrupted"] += 1
    density: dict[str, dict] = {}
    for r in sorted(rows, key=lambda r: _density_order(r["density"])):
        cell = density.setdefault(r["density"], {"episodes": 0, "dev": 0, "test": 0, "clean": 0, "corrupted": 0})
        cell["episodes"] += 1
        cell[r["split"]] += 1
        cell["clean" if r["clean"] else "corrupted"] += 1

    def solved(name: str) -> dict:
        count = sum(r[name] for r in corrupted)
        return {"corrupted_solved": count, "corrupted_episodes": len(corrupted),
                "fraction": round(count / len(corrupted), 4) if corrupted else None,
                "clean_damaged": sum(not r[name] for r in rows if r["clean"])}

    return {
        "episodes": len(rows), "clean_episodes": len(rows) - len(corrupted), "corrupted_episodes": len(corrupted),
        "split_counts": dict(sorted(Counter(r["split"] for r in rows).items())),
        "rejected_records": rejects,
        "op_distribution": {op: sum(e["op"] == op for e in edits) for op in OP_TYPES},
        "rejected_edit_candidates": dict(sorted(Counter(e["op"] for r in rows for e in r["rejected_edit_candidates"]).items())),
        "edit_modes": dict(sorted(Counter(f"{e['op']}:{e['mode']}" for e in edits if "mode" in e).items())),
        "class_edits_supercategory": {
            "edits": len(class_edits),
            "same": sum(e["same_supercategory"] is True for e in class_edits),
            "different": sum(e["same_supercategory"] is False for e in class_edits),
            "no_same_supercategory_option": sum(e["same_supercategory"] is None for e in class_edits)},
        "edits_per_episode": {str(k): v for k, v in sorted(Counter(len(r["edits"]) for r in corrupted).items())},
        "domain_split_clean": table,
        "density": density,
        "initial_q_corrupted": _distribution([r["q"] for r in corrupted]),
        "image_free_heuristics": {
            "exact_dedupe": solved("exact_dedupe"),
            "same_label_overlap_dedupe": solved("same_label_overlap_dedupe"),
            "note": "Fraction of corrupted episodes whose state equals the reference at IoU 0.75 after the rule, "
                    "without looking at the image; clean_damaged counts clean episodes the rule breaks.",
        },
        "selection": selection,
    }


def build_dataset(records: Iterable[dict], output_dir: str | Path, *, seed: int = 20261031,
                  dev_episodes: int | None = None,
                  near_duplicate_hamming: int | None = 2, scale_id: str = "pilot",
                  supercategories: dict[str, str] | None = None, force: bool = False) -> dict:
    """Materialize an isolated single-image benchmark (one episode per record).

    A record contains ``image_path, source_dataset, original_id, categories,
    annotations`` (label/bbox), plus scope/review/provenance metadata. Human review
    is never inferred from a source dataset's annotation file. Records with invalid
    geometry are rejected and listed in ``builder_private/build_report.json``.
    A selected record whose assigned corruption cannot pass QA fails the build.
    ``dev_episodes`` defaults to all but a quarter (rounded) of the accepted records.
    ``supercategories`` maps each category to its group for class edits. Per-split
    TP targets are rounded to the nearest integer; only coco500 requires every
    split and the total to fall within 10–15%, since tiny fixtures may have no
    integer count in that range.

    The destination must be new/empty; force only replaces this module's known
    generated paths. Input source images must not live inside the destination.
    """
    prepared, rejects = [], []
    for record in records:
        try:
            prepared.append(_normalise_record(record))
        except RecordRejected as error:
            rejects.append({"source_dataset": record.get("source_dataset"),
                            "original_id": str(record.get("original_id")), "reason": str(error)})
    return _materialize(prepared, rejects, output_dir, seed=seed,
                        dev_episodes=dev_episodes, near_duplicate_hamming=near_duplicate_hamming,
                        scale_id=scale_id, force=force, supercategories=supercategories)["dataset_manifest"]


def build_fixture(output_dir: str | Path, num_episodes: int = 8, seed: int = 20261031,
                  *, force: bool = False) -> dict:
    """Create exact procedural shapes for CPU integration and invariance tests.

    Images are generated once into a temporary directory and copied as immutable
    public assets.
    """
    import tempfile
    if type(num_episodes) is not int or num_episodes < 1:
        raise ValueError("num_episodes must be a positive integer")
    rng = random.Random(seed)
    records = []
    with tempfile.TemporaryDirectory(prefix="annotrepair-shapes-") as temp:
        for i in range(num_episodes):
            width, height = 480, 360
            image = Image.new("RGB", (width, height), (246, 244, 239))
            draw = ImageDraw.Draw(image)
            cells = [(28, 25), (180, 25), (332, 25), (28, 192), (180, 192), (332, 192)]
            rng.shuffle(cells)
            annotations = []
            for j in range(3 + (i % 3)):
                x0, y0 = cells[j]
                x, y = x0 + rng.randint(0, 10), y0 + rng.randint(0, 10)
                w, h = rng.randint(62, 110), rng.randint(62, 110)
                label = FIXTURE_CATEGORIES[(i + j) % 3]
                color = rng.choice([(25, 115, 210), (225, 90, 45), (40, 145, 100), (145, 75, 175)])
                # PIL's integer drawing endpoints are inclusive; half-open xywh
                # boxes therefore use xmax=x+w-1 and ymax=y+h-1.
                bounds = (x, y, x + w - 1, y + h - 1)
                if label == "rectangle":
                    draw.rectangle(bounds, fill=color)
                elif label == "circle":
                    side = min(w, h)
                    w = h = side
                    draw.ellipse((x, y, x + w - 1, y + h - 1), fill=color)
                else:
                    draw.polygon([(x, y + h - 1), (x + (w - 1) // 2, y), (x + w - 1, y + h - 1)], fill=color)
                annotations.append({"label": label, "bbox": [x, y, w, h]})
            path = Path(temp) / f"shape_{i:04d}.png"
            image.save(path, optimize=False)
            records.append({
                "image_path": str(path), "source_dataset": "procedural_shapes",
                "original_id": f"shape_{i:04d}", "original_group": f"shape_{i:04d}",
                "domain": "software_fixture", "categories": FIXTURE_CATEGORIES,
                "annotations": annotations, "complete": True,
                "review_status": "synthetic_by_construction", "ignore_policy": "none",
                "provenance": {"generator": "annotrepair.data.build_fixture", "license": "CC0-1.0",
                               "scope": "software testing; not a natural-image research dataset"},
            })
        return build_dataset(records, output_dir, seed=seed, scale_id="fixture",
                             near_duplicate_hamming=None, force=force)


# ---------------------------------------------------------------------------
# COCO


def _coco_record(im: dict, source_anns: list[dict], cat_map: dict, scope: list[str], licenses: dict,
                 image_dir: Path, source_dataset: str) -> dict:
    source_path = (image_dir / im["file_name"]).resolve()
    if not source_path.is_relative_to(image_dir.resolve()):
        raise ValueError(f"Unsafe image file_name in source metadata for id={im['id']}: {im['file_name']!r}")
    anns = [{"label": cat_map[a["category_id"]], "bbox": list(a["bbox"])}
            for a in sorted(source_anns, key=lambda x: x["id"])]
    return {
        "image_path": str(source_path), "source_dataset": source_dataset,
        "original_id": str(im["id"]), "original_group": f"{source_dataset}:{im['id']}",
        "domain": infer_domain([a["label"] for a in anns]), "categories": scope,
        "annotations": anns, "review_status": "pending_human_review", "complete": False,
        "ignore_policy": "none",
        "provenance": {"coco_image_id": im["id"], "file_name": im["file_name"],
                       "coco_url": im.get("coco_url"), "flickr_url": im.get("flickr_url"),
                       "license": licenses.get(im.get("license")),
                       "annotation_source": "COCO Consortium", "annotation_license": "CC-BY-4.0"},
    }


def infer_domain(labels: list[str]) -> str:
    """A disclosed, coarse analysis stratum; it is not fed to the agent.

    The domain with the most matching labels wins; ties go to the earliest domain
    in ``DOMAIN_GROUPS`` order (animals_outdoors, sports_leisure, food_kitchen,
    transport_street, home_office). No matching label gives ``daily_life_other``.
    """
    counts = {name: sum(x in members for x in labels) for name, members in DOMAIN_GROUPS.items()}
    best = max(counts.values())
    return next(name for name, count in counts.items() if count == best) if best else OTHER_DOMAIN


def coco_pool(data: dict, *, min_objects: int, max_objects: int, min_box_side: float) -> tuple[list[dict], dict]:
    """Filter COCO images on annotations alone: whole images are excluded, boxes are never dropped.

    An image is excluded if any annotation is ``iscrowd``, if its object count is
    outside [min_objects, max_objects], or if any box has a side below
    ``min_box_side`` px. Returns candidates sorted by image id and the filter funnel.
    """
    cat_map = {c["id"]: c["name"] for c in data["categories"]}
    anns_by_image: dict[Any, list[dict]] = defaultdict(list)
    for ann in data["annotations"]:
        anns_by_image[ann["image_id"]].append(ann)
    excluded = Counter()
    pool = []
    for im in sorted(data["images"], key=lambda x: x["id"]):
        anns = sorted(anns_by_image[im["id"]], key=lambda a: a["id"])
        if any(a.get("iscrowd", 0) for a in anns):
            excluded["excluded_iscrowd"] += 1
        elif not min_objects <= len(anns) <= max_objects:
            excluded["excluded_object_count"] += 1
        elif any(min(a["bbox"][2], a["bbox"][3]) < min_box_side for a in anns):
            excluded["excluded_small_box"] += 1
        else:
            pool.append({"image": im, "annotations": anns, "density": density_bin(len(anns)),
                         "domain": infer_domain([cat_map[a["category_id"]] for a in anns])})
    funnel = {"images": len(data["images"]), **{k: excluded[k] for k in
              ("excluded_iscrowd", "excluded_object_count", "excluded_small_box")}, "pool": len(pool)}
    return pool, funnel


def _code_identity() -> dict:
    package = Path(__file__).resolve().parent

    def git(*args: str) -> str:
        try:
            return subprocess.run(["git", "-C", str(package), *args], check=True, capture_output=True,
                                  text=True).stdout
        except (OSError, subprocess.CalledProcessError) as error:
            detail = getattr(error, "stderr", "") or error
            raise RuntimeError(f"Recording the code version needs a git checkout of {package}: {detail}") from error

    files = {p.name: file_sha256(p) for p in sorted(package.glob("*.py"))}
    return {"git_sha": git("rev-parse", "HEAD").strip(), "git_dirty": bool(git("status", "--porcelain", "--", ".").strip()),
            "package_version": __version__, "implementation_sha256": digest(files)}


def _tree_hashes(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): file_sha256(p) for p in sorted(root.rglob("*")) if p.is_file()}


def build_coco(annotation_file: str | Path, image_dir: str | Path, output_dir: str | Path, *, seed: int,
               manifest_out: str | Path, num_episodes: int = 500, image_ids_from: str | Path | None = None,
               min_objects: int = 2, max_objects: int = 15, min_box_side: float = 16.,
               dev_episodes: int = 100,
               annotation_sha256: str | None = None,
               near_duplicate_hamming: int | None = 2, force: bool = False) -> dict:
    """Build the COCO benchmark from local annotations and images; write its manifest.

    References are the COCO source labels (``pending_human_review``). Sampling:
    equal quotas over ``DOMAINS``, density bins within a domain in pool proportion,
    seeded shuffles per (domain, bin) stratum; a rejected candidate is listed and
    replaced by the stratum's next image. ``image_ids_from`` rebuilds the exact image
    set pinned in an earlier manifest instead of sampling: every pinned image must
    pass the filter and match its pinned sha256, and its pinned episode IDs and splits are preserved; a different seed that
    changes episode IDs is rejected. A missing image is an error naming its id.
    ``annotation_sha256`` defaults to the COCO val2017 instances file.
    The manifest holds checksums and counts, never reference boxes.
    """
    annotation_file, image_dir = Path(annotation_file), Path(image_dir).resolve()
    root, manifest_out = Path(output_dir).resolve(), Path(manifest_out).resolve()
    if manifest_out.is_relative_to(root):
        raise ValueError(f"The manifest {manifest_out} must be written outside the dataset it describes ({root})")
    if type(num_episodes) is not int or num_episodes < 1:
        raise ValueError(f"num_episodes must be a positive integer, got {num_episodes!r}")
    if type(min_objects) is not int or type(max_objects) is not int or not 2 <= min_objects <= max_objects:
        raise ValueError(f"Object-count filter needs integers 2 <= min_objects <= max_objects, got "
                         f"{min_objects!r}, {max_objects!r}")
    expected_sha = COCO_VAL2017_ANNOTATIONS_SHA256 if annotation_sha256 is None else annotation_sha256
    actual_sha = file_sha256(annotation_file)
    if actual_sha != expected_sha:
        raise ValueError(f"{annotation_file} has sha256 {actual_sha}, expected {expected_sha}")
    data = json.loads(annotation_file.read_text(encoding="utf-8"))
    unnamed = [c["name"] for c in data["categories"] if not c.get("supercategory")]
    if unnamed:
        raise ValueError(f"COCO categories without supercategory: {unnamed}")
    scope = [c["name"] for c in data["categories"]]
    supercategories = {c["name"]: c["supercategory"] for c in data["categories"]}
    cat_map = {c["id"]: c["name"] for c in data["categories"]}
    licenses = {x["id"]: x for x in data.get("licenses", [])}
    filters = {"exclude_iscrowd_images": True, "min_objects": min_objects, "max_objects": max_objects,
               "min_box_side": min_box_side}
    pool, funnel = coco_pool(data, min_objects=min_objects, max_objects=max_objects, min_box_side=min_box_side)

    def prepare(candidate: dict) -> dict:
        im = candidate["image"]
        record = _coco_record(im, candidate["annotations"], cat_map, scope, licenses, image_dir, "COCO2017")
        if not Path(record["image_path"]).is_file():
            raise FileNotFoundError(f"COCO image id={im['id']} ({im['file_name']}) is missing from {image_dir}")
        r = _normalise_record(record)
        if (r["width"], r["height"]) != (im["width"], im["height"]):
            raise RecordRejected(f"image is {r['width']}x{r['height']} but COCO declares {im['width']}x{im['height']}")
        return r

    quotas = _allocate(dict.fromkeys(DOMAINS, 1), num_episodes)
    prepared: list[dict] = []
    pinned_episodes = None
    if image_ids_from is None:
        rejects = []
        for domain in DOMAINS:
            members = [c for c in pool if c["domain"] == domain]
            if len(members) < quotas[domain]:
                raise ValueError(f"Domain {domain} has {len(members)} filtered images, below its quota {quotas[domain]}")
            bins = {b: [c for c in members if c["density"] == b]
                    for b in sorted({c["density"] for c in members}, key=_density_order)}
            bin_quota = _allocate({b: len(v) for b, v in bins.items()}, quotas[domain])
            for b, stratum in bins.items():
                random.Random(f"{seed}:sample:{domain}:{b}").shuffle(stratum)
                accepted = 0
                for candidate in stratum:
                    if accepted == bin_quota[b]:
                        break
                    try:
                        prepared.append(prepare(candidate))
                        accepted += 1
                    except RecordRejected as error:
                        rejects.append({"coco_image_id": candidate["image"]["id"], "reason": str(error)})
                if accepted < bin_quota[b]:
                    raise ValueError(f"Stratum {domain}/{b}: only {accepted} acceptable images for quota "
                                     f"{bin_quota[b]} (pool {len(stratum)})")
    else:
        pinned = load_json(image_ids_from)
        if pinned.get("format") != MANIFEST_FORMAT:
            raise ValueError(f"{image_ids_from} is not a {MANIFEST_FORMAT} manifest")
        if pinned["source"]["annotation_sha256"] != actual_sha:
            raise ValueError(f"{image_ids_from} pins images of annotations {pinned['source']['annotation_sha256']}, "
                             f"not {actual_sha}")
        entries = pinned["images"]
        ids = [e["coco_image_id"] for e in entries]
        if len(ids) != num_episodes or len(set(ids)) != len(ids):
            raise ValueError(f"{image_ids_from} pins {len(ids)} images ({len(set(ids))} unique); "
                             f"num_episodes is {num_episodes}")
        pinned_episodes = {str(e["coco_image_id"]): e for e in pinned["episodes"]}
        if len(pinned_episodes) != num_episodes:
            raise ValueError("Pinned manifest episode mapping is incomplete or has duplicate image IDs")
        by_id = {c["image"]["id"]: c for c in pool}
        for entry in entries:
            candidate = by_id.get(entry["coco_image_id"])
            if candidate is None:
                raise ValueError(f"Pinned image id={entry['coco_image_id']} does not pass the filter {filters}")
            try:
                r = prepare(candidate)
            except RecordRejected as error:
                raise ValueError(f"Pinned image id={entry['coco_image_id']} was rejected: {error}") from error
            if r["asset_sha256"] != entry["sha256"]:
                raise ValueError(f"Image id={entry['coco_image_id']} ({entry['file_name']}) has sha256 "
                                 f"{r['asset_sha256']}, pinned {entry['sha256']}")
            prepared.append(r)
        rejects = pinned["selection_rejects"]
    selected = Counter((r["domain"], density_bin(len(r["annotations"]))) for r in prepared)
    pooled = Counter((c["domain"], c["density"]) for c in pool)
    selection = {"filter": filters, "funnel": funnel, "domains": {
        d: {"pool": sum(v for (dd, _), v in pooled.items() if dd == d), "quota": quotas[d],
            "density": {b: {"pool": pooled[(d, b)], "selected": selected[(d, b)]}
                        for b in sorted({b for dd, b in pooled if dd == d}, key=_density_order)}}
        for d in DOMAINS}}
    scale_id = f"coco{num_episodes}"
    built = _materialize(prepared, rejects, root, seed=seed, dev_episodes=dev_episodes,
                         near_duplicate_hamming=near_duplicate_hamming, scale_id=scale_id, force=force,
                         selection=selection, supercategories=supercategories, pinned_episodes=pinned_episodes)
    hashes = _tree_hashes(root)
    expected = dict(hashes)
    episodes = []
    for e in built["episodes"]:
        entry = {"episode_id": e["episode_id"], "image_id": e["image_id"],
                 "coco_image_id": int(e["original_id"]), "split": e["split"]}
        for kind in ("input", "reference", "asset"):
            entry[kind], entry[f"{kind}_sha256"] = e[kind], hashes.pop(e[kind])
        episodes.append(entry)
    dm = built["dataset_manifest"]
    manifest = {
        "format": MANIFEST_FORMAT, "dataset_id": scale_id, "code": _code_identity(),
        "source": {"dataset": "COCO2017", "annotation_file": annotation_file.name,
                   "annotation_sha256": actual_sha, "images_in_annotation_file": len(data["images"])},
        "filter": filters, "pool": funnel,
        "build": {"seed": seed, "num_episodes": num_episodes,
                  "dev_episodes": dev_episodes, "near_duplicate_hamming": near_duplicate_hamming,
                  "corruption": corruption_config()},
        "counts": {"episodes": dm["episodes"], "clean": dm["clean_episodes"], "corrupted": dm["corrupted_episodes"],
                   "split": dict(sorted(dm["split_counts"].items())), "rejected_candidates": len(rejects)},
        "images": sorted(({"coco_image_id": r["provenance"]["coco_image_id"], "file_name": r["provenance"]["file_name"],
                           "sha256": r["asset_sha256"]} for r in built["records"]), key=lambda x: x["coco_image_id"]),
        "selection_rejects": rejects,
        "episodes": episodes,
        "files": hashes,
        "tree_sha256": digest(expected),
    }
    _dump(manifest_out, manifest)
    report = built["report"]
    return {"output": str(root), "manifest": str(manifest_out), "pool": funnel, "episodes": dm["episodes"],
            "clean": dm["clean_episodes"], "corrupted": dm["corrupted_episodes"], "split": manifest["counts"]["split"],
            "rejected_candidates": len(rejects), "initial_object_metrics": report["initial_object_metrics"],
            "repair_calls": report["repair_calls"], "op_distribution": report["op_distribution"],
            "edits_per_episode": report["edits_per_episode"], "initial_q_corrupted": report["initial_q_corrupted"],
            "image_free_heuristics": {k: v["fraction"] for k, v in report["image_free_heuristics"].items()
                                      if isinstance(v, dict)},
            "tree_sha256": manifest["tree_sha256"]}


def verify_dataset(dataset: str | Path, manifest_path: str | Path) -> dict:
    """Re-hash every file of ``dataset`` against a ``build_coco`` manifest; raise on any difference.

    Missing, unexpected and changed files are all errors, and the manifest's own
    file list must match its ``tree_sha256``.
    """
    root = Path(dataset).resolve()
    manifest = load_json(manifest_path)
    if manifest.get("format") != MANIFEST_FORMAT:
        raise ValueError(f"{manifest_path} is not a {MANIFEST_FORMAT} manifest")
    expected = dict(manifest["files"])
    for episode in manifest["episodes"]:
        for kind in ("input", "reference", "asset"):
            if episode[kind] in expected:
                raise ValueError(f"{manifest_path} lists {episode[kind]} twice")
            expected[episode[kind]] = episode[f"{kind}_sha256"]
    if digest(expected) != manifest["tree_sha256"]:
        raise ValueError(f"{manifest_path} file list does not match its tree_sha256 (the manifest was edited)")
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory {root} does not exist")
    actual = _tree_hashes(root)
    missing = sorted(expected.keys() - actual.keys())
    unexpected = sorted(actual.keys() - expected.keys())
    changed = sorted(p for p in expected.keys() & actual.keys() if expected[p] != actual[p])
    if missing or unexpected or changed:
        raise ValueError(f"Dataset {root} does not match {manifest_path}: {len(missing)} missing {missing[:5]}, "
                         f"{len(unexpected)} unexpected {unexpected[:5]}, {len(changed)} changed {changed[:5]}")
    return {"dataset": str(root), "manifest": str(Path(manifest_path).resolve()), "verified_files": len(expected),
            "episodes": len(manifest["episodes"]), "tree_sha256": manifest["tree_sha256"]}
