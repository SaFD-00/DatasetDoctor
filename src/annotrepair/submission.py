"""Validate and score final-state JSON submissions against the official dataset."""
from __future__ import annotations

from pathlib import Path

from .common import load_json
from .dataset_verification import verify_dataset
from .evaluation import review_gate
from .matching import match_annotations
from .path_contract import safe_path
from .schemas import SUBMISSION_SCHEMA, validate_annotations, validate_input, validate_schema
from .source_semantics import match_annotations as match_source_annotations

IOU_THRESHOLD = 0.75
MAX_TOOL_CALLS = 30
MAX_WALL_TIME_S = 500


def _official_inputs(dataset: Path) -> dict[str, dict]:
    input_root = dataset / "input"
    expected = load_json(dataset / "benchmark.json")["scale"]["num_episodes"]
    if type(expected) is not int or expected < 1:
        raise ValueError(f"Invalid official benchmark episode count: {expected!r}")
    episodes = load_json(input_root / "episodes.json")["episodes"]
    if not isinstance(episodes, list) or len(episodes) != expected:
        raise ValueError(f"The official episode manifest must contain exactly {expected} test episodes")
    inputs = {}
    for entry in episodes:
        episode_id = entry["episode_id"]
        if entry.get("split") != "test":
            raise ValueError(f"Official episode {episode_id!r} is outside the test split")
        path = safe_path(dataset, entry["input"])
        if not path.is_relative_to(input_root / "episodes"):
            raise ValueError(f"Official episode {episode_id!r} input must be inside input/episodes")
        public = load_json(path)
        validate_input(public)
        if public["episode_id"] != episode_id or episode_id in inputs:
            raise ValueError(f"Duplicate or mismatched official episode ID {episode_id!r}")
        inputs[episode_id] = public
    return inputs


def _scored_references(dataset: Path, public: dict) -> list[dict]:
    episode_id = public["episode_id"]
    if Path(episode_id).name != episode_id:
        raise ValueError(f"Invalid official episode ID {episode_id!r}")
    reference = load_json(safe_path(dataset / "ground_truth", f"episodes/{episode_id}/reference.json"))
    if reference["episode_id"] != episode_id or reference["image_id"] != public["image"]["id"]:
        raise ValueError(f"Official reference binding mismatch for episode {episode_id!r}")
    effective, _, _ = review_gate(reference, allow_unreviewed=False)
    annotations = effective["state"]["annotations"]
    semantics = effective.get("source_semantics")
    if semantics is None:
        raise ValueError(f"Official reference for episode {episode_id!r} lacks source semantics")
    # Match an empty state to select the source profile's scored reference units.
    indices = match_source_annotations([], annotations, IOU_THRESHOLD, semantics)["unmatched_references"]
    scored = [annotations[index] for index in indices]
    if not scored:
        raise ValueError(f"Official reference for episode {episode_id!r} has no scored units")
    validate_annotations(scored, public)
    return scored


def evaluate_submission(dataset: str | Path, submission: str | Path) -> dict:
    """Return the complete submission score, or reject malformed or unbound data."""
    try:
        payload = load_json(submission)
        validate_schema(payload, SUBMISSION_SCHEMA)
    except RecursionError as error:
        raise ValueError(f"Submission JSON nesting is too deep: {submission}") from error
    root = Path(dataset).resolve()
    verification = verify_dataset(root)
    if verification["mode"] != "collected_benchmark":
        raise ValueError(f"Submission requires an official dataset with a verified manifest: {root}")
    fingerprint = verification["binding"]["manifest_sha256"]
    if payload["dataset_fingerprint"] != fingerprint:
        raise ValueError(f"Submission dataset_fingerprint does not match the official manifest SHA-256 ({fingerprint})")

    inputs = _official_inputs(root)
    if len(payload["episodes"]) != len(inputs):
        raise ValueError(f"Submission must contain exactly {len(inputs)} official episodes, got {len(payload['episodes'])}")
    submitted = {}
    for row in payload["episodes"]:
        episode_id = row["episode_id"]
        if episode_id in submitted:
            raise ValueError(f"Duplicate submission episode_id {episode_id!r}")
        if episode_id not in inputs:
            raise ValueError(f"Unknown submission episode_id {episode_id!r}")
        public = inputs[episode_id]
        if row["image_id"] != public["image"]["id"]:
            raise ValueError(f"Submission image_id does not match the official input for episode {episode_id!r}")
        try:
            validate_annotations(row["annotations"], public)
        except ValueError as error:
            raise ValueError(f"Invalid annotations for submission episode {episode_id!r}: {error}") from error
        submitted[episode_id] = row

    results = []
    for episode_id, public in inputs.items():
        row = submitted[episode_id]
        references = _scored_references(root, public)
        annotations = row["annotations"]
        # True-positive cardinality is symmetric. Put the smaller source set on
        # the row side of the assignment to keep large submissions manageable.
        tp = match_annotations(references, annotations, IOU_THRESHOLD)["tp"]
        fp, fn = len(annotations) - tp, len(references) - tp
        within_budget = 1 <= row["tool_calls"] <= MAX_TOOL_CALLS and row["wall_time_s"] <= MAX_WALL_TIME_S
        results.append({**{k: v for k, v in row.items() if k != "annotations"},
                        "tp": tp, "fp": fp, "fn": fn, "within_budget": within_budget,
                        "episode_success": fp == fn == 0 and row["termination"] == "finished" and within_budget})
    successful = sum(row["episode_success"] for row in results)
    return {"dataset_fingerprint": fingerprint, "num_episodes": len(results),
            "successful_episodes": successful, "episode_success_rate": successful / len(results), "episodes": results}
