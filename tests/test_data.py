"""Build-time safety/regression checks, not model-performance tests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from annotrepair.data import POLICY_TEXT, build_dataset, build_fixture, file_sha256, observed_counts
from annotrepair.matching import bbox_iou


EXPECTED_POLICY = ("Annotate each visible object belonging to the listed categories exactly once. "
                   "All annotation boxes presented to the agent and all boxes emitted by the agent use full-image "
                   "normalized xyxy coordinates: [x1, y1, x2, y2], integers from 0 to 1000, origin at the top-left "
                   "of the full image. The agent harness converts to and from the dataset's pixel xywh format. "
                   "Do not annotate out-of-scope classes. This base profile has no ignore regions.")


def load(path):
    return json.loads(Path(path).read_text())


def record(tmp_path, name="one", *, complete=False):
    p = tmp_path / f"{name}.png"
    Image.new("RGB", (100, 100), "white").save(p)
    return {"image_path": str(p), "source_dataset": "source", "original_id": name,
            "original_group": name, "categories": ["cat", "dog"],
            "annotations": [{"label": "cat", "bbox": [10, 10, 20, 20]},
                            {"label": "dog", "bbox": [50, 50, 20, 20]}],
            "complete": complete, "review_status": "pending_human_review"}


def test_fixture_reproducible_and_has_observed_controls(tmp_path):
    first, second = tmp_path / "a", tmp_path / "b"
    manifest = build_fixture(first, num_episodes=8, seed=51)
    build_fixture(second, num_episodes=8, seed=51)
    assert manifest["images"] == manifest["episodes"] == 8
    assert manifest["official_natural_image_benchmark_ready"] is False
    for path in first.rglob("*"):
        if path.is_file():
            assert file_sha256(path) == file_sha256(second / path.relative_to(first))
    qa = load(first / "builder_private/observed_qa.json")["episodes"]
    assert any(x["tp"] == 0 for x in qa)
    assert all(x["min_repair_calls"] + 1 <= 30 and x["repair_calls_upper_bound"] + 1 <= 30 for x in qa)
    assert all((x["fp"], x["fn"]) == (x["expected_fp"], x["expected_fn"]) for x in qa)
    assert all(x["fp"] + x["fn"] > 0 for x in qa if not x["observed_clean"])
    histories = [load(x) for x in sorted((first / "builder_private/generation_logs").glob("*.json"))]
    assert sum(h["profile"] == "clean" for h in histories) == manifest["observed_clean_episodes"]
    assert all(h["edits"] for h in histories if h["profile"] == "corrupted")
    report = load(first / "builder_private/build_report.json")
    assert report["rejected_records"] == [] and report["corrupted_episodes"] + report["clean_episodes"] == 8
    for split in ("dev", "test"):
        metrics = report["initial_object_metrics"][split]
        assert metrics["tp"] == (metrics["gt"] + 4) // 8


def test_built_fixture_exposes_single_annotation_tools_and_execution_budget(tmp_path):
    from annotrepair.schemas import validate_config

    root = tmp_path / "fixture"
    build_fixture(root)
    config = load(root / "benchmark.json")
    validate_config(config)
    assert config["tools"] == ["create_annotation", "edit_annotation", "delete_annotation", "revert", "finish"]
    assert config["budget"] == {"max_tool_calls": 30, "max_wall_time_s": 500}
    assert "recheck_policy" not in config


def test_public_private_boundary_and_reference_ids(tmp_path):
    root = tmp_path / "fixture"
    build_fixture(root)
    public_manifest = load(root / "public/episodes.json")
    private_manifest = load(root / "evaluator_private/episodes.json")
    assert len(public_manifest["episodes"]) == len(private_manifest["episodes"]) == 8
    for item in public_manifest["episodes"]:
        p = load(root / item["input"])
        r = load(root / f"evaluator_private/episodes/{item['episode_id']}/reference.json")
        assert isinstance(p["image"], dict) and "images" not in p
        assert p["image"]["file"].startswith("assets/im_")
        assert set(p["image"]["metadata"]) == {"document_ids"}
        assert not {"operations", "profile", "seed", "generation_logs", "original_id"} & set(r)
        assert r["scope"]["complete"] is True
        assert r["scope"]["review_status"] == "synthetic_by_construction"
        assert all(a["id"].startswith("g_") for a in r["state"]["annotations"])
        assert not {a["id"] for a in p["state"]["annotations"]} & {a["id"] for a in r["state"]["annotations"]}


def test_pixel_duplicates_never_cross_splits(tmp_path):
    a = record(tmp_path, "a")
    b = record(tmp_path, "b")  # Different names, identical pixels.
    c = record(tmp_path, "c")
    Image.new("RGB", (100, 100), "blue").save(c["image_path"])
    root = tmp_path / "built"
    manifest = build_dataset([a, b, c], root, dev_episodes=1, near_duplicate_hamming=None)
    episodes = load(root / "evaluator_private/episodes.json")["episodes"]
    assert manifest["episodes"] == 3 and manifest["group_count"] == 2
    assert manifest["split_counts"] == {"dev": 1, "test": 2}
    groups = {}
    for e in episodes:
        groups.setdefault(e["original_group"], set()).add(e["split"])
    assert all(len(values) == 1 for values in groups.values())
    provenance = {p["original_id"]: p for p in load(root / "builder_private/provenance.json")["images"]}
    assert provenance["a"]["split_group"] == provenance["b"]["split_group"] != provenance["c"]["split_group"]
    assert provenance["a"]["split"] == provenance["b"]["split"] == "test"


def test_pending_source_is_not_promoted_implicitly(tmp_path):
    r = record(tmp_path)
    m = build_dataset([r], tmp_path / "draft")
    assert not m["official_natural_image_benchmark_ready"]
    ref = load(tmp_path / "draft/evaluator_private/episodes/ep_000001/reference.json")
    assert ref["scope"]["complete"] is False
    with pytest.raises(ValueError, match="Completeness"):
        build_dataset([dict(r, complete=True)], tmp_path / "fake")


@pytest.mark.parametrize("box", [[False, 0, 10, 10], [0, 0, float("nan"), 10], [90, 0, 20, 10], [0, 0, 0, 10]])
def test_invalid_source_geometry_is_not_silently_clipped(tmp_path, box):
    r = record(tmp_path)
    r["annotations"][0]["bbox"] = box
    with pytest.raises(ValueError, match="Invalid annotation"):
        build_dataset([r], tmp_path / "invalid")
    # One bad record is rejected with its reason; the rest of the build continues.
    good = record(tmp_path, "good")
    manifest = build_dataset([r, good], tmp_path / "partial")
    assert manifest["episodes"] == 1 and manifest["rejected_records"] == 1
    rejected = load(tmp_path / "partial/builder_private/build_report.json")["rejected_records"]
    assert rejected == [{"source_dataset": "source", "original_id": "one", "reason": "Invalid annotation 0 in one"}]


def test_observed_qa_matches_outcomes_not_history():
    target = [{"label": "cat", "bbox": [0, 0, 10, 10]}]
    same = [{"id": "different", "label": "cat", "bbox": [0, 0, 10, 10]}]
    assert observed_counts(same, target) == {"tp": 1, "fp": 0, "fn": 0, "q": 1.0, "observed_clean": True}
    assert observed_counts(same * 2, target)["fp"] == 1
    assert observed_counts([], [])["q"] == 1.0
    assert observed_counts([{"label": "dog", "bbox": [50, 50, 10, 10]}], target)["fn"] == 1
    # Review repro SC-07: exact IoU 3/4 evaluates to 0.7499999999999998 in floats;
    # QA must judge it with the scorer's tolerant threshold, i.e. as a match.
    a, b = [57.0, 19.98, 30.1, 176.6], [57.0, 19.98, 30.1, 132.45]
    assert bbox_iou(a, b) < .75
    assert observed_counts([{"label": "cat", "bbox": a}], [{"label": "cat", "bbox": b}])["tp"] == 1


def test_existing_destination_requires_explicit_force(tmp_path):
    root = tmp_path / "fixture"
    build_fixture(root, num_episodes=2)
    with pytest.raises(FileExistsError):
        build_fixture(root, num_episodes=2)
    (root / "owner-note.txt").write_text("Keep unrelated content")
    build_fixture(root, num_episodes=3, force=True)
    assert (root / "owner-note.txt").read_text() == "Keep unrelated content"


def test_every_episode_carries_the_normalized_xyxy_policy_document(tmp_path):
    assert POLICY_TEXT == EXPECTED_POLICY
    build_dataset([record(tmp_path)], tmp_path / "generic")
    build_dataset([dict(record(tmp_path, "own"), policy="A record cannot replace the policy.")], tmp_path / "own")
    build_fixture(tmp_path / "fixture", num_episodes=2)
    for root in (tmp_path / "generic", tmp_path / "own", tmp_path / "fixture"):
        inputs = sorted((root / "public/episodes").glob("ep_*/input.json"))
        assert inputs
        for path in inputs:
            public = load(path)
            assert public["documents"] == {"policy_1": {"kind": "annotation_policy", "text": EXPECTED_POLICY}}
            assert public["image"]["metadata"] == {"document_ids": ["policy_1"]}


def test_tiny_fixture_uses_nearest_integer_not_impossible_percentage(tmp_path):
    root = tmp_path / "tiny"
    manifest = build_dataset([record(tmp_path)], root)
    metrics = manifest["initial_object_metrics"]
    assert metrics["all"]["gt"] == 2
    assert metrics["all"]["tp"] == 0
    assert metrics["all"]["tp_over_gt"] == 0
    assert metrics["all"]["tp_over_input"] in (0, None)
    qa = load(root / "builder_private/observed_qa.json")["episodes"][0]
    assert qa["min_repair_calls"] == max(qa["fp"], qa["fn"])
    assert qa["repair_calls_upper_bound"] + 1 <= 30


def test_fixture_split_quota_precision_and_repair_budget(tmp_path):
    root = tmp_path / "fixture"
    manifest = build_fixture(root, num_episodes=40, seed=20261031)
    metrics = manifest["initial_object_metrics"]
    for split in ("dev", "test"):
        values = metrics[split]
        assert values["tp"] == (values["gt"] + 4) // 8
        assert .10 <= values["tp_over_gt"] <= .15
        assert values["tp_over_input"] == values["tp"] / values["input"]
    assert metrics["all"]["gt"] == metrics["dev"]["gt"] + metrics["test"]["gt"]
    assert metrics["all"]["tp"] == metrics["dev"]["tp"] + metrics["test"]["tp"]
    report = load(root / "builder_private/build_report.json")
    assert report["repair_calls"]["episodes_over_budget_with_finish"] == 0
    assert report["repair_calls"]["max_constructive_repairs"] + 1 <= 30
    assert all(report["op_distribution"][kind] > 0 for kind in ("missing", "class", "localization", "joint", "duplicate", "spurious"))
