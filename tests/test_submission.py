"""Submission validation and scoring over sealed test corpora."""
from copy import deepcopy
import json
import shutil
from zipfile import ZipFile

import pytest
from PIL import Image

from annotrepair.cli import main
from annotrepair.common import digest, file_sha256, load_json, write_json
from annotrepair.dataset_verification import MANIFEST_FORMAT, DatasetVerificationError
from annotrepair.schemas import DEFAULT_CONFIG, SUBMISSION_SCHEMA
from annotrepair.submission import evaluate_submission


@pytest.fixture(scope="module")
def official(tmp_path_factory):
    return make_official(tmp_path_factory.mktemp("submission-dataset"), 500)


def make_official(root, count):
    assets = root / "input/assets"
    assets.mkdir(parents=True)
    Image.new("RGB", (100, 100)).save(assets / "image.png")
    config = deepcopy(DEFAULT_CONFIG)
    config["scale"].update(id="collected", num_episodes=count)
    write_json(root / "benchmark.json", config)
    entries, rows = [], []
    cat = {"id": "r_cat", "label": "cat", "bbox": [10, 10, 40, 40]}
    dog = {"id": "r_dog", "label": "dog", "bbox": [60, 60, 20, 20]}
    crowd = {"id": "r_crowd", "label": "cat", "bbox": [60, 10, 20, 20]}
    for index in range(count):
        episode_id, image_id = f"ep{index:03}", f"im{index:03}"
        input_path = f"input/episodes/{episode_id}/input.json"
        entries.append({"episode_id": episode_id, "split": "test", "input": input_path})
        write_json(root / input_path, {
            "episode_id": episode_id, "task": "Repair annotations",
            "image": {"id": image_id, "file": "assets/image.png", "width": 100, "height": 100},
            "categories": ["cat", "dog"], "documents": {}, "state": {"annotations": []},
        })
        references = [cat, dog]
        roles = {"r_cat": "instance", "r_dog": "group_region"}
        semantics = {"source_key": "coco", "profile_version": "1", "roles": roles}
        prediction = references
        if index == 8:
            references = [cat, dog, crowd]
            roles["r_crowd"] = "crowd_region"
        if index in (9, 10):
            semantics.update(source_key="visdrone", ignore_regions=[{"label": None, "bbox": cat["bbox"]}])
            prediction = [dog]
        write_json(root / "ground_truth/episodes" / episode_id / "reference.json", {
            "episode_id": episode_id, "image_id": image_id,
            "evaluation_basis": "source_annotation_reconstruction", "automated_validation": "passed",
            "annotation_coverage": "source_declared", "scope": {"review_status": "not_reviewed"},
            "source_semantics": semantics, "state": {"annotations": references},
        })
        rows.append({"episode_id": episode_id, "image_id": image_id,
                     "annotations": [{**deepcopy(a), "id": "p_" + a["id"]} for a in prediction],
                     "termination": "finished", "tool_calls": 1, "wall_time_s": 0})
    write_json(root / "input/episodes.json", {"episodes": entries})
    fingerprint = seal(root)
    return root, {"format": "annotrepair-submission-v1", "dataset_fingerprint": fingerprint, "episodes": rows}


def seal(root):
    manifest = root / "dataset_manifest.json"
    files = {p.relative_to(root).as_posix(): file_sha256(p) for p in root.rglob("*") if p.is_file() and p != manifest}
    write_json(manifest, {"format": MANIFEST_FORMAT, "files": files, "tree_sha256": digest(files),
                          "source_policy_fingerprint": "a" * 64})
    return file_sha256(manifest)


@pytest.mark.parametrize("count", [60, 500])
def test_evaluate_submission_cli_scores_every_official_episode(official, tmp_path, capsys, count):
    dataset, template = official if count == 500 else make_official(tmp_path / "dataset", count)
    payload = deepcopy(template)
    rows = payload["episodes"]
    rows[0].update(tool_calls=30, wall_time_s=500)
    rows[0]["annotations"][0]["bbox"][2] = 30  # Exactly 0.75 IoU.
    rows[1]["annotations"][0]["bbox"][2] = 29.99
    rows[2].update(termination="timeout", tool_calls=0, wall_time_s=501)
    rows[3].update(tool_calls=0)
    rows[4].update(tool_calls=31)
    rows[5].update(wall_time_s=500.001)
    rows[6]["annotations"].append({**rows[6]["annotations"][0], "id": "duplicate_box"})
    rows[7]["annotations"][0]["label"] = "dog"
    rows[8]["annotations"].append({"id": "crowd_box", "label": "cat", "bbox": [60, 10, 20, 20]})
    rows[10]["annotations"].append({"id": "ignored_box", "label": "cat", "bbox": [10, 10, 40, 40]})
    rows[11].update(termination="interrupted")
    rows[12].update(termination="agent_error")
    rows[13].update(termination="budget_exceeded")
    rows[14].update(annotations=[])
    payload["episodes"].reverse()
    path = tmp_path / "submission.json"
    write_json(path, payload)

    assert main(["evaluate-submission", "--dataset", str(dataset), "--submission", str(path)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["dataset_fingerprint"] == template["dataset_fingerprint"]
    assert result["num_episodes"] == len(result["episodes"]) == count
    assert result["successful_episodes"] == count - 13
    assert result["episode_success_rate"] == (count - 13) / count
    scored = result["episodes"]
    assert [r["episode_id"] for r in scored] == [r["episode_id"] for r in template["episodes"]]
    assert [(r["tp"], r["fp"], r["fn"], r["episode_success"]) for r in scored[:15]] == [
        (2, 0, 0, True), (1, 1, 1, False), (2, 0, 0, False), (2, 0, 0, False), (2, 0, 0, False),
        (2, 0, 0, False), (2, 1, 0, False), (1, 1, 1, False), (2, 1, 0, False), (1, 0, 0, True),
        (1, 1, 0, False), (2, 0, 0, False), (2, 0, 0, False), (2, 0, 0, False), (0, 0, 2, False),
    ]
    assert [r["within_budget"] for r in scored[:6]] == [True, True, False, False, False, False]


def test_submission_episode_count_is_bound_to_verified_benchmark(tmp_path):
    dataset, payload = make_official(tmp_path / "dataset", 60)
    path = tmp_path / "submission.json"
    for rows in (payload["episodes"][:-1], payload["episodes"] + [payload["episodes"][0]]):
        write_json(path, {**payload, "episodes": rows})
        with pytest.raises(ValueError, match="Submission must contain exactly 60 official episodes"):
            evaluate_submission(dataset, path)

    config = load_json(dataset / "benchmark.json")
    config["scale"]["num_episodes"] = 61
    write_json(dataset / "benchmark.json", config)
    write_json(path, {**payload, "dataset_fingerprint": seal(dataset)})
    with pytest.raises(ValueError, match="official episode manifest must contain exactly 61"):
        evaluate_submission(dataset, path)


@pytest.mark.parametrize(("field", "value"), [
    ("tool_calls", True), ("tool_calls", 1.0), ("tool_calls", -1),
    ("wall_time_s", True), ("wall_time_s", -0.1), ("wall_time_s", float("inf")),
    ("termination", "unknown"), ("bbox", [10, 10, 40, float("nan")]),
    ("bbox", [10, 10, 40, True]), ("bbox", [90, 10, 40, 40]), ("bbox", [0, 0, 0, 40]),
    ("label", "unknown"), ("id", "p_r_dog"),
    ("episode_id", "ep001"), ("episode_id", "unknown"), ("image_id", "im001"),
])
def test_submission_rejects_malformed_row(official, tmp_path, field, value):
    dataset, template = official
    payload = deepcopy(template)
    row = payload["episodes"][0]
    target = row["annotations"][0] if field in {"bbox", "label", "id"} else row
    target[field] = value
    path = tmp_path / "submission.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError):
        evaluate_submission(dataset, path)


def test_submission_rejects_wrong_shape_and_manifest_binding(official, tmp_path, capsys):
    dataset, template = official
    path = tmp_path / "submission.json"
    for overrides in ({"format": "annotrepair-submission-v2"}, {"episodes": template["episodes"][:-1]},
                      {"episodes": template["episodes"] + template["episodes"][:1]},
                      {"dataset_fingerprint": load_json(dataset / "dataset_manifest.json")["tree_sha256"]}):
        write_json(path, {**template, **overrides})
        with pytest.raises(ValueError):
            evaluate_submission(dataset, path)
    assert main(["evaluate-submission", "--dataset", str(dataset), "--submission", str(path)]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "official manifest SHA-256" in captured.err


def test_submission_rejects_tampered_tree(official, tmp_path):
    dataset, payload = official
    copy = shutil.copytree(dataset, tmp_path / "dataset")
    reference_path = copy / "ground_truth/episodes/ep000/reference.json"
    reference_path.write_bytes(reference_path.read_bytes() + b" ")
    path = tmp_path / "submission.json"
    write_json(path, payload)
    with pytest.raises(DatasetVerificationError, match="tree verification failed"):
        evaluate_submission(copy, path)


def test_submission_requires_plain_utf8_json(official, tmp_path):
    dataset, payload = official
    raw = json.dumps(payload)
    path = tmp_path / "submission.json"
    for invalid in (raw.encode("utf-16"), b'{"format": 0, "format": 1}', b"[" * 2000):
        path.write_bytes(invalid)
        with pytest.raises(ValueError):
            evaluate_submission(dataset, path)
    with ZipFile(path, "w") as archive:
        archive.writestr("submission.json", raw)
    with pytest.raises(ValueError):
        evaluate_submission(dataset, path)


def test_cli_exports_submission_schema(tmp_path):
    assert main(["schemas", "--output", str(tmp_path)]) == 0
    assert load_json(tmp_path / "submission.schema.json") == SUBMISSION_SCHEMA
