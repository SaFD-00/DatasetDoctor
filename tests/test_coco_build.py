"""Corruption engine, generation QA, COCO build/rebuild and manifest verification.

Uses a tiny synthetic COCO JSON and noise images in tmp_path, never the real cache.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import random

import pytest
from PIL import Image

from annotrepair import __version__, data
from annotrepair.cli import main, validate_dataset
from annotrepair.data import (DOMAINS, OP_EXPECTED, OP_TYPES, POLICY_TEXT, RecordRejected, build_coco,
                              build_dataset, corrupt_annotations, file_sha256, infer_domain, qa_problem,
                              verify_dataset)
from annotrepair.matching import bbox_iou, match_annotations

CATEGORIES = [(1, "person", "person"), (2, "umbrella", "accessory"), (3, "dog", "animal"), (4, "cat", "animal"),
              (5, "kite", "sports"), (6, "skis", "sports"), (7, "pizza", "food"), (8, "cup", "kitchen"),
              (9, "car", "vehicle"), (10, "bus", "vehicle"), (11, "chair", "furniture"), (12, "tv", "electronic")]
DOMAIN_CATEGORY_IDS = {"animals_outdoors": (3, 4), "sports_leisure": (5, 6), "food_kitchen": (7, 8),
                       "transport_street": (9, 10), "home_office": (11, 12), "daily_life_other": (1, 2)}
WIDTH, HEIGHT = 200, 150  # a 4x3 grid of 50 px cells, one object per cell


def load(path):
    return json.loads(Path(path).read_text())


def tree(root: Path) -> dict:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def write_coco(tmp_path: Path) -> tuple[Path, Path]:
    """Four filter-passing images per domain (2, 3, 5, 6 objects) plus one image per exclusion rule."""
    rng = random.Random(7)
    image_dir = tmp_path / "val"
    image_dir.mkdir()
    images, annotations = [], []

    def add(image_id, objects, crowd=False):
        name = f"{image_id:012d}.jpg"
        Image.frombytes("RGB", (WIDTH, HEIGHT), rng.randbytes(WIDTH * HEIGHT * 3)).save(image_dir / name, quality=75)
        images.append({"id": image_id, "file_name": name, "width": WIDTH, "height": HEIGHT, "license": 1})
        for category, box in objects:
            annotations.append({"id": len(annotations) + 1, "image_id": image_id, "category_id": category,
                                "bbox": box, "iscrowd": int(crowd), "area": box[2] * box[3]})

    def objects(category_ids, n, size=(30, 40)):
        return [(category_ids[k % 2], [cell % 4 * 50 + rng.randint(2, 8), cell // 4 * 50 + rng.randint(2, 8),
                                       rng.randint(*size), rng.randint(*size)])
                for k, cell in enumerate(rng.sample(range(12), n))]

    image_id = 100
    for category_ids in DOMAIN_CATEGORY_IDS.values():
        for n in (2, 3, 5, 6):
            add(image_id, objects(category_ids, n))
            image_id += 1
    add(900, objects((3, 4), 3), crowd=True)
    add(901, objects((3, 4), 1))
    add(902, objects((3, 4), 3, size=(10, 12)))
    path = tmp_path / "instances.json"
    path.write_text(json.dumps({"images": images, "annotations": annotations,
                                "licenses": [{"id": 1, "name": "test-only", "url": ""}],
                                "categories": [{"id": i, "name": n, "supercategory": s} for i, n, s in CATEGORIES]}))
    return path, image_dir


def build(tmp_path: Path, name: str, **overrides) -> dict:
    annotations, images = tmp_path / "instances.json", tmp_path / "val"
    options = dict(seed=5, manifest_out=tmp_path / f"{name}.json", num_episodes=12, dev_episodes=4,
                   annotation_sha256=file_sha256(annotations))
    options.update(overrides)
    return build_coco(annotations, images, tmp_path / name, **options)


def grid_target(rng: random.Random, n: int, labels: list[str]) -> list[dict]:
    cells = rng.sample(range(48), n)  # 8x6 grid of 80 px cells on 640x480
    return [{"label": rng.choice(labels),
             "bbox": [c % 8 * 80 + rng.randint(2, 10), c // 8 * 80 + rng.randint(2, 10),
                      rng.randint(30, 66), rng.randint(30, 66)]} for c in cells]


def test_corruption_engine_invariants():
    labels = ["person", "dog", "cat", "car", "bus", "pizza", "cup"]
    supercategories = {"person": "person", "dog": "animal", "cat": "animal", "car": "vehicle", "bus": "vehicle",
                       "pizza": "food", "cup": "kitchen"}
    ops, modes, ks, rejected = Counter(), Counter(), Counter(), 0
    for seed in range(400):
        rng = random.Random(seed)
        n = rng.randint(2, 15)
        target = grid_target(rng, n, labels)
        try:
            retained = set(rng.sample(range(n), rng.randrange(n + 1)))
            state, edits, rejected_candidates = corrupt_annotations(target, labels, 640, 480, rng, retained_indices=retained, supercategories=supercategories)
        except RecordRejected:
            rejected += 1
            continue
        assert n - len(retained) <= len(edits) <= n - len(retained) + 1
        assert all(e["reason"] and e["attempts"] == data.EDIT_ATTEMPTS for e in rejected_candidates)
        assert len(edits) + 1 <= 20
        ks[len(edits)] += 1
        touched = [e["reference_id"] for e in edits if "reference_id" in e]
        base_touched = [e["reference_id"] for e in edits if e["op"] not in {"duplicate", "spurious"}]
        assert len(base_touched) == len(set(base_touched))
        present = Counter((a["label"], tuple(a["bbox"])) for a in state)
        untouched = [a for j, a in enumerate(target) if j in retained]
        assert all(present[(a["label"], tuple(a["bbox"]))] for a in untouched)
        for e in edits:
            ops[e["op"]] += 1
            modes[e.get("mode")] += 1
            if e["op"] == "missing":
                continue
            after = e["after"]
            assert data._valid_box(after["bbox"], 640, 480) and min(after["bbox"][2:]) >= 16
            if e["op"] in {"class", "joint"}:
                assert after["label"] != e["before"]["label"] and after["label"] in labels
            if e["op"] in {"localization", "joint"}:
                assert .30 - 1e-9 <= bbox_iou(after["bbox"], e["before"]["bbox"]) < .70
            if e["op"] == "localization":
                assert after["label"] == e["before"]["label"]
            if e["op"] == "duplicate":
                assert after["label"] == e["before"]["label"]
                assert .75 - 1e-9 <= bbox_iou(after["bbox"], e["before"]["bbox"]) <= .95 + 1e-9
            if e["op"] == "spurious":
                assert max(bbox_iou(after["bbox"], a["bbox"]) for a in target) < .1
                assert after["label"] in {a["label"] for a in target}
        fp = sum(OP_EXPECTED[e["op"]][0] for e in edits)
        fn = sum(OP_EXPECTED[e["op"]][1] for e in edits)
        assert qa_problem(state, target, fp, fn) is None
        matched = match_annotations(state, target)
        assert (matched["fp"], matched["fn"], matched["tp"]) == (fp, fn, len(retained))
        assert all(state[m["prediction_index"]]["bbox"] == target[m["reference_index"]]["bbox"]
                   for m in matched["matches"]), "every initial TP is an exact copy"
    assert set(ops) == set(OP_TYPES)
    assert {"shift", "scale", "aspect"} <= set(modes)
    assert rejected < 20


def test_engine_rejects_impossible_edits_explicitly(monkeypatch):
    target = [{"label": "cat", "bbox": [0, 0, 50, 100]}, {"label": "dog", "bbox": [50, 0, 50, 100]}]
    with pytest.raises(ValueError, match="retained_indices"):
        corrupt_annotations(target, ["cat", "dog"], 100, 100, random.Random(0), retained_indices={2})
    monkeypatch.setattr(data, "_apply_edit", lambda *args, **kwargs: (None, "impossible test candidate"))
    with pytest.raises(RecordRejected, match="failed QA.*impossible test candidate"):
        corrupt_annotations(target, ["cat", "dog"], 100, 100, random.Random(0), retained_indices=set())


def test_class_edits_prefer_same_supercategory():
    labels = ["dog", "cat", "horse", "car", "bus", "person"]
    groups = {"dog": "animal", "cat": "animal", "horse": "animal", "car": "vehicle", "bus": "vehicle",
              "person": "person"}
    rng = random.Random(0)
    draws = [data._wrong_label("dog", labels, groups, rng) for _ in range(4000)]
    assert all(label != "dog" and (groups[label] == "animal") == same for label, same in draws)
    assert .66 < sum(same for _, same in draws) / len(draws) < .74
    label, same = data._wrong_label("person", labels, groups, rng)
    assert same is None and label != "person"


def test_qa_rejects_cancelled_and_hidden_edits():
    target = [{"label": "dog", "bbox": [0, 0, 40, 40]}, {"label": "cat", "bbox": [100, 100, 40, 40]}]
    assert qa_problem([dict(a) for a in target], target, 0, 0) is None
    # Cardinality alone cannot see a localization edit with IoU in [tau, 1).
    hidden = [target[0], {"label": "cat", "bbox": [104, 100, 40, 40]}]  # IoU 36/44
    assert "in [0.75, 1)" in qa_problem(hidden, target, 0, 0)
    assert "differ from the expected 1/1" in qa_problem(hidden, target, 1, 1)
    # A "duplicate" of one object that lands on a second reference object cancels the FP.
    pair = [{"label": "dog", "bbox": [0, 0, 40, 40]}, {"label": "dog", "bbox": [4, 0, 40, 40]}]
    cancelled = [pair[0], {"label": "dog", "bbox": [3, 0, 40, 40]}]
    assert "observed FP/FN 0/0 differ from the expected 1/0" in qa_problem(cancelled, pair, 1, 0)


def test_public_ids_are_shuffled_and_gapless():
    state = [{"label": "dog", "bbox": [i * 20, 0, 18, 18], "tag": f"g{i}"} for i in range(5)]
    state.append({"label": "dog", "bbox": [0, 50, 18, 18], "tag": "e1"})
    positions = Counter()
    for seed in range(60):
        published, ids = data._publish(state, random.Random(seed))
        assert [a["id"] for a in published] == [f"a_{i:04d}" for i in range(1, 7)]
        assert sorted(ids) == sorted(a["tag"] for a in state)
        positions[ids["e1"]] += 1
    assert len(positions) == 6, "an inserted annotation is not always last"


def test_infer_domain_uses_fixed_priority():
    assert infer_domain(["dog", "chair"]) == "animals_outdoors"
    assert infer_domain(["kite", "car"]) == "sports_leisure"
    assert infer_domain(["car", "cup"]) == "food_kitchen"
    assert infer_domain(["bus", "tv"]) == "transport_street"
    assert infer_domain(["chair", "tv", "dog"]) == "home_office"
    assert infer_domain(["person", "umbrella"]) == infer_domain([]) == "daily_life_other"


def test_build_coco_selection_splits_ids_and_manifest(tmp_path):
    annotations, images = write_coco(tmp_path)
    summary = build(tmp_path, "a")
    root, manifest = tmp_path / "a", load(tmp_path / "a.json")
    assert summary["pool"] == {"images": 27, "excluded_iscrowd": 1, "excluded_object_count": 1,
                               "excluded_small_box": 1, "pool": 24}
    assert summary["episodes"] == 12 and summary["clean"] + summary["corrupted"] == 12
    assert summary["split"] == {"dev": 4, "test": 8} and summary["rejected_candidates"] == 0
    report = load(root / "builder_private/build_report.json")
    per_domain = {d: sum(n for split in cells.values() for n in split.values())
                  for d, cells in report["domain_split_clean"].items()}
    assert per_domain == dict.fromkeys(DOMAINS, 2)
    assert all(bin_["selected"] == 1 for domain in report["selection"]["domains"].values()
               for bin_ in domain["density"].values())
    assert sum(report["edits_per_episode"].values()) == summary["corrupted"]
    assert report["initial_q_corrupted"]["n"] == summary["corrupted"]
    for metrics in report["initial_object_metrics"].values():
        if metrics is not report["initial_object_metrics"]["all"]:
            assert metrics["tp"] == (metrics["gt"] + 4) // 8
    assert report["image_free_heuristics"]["exact_dedupe"]["corrupted_solved"] == 0

    assert manifest["source"] == {"dataset": "COCO2017", "annotation_file": "instances.json",
                                  "annotation_sha256": file_sha256(annotations), "images_in_annotation_file": 27}
    assert manifest["filter"] == {"exclude_iscrowd_images": True, "min_objects": 2, "max_objects": 15,
                                  "min_box_side": 16.0}
    assert manifest["build"]["seed"] == 5 and manifest["code"]["package_version"] == __version__
    assert len(manifest["code"]["git_sha"]) == 40
    assert manifest["counts"] == {"episodes": 12, "clean": summary["clean"], "corrupted": summary["corrupted"],
                                  "split": {"dev": 4, "test": 8}, "rejected_candidates": 0}
    assert len(manifest["images"]) == 12
    assert all(file_sha256(images / e["file_name"]) == e["sha256"] for e in manifest["images"])
    assert sorted(e["coco_image_id"] for e in manifest["episodes"]) == [e["coco_image_id"] for e in manifest["images"]]
    assert "bbox" not in (tmp_path / "a.json").read_text(), "the committable manifest holds no boxes"

    logs = {p.stem: load(p) for p in (root / "builder_private/generation_logs").glob("*.json")}
    for entry in manifest["episodes"]:
        public = load(root / entry["input"])
        assert public["documents"] == {"policy_1": {"kind": "annotation_policy", "text": POLICY_TEXT}}
        ids = [a["id"] for a in public["state"]["annotations"]]
        assert ids == [f"a_{i:04d}" for i in range(1, len(ids) + 1)]
        for edit in logs[entry["episode_id"]]["edits"]:
            assert (edit["annotation_id"] is None) == (edit["op"] == "missing")
            assert edit["annotation_id"] is None or edit["annotation_id"] in ids
        reference = load(root / entry["reference"])
        assert reference["scope"]["review_status"] == "pending_human_review" and not reference["scope"]["complete"]
        assert reference["metadata"]["split"] == entry["split"]
    assert validate_dataset(root)["group_split_leaks"] == 0
    assert verify_dataset(root, tmp_path / "a.json")["verified_files"] == len(tree(root))
    status = load(root / "dataset_manifest.json")["status_note"]
    assert "unreviewed COCO2017" in status and "--allow-unreviewed" in status and "clean episodes" in status
    with pytest.raises(ValueError, match="outside the dataset"):
        build(tmp_path, "inside", manifest_out=tmp_path / "inside" / "m.json")


def test_pinned_rebuild_is_byte_identical_and_checks_images(tmp_path):
    write_coco(tmp_path)
    build(tmp_path, "a")
    build(tmp_path, "b", image_ids_from=tmp_path / "a.json")
    assert tree(tmp_path / "a") == tree(tmp_path / "b")
    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()
    with pytest.raises(ValueError, match="pins 12 images"):
        build(tmp_path, "n", image_ids_from=tmp_path / "a.json", num_episodes=6)
    pinned = load(tmp_path / "a.json")["images"][0]
    image = tmp_path / "val" / pinned["file_name"]
    image.write_bytes(image.read_bytes() + b"\0")  # still decodes, different bytes
    with pytest.raises(ValueError, match=f"id={pinned['coco_image_id']} .*sha256"):
        build(tmp_path, "c", image_ids_from=tmp_path / "a.json")
    image.unlink()
    with pytest.raises(FileNotFoundError, match=f"id={pinned['coco_image_id']} "):
        build(tmp_path, "d", image_ids_from=tmp_path / "a.json")
    assert not (tmp_path / "c").exists() and not (tmp_path / "d").exists()
    with pytest.raises(FileNotFoundError, match="is missing"):
        build(tmp_path, "e", num_episodes=24)  # sampling must use every image, including the deleted one


def test_annotation_checksum_is_enforced(tmp_path):
    annotations, images = write_coco(tmp_path)
    with pytest.raises(ValueError, match="expected e8c7f790"):
        build_coco(annotations, images, tmp_path / "x", seed=5, manifest_out=tmp_path / "x.json",
                   num_episodes=12, dev_episodes=4)
    assert not (tmp_path / "x").exists()


def test_rejected_candidate_is_listed_and_replaced_not_aborted(tmp_path, monkeypatch):
    write_coco(tmp_path)
    original, calls = data._normalise_record, []

    def first_fails(record):
        calls.append(int(record["original_id"]))
        if len(calls) == 1:
            raise RecordRejected("synthetic QA failure")
        return original(record)

    monkeypatch.setattr(data, "_normalise_record", first_fails)
    summary = build(tmp_path, "a")
    assert summary["episodes"] == 12 and summary["rejected_candidates"] == 1
    manifest = load(tmp_path / "a.json")
    assert manifest["selection_rejects"] == [{"coco_image_id": calls[0], "reason": "synthetic QA failure"}]
    assert load(tmp_path / "a/builder_private/build_report.json")["rejected_records"] == manifest["selection_rejects"]
    assert calls[0] not in {e["coco_image_id"] for e in manifest["images"]}
    monkeypatch.setattr(data, "_normalise_record", original)
    build(tmp_path, "b", image_ids_from=tmp_path / "a.json")  # pinned: no resampling, same recorded rejects
    assert tree(tmp_path / "a") == tree(tmp_path / "b")


def test_legacy_builder_and_standalone_verification_are_not_cli_commands(capsys):
    for command in ("build-coco", "verify"):
        with pytest.raises(SystemExit) as stopped:
            main([command])
        assert stopped.value.code == 2
        assert "invalid choice" in capsys.readouterr().err


def test_pinned_manifest_preserves_split_and_episode_ids_without_repartition(tmp_path, monkeypatch):
    write_coco(tmp_path)
    build(tmp_path, "a")
    pinned = load(tmp_path / "a.json")
    first_dev = next(e for e in pinned["episodes"] if e["split"] == "dev")
    first_test = next(e for e in pinned["episodes"] if e["split"] == "test")
    first_dev["split"], first_test["split"] = "test", "dev"
    modified = tmp_path / "split-pin.json"
    modified.write_text(json.dumps(pinned))
    def cannot_repartition(*args):
        raise AssertionError("Pinned datasets must not recompute the split")
    monkeypatch.setattr(data, "_assign_splits", cannot_repartition)
    build(tmp_path, "pinned", image_ids_from=modified)
    rebuilt = load(tmp_path / "pinned.json")
    for old, new in zip(pinned["episodes"], rebuilt["episodes"]):
        assert (new["episode_id"], new["image_id"], new["coco_image_id"], new["split"]) == (
            old["episode_id"], old["image_id"], old["coco_image_id"], old["split"])
        old_ref = load(tmp_path / "a" / old["reference"])
        new_ref = load(tmp_path / "pinned" / new["reference"])
        assert new_ref["state"] == old_ref["state"]
        assert (tmp_path / "a" / old["asset"]).read_bytes() == (tmp_path / "pinned" / new["asset"]).read_bytes()


def test_pinned_manifest_rejects_seed_that_changes_episode_identity(tmp_path):
    write_coco(tmp_path)
    build(tmp_path, "a")
    with pytest.raises(ValueError, match="does not preserve episode/image IDs"):
        build(tmp_path, "different", image_ids_from=tmp_path / "a.json", seed=6)


def test_impossible_optional_extra_is_recorded_without_changing_tp_quota():
    target = [{"label": "cat", "bbox": [0, 0, 100, 100]}, {"label": "dog", "bbox": [0, 0, 100, 100]}]
    state, edits, rejected = corrupt_annotations(target, ["cat", "dog"], 100, 100, random.Random(4), retained_indices=set())
    assert any(x["op"] == "spurious" and x["reason"] for x in rejected)
    assert all(e["op"] != "spurious" for e in edits)
    assert match_annotations(state, target)["tp"] == 0


def test_candidate_rejections_are_recorded_in_private_report(tmp_path, monkeypatch):
    original = data._apply_edit
    def block_spurious(op, *args, **kwargs):
        if op == "spurious":
            return None, "no safe spurious placement"
        return original(op, *args, **kwargs)
    monkeypatch.setattr(data, "_apply_edit", block_spurious)
    data.build_fixture(tmp_path / "built", num_episodes=12, seed=51)
    root = tmp_path / "built"
    report = load(root / "builder_private/build_report.json")
    logs = [load(path) for path in (root / "builder_private/generation_logs").glob("*.json")]
    rejected = [entry for log in logs for entry in log["rejected_edit_candidates"]]
    assert any(entry["op"] == "spurious" and entry["reason"] == "no safe spurious placement" for entry in rejected)
    assert report["rejected_edit_candidates"]["spurious"] == sum(entry["op"] == "spurious" for entry in rejected)
    assert all("rejected_edit_candidates" not in load(path) for path in (root / "public/episodes").glob("*/input.json"))


def test_builder_fails_if_independent_and_evaluator_matchers_disagree(tmp_path, monkeypatch):
    original = data.match_annotations
    def forged_match(*args, **kwargs):
        result = original(*args, **kwargs)
        # Leave match pairs intact to pass candidate geometry QA while changing the final count.
        result["tp"] += 1
        return result
    monkeypatch.setattr(data, "match_annotations", forged_match)
    with pytest.raises(AssertionError, match="Independent and evaluator matching disagree"):
        data.build_fixture(tmp_path / "bad", num_episodes=2)


def test_wrong_label_cannot_hide_match_to_another_overlapping_reference():
    # A changed cat box can match the dog only after the original dog is removed.
    # The intermediate TP/FP/FN alone does not expose this latent match.
    target = [{"label": "cat", "bbox": [10, 10, 40, 40]},
              {"label": "dog", "bbox": [10, 10, 40, 40]}]
    state, edits, rejected = corrupt_annotations(target, ["cat", "dog", "bird"], 100, 100,
                                                  random.Random(10), retained_indices=set())
    matched = match_annotations(state, target)
    assert matched["tp"] == 0
    assert (matched["fp"], matched["fn"]) == (sum(OP_EXPECTED[e["op"]][0] for e in edits),
                                               sum(OP_EXPECTED[e["op"]][1] for e in edits))
    for edit in edits:
        if edit["op"] in {"class", "localization", "joint"}:
            assert all(edit["after"]["label"] != ref["label"] or
                       bbox_iou(edit["after"]["bbox"], ref["bbox"]) < data.TAU - data.IOU_EPSILON
                       for ref in target)
