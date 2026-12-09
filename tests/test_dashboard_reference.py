"""Dashboard GT binding is independent of agent execution and replay exports."""
from copy import deepcopy

import pytest
from PIL import Image

from annotrepair.agents import BaseAgent
from annotrepair.common import digest, load_json, write_json
from annotrepair.dashboard_reference import ReferenceStore
from annotrepair.observability import SessionStore
from annotrepair.runner import run_episode
from annotrepair.schemas import DEFAULT_CONFIG


@pytest.fixture
def bound_reference(tmp_path):
    dataset, runs = tmp_path / "dataset", tmp_path / "runs"
    (dataset / "public/assets").mkdir(parents=True)
    Image.new("RGB", (64, 48), "white").save(dataset / "public/assets/image.png")
    public = {"episode_id": "ep", "task": "Audit annotations",
              "image": {"id": "im", "file": "assets/image.png", "width": 64, "height": 48},
              "categories": ["cat", "dog"], "documents": {},
              "state": {"annotations": [{"id": "a1", "label": "cat", "bbox": [5, 5, 20, 20]}]}}
    reference = {"episode_id": "ep", "image_id": "im",
                 "state": {"annotations": [{"id": "g1", "label": "dog", "bbox": [5, 5, 20, 20]}]},
                 "scope": {"review_status": "pending_human_review", "complete": False}}
    write_json(dataset / "public/episodes/ep/input.json", public)
    write_json(dataset / "evaluator_private/episodes/ep/reference.json", reference)

    class Finish(BaseAgent):
        def act(self, last_result=None, image=None, *, observation=None):
            return {"tool": "finish", "arguments": {}}

    run_episode(public, deepcopy(DEFAULT_CONFIG), dataset / "public", runs / "run/ep", Finish())
    write_json(runs / "run/run_manifest.json", {"episodes": [
        {"episode_id": "ep", "reference_fingerprint": digest(reference)}]})
    return dataset, runs, reference


def test_load_pending_reference_without_scoring_or_changing_session(bound_reference):
    dataset, runs, reference = bound_reference
    session = SessionStore(runs).load_session("run/ep")
    before = session.snapshot(len(session.events))
    assert ReferenceStore(dataset).load_reference(session) == {
        "annotations": reference["state"]["annotations"], "review_status": "pending_human_review",
        "complete": False, "run_reference_verified": True}
    assert session.snapshot(len(session.events)) == before
    assert "reference" not in before and "ground_truth" not in before
    assert session.public_input["state"]["annotations"][0]["label"] == "cat"


def test_current_benchmark_reference_uses_its_own_assets(bound_reference, tmp_path):
    import shutil

    dataset, runs, reference = bound_reference
    benchmark = tmp_path / "benchmark"
    shutil.copytree(dataset / "public", benchmark / "input")
    shutil.copytree(dataset / "evaluator_private", benchmark / "ground_truth")
    write_json(benchmark / "input/episodes.json", {"episodes": [{"episode_id": "ep", "input": "input/episodes/ep/input.json"}]})
    session = SessionStore(runs).load_session("run/ep")
    assert ReferenceStore(benchmark).load_reference(session)["annotations"] == reference["state"]["annotations"]
    Image.new("RGB", (64, 48), "black").save(benchmark / "input/assets/image.png")
    with pytest.raises(ValueError, match="image SHA-256"):
        ReferenceStore(benchmark).load_reference(session)


@pytest.mark.parametrize("target,change,message", [
    ("public/episodes/ep/input.json", lambda d: d.update(task="different input"), "input does not match"),
    ("evaluator_private/episodes/ep/reference.json", lambda d: d.update(image_id="different"), "binding mismatch"),
    ("evaluator_private/episodes/ep/reference.json", lambda d: d["scope"].update(complete=True), "fingerprint mismatch"),
])
def test_reference_rejects_binding_drift(bound_reference, target, change, message):
    dataset, runs, _ = bound_reference
    path = dataset / target
    document = load_json(path)
    change(document)
    write_json(path, document)
    with pytest.raises(ValueError, match=message):
        ReferenceStore(dataset).load_reference(SessionStore(runs).load_session("run/ep"))


def test_reference_rejects_changed_image(bound_reference):
    dataset, runs, _ = bound_reference
    Image.new("RGB", (64, 48), "black").save(dataset / "public/assets/image.png")
    with pytest.raises(ValueError, match="image SHA-256"):
        ReferenceStore(dataset).load_reference(SessionStore(runs).load_session("run/ep"))


def test_reference_without_run_fingerprint_is_explicit_and_validates_boxes(bound_reference):
    dataset, runs, reference = bound_reference
    write_json(runs / "run/run_manifest.json", {})
    session = SessionStore(runs).load_session("run/ep")
    assert ReferenceStore(dataset).load_reference(session)["run_reference_verified"] is False
    reference["state"]["annotations"][0]["bbox"] = [0, 0, 100, 100]
    write_json(dataset / "evaluator_private/episodes/ep/reference.json", reference)
    with pytest.raises(ValueError, match="Invalid original-pixel"):
        ReferenceStore(dataset).load_reference(session)


def test_reference_missing_seed_or_file_is_explicit(bound_reference):
    dataset, runs, _ = bound_reference
    store = SessionStore(runs)
    (dataset / "evaluator_private/episodes/ep/reference.json").unlink()
    with pytest.raises(FileNotFoundError):
        ReferenceStore(dataset).load_reference(store.load_session("run/ep"))
    (runs / "run/ep/session.json").unlink()
    with pytest.raises(ValueError, match="No session.json"):
        ReferenceStore(dataset).load_reference(store.load_session("run/ep"))


def test_reference_paths_reject_traversal_and_symlinks(bound_reference):
    dataset, runs, _ = bound_reference
    reader = ReferenceStore(dataset)
    with pytest.raises(ValueError, match="relative paths"):
        reader._path("../outside.json")
    target = dataset / "evaluator_private/episodes/ep/reference.json"
    original = target.read_bytes()
    target.unlink()
    outside = dataset.parent / "reference.json"
    outside.write_bytes(original)
    target.symlink_to(outside)
    with pytest.raises(ValueError, match="Symlink|escapes"):
        reader.load_reference(SessionStore(runs).load_session("run/ep"))
