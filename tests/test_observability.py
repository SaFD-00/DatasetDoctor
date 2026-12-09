from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from PIL import Image

from annotrepair.agents import BaseAgent, DatasetDoctorAgent
from annotrepair.common import PROTOCOL_VERSION, canonical_json, digest, write_json
from annotrepair.models import ModelResponse, ScriptedBackend
from annotrepair.observability import SessionStore
from annotrepair.runner import run_episode
from annotrepair.schemas import DEFAULT_CONFIG


@pytest.fixture
def fixture(tmp_path):
    assets = tmp_path / "assets"
    assets.mkdir()
    Image.new("RGB", (64, 48), "white").save(assets / "test.png")
    public = {"episode_id": "ep", "task": "Audit annotations", "image": {"id": "im", "file": "assets/test.png", "width": 64, "height": 48},
              "categories": ["red", "blue"], "documents": {},
              "state": {"annotations": [{"id": "a0", "label": "red", "bbox": [5, 5, 20, 20]}]}}
    return tmp_path, public


class FinishAgent(BaseAgent):
    def act(self, last_result=None, image=None, *, observation=None):
        return {"tool": "finish", "arguments": {}}


class ScriptAgent(FinishAgent):
    def reset(self, public_input, schemas=None):
        super().reset(public_input, schemas)
        self.actions = iter([
            {"tool": "create_annotation", "arguments": {"label": "red", "bbox": [1, 1, 3, 3]}},
            {"tool": "edit_annotation", "arguments": {"annotation_id": "a0", "label": "blue"}},
            {"tool": "delete_annotation", "arguments": {"annotation_id": "n_0001"}},
            {"tool": "edit_annotation", "arguments": {"annotation_id": "missing", "label": "blue"}},
            {"tool": "revert", "arguments": {"revision": 1}},
            {"tool": "create_annotation", "arguments": {"label": "blue", "bbox": [10, 10, 3, 3]}},
            {"tool": "finish", "arguments": {}},
        ])

    def act(self, last_result=None, image=None, *, observation=None):
        return next(self.actions)


def test_replay_actions_reverts_errors_delivery_and_artifact(fixture):
    root, public = fixture
    episode = root / "run" / "ep"
    run_episode(public, copy.deepcopy(DEFAULT_CONFIG), root, episode, ScriptAgent())
    store = SessionStore(root)
    listed = store.list_sessions(query="audit", status="completed")
    assert [entry["id"] for entry in listed] == ["run/ep"]
    assert listed[0]["agent"] == "DatasetDoctor" and "baseline" not in listed[0]
    session = store.load_session("run/ep")
    results = [e for e in session.events if e["kind"] == "result"]
    create, edit, delete, error, revert, branch, finish = results
    assert error["result"]["status"] == "error"
    assert session.snapshot(error["seq"])["state"] == session.snapshot(delete["seq"])["state"]
    assert session.snapshot(error["seq"])["state_history"] == session.snapshot(delete["seq"])["state_history"]
    assert session.snapshot(edit["seq"])["state"][0]["label"] == "blue"
    assert session.snapshot(revert["seq"])["state"][0]["label"] == "red"
    assert [a["number"] for a in session.snapshot(revert["seq"])["action_history"]] == [1, 5]
    assert len(session.snapshot(revert["seq"])["action_audit"]) == 5
    old = session.snapshot(edit["seq"])["current_state"]
    new = session.snapshot(branch["seq"])["current_state"]
    assert old["revision"] == new["revision"] == 2
    assert old["seq"] != new["seq"] and old["state_sha256"] != new["state_sha256"]
    assert [a["id"] for a in session.snapshot(branch["seq"])["state"]] == ["a0", "n_0001", "n_0002"]
    for seq in range(len(session.events) + 1):
        snap = session.snapshot(seq)
        assert snap["initial_state"] == public["state"]["annotations"]
        assert len(snap["state_history"]) == snap["revision"]
        assert snap["current_state"]["state_sha256"] == digest(snap["state"])
    observation = next(e for e in session.events if e["kind"] == "observation")
    artifact = observation["observation"]["image"]["asset_ref"]
    assert session.snapshot(observation["seq"] - 1)["artifacts"] == ["input_image"]
    assert artifact in session.snapshot(observation["seq"])["artifacts"]
    assert store.safe_artifact_path("run/ep", artifact).is_file()
    assert any(e["kind"] == "delivery" and e["observation_id"] for e in session.events)
    assert session.snapshot(len(session.events))["resources"]["tool_calls"] == 7
    assert session.snapshot(0)["resources"] is None
    session.public_input["state"]["annotations"].clear()
    session.snapshot(0)["initial_state"].clear()
    assert session.snapshot(0)["initial_state"] == public["state"]["annotations"]
    with pytest.raises(ValueError):
        store.safe_artifact_path("run/ep", "../assets/test.png")
    (episode / artifact).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="Observation artifact SHA-256"):
        store.safe_artifact_path("run/ep", artifact)
    (episode / artifact).unlink()
    (episode / artifact).symlink_to(root / "assets" / "test.png")
    with pytest.raises(ValueError, match="Symlink"):
        store.safe_artifact_path("run/ep", artifact)


def test_seed_written_before_agent_and_historical_unavailable(fixture):
    root, public = fixture
    episode = root / "run" / "ep"

    class SeedCheckingAgent(FinishAgent):
        def act(self, last_result=None, image=None, *, observation=None):
            assert json.loads((episode / "session.json").read_text())["public_input"] == public
            assert (episode / "input_image").read_bytes() == (root / "assets" / "test.png").read_bytes()
            return super().act(last_result, image, observation=observation)

    run_episode(public, copy.deepcopy(DEFAULT_CONFIG), root, episode, SeedCheckingAgent())
    seed = json.loads((episode / "session.json").read_text())
    seed["started_at"] = "2026-11-02T15:30:00+00:00"
    write_json(episode / "session.json", seed)
    store = SessionStore(root)
    assert len(store.list_sessions(since="2026-11-03", until="2026-11-03")) == 1
    assert not store.list_sessions(until="2026-11-02")
    (episode / "session.json").unlink()
    historical = store.load_session("run/ep")
    assert not historical.descriptor["replay_available"]
    assert "session.json" in historical.descriptor["replay_unavailable_reason"]
    assert historical.snapshot(len(historical.events))["state"] is None
    assert historical.snapshot(0)["diff"] is None
    assert historical.snapshot(0)["initial_state"] is None
    assert historical.snapshot(0)["replay_unavailable_reason"] == historical.descriptor["replay_unavailable_reason"]


def test_crash_tail_and_integrity_errors(fixture):
    root, public = fixture
    episode = root / "ep"
    run_episode(public, copy.deepcopy(DEFAULT_CONFIG), root, episode, FinishAgent())
    store = SessionStore(root)
    path = episode / "trajectory.jsonl"
    original = path.read_bytes()
    with path.open("ab") as stream:
        stream.write(b'{"seq":')
    assert store.load_session("ep").events
    path.write_bytes(original + b'{"seq":}\n')
    with pytest.raises(ValueError, match="trajectory.jsonl"):
        store.load_session("ep")
    for pending in (b'{"ok": fal', b'{"x":1,', b'{"seq":123}', b'garbage'):
        path.write_bytes(original + pending)
        assert len(store.load_session("ep").events) == len(original.splitlines())
    events = [json.loads(line) for line in original.splitlines()]
    events[0]["episode_id"] = "tampered"
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n")
    with pytest.raises(ValueError, match="hash chain"):
        store.load_session("ep")


def test_model_turns_are_bound_to_usage_not_future(fixture):
    root, public = fixture

    class ThinkingBackend(ScriptedBackend):
        def generate(self, messages):
            response = super().generate(messages)
            return ModelResponse(response.text, input_tokens=10, output_tokens=4, thinking_text="thinking")

    backend = ThinkingBackend([{"tool": "finish", "arguments": {}}])
    episode = root / "ep"
    run_episode(public, copy.deepcopy(DEFAULT_CONFIG), root, episode, DatasetDoctorAgent(backend))
    session = SessionStore(root).load_session("ep")
    usage = next(e for e in session.events if e["kind"] == "model_usage")
    assert session.snapshot(usage["seq"] - 1)["model_turns"] == []
    snapshot = session.snapshot(usage["seq"])
    assert snapshot["model_turns"][0]["thinking_text"] == "thinking"
    assert snapshot["model_usage"][0]["input_tokens"] == 10
    turn = snapshot["model_turns"][0]
    assert turn["observation_id"] == usage["observation_id"]
    assert "Current State" in turn["user_text"] and "Action History" in turn["user_text"]
    sidecar = episode / "model_turns.jsonl"
    bound = json.loads(sidecar.read_text())
    bound["turn"]["observation_id"] = "future"
    sidecar.write_text(canonical_json(bound) + "\n")
    with pytest.raises(ValueError, match="model observation binding"):
        SessionStore(root).load_session("ep")


def test_private_roots_and_symlinks_not_discovered(fixture):
    root, public = fixture
    run_episode(public, copy.deepcopy(DEFAULT_CONFIG), root, root / "actual", FinishAgent())
    (root / "data").mkdir()
    (root / "data" / "hidden").symlink_to(root / "actual", target_is_directory=True)
    (root / "alias").symlink_to(root / "actual", target_is_directory=True)
    store = SessionStore(root)
    assert [item["id"] for item in store.list_sessions()] == ["actual"]
    with pytest.raises(ValueError):
        store.load_session("alias")
    with pytest.raises(ValueError):
        SessionStore(root / "data")


@pytest.mark.parametrize("private", ["raw", "ground_truth", "build_metadata"])
def test_collection_and_benchmark_private_roots_not_discovered(fixture, private):
    root, public = fixture
    run_episode(public, copy.deepcopy(DEFAULT_CONFIG), root, root / private / "hidden", FinishAgent())
    assert SessionStore(root).list_sessions() == []
    with pytest.raises(ValueError):
        SessionStore(root / private)
    with pytest.raises(ValueError):
        SessionStore(root).load_session(f"{private}/hidden")


def test_cache_reloads_changes_and_preserves_errors(fixture):
    root, public = fixture
    episode = root / "ep"
    run_episode(public, copy.deepcopy(DEFAULT_CONFIG), root, episode, FinishAgent())
    store = SessionStore(root)
    first = store.load_session("ep")
    assert store.load_session("ep") is first
    path = episode / "trajectory.jsonl"
    with path.open("ab") as stream:
        stream.write(b'{"seq":')
    assert store.load_session("ep") is not first
    with path.open("ab") as stream:
        stream.write(b'}\n')
    with pytest.raises(ValueError, match="Invalid JSONL"):
        store.load_session("ep")


def test_seed_mismatch_fails_instead_of_inventing_state(fixture):
    root, public = fixture
    episode = root / "ep"
    run_episode(public, copy.deepcopy(DEFAULT_CONFIG), root, episode, FinishAgent())
    seed_path = episode / "session.json"
    seed = json.loads(seed_path.read_text())
    seed["public_input"]["state"]["annotations"][0]["label"] = "blue"
    write_json(seed_path, seed)
    with pytest.raises(ValueError, match="seed does not match"):
        SessionStore(root).load_session("ep")
    seed["format"] = "unknown"
    write_json(seed_path, seed)
    with pytest.raises(ValueError, match="Unrecognized session seed format"):
        SessionStore(root).list_sessions()


def test_listing_reads_only_start_and_final_events_and_detail_checks_full_chain(fixture):
    root, public = fixture
    episode = root / "ep"
    run_episode(public, copy.deepcopy(DEFAULT_CONFIG), root, episode, FinishAgent())
    path = episode / "trajectory.jsonl"
    original = path.read_text().splitlines()
    lines = list(original)
    lines[1] = "malformed"
    path.write_text("\n".join(lines) + "\n")
    store = SessionStore(root)
    assert store.list_sessions()[0]["event_count"] == len(lines)
    assert not store._cache
    with pytest.raises(ValueError, match="Invalid JSONL"):
        store.load_session("ep")
    lines = list(original)
    lines[0] = "malformed"
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="Invalid first JSONL event"):
        SessionStore(root).list_sessions()


def test_concurrent_usage_and_turn_append_produces_consistent_prefix(fixture, monkeypatch):
    import annotrepair.observability as observability
    from annotrepair.common import canonical_json, digest

    root, public = fixture
    episode = root / "ep"
    run_episode(public, copy.deepcopy(DEFAULT_CONFIG), root, episode, FinishAgent())
    path = episode / "trajectory.jsonl"
    previous = json.loads(path.read_text().splitlines()[-1])
    usage = {"seq": previous["seq"] + 1, "kind": "model_usage", "episode_id": "ep", "image_id": "im",
             "elapsed_s": previous["elapsed_s"], "previous_hash": previous["event_hash"],
             "usage": {"input_tokens": 3, "output_tokens": 2, "elapsed_s": 0.1, "peak_vram_mb": None}}
    usage["event_hash"] = digest(usage)
    original_read = observability._jsonl
    interleaved = False

    def read_with_append(read_path):
        nonlocal interleaved
        result = original_read(read_path)
        if not interleaved:
            interleaved = True
            with path.open("a") as stream:
                stream.write(canonical_json(usage) + "\n")
            with (episode / "model_turns.jsonl").open("a") as stream:
                stream.write(canonical_json({"seq": usage["seq"], "turn": {"text": "answer"}}) + "\n")
        return result

    monkeypatch.setattr(observability, "_jsonl", read_with_append)
    store = SessionStore(root)
    first = store.load_session("ep")
    assert first.events[-1]["seq"] == usage["seq"]
    assert first.snapshot(usage["seq"])["model_turns"] == []
    second = store.load_session("ep")
    assert second.snapshot(usage["seq"])["model_turns"] == [{"text": "answer"}]


def test_original_image_available_at_seq_zero_without_dataset(fixture):
    root, public = fixture
    original = (root / "assets" / "test.png").read_bytes()
    episode = root / "run" / "ep"
    run_episode(public, copy.deepcopy(DEFAULT_CONFIG), root, episode, ScriptAgent())
    (root / "assets" / "test.png").unlink()
    store = SessionStore(root)
    session = store.load_session("run/ep")
    first = session.snapshot(0)
    assert first["image_artifact"] == "input_image"
    assert first["image"] == {"width": 64, "height": 48}
    assert first["artifacts"] == ["input_image"]
    image_path = store.safe_artifact_path("run/ep", first["image_artifact"])
    assert image_path.read_bytes() == original
    with Image.open(image_path) as image:
        assert image.size == (64, 48)
    assert session.snapshot(len(session.events))["image_artifact"] == first["image_artifact"]


def test_original_image_hash_and_start_binding_are_checked(fixture):
    root, public = fixture
    episode = root / "ep"
    run_episode(public, copy.deepcopy(DEFAULT_CONFIG), root, episode, FinishAgent())
    store = SessionStore(root)
    (episode / "input_image").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        store.safe_artifact_path("ep", "input_image")
    seed_path = episode / "session.json"
    seed = json.loads(seed_path.read_text())
    seed["image_sha256"] = "0" * 64
    write_json(seed_path, seed)
    with pytest.raises(ValueError, match="image artifact binding"):
        store.load_session("ep")


def test_historical_seed_without_original_image_has_no_source_artifact(fixture):
    root, public = fixture
    episode = root / "ep"
    run_episode(public, copy.deepcopy(DEFAULT_CONFIG), root, episode, ScriptAgent())
    seed_path = episode / "session.json"
    seed = json.loads(seed_path.read_text())
    seed.pop("image_artifact")
    seed.pop("image_sha256")
    write_json(seed_path, seed)
    store = SessionStore(root)
    session = store.load_session("ep")
    first = session.snapshot(0)
    assert first["image_artifact"] is None
    assert first["image"] == {"width": 64, "height": 48}
    assert first["artifacts"] == []
    assert any(path.startswith("observations/") for path in session.snapshot(len(session.events))["artifacts"])
    with pytest.raises(ValueError, match="not recorded"):
        store.safe_artifact_path("ep", "input_image")


def _rewrite_protocol(path: Path, version: str) -> None:
    """Rewrite the start event's protocol_version and re-chain every event hash."""
    events = [json.loads(line) for line in path.read_text().splitlines()]
    events[0]["protocol_version"] = version
    previous = "0" * 64
    for event in events:
        event["previous_hash"] = previous
        event.pop("event_hash")
        event["event_hash"] = digest(event)
        previous = event["event_hash"]
    path.write_text("".join(canonical_json(event) + "\n" for event in events))


def test_other_protocol_session_is_listed_without_replay_and_with_an_explicit_reason(fixture):
    root, public = fixture
    episode = root / "run" / "ep"
    run_episode(public, copy.deepcopy(DEFAULT_CONFIG), root, episode, ScriptAgent())
    _rewrite_protocol(episode / "trajectory.jsonl", "1.0")
    store = SessionStore(root)
    listed = store.list_sessions()
    assert [entry["id"] for entry in listed] == ["run/ep"]
    reason = listed[0]["replay_unavailable_reason"]
    assert listed[0]["replay_available"] is False and listed[0]["status"] == "completed"
    assert "'1.0'" in reason and repr(PROTOCOL_VERSION) in reason
    session = store.load_session("run/ep")
    assert session.descriptor["replay_available"] is False
    assert session.descriptor["replay_unavailable_reason"] == reason
    for seq in range(len(session.events) + 1):
        snapshot = session.snapshot(seq)
        assert snapshot["state"] is None and snapshot["diff"] is None
        assert snapshot["replay_available"] is False and snapshot["replay_unavailable_reason"] == reason
    final = session.snapshot(len(session.events))
    assert final["image_artifact"] == "input_image"
    observations = [path for path in final["artifacts"] if path.startswith("observations/")]
    assert final["artifacts"][0] == "input_image" and len(observations) == 7
    assert store.safe_artifact_path("run/ep", observations[0]).is_file()
    assert store.safe_artifact_path("run/ep", "input_image").is_file()


def test_budget_and_stall_termination_remain_visible_only_at_the_recorded_prefix(fixture):
    from annotrepair.dashboard import budget_telemetry, replay_status

    root, public = fixture

    class InvalidAgent(FinishAgent):
        def act(self, last_result=None, image=None, *, observation=None):
            return {"tool": "delete_annotation", "arguments": {"annotation_id": "missing"}}

    config = copy.deepcopy(DEFAULT_CONFIG)
    config["budget"]["max_tool_calls"] = 2
    run_episode(public, config, root, root / "budget", InvalidAgent())
    budget_session = SessionStore(root).load_session("budget")
    final = budget_session.snapshot(len(budget_session.events))
    assert budget_telemetry(final)["termination"] == "budget_exceeded"
    assert budget_telemetry(final)["tool_calls_used"] == 2
    assert replay_status(final) == "failed"
    before = budget_session.snapshot(len(budget_session.events) - 2)
    assert budget_telemetry(before)["termination"] is None and before["resources"] is None
    assert before["state"] == public["state"]["annotations"]

    backend = ScriptedBackend([{"tool": "delete_annotation", "arguments": {"annotation_id": "missing"}}] * 8)
    exported = run_episode(public, copy.deepcopy(DEFAULT_CONFIG), root, root / "stall", DatasetDoctorAgent(backend))
    assert exported["agent_metadata"]["stall_guard_used"] is True
    session = SessionStore(root).load_session("stall")
    snapshot = session.snapshot(len(session.events))
    assert budget_telemetry(snapshot)["termination"] == "finished"
    assert budget_telemetry(snapshot)["tool_calls_used"] == 9
    assert len(snapshot["action_audit"]) == 9 and not snapshot["state_history"]
    assert all(entry["result"]["status"] == "error" for entry in snapshot["action_audit"][:-1])
    assert snapshot["state"] == public["state"]["annotations"]


@pytest.mark.parametrize("limits", [{"max_tool_calls": 20, "max_wall_time_s": 300},
                                   {"max_tool_calls": 2, "max_wall_time_s": 12}])
def test_recorded_budget_limits_and_pending_call_prefix(fixture, limits):
    from annotrepair.dashboard import budget_telemetry

    root, public = fixture
    config = copy.deepcopy(DEFAULT_CONFIG)
    config["budget"].update(limits)
    episode = root / "ep"
    run_episode(public, config, root, episode, FinishAgent())
    session = SessionStore(root).load_session("ep")
    assert session.snapshot(0)["budget_limits"] == limits
    call = next(event for event in session.events if event["kind"] == "call")
    before = budget_telemetry(session.snapshot(call["seq"] - 1))
    pending = budget_telemetry(session.snapshot(call["seq"]))
    assert before["tool_calls_remaining"] == limits["max_tool_calls"]
    assert pending["tool_calls_used"] == 1
    assert pending["tool_calls_remaining"] == limits["max_tool_calls"] - 1
    assert pending["max_tool_calls"] == limits["max_tool_calls"]
    assert pending["max_wall_time_s"] == limits["max_wall_time_s"]


def test_seed_budget_and_config_tampering_fail_and_legacy_limits_are_unknown(fixture):
    from annotrepair.dashboard import budget_telemetry

    root, public = fixture
    episode = root / "ep"
    run_episode(public, copy.deepcopy(DEFAULT_CONFIG), root, episode, FinishAgent())
    path = episode / "session.json"
    original = json.loads(path.read_text())
    budget_tampered = copy.deepcopy(original)
    budget_tampered["budget"]["max_tool_calls"] = 1
    write_json(path, budget_tampered)
    with pytest.raises(ValueError, match="seed budget does not match recorded config"):
        SessionStore(root).load_session("ep")
    config_tampered = copy.deepcopy(original)
    config_tampered["config"]["budget"]["max_wall_time_s"] = 12
    config_tampered["budget"] = copy.deepcopy(config_tampered["config"]["budget"])
    write_json(path, config_tampered)
    with pytest.raises(ValueError, match="seed config does not match trajectory start"):
        SessionStore(root).load_session("ep")
    legacy = copy.deepcopy(original)
    del legacy["config"]
    # A budget without the hash-bound config cannot establish authentic limits.
    write_json(path, legacy)
    assert SessionStore(root).load_session("ep").snapshot(0)["budget_limits"] is None
    del legacy["budget"]
    write_json(path, legacy)
    session = SessionStore(root).load_session("ep")
    snapshot = session.snapshot(len(session.events))
    assert snapshot["budget_limits"] is None
    telemetry = budget_telemetry(snapshot)
    assert telemetry["max_tool_calls"] is None and telemetry["max_wall_time_s"] is None
    assert telemetry["tool_calls_remaining"] is None
