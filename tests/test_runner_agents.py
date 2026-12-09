"""Single policy integration against Runner-owned state and independent replay."""
from __future__ import annotations

import copy
import json
import signal
import threading
import time
from unittest.mock import patch

import pytest
from PIL import Image

from annotrepair import environment
from annotrepair.agents import BaseAgent, DatasetDoctorAgent, Norm1000Codec
from annotrepair.integrity import verify_trajectory
from annotrepair.models import ScriptedBackend
from annotrepair.runner import run_episode
from annotrepair.schemas import DEFAULT_CONFIG


def public():
    return {"episode_id": "ep", "task": "Audit and repair this image's annotations without damaging valid content.",
            "image": {"id": "im", "file": "image.png", "width": 333, "height": 217},
            "categories": ["red", "blue"],
            "documents": {"policy": {"kind": "annotation_policy", "text": "Use original xywh pixels."}},
            "state": {"annotations": [{"id": "a0", "label": "red", "bbox": [12.5, 20.25, 100.75, 80.5]}]}}


FINISH = {"tool": "finish", "arguments": {}}
EDIT = {"tool": "edit_annotation", "arguments": {"annotation_id": "a0", "label": "blue"}}
DELETE = {"tool": "delete_annotation", "arguments": {"annotation_id": "a0"}}
CREATE = {"tool": "create_annotation", "arguments": {"label": "red", "bbox": [100, 200, 400, 700]}}


@pytest.fixture
def run(tmp_path):
    Image.new("RGB", (333, 217), "white").save(tmp_path / "image.png")
    count = 0
    def execute(responses=None, *, config=None, policy=None):
        nonlocal count
        count += 1
        output = tmp_path / f"run{count}"
        backend = ScriptedBackend(responses or [])
        agent = policy or DatasetDoctorAgent(backend)
        cfg = copy.deepcopy(config or DEFAULT_CONFIG)
        exported = run_episode(public(), cfg, tmp_path, output, agent, attestation_key=b"test-key")
        replay = verify_trajectory(cfg, public(), exported["prediction"], exported["trajectory"],
                                   run_dir=output, asset_root=tmp_path, attestation_key=b"test-key")
        assert replay["valid_trajectory"], replay
        return exported, backend, agent, output
    return execute


def calls(exported):
    return [e["action"] for e in exported["trajectory"] if e["kind"] == "call"]


def text(backend, index=-1):
    return backend.calls[index][1]["content"][0]["text"]


def test_first_turn_has_current_overlay_without_any_tool_call(run):
    exported, backend, _, _ = run([FINISH])
    assert exported["prediction"]["termination"] == "finished"
    assert calls(exported) == [FINISH]
    assert exported["resources"]["tool_calls"] == 1
    assert exported["resources"]["wall_time_s"] < DEFAULT_CONFIG["budget"]["max_wall_time_s"]
    assert [e["kind"] for e in exported["trajectory"]][:4] == ["start", "observation", "delivery", "model_usage"]
    assert len(backend.calls) == 1
    assert isinstance(backend.calls[0][1]["content"][-1]["image"], Image.Image)


def test_single_edits_apply_and_current_overlay_follows_each_success(run):
    exported, backend, _, _ = run([EDIT, DELETE, CREATE, FINISH])
    assert exported["prediction"]["final_revision"] == 3
    final = exported["prediction"]["state"]["annotations"]
    assert len(final) == 1 and final[0]["id"] == "n_0001"
    assert final[0]["bbox"] == Norm1000Codec(333, 217).decode(CREATE["arguments"]["bbox"])
    assert 'a0.label from "red" to "blue"' in text(backend, 1)
    assert "removed a0" in text(backend, 2)
    assert "created n_0001" in text(backend, 3)
    for index, messages in enumerate(backend.calls):
        assert f"The current revision is {index}." in messages[1]["content"][0]["text"]
        assert sum(i["type"] == "image" for m in messages for i in m["content"]) == 1


def test_error_keeps_state_and_provides_fresh_same_revision_overlay(run):
    missing = {"tool": "delete_annotation", "arguments": {"annotation_id": "missing"}}
    exported, backend, _, _ = run([missing, FINISH])
    assert exported["prediction"]["state"] == public()["state"]
    assert "Action 1 (fail)" in text(backend)
    assert "INVALID_EDIT" in text(backend)
    assert "revision 0 -> 0" in text(backend)
    assert "There are no earlier states." in text(backend)


def test_malformed_replies_are_actual_counted_attempts_with_raw_turns(run):
    exported, backend, _, output = run(["broken JSON", FINISH])
    assert len(calls(exported)) == 2
    assert "broken JSON" in calls(exported)[0]
    assert "broken JSON" in text(backend)
    raw = [json.loads(line) for line in (output / "model_turns.jsonl").read_text().splitlines()]
    assert raw[0]["turn"]["text"] == "broken JSON"
    assert "broken JSON" in raw[1]["turn"]["user_text"]


def test_local_regeneration_has_separate_usage_seq_same_observation_no_attempt_charge(run):
    noop = {"tool": "edit_annotation", "arguments": {"annotation_id": "a0", "label": "red"}}
    exported, backend, _, output = run([noop, EDIT, FINISH])
    assert len(calls(exported)) == 2
    assert len(backend.calls) == 3
    usage = [e for e in exported["trajectory"] if e["kind"] == "model_usage"]
    raw = [json.loads(line) for line in (output / "model_turns.jsonl").read_text().splitlines()]
    assert [r["seq"] for r in raw] == [u["seq"] for u in usage]
    assert usage[0]["observation_id"] == usage[1]["observation_id"]
    assert usage[1]["observation_id"] != usage[2]["observation_id"]
    assert "You have 30 tool calls left." in text(backend, 1)
    assert "Your last reply was not executed" in text(backend, 2)


def test_noop_retries_exhaust_to_one_runner_invalid_attempt(run):
    noop = {"tool": "edit_annotation", "arguments": {"annotation_id": "a0", "label": "red"}}
    exported, backend, _, _ = run([noop, noop, FINISH])
    assert exported["resources"]["tool_calls"] == 2
    assert len(backend.calls) == 3
    assert "changes nothing" in text(backend)


def test_revert_discards_model_branch_history_and_reuses_revision_with_fresh_id(run):
    actions = [CREATE, DELETE, {"tool": "revert", "arguments": {"revision": 0}}, CREATE, FINISH]
    exported, backend, _, _ = run(actions)
    assert exported["prediction"]["final_revision"] == 1
    assert [a["id"] for a in exported["prediction"]["state"]["annotations"]] == ["a0", "n_0002"]
    reverted = text(backend, 3)
    assert "- Action 1" not in reverted and "- Action 2" not in reverted
    assert "Action 3 (success): revert restored revision 0 from revision 2" in reverted
    assert "Discarded action 1: create_annotation" in reverted
    assert "Discarded action 2: delete_annotation" in reverted
    assert "There are no earlier states." in reverted
    assert "Action 4 (success)" in text(backend)
    assert len([e for e in exported["trajectory"] if e["kind"] == "call"]) == 5


def test_stall_eight_failed_runner_attempts_forces_finish_without_generate(run):
    missing = {"tool": "delete_annotation", "arguments": {"annotation_id": "missing"}}
    exported, backend, agent, _ = run([missing] * 8)
    assert exported["prediction"]["termination"] == "finished"
    assert len(backend.calls) == 8 and len(calls(exported)) == 9
    assert agent.stall_guard_used
    assert len([e for e in exported["trajectory"] if e["kind"] == "observation"]) == 9
    assert len([e for e in exported["trajectory"] if e["kind"] == "model_usage"]) == 8


def test_thirtieth_call_is_reserved_for_finish_even_when_progress_continues(run):
    responses = [CREATE] * 29
    exported, backend, agent, _ = run(responses)
    assert exported["prediction"]["termination"] == "finished"
    assert exported["resources"]["tool_calls"] == 30
    assert len(backend.calls) == 29 and calls(exported)[-1] == FINISH
    assert agent.budget_guard_used
    assert "You have 2 tool calls left." in text(backend)


def test_session_identifies_single_agent_and_saved_budget(run):
    exported, _, _, output = run([FINISH])
    session = json.loads((output / "session.json").read_text())
    assert session["agent"] == "DatasetDoctor"
    assert session["budget"] == {"max_tool_calls": 30, "max_wall_time_s": 500}
    assert session["config"] == DEFAULT_CONFIG
    assert "baseline" not in session
    assert exported["agent_metadata"]["agent"] == "DatasetDoctor"
    assert "baseline_id" not in exported["agent_metadata"]


def test_agent_failure_is_explicit_and_trace_still_replays(run):
    class Broken(BaseAgent):
        def act(self, last_result=None, image=None, *, observation=None):
            raise RuntimeError("deliberate failure")
    exported, _, _, _ = run(policy=Broken())
    assert exported["prediction"]["termination"] == "agent_error"
    assert exported["prediction"]["state"] == public()["state"]
    assert "deliberate failure" in next(e["detail"] for e in exported["trajectory"] if e["kind"] == "abort")


def test_exact_context_overflow_aborts_before_generation_with_intact_state(run):
    class FullBackend(ScriptedBackend):
        max_input_tokens = 100
        max_new_tokens = 10
        def count_tokens(self, messages):
            return 91
    exported, _, _, _ = run(policy=DatasetDoctorAgent(FullBackend([])))
    assert exported["prediction"]["termination"] == "agent_error"
    assert not calls(exported)
    assert "Histories were not truncated" in next(e["detail"] for e in exported["trajectory"] if e["kind"] == "abort")


@pytest.mark.skipif(not hasattr(signal, "setitimer") or threading.current_thread() is not threading.main_thread(), reason="POSIX timer")
def test_model_inference_deadline_aborts_without_late_edit(run):
    class SlowBackend(ScriptedBackend):
        def generate(self, messages):
            time.sleep(.12)
            return super().generate(messages)
    config = copy.deepcopy(DEFAULT_CONFIG); config["budget"]["max_wall_time_s"] = .03
    exported, _, _, _ = run(config=config, policy=DatasetDoctorAgent(SlowBackend([EDIT])))
    assert exported["prediction"]["termination"] == "timeout"
    assert not calls(exported)
    assert exported["prediction"]["state"] == public()["state"]


@pytest.mark.skipif(not hasattr(signal, "getitimer"), reason="POSIX timer")
def test_async_alarm_does_not_interrupt_trusted_transactions(run):
    checked = []
    def checked_call(function):
        def wrapped(*args, **kwargs):
            assert signal.getitimer(signal.ITIMER_REAL)[0] == 0
            checked.append(function.__name__)
            return function(*args, **kwargs)
        return wrapped
    with patch.object(environment, "render_observation", checked_call(environment.render_observation)), \
         patch.object(environment, "apply_operations", checked_call(environment.apply_operations)):
        exported, _, _, _ = run([EDIT, FINISH])
    assert exported["prediction"]["termination"] == "finished"
    assert set(checked) == {"render_observation", "apply_operations"}


def test_semantic_recreated_state_after_revert_is_still_seen_despite_fresh_id(run):
    exported, backend, agent, _ = run([CREATE, {"tool": "revert", "arguments": {"revision": 0}}, CREATE, FINISH])
    assert exported["prediction"]["state"]["annotations"][-1]["id"] == "n_0002"
    assert agent._stall == 2
    assert agent.repeat_notes == 1
    assert "already proposed 1 time(s)" in text(backend)


def test_wall_clock_limit_is_exactly_five_hundred_seconds(run):
    clock = [0.0]
    class AtDeadline(BaseAgent):
        def act(self, last_result=None, image=None, *, observation=None):
            clock[0] = 500.0
            return EDIT
    original_environment = environment.EpisodeEnvironment
    def controlled_environment(*args, **kwargs):
        return original_environment(*args, **kwargs, clock=lambda: clock[0])
    with patch("annotrepair.runner.EpisodeEnvironment", controlled_environment):
        exported, _, _, _ = run(policy=AtDeadline())
    assert exported["prediction"]["termination"] == "timeout"
    assert exported["resources"]["wall_time_s"] == 500
    assert exported["prediction"]["state"] == public()["state"]
    assert not calls(exported)


def test_distinct_local_refusal_is_preserved_when_regenerated_reply_is_malformed(run):
    noop = {"tool": "edit_annotation", "arguments": {"annotation_id": "a0", "label": "red"}}
    exported, backend, _, output = run([noop, "broken", FINISH])
    assert len(calls(exported)) == 2
    prompt = text(backend)
    assert "Action 1 (fail)" in prompt
    assert "changes nothing" in prompt
    assert "No JSON object found" in prompt
    assert "Raw reply" in prompt and "broken" in prompt
    raw = [json.loads(line) for line in (output / "model_turns.jsonl").read_text().splitlines()]
    assert len(raw) == 3
    assert "changes nothing" in raw[0]["turn"]["error"]
    assert "No JSON object found" in raw[1]["turn"]["error"]
    assert len({r["seq"] for r in raw}) == 3
