"""CPU coverage of the single policy's model-facing contract."""
import copy
import json
from pathlib import Path
import pytest
from PIL import Image

from annotrepair.agents import (AgentError, DatasetDoctorAgent, DegenerateBoxError,
                               Norm1000Codec, ReplyError, create_agent, extract_json_object)
from annotrepair.models import ModelResponse, ScriptedBackend
from annotrepair.prompts import SYSTEM, TOOL_EXAMPLES, build_system_prompt
from annotrepair.schemas import tool_schemas


def public():
    return {"episode_id": "ep", "task": "Audit and repair this image's annotations without damaging valid content.",
            "image": {"id": "im", "file": "image.png", "width": 333, "height": 217},
            "categories": ["cat", "dog", "person"],
            "documents": {"private_policy": {"kind": "annotation_policy", "text": "pixel xywh"}},
            "state": {"annotations": [{"id": "a", "label": "dog", "bbox": [12.5, 20.25, 100.75, 80.5]}]}}


def observation(annotations=None, revision=0, remaining=30, past=None):
    return {"observation_id": f"obs_{30-remaining+1:04d}", "revision": revision,
            "state": {"annotations": copy.deepcopy(public()["state"]["annotations"] if annotations is None else annotations)},
            "state_history": copy.deepcopy(past or []),
            "budget": {"tool_calls_remaining": remaining, "wall_time_remaining_s": 500}}


def feedback(tool, revision=0, ok=True):
    return {"episode_id": "ep", "image_id": "im", "tool": tool, "status": "ok" if ok else "error",
            "revision": revision, "data": {}, "error": {"code": "INVALID_EDIT", "message": "Unknown annotation a_missing"}}


def policy(responses, backend=None):
    backend = backend or ScriptedBackend(responses)
    agent = DatasetDoctorAgent(backend)
    agent.reset(public(), tool_schemas())
    return agent, backend


def act(agent, result=None, obs=None):
    return agent.act(result, Image.new("RGB", (333, 217)), observation=obs or observation())


def user_text(backend, index=-1):
    return backend.calls[index][1]["content"][0]["text"]


def test_factory_has_one_explicit_policy_and_requires_backend():
    with pytest.raises(ValueError, match="explicit"):
        create_agent()
    with pytest.raises(TypeError):
        create_agent("B4", backend=ScriptedBackend([]))
    assert create_agent(backend=ScriptedBackend([])).name == "DatasetDoctor"


def test_exact_approved_system_and_five_schema_examples():
    draft = Path(".claude/reviews/2026-11-02_19-11-06_prompt-research-plan/PROMPT_DRAFT.md")
    if draft.exists():
        expected = draft.read_text().split("## SYSTEM\n")[1].split("```text\n")[1].split("\n```")[0]
        assert SYSTEM == expected
    assert set(TOOL_EXAMPLES) == {s["name"] for s in tool_schemas()}
    assert build_system_prompt(tool_schemas()) == SYSTEM
    with pytest.raises(ValueError, match="differ"):
        build_system_prompt([])


def test_prose_initial_input_has_one_image_and_no_public_documents_or_geometry():
    agent, backend = policy([{"tool": "finish", "arguments": {}}])
    assert act(agent) == {"tool": "finish", "arguments": {}}
    text = user_text(backend)
    assert text.startswith(public()["task"])
    assert 'The allowed categories are "cat", "dog", and "person".' in text
    assert "You have 30 tool calls left." in text
    assert "Action History\nNo actions have been taken." in text
    assert "State History\nThere are no earlier states." in text
    assert "The current revision is 0." in text
    assert '"bbox": [\n      38,\n      93,\n      340,\n      464' in text
    for absent in ("documents", "private_policy", "pixel xywh", "wall_time", "notes", '"width"', '"height"'):
        assert absent not in text
    assert sum(i["type"] == "image" for m in backend.calls[0] for i in m["content"]) == 1
    assert "baseline" not in agent.metadata()
    assert "baseline_id" not in agent.metadata()


def test_missing_bound_observation_or_pixels_fails_before_model():
    agent, backend = policy([])
    with pytest.raises(AgentError, match="Runner observation"):
        agent.act()
    with pytest.raises(AgentError, match="Runner observation"):
        agent.act(observation=observation())
    assert not backend.calls


def test_label_edit_preserves_exact_original_pixel_box_on_roundtrip():
    box = public()["state"]["annotations"][0]["bbox"]
    encoded = Norm1000Codec(333, 217).encode(box)
    agent, _ = policy([{"tool": "edit_annotation", "arguments": {"annotation_id": "a", "label": "cat", "bbox": encoded}}])
    assert act(agent)["arguments"]["bbox"] == box


@pytest.mark.parametrize("box", [[1, 2, 1, 3], [10, 10, 11, 20], [500, 500, 400, 900]])
def test_degenerate_boxes_are_rejected(box):
    with pytest.raises(DegenerateBoxError):
        Norm1000Codec(333, 217).decode(box)


@pytest.mark.parametrize("box", [[1.0, 2, 3, 4], [-1, 2, 3, 4], [1, 2, 1001, 4], [True, 2, 3, 4]])
def test_model_box_requires_bounded_integers(box):
    with pytest.raises(ReplyError):
        Norm1000Codec(333, 217).decode(box)


def test_no_change_regenerates_once_with_same_image_and_unchanged_budget():
    noop = {"tool": "edit_annotation", "arguments": {"annotation_id": "a", "label": "dog"}}
    agent, backend = policy([noop, {"tool": "finish", "arguments": {}}])
    assert act(agent)["tool"] == "finish"
    assert len(backend.calls) == 2
    assert "Your last reply was not executed" in user_text(backend)
    assert "You have 30 tool calls left." in user_text(backend)
    assert "Action 1" not in user_text(backend)
    for messages in backend.calls:
        assert sum(i["type"] == "image" for m in messages for i in m["content"]) == 1
    assert len(agent.pop_model_usage()) == 2
    assert len(agent._turns) == 2
    assert all(t["observation_id"] == "obs_0001" for t in agent._turns)


def test_second_unsent_reply_is_countable_and_next_turn_feedback_explains_it():
    noop = {"tool": "edit_annotation", "arguments": {"annotation_id": "a", "label": "dog"}}
    agent, backend = policy([noop, noop, {"tool": "finish", "arguments": {}}])
    assert "invalid_model_reply" in act(agent)
    act(agent, feedback(None, ok=False), observation(remaining=29))
    assert "Action 1 (fail)" in user_text(backend)
    assert "changes nothing" in user_text(backend)
    assert "Raw reply" in user_text(backend)


def test_malformed_response_does_not_trigger_local_regeneration():
    agent, backend = policy(["broken"])
    assert "invalid_model_reply" in act(agent)
    assert len(backend.calls) == 1
    assert agent._turns[0]["text"] == "broken"


@pytest.mark.parametrize("action", [{"tool": "edit_annotation", "arguments": {"annotation_id": "a", "set": {"label": "cat"}}},
                                    {"tool": "finish", "arguments": {"revision": 0}},
                                    {"tool": "finish", "arguments": {}, "reason": "extra"},
                                    {"tool": "view_image", "arguments": {}}])
def test_legacy_tools_and_extra_fields_are_countable_rejections(action):
    agent, _ = policy([action])
    assert isinstance(act(agent), str)


def test_action_results_and_full_state_history_use_authoritative_observation():
    agent, backend = policy([{"tool": "edit_annotation", "arguments": {"annotation_id": "a", "label": "cat"}},
                             {"tool": "finish", "arguments": {}}])
    act(agent)
    old = public()["state"]["annotations"]
    new = copy.deepcopy(old); new[0]["label"] = "cat"
    act(agent, feedback("edit_annotation", 1), observation(new, 1, 29, [{"revision": 0, "annotations": old}]))
    text = user_text(backend)
    assert 'Action 1 (success): edit_annotation' in text
    assert 'a.label from "dog" to "cat"' in text
    assert "revision 0 -> 1" in text
    assert text.count('"id": "a"') == 2
    assert "Revision 0:" in text
    assert "The current revision is 1." in text


def test_revert_restores_creation_checkpoint_but_keeps_global_attempt_numbers_and_seen_states():
    actions = [{"tool": "edit_annotation", "arguments": {"annotation_id": "a", "label": "cat"}},
               {"tool": "delete_annotation", "arguments": {"annotation_id": "a"}},
               {"tool": "revert", "arguments": {"revision": 1}}, {"tool": "finish", "arguments": {}}]
    agent, backend = policy(actions)
    old = public()["state"]["annotations"]; cat = copy.deepcopy(old); cat[0]["label"] = "cat"
    act(agent)
    act(agent, feedback("edit_annotation", 1), observation(cat, 1, 29, [{"revision": 0, "annotations": old}]))
    act(agent, feedback("delete_annotation", 2), observation([], 2, 28, [{"revision": 0, "annotations": old}, {"revision": 1, "annotations": cat}]))
    seen = copy.deepcopy(agent._seen)
    act(agent, feedback("revert", 1), observation(cat, 1, 27, [{"revision": 0, "annotations": old}]))
    text = user_text(backend)
    assert "Action 1 (success)" in text
    assert "- Action 2" not in text
    assert "Action 3 (success): revert restored revision 1 from revision 2" in text
    assert "Discarded action 2: delete_annotation" in text
    assert '"annotation_id":"a"' in text
    assert "Do not blindly repeat discarded edits" in text
    assert "Revision 1:" not in text
    assert seen <= agent._seen
    assert agent._stall == 1


def test_semantic_seen_multiset_ignores_ids_and_order_but_preserves_duplicates():
    from annotrepair.agents import _semantic_key
    old = public()["state"]["annotations"]
    renamed = copy.deepcopy(old); renamed[0]["id"] = "other"; renamed[0]["bbox"] = [float(v) for v in old[0]["bbox"]]
    assert _semantic_key(old) == _semantic_key(renamed)
    assert _semantic_key(old) != _semantic_key(old + renamed)
    assert _semantic_key(old + renamed) == _semantic_key(renamed + old)


def test_stall_after_eight_actual_failed_attempts_finishes_without_generation():
    action = {"tool": "delete_annotation", "arguments": {"annotation_id": "missing"}}
    agent, backend = policy([action] * 8)
    act(agent)
    for number in range(1, 9):
        result = act(agent, feedback("delete_annotation", ok=False), observation(remaining=30-number))
    assert result == {"tool": "finish", "arguments": {}}
    assert len(backend.calls) == 8
    assert agent.stall_guard_used


def test_last_remaining_call_finishes_without_model_generate():
    agent, backend = policy([])
    assert act(agent, obs=observation(remaining=1)) == {"tool": "finish", "arguments": {}}
    assert agent.budget_guard_used and not backend.calls


def test_whole_context_exact_check_never_drops_history_and_reserves_output():
    class CountingBackend(ScriptedBackend):
        max_input_tokens = 100
        max_new_tokens = 10
        reserved_output_tokens = 20
        def count_tokens(self, messages):
            assert sum(i["type"] == "image" for m in messages for i in m["content"]) == 1
            return 81
    agent, backend = policy([], CountingBackend([]))
    with pytest.raises(AgentError, match="Histories were not truncated"):
        act(agent)
    assert agent.token_budget == 80 and not backend.calls


def test_reset_discards_episode_history_and_backend_script_position():
    agent, backend = policy([{"tool": "finish", "arguments": {}}])
    act(agent)
    agent.reset(public(), tool_schemas())
    act(agent)
    assert len(backend.calls) == 1
    assert "No actions have been taken" in user_text(backend)
    assert len(agent._turns) == 1


def test_parser_preserves_existing_lenient_json_wrapper():
    value, notes = extract_json_object('```json\n{"tool":"finish","arguments":{}}\n```')
    assert value["tool"] == "finish" and "code_fence" in notes


def test_float_bbox_cannot_bypass_integer_check_by_matching_encoded_existing_box():
    box = Norm1000Codec(333, 217).encode(public()["state"]["annotations"][0]["bbox"])
    agent, _ = policy([{"tool": "edit_annotation", "arguments": {"annotation_id": "a", "label": "cat", "bbox": [float(v) for v in box]}}])
    assert isinstance(act(agent), str)
    assert "integers" in agent._turns[0]["error"]
