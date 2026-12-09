"""Episode Success uses final correctness and independently verified execution."""
from copy import deepcopy

import pytest

from annotrepair.evaluation import evaluate_episode
from annotrepair.metrics import aggregate_results, paired_comparison
from test_environment import call, make_env


@pytest.mark.parametrize("initially_clean", [False, True])
@pytest.mark.parametrize("width", [10.5, 9, 7.5, 7.49])
def test_success_accepts_any_final_tp_above_primary_threshold(tmp_path, initially_clean, width):
    env = make_env(tmp_path)
    reference = {
        "episode_id": "ep", "image_id": "im",
        "scope": {"complete": True, "ignore_policy": "none", "review_status": "synthetic_by_construction"},
        "metadata": {"source_dataset": "fixture", "domain": "fixture", "original_group": "fixture:ep"},
        "state": deepcopy(env.input["state"]),
    }
    if not initially_clean:
        reference["state"]["annotations"].append(
            {"id": "missing", "label": "blue", "bbox": [50, 10, 10, 10]})
        call(env, "create_annotation", label="blue", bbox=[50, 10, 10, 10])
    call(env, "edit_annotation", annotation_id="a_0", bbox=[5, 10, width, 20])
    call(env, "finish")
    execution = env.export()
    result = evaluate_episode(env.config, env.input, reference,
                              execution["prediction"], execution["trajectory"],
                              run_dir=env.output_dir, asset_root=tmp_path)
    correct = width >= 7.5
    assert result["process"]["valid_trajectory"], result["process"]["errors"]
    assert result["process"]["finished"] and result["process"]["within_budget"]
    assert result["outcome"]["initial_clean"] is initially_clean
    assert "clean_content_preserved" not in result["outcome"]
    assert result["outcome"]["final_state_correct"] is correct
    assert result["episode_success"] is correct
    # IoU-loss and exact-content diagnostics do not gate success.
    assert result["outcome"]["clean_content_preservation"]["rate"] == 0.5
    if initially_clean:
        assert result["outcome"]["clean_episode_preserved"] is False
    summary = aggregate_results([result])
    assert summary["episode_success_rate"] == float(correct)
    assert summary["by_source"]["fixture"]["episode_success_rate"] == float(correct)
    assert summary["bootstrap"]["episode_success_rate"]["low"] == float(correct)
    assert summary["bootstrap"]["episode_success_rate"]["high"] == float(correct)
    comparison = paired_comparison([result], [result])
    assert comparison["episode_success"]["a"] == float(correct)
    assert comparison["episode_success"]["difference"] == 0


@pytest.mark.parametrize("recreate", [False, True])
def test_initially_clean_refinement_or_replacement_can_succeed(tmp_path, recreate):
    env = make_env(tmp_path)
    reference = {
        "episode_id": "ep", "image_id": "im",
        "scope": {"complete": True, "ignore_policy": "none", "review_status": "synthetic_by_construction"},
        "metadata": {"source_dataset": "fixture", "domain": "fixture", "original_group": "fixture:ep"},
        "state": deepcopy(env.input["state"]),
    }
    reference["state"]["annotations"][0]["bbox"] = [5, 10, 9, 20]
    if recreate:
        call(env, "delete_annotation", annotation_id="a_0")
        call(env, "create_annotation", label="red", bbox=[5, 10, 9, 20])
    else:
        call(env, "edit_annotation", annotation_id="a_0", bbox=[5, 10, 9, 20])
    call(env, "finish")
    execution = env.export()
    result = evaluate_episode(env.config, env.input, reference,
                              execution["prediction"], execution["trajectory"],
                              run_dir=env.output_dir, asset_root=tmp_path)
    assert result["episode_success"], result["process"]["errors"]
    assert result["outcome"]["initial_clean"]
    assert result["outcome"]["clean_episode_preserved"] is False
    assert result["outcome"]["initial_correct_object_retention"]["rate"] == 1
    assert result["outcome"]["new_fn"] == 0


@pytest.mark.parametrize("failure", ["missing", "extra", "class", "unfinished", "timeout", "call_limit", "tampered"])
def test_episode_success_still_rejects_content_and_execution_failures(tmp_path, failure):
    clock = [0.0]
    env = make_env(tmp_path, clock=lambda: clock[0])
    reference = {
        "episode_id": "ep", "image_id": "im",
        "scope": {"complete": True, "ignore_policy": "none", "review_status": "synthetic_by_construction"},
        "metadata": {"source_dataset": "fixture", "domain": "fixture", "original_group": "fixture:ep"},
        "state": deepcopy(env.input["state"]),
    }
    if failure == "missing":
        call(env, "delete_annotation", annotation_id="a_0")
    elif failure == "extra":
        call(env, "create_annotation", label="red", bbox=[5, 10, 10, 20])
    elif failure == "class":
        call(env, "edit_annotation", annotation_id="a_0", label="blue")
    elif failure == "unfinished":
        env.abort("agent_error")
    elif failure == "timeout":
        clock[0] = env.config["budget"]["max_wall_time_s"] + 1
        env.abort("timeout")
    elif failure == "call_limit":
        for _ in range(env.config["budget"]["max_tool_calls"]):
            call(env, "delete_annotation", annotation_id="missing")
    if failure not in ("unfinished", "timeout", "call_limit"):
        call(env, "finish")
    execution = env.export()
    if failure == "tampered":
        # Annotation IDs do not affect correctness but must match the replay.
        execution["prediction"]["state"]["annotations"][0]["id"] = "forged"
    result = evaluate_episode(env.config, env.input, reference,
                              execution["prediction"], execution["trajectory"],
                              run_dir=env.output_dir, asset_root=tmp_path)
    assert result["episode_success"] is False
    assert aggregate_results([result])["episode_success_rate"] == 0
    if failure == "tampered":
        assert result["outcome"]["final_state_correct"]
        assert result["process"]["valid_trajectory"] is False
    else:
        assert result["process"]["valid_trajectory"], result["process"]["errors"]
