"""Independent replay tests against rehashed tampering and branch reuse."""
from copy import deepcopy

from annotrepair.common import digest
from annotrepair.integrity import verify_trajectory
from test_environment import call, make_env


def rehash(events):
    head = "0" * 64
    for event in events:
        event["previous_hash"] = head
        event.pop("event_hash", None)
        head = event["event_hash"] = digest(event)
    return events


def run_case(tmp_path, key=None):
    env = make_env(tmp_path, attestation_key=key)
    obs = env.observe()
    env.deliver(obs)
    env.record_model_usage({"input_tokens": 5, "output_tokens": 2, "peak_vram_mb": 50}, observation_id=obs["observation_id"])
    call(env, "create_annotation", label="blue", bbox=[50, 10, 10, 10])
    env.observe()
    call(env, "revert", revision=0)
    call(env, "create_annotation", label="red", bbox=[60, 10, 10, 10])
    obs = env.observe()
    env.deliver(obs)
    call(env, "finish")
    return env, env.export()


def verify(env, export, *, key=None):
    return verify_trajectory(env.config, env.input, export["prediction"], export["trajectory"],
                             run_dir=env.output_dir, asset_root=env.asset_path.parent, attestation_key=key)


def test_valid_replay_checks_attestation_and_revert(tmp_path):
    env, export = run_case(tmp_path, key=b"secret")
    result = verify(env, export, key=b"secret")
    assert result["valid_trajectory"], result
    assert result["attestation_verified"] and result["pixel_evidence_verified"]
    assert result["finished"] and result["within_budget"]
    assert result["edit_count"] == 2 and result["revert_count"] == 1
    assert not verify(env, export, key=b"wrong")["valid_trajectory"]


def test_rehashed_observation_state_history_and_usage_tampering_rejected(tmp_path):
    env, export = run_case(tmp_path)
    altered = deepcopy(export)
    event = next(e for e in altered["trajectory"] if e["kind"] == "observation")
    event["observation"]["state"]["annotations"][0]["label"] = "blue"
    rehash(altered["trajectory"])
    assert not verify(env, altered)["valid_trajectory"]
    altered = deepcopy(export)
    event = next(e for e in altered["trajectory"] if e["kind"] == "observation" and e["observation"]["revision"] == 1)
    event["observation"]["state_history"] = []
    rehash(altered["trajectory"])
    assert not verify(env, altered)["valid_trajectory"]
    altered = deepcopy(export)
    event = next(e for e in altered["trajectory"] if e["kind"] == "model_usage")
    event["observation_id"] = "obs_9999"
    rehash(altered["trajectory"])
    assert not verify(env, altered)["valid_trajectory"]



def test_rehashed_revision_id_and_prediction_tampering_rejected(tmp_path):
    env, export = run_case(tmp_path)
    altered = deepcopy(export)
    result = [e for e in altered["trajectory"] if e["kind"] == "result" and e["result"]["tool"] == "create_annotation"][-1]
    result["result"]["data"]["new_annotation_ids"] = ["n_0002"]
    rehash(altered["trajectory"])
    assert not verify(env, altered)["valid_trajectory"]
    altered = deepcopy(export)
    altered["prediction"]["state"]["annotations"] = []
    assert not verify(env, altered)["valid_trajectory"]


def test_saved_png_tampering_and_missing_asset_rejected(tmp_path):
    env, export = run_case(tmp_path)
    image = env.output_dir / export["trajectory"][1]["observation"]["image"]["asset_ref"]
    image.write_bytes(b"not a PNG")
    assert not verify(env, export)["valid_trajectory"]
    assert not verify_trajectory(env.config, env.input, export["prediction"], export["trajectory"])["valid_trajectory"]


def test_rehashed_failed_state_cross_episode_and_renderer_tampering(tmp_path):
    env, export = run_case(tmp_path)
    mutations = [
        lambda events: events[0].update(episode_id="other"),
        lambda events: events[0]["render"].update(pillow="0.0"),
        lambda events: next(e for e in events if e["kind"] == "result").update(state_sha256="0" * 64),
        lambda events: next(e for e in events if e["kind"] == "delivery").update(asset_sha256="0" * 64),
        lambda events: events[-1]["resources"].update(input_tokens=500),
    ]
    for mutate in mutations:
        altered = deepcopy(export)
        mutate(altered["trajectory"])
        rehash(altered["trajectory"])
        assert not verify(env, altered)["valid_trajectory"]


def test_observation_without_delivery_is_not_pixel_delivery_evidence(tmp_path):
    env = make_env(tmp_path)
    env.observe()
    env.abort("agent_error")
    process = verify(env, env.export())
    assert process["valid_trajectory"] and not process["pixel_evidence_verified"], process


def test_missing_observation_or_late_forged_transition_fails(tmp_path):
    env, export = run_case(tmp_path)
    altered = deepcopy(export)
    delivery = next(e for e in altered["trajectory"] if e["kind"] == "delivery")
    delivery["kind"] = "observation"
    rehash(altered["trajectory"])
    assert not verify(env, altered)["valid_trajectory"]
    altered = deepcopy(export)
    result = next(e for e in altered["trajectory"] if e["kind"] == "result")
    result["transition_elapsed_s"] = env.config["budget"]["max_wall_time_s"]
    rehash(altered["trajectory"])
    assert not verify(env, altered)["valid_trajectory"]


def test_failed_edit_state_hash_and_discarded_action_are_checked(tmp_path):
    env = make_env(tmp_path)
    call(env, "edit_annotation", annotation_id="missing", label="blue")
    call(env, "edit_annotation", annotation_id="a_0", label="blue")
    call(env, "revert", revision=0)
    call(env, "finish")
    export = env.export()
    assert verify(env, export)["valid_trajectory"]
    altered = deepcopy(export)
    event = next(e for e in altered["trajectory"] if e["kind"] == "result" and e["result"]["status"] == "error")
    event["state_sha256"] = "0" * 64
    rehash(altered["trajectory"])
    assert not verify(env, altered)["valid_trajectory"]
    altered = deepcopy(export)
    event = next(e for e in altered["trajectory"] if e["kind"] == "result" and e["result"]["tool"] == "revert")
    event["result"]["data"]["discarded"][0]["action_seq"] = 999
    rehash(altered["trajectory"])
    assert not verify(env, altered)["valid_trajectory"]
