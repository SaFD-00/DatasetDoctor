"""Deadline and hostile action text regressions for protocol 3."""
from annotrepair.integrity import verify_trajectory
from test_environment import call, make_env


def test_late_result_keeps_successful_in_budget_transition(tmp_path):
    clock = [0.0]
    env = make_env(tmp_path, clock=lambda: clock[0])
    clock[0] = .9
    env.deliver(env.observe())
    real_budget = env.budget
    def delayed_budget():
        clock[0] = env.config["budget"]["max_wall_time_s"] + 1
        return real_budget()
    env.budget = delayed_budget
    assert env.call({"tool": "edit_annotation", "arguments": {"annotation_id": "a_0", "label": "blue"}})["status"] == "ok"
    export = env.export()
    assert export["prediction"]["termination"] == "timeout"
    process = verify_trajectory(env.config, env.input, export["prediction"], export["trajectory"], run_dir=env.output_dir, asset_root=tmp_path)
    assert process["valid_trajectory"] and not process["within_budget"], process


def test_hostile_json_is_recoverable_and_does_not_consume_ids(tmp_path):
    env = make_env(tmp_path)
    malformed = '{"tool":"finish","arguments":{"x":"\\ud83d"}}'
    deep = '{"tool":"finish","arguments":' + '[' * 1100 + ']' * 1100 + '}'
    for action in (malformed, deep, '{"tool":"finish","tool":"finish","arguments":{}}'):
        env.deliver(env.observe())
        assert env.call(action)["error"]["code"] == "MALFORMED_JSON"
    assert call(env, "create_annotation", label="blue", bbox=[50, 10, 10, 10])["data"]["new_annotation_ids"] == ["n_0002"]
    call(env, "finish")
    export = env.export()
    process = verify_trajectory(env.config, env.input, export["prediction"], export["trajectory"], run_dir=env.output_dir, asset_root=tmp_path)
    assert process["valid_trajectory"], process


def test_cyclic_python_actions_are_rejected_and_leave_id_counter_unchanged(tmp_path):
    env = make_env(tmp_path)
    dictionary = {}
    dictionary["self"] = dictionary
    sequence = []
    sequence.append(sequence)
    for value in (dictionary, sequence):
        env.deliver(env.observe())
        result = env.call({"tool": "finish", "arguments": {"cycle": value}})
        assert result["status"] == "error" and result["error"]["code"] == "INVALID_ARGUMENT"
        assert env.revision == 0
    assert call(env, "create_annotation", label="blue", bbox=[50, 10, 10, 10])["data"]["new_annotation_ids"] == ["n_0002"]
    call(env, "finish")
    exported = env.export()
    process = verify_trajectory(env.config, env.input, exported["prediction"], exported["trajectory"],
                                run_dir=env.output_dir, asset_root=tmp_path)
    assert process["valid_trajectory"], process
