"""Protocol 3 state, observation and input boundary tests."""
from copy import deepcopy
import io

import pytest
from PIL import Image

from annotrepair.common import ProtocolError
from annotrepair.environment import EpisodeEnvironment, render_observation
from annotrepair.schemas import DEFAULT_CONFIG, parse_action, tool_schemas, validate_config


def make_public():
    return {"episode_id": "ep", "task": "Audit image", "image": {"id": "im", "file": "im.png", "width": 200, "height": 100},
            "categories": ["red", "blue"], "documents": {}, "state": {"annotations": [
                {"id": "a_0", "label": "red", "bbox": [5, 10, 10, 20]},
                {"id": "n_0001", "label": "red", "bbox": [25, 10, 10, 20]}]}}


def make_env(tmp_path, **kwargs):
    Image.new("RGB", (200, 100), "white").save(tmp_path / "im.png")
    return EpisodeEnvironment(make_public(), deepcopy(DEFAULT_CONFIG), tmp_path, tmp_path / "run", **kwargs)


def call(env, tool, **arguments):
    env.deliver(env.observe())
    return env.call({"tool": tool, "arguments": arguments})


def test_schemas_strict_and_config_rejects_old_policy():
    assert [s["name"] for s in tool_schemas()] == ["create_annotation", "edit_annotation", "delete_annotation", "revert", "finish"]
    for action in [
        {"tool": "edit_annotation", "arguments": {"annotation_id": "a_0"}},
        {"tool": "edit_annotation", "arguments": {"annotation_id": "a_0", "set": {"label": "blue"}}},
        {"tool": "finish", "arguments": {"revision": 0}},
        {"tool": "revert", "arguments": {"revision": True}},
        {"tool": "create_annotation", "arguments": {"label": "red", "bbox": [1, 2, 3]}},
    ]:
        with pytest.raises(ProtocolError) as exc:
            parse_action(action)
        assert exc.value.code == "INVALID_ARGUMENT"
    old = deepcopy(DEFAULT_CONFIG)
    old["recheck_policy"] = "post_change_full_image_state_and_visual"
    with pytest.raises(ValueError, match="recheck_policy"):
        validate_config(old)
    assert DEFAULT_CONFIG["budget"] == {"max_tool_calls": 30, "max_wall_time_s": 500}


def test_single_edits_atomic_errors_and_revert_branch_ids(tmp_path):
    env = make_env(tmp_path)
    original = env.annotations
    failed = call(env, "create_annotation", label="bad", bbox=[1, 2, 3, 4])
    assert failed["error"]["code"] == "INVALID_EDIT"
    assert env.revision == 0 and env.annotations == original
    no_op = call(env, "edit_annotation", annotation_id="a_0", label="red")
    assert no_op["error"]["code"] == "INVALID_EDIT" and env.revision == 0
    for args in ({"annotation_id": "missing", "label": "blue"}, {"annotation_id": "a_0", "bbox": [-1, 0, 2, 2]}):
        assert call(env, "edit_annotation", **args)["error"]["code"] == "INVALID_EDIT"
    first = call(env, "create_annotation", label="blue", bbox=[50, 10, 10, 10])
    assert first["data"]["new_annotation_ids"] == ["n_0002"]
    assert call(env, "edit_annotation", annotation_id="a_0", label="blue")["revision"] == 2
    assert call(env, "delete_annotation", annotation_id="n_0001")["revision"] == 3
    rewound = call(env, "revert", revision=0)
    assert rewound["revision"] == 0 and env.annotations == original
    assert [item["revision"] for item in rewound["data"]["discarded"]] == [1, 2, 3]
    assert [item["tool"] for item in rewound["data"]["discarded"]] == ["create_annotation", "edit_annotation", "delete_annotation"]
    second = call(env, "create_annotation", label="blue", bbox=[60, 10, 10, 10])
    assert second["data"]["new_annotation_ids"] == ["n_0003"] and second["revision"] == 1
    assert call(env, "revert", revision=1)["error"]["code"] == "INVALID_ARGUMENT"
    assert call(env, "finish")["status"] == "ok"
    assert set(env.prediction()) == {"episode_id", "image_id", "final_revision", "state", "termination"}


def test_observe_full_overlay_active_history_delivery(tmp_path):
    env = make_env(tmp_path)
    first = env.observe()
    assert first["state_history"] == []
    assert first["image"]["full_image"] and first["image"]["annotations_complete"]
    assert env.deliver(first).size == (200, 100)
    with pytest.raises(ValueError):
        env.deliver(first)
    call(env, "edit_annotation", annotation_id="a_0", label="blue")
    second = env.observe()
    assert second["state_history"] == [{"revision": 0, "annotations": first["state"]["annotations"]}]
    assert second["state"]["annotations"][0]["label"] == "blue"
    env.deliver(second)
    env.record_model_usage({"input_tokens": 9, "output_tokens": 2}, observation_id=second["observation_id"])
    call(env, "revert", revision=0)
    assert env.observe()["state_history"] == []


def test_deadline_blocks_mutations_and_last_call_finish(tmp_path):
    clock = [0.0]
    env = make_env(tmp_path, clock=lambda: clock[0])
    clock[0] = 500.0
    result = call(env, "edit_annotation", annotation_id="a_0", label="blue")
    assert result["error"]["code"] == "BUDGET_EXCEEDED" and env.revision == 0
    assert env.termination == "timeout"
    other = tmp_path / "other"
    other.mkdir()
    env = make_env(other)
    for _ in range(29):
        assert call(env, "edit_annotation", annotation_id="missing", label="blue")["status"] == "error"
    assert call(env, "finish")["status"] == "ok" and env.termination == "finished"


def test_delivery_rejects_modified_stale_observations_and_assets(tmp_path):
    env = make_env(tmp_path)
    observation = env.observe()
    altered = deepcopy(observation)
    altered["state"]["annotations"][0]["label"] = "blue"
    with pytest.raises(ValueError, match="unmodified"):
        env.deliver(altered)
    call(env, "edit_annotation", annotation_id="missing", label="blue")
    with pytest.raises(ValueError, match="current"):
        env.deliver(observation)
    observation = env.observe()
    (env.output_dir / observation["image"]["asset_ref"]).write_bytes(b"modified")
    with pytest.raises(ValueError, match="changed"):
        env.deliver(observation)


def test_input_path_and_dimension_guards(tmp_path):
    public = make_public()
    Image.new("RGB", (200, 100), "white").save(tmp_path / "im.png")
    public["image"]["file"] = "../escape.png"
    with pytest.raises(ValueError, match="relative"):
        EpisodeEnvironment(public, deepcopy(DEFAULT_CONFIG), tmp_path, tmp_path / "run1")
    public["image"].update(file="im.png", width=201)
    with pytest.raises(ValueError, match="dimensions"):
        EpisodeEnvironment(public, deepcopy(DEFAULT_CONFIG), tmp_path, tmp_path / "run2")


def test_render_preserves_full_image_ratio_at_limit(tmp_path):
    public = make_public()
    public["image"].update(width=2400, height=1200)
    Image.new("RGB", (2400, 1200), "white").save(tmp_path / "im.png")
    env = EpisodeEnvironment(public, deepcopy(DEFAULT_CONFIG), tmp_path, tmp_path / "run")
    observation = env.observe()
    assert observation["image"]["original_size"] == [2400, 1200]
    assert observation["image"]["rendered_size"] == [1024, 512]
    assert env.deliver(observation).size == (1024, 512)


@pytest.mark.parametrize("size,box,limit,expected", [
    ((60, 60), [10, 10, 20, 20], 1024, [10, 11, 28, 29]),
    ((60, 60), [10.6, 10, 20.8, 20], 1024, [11, 12, 29, 30]),
    ((120, 120), [20, 20, 40, 40], 60, [10, 11, 28, 29]),
])
def test_outline_marks_first_and_last_pixels_inside_box(size, box, limit, expected):
    png, _ = render_observation(Image.new("RGB", size, "white"),
                                [{"id": "a", "label": "red", "bbox": box}],
                                overlay=True, max_dimension=limit)
    image = Image.open(io.BytesIO(png)).convert("RGB")
    assert [x for x in range(image.width) if image.getpixel((x, 20)) == (251, 191, 36)] == expected


def test_unscaled_pixels_are_identical_and_downscale_preserves_thin_objects():
    original = Image.effect_noise((64, 48), 80).convert("RGB")
    png, _ = render_observation(original, [], overlay=True)
    assert Image.open(io.BytesIO(png)).convert("RGB").tobytes() == original.tobytes()
    for phase in range(4):
        pole = Image.new("L", (400, 16))
        pole.paste(255, (200 + phase, 0, 201 + phase, 16))
        png, metadata = render_observation(pole.convert("RGB"), [], overlay=True, max_dimension=100)
        assert metadata["rendered_size"] == [100, 4]
        assert metadata["display_to_original"] == {"scale_x": 4.0, "scale_y": 4.0, "offset_x": 0, "offset_y": 0}
        assert max(Image.open(io.BytesIO(png)).convert("L").tobytes()) > 30
