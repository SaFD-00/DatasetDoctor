"""Read-only replay controls, prefix isolation, exports and measured presentation."""
from copy import deepcopy
import builtins
import json
from pathlib import Path

import pytest

from annotrepair.dashboard import (ReplayController, annotation_diff, ansi_html, event_summary,
                                   action_history_lines, annotation_views, budget_telemetry, format_kst, measured_telemetry, replay_exports, replay_status,
                                   serve_dashboard, status_label, workflow_nodes, workflow_svg)
from annotrepair.observability import ReplaySession

REPLAYABLE = {"replay_available": True, "replay_unavailable_reason": None}
NO_SEED = {"replay_available": False,
           "replay_unavailable_reason": "No session.json was recorded, so annotation states cannot be replayed."}


def events():
    return [
        {"seq": 1, "kind": "start", "elapsed_s": 0.0},
        {"seq": 2, "kind": "call", "call_id": "c1", "action": {"tool": "query_episode"}, "elapsed_s": .1},
        {"seq": 3, "kind": "result", "call_id": "c1", "result": {"tool": "query_episode", "status": "ok"}, "elapsed_s": .2},
        {"seq": 4, "kind": "model_usage", "usage": {"output_tokens": 12, "elapsed_s": 2.0}, "elapsed_s": 2.2},
        {"seq": 5, "kind": "call", "call_id": "c2", "action": {"tool": "finish"}, "elapsed_s": 2.3},
        {"seq": 6, "kind": "result", "call_id": "c2", "result": {"tool": "finish", "status": "ok"}, "elapsed_s": 2.4},
        {"seq": 7, "kind": "end", "termination": "finished", "resources": {"wall_time_s": 2.5}, "elapsed_s": 2.5},
    ]


class Store:
    def __init__(self):
        self.rows = events()[:3]
        self.descriptors = [{"id": "run/episode", "episode": "episode", "run": "run", "status": "running"}]
        self.failure = None
        self.filters = None

    def list_sessions(self, **filters):
        self.filters = filters
        if self.failure:
            raise self.failure
        return deepcopy(self.descriptors)

    def load_session(self, sid):
        return ReplaySession({"id": sid, **NO_SEED}, None, deepcopy(self.rows), [])

    def safe_artifact_path(self, sid, relative):
        return Path("/recorded") / relative


def test_live_tail_paused_replay_and_playback_keep_one_position():
    store = Store()
    replay = ReplayController(store)
    replay.refresh()
    assert replay.seq == 3 and replay.live_follow
    store.rows = events()[:4]
    replay.tick()
    assert replay.seq == 4
    replay.seek(1)
    store.rows = events()
    replay.tick()
    assert replay.seq == 1 and not replay.live_follow
    assert replay.snapshot()["events"] == events()[:1]
    replay.toggle_play()
    replay.tick()
    assert replay.seq == 2 and replay.playing
    replay.seek(7)
    replay.toggle_play()
    assert replay.seq == 0 and replay.playing
    for _ in range(7):
        replay.tick()
    assert replay.seq == 7 and not replay.playing
    replay.follow(True)
    assert replay.seq == 7 and replay.live_follow


def test_refresh_updates_history_while_preserving_selection_and_filter_arguments():
    store = Store()
    replay = ReplayController(store, query="foo", status="completed", since="2026-11-01", until="2026-11-02")
    replay.refresh()
    replay.seek(2)
    store.descriptors.append({"id": "run/other"})
    replay.refresh()
    assert len(replay.sessions) == 2 and replay.selected_id == "run/episode" and replay.seq == 2
    assert store.filters == {"query": "foo", "status": "completed", "since": "2026-11-01", "until": "2026-11-02"}
    old_session = replay.session
    store.failure = ValueError("Malformed completed record at line 4")
    with pytest.raises(ValueError, match="line 4"):
        replay.refresh()
    assert replay.session is old_session and replay.seq == 2


def test_session_selection_and_seek_validation():
    replay = ReplayController(Store())
    replay.refresh()
    replay.seek(1)
    replay.select("run/other")
    assert replay.seq == 0 and replay.selected_id == "run/other"
    for value in (-1, 4, 0.5, True):
        with pytest.raises(ValueError, match="Replay seq"):
            replay.seek(value)


def test_history_pagination_bounds_rendered_session_count():
    replay = ReplayController(Store(), sessions=[{"id": str(i)} for i in range(101)])
    assert replay.page_count == 3 and len(replay.visible_sessions) == 40
    replay.set_page(3)
    assert len(replay.visible_sessions) == 21
    assert replay.visible_sessions[0]["id"] == "80"
    with pytest.raises(ValueError, match="Session page"):
        replay.set_page(4)


def test_no_future_calls_status_models_or_artifacts_at_selected_prefix():
    rows = events()
    assert workflow_nodes(rows, 1) == []
    assert workflow_nodes(rows, 2) == [{"seq": 2, "label": "query_episode", "status": "running"}]
    assert workflow_nodes(rows, 3) == [{"seq": 2, "label": "query_episode", "status": "completed"}]
    assert replay_status({"events": rows[:6]}) == "running"
    assert replay_status({"events": rows}) == "completed"
    assert status_label("running") == "Unfinished"
    session = ReplaySession(dict(NO_SEED), None, rows, [{"seq": 4, "turn": {"text": "answer", "thinking_text": "recorded"}}])
    assert session.snapshot(3)["model_turns"] == []
    assert json.loads(replay_exports(session.snapshot(3))["transcript.json"]) == []
    assert session.snapshot(4)["model_turns"][0]["text"] == "answer"


def test_workflow_click_ids_are_actual_seq_and_svg_escapes_recorded_labels():
    svg, width, height = workflow_svg([{"seq": 2, "label": '<img onerror="evil">', "status": "running"}], 2)
    assert 'id="step-2" pointer-events="all"' in svg
    assert '&lt;img' in svg and '<img' not in svg
    assert width > 0 and height > 0


def test_telemetry_uses_measured_usage_and_does_not_infer_unknown_tokens():
    assert measured_telemetry({"events": []}) == {"elapsed_s": None, "tokens_per_s": None, "model_latency_s": None}
    telemetry = measured_telemetry({"events": events()[:4]})
    assert telemetry == {"elapsed_s": 2.2, "tokens_per_s": 6.0, "model_latency_s": 2.0}
    incomplete = {"kind": "model_usage", "usage": {"output_tokens": None, "elapsed_s": 1}}
    assert measured_telemetry({"events": events() + [incomplete]})["tokens_per_s"] is None
    for value in (float("nan"), float("inf"), -1, True):
        assert measured_telemetry({"events": [{"elapsed_s": value}]})["elapsed_s"] is None


def test_selected_exports_are_annotation_state_csv_and_recorded_transcript():
    snapshot = {"seq": 3, "state": [{"id": "a1", "label": "person", "bbox": [1, 2, 3, 4]}],
                "model_turns": [{"text": "recorded answer"}], "events": events()[:3]}
    exports = replay_exports(snapshot)
    assert json.loads(exports["annotations.json"]) == snapshot["state"]
    assert 'a1,person,"[1, 2, 3, 4]"' in exports["annotations.csv"].decode()
    assert json.loads(exports["transcript.json"]) == snapshot["model_turns"]
    assert json.loads(exports["replay.json"])["seq"] == 3
    assert "annotations.csv" not in replay_exports({**snapshot, "state": None})


def test_artifact_download_requires_selected_prefix_even_if_store_permits_file():
    replay = ReplayController(Store())
    replay.refresh()
    with pytest.raises(ValueError, match="not available at replay seq 3"):
        replay.artifact_path("observations/future.png")


def test_ansi_and_diff_escape_markup_and_preserve_real_details():
    rendered = ansi_html('\x1b[31m<script>alert(1)</script>\x1b[0m ok')
    assert '#f43f5e' in rendered and '&lt;script&gt;' in rendered and '<script>' not in rendered
    assert event_summary({"kind": "abort", "reason": "agent_error", "detail": "actual error"}) == "agent_error: actual error"
    assert annotation_diff(None, []) is None
    assert annotation_diff([], []) == ""
    assert '+  "changed"' in annotation_diff([], ["changed"])
    assert format_kst("2026-11-01T15:00:00+00:00") == "2026-11-02 00:00:00 KST"
    with pytest.raises(ValueError, match="no timezone"):
        format_kst("2026-11-02T00:00:00")


def test_missing_optional_dependency_is_actionable(monkeypatch, tmp_path):
    real_import = builtins.__import__
    def importing(name, *args, **kwargs):
        if name == "nicegui":
            raise ModuleNotFoundError("No module named nicegui", name="nicegui")
        return real_import(name, *args, **kwargs)
    monkeypatch.setattr(builtins, "__import__", importing)
    with pytest.raises(RuntimeError, match=r"uv pip install -e '.\[dashboard\]'"):
        serve_dashboard(tmp_path)


@pytest.mark.parametrize("options", [{"port": 0}, {"port": 65536}, {"refresh_interval": 0},
                                     {"refresh_interval": float("nan")}, {"host": ""}])
def test_server_rejects_invalid_options_before_import(options, tmp_path):
    with pytest.raises(ValueError):
        serve_dashboard(tmp_path, **options)


def image_replay(tmp_path):
    from PIL import Image
    from annotrepair.common import digest

    original = tmp_path / "input_image"
    Image.new("RGB", (1280, 640), "white").save(original, format="PNG")
    initial = [{"id": "a1", "label": "cat", "bbox": [400, 300, 200, 100]}]
    final = [{"id": "a1", "label": "dog", "bbox": [800, 400, 100, 100]}]
    seed = {"public_input": {"state": {"annotations": initial}, "image": {"width": 1280, "height": 640}},
            "image_artifact": "input_image"}
    rows = [{"seq": 1, "kind": "call", "revision": 0, "call_id": "c1",
             "action": {"tool": "edit_annotation"}},
            {"seq": 2, "kind": "result", "call_id": "c1", "state_sha256": digest(final),
             "result": {"tool": "edit_annotation", "status": "ok", "revision": 1,
                        "data": {"applied_operations": [{"op": "update_annotation", "annotation_id": "a1",
                                                          "set": {"label": "dog", "bbox": [800, 400, 100, 100]}}]}}}]
    class ImageStore(Store):
        def __init__(self):
            super().__init__()
            self.rows = rows
            self.checked_paths = []
        def load_session(self, sid):
            return ReplaySession({"id": sid, **REPLAYABLE}, seed, deepcopy(self.rows), [])
        def safe_artifact_path(self, sid, relative):
            self.checked_paths.append((sid, relative))
            assert relative == "input_image"
            return original
    controller = ReplayController(ImageStore())
    controller.refresh()
    return controller


def test_selected_source_image_redraws_boxes_and_class_after_patch_without_view(tmp_path):
    import io
    from PIL import Image
    from annotrepair.dashboard import selected_image

    controller = image_replay(tmp_path)
    controller.seek(0)
    before = selected_image(controller)
    before_pixels = Image.open(io.BytesIO(before["png"]))
    assert before_pixels.size == (1024, 512)
    # Exact environment display transform: original x/y divided by 1.25.
    assert before_pixels.getpixel((320, 240)) == (251, 191, 36)
    assert before_pixels.getpixel((479, 319)) == (251, 191, 36)
    assert before_pixels.getpixel((480, 319)) == (255, 255, 255)
    assert before_pixels.getpixel((640, 320)) == (255, 255, 255)
    controller.seek(2)
    after = selected_image(controller)
    after_pixels = Image.open(io.BytesIO(after["png"]))
    assert after_pixels.getpixel((320, 240)) == (255, 255, 255)
    assert after_pixels.getpixel((640, 320)) == (251, 191, 36)
    assert after["revision"] == 1 and after["recorded_seq"] is None
    assert controller.snapshot()["state"][0]["label"] == "dog"
    # The larger label has an opaque backdrop above the new box and real glyph pixels.
    assert after_pixels.getpixel((640, 295)) == (9, 9, 11)
    assert any(after_pixels.getpixel((x, y)) == (251, 191, 36)
               for x in range(644, 715) for y in range(298, 314))
    assert controller.store.checked_paths == [("run/episode", "input_image")] * 2


def test_paused_image_replay_never_draws_future_patched_boxes(tmp_path):
    import io
    from PIL import Image
    from annotrepair.dashboard import selected_image

    controller = image_replay(tmp_path)
    controller.seek(0)
    controller.tick()
    assert controller.seq == 0
    pixels = Image.open(io.BytesIO(selected_image(controller)["png"]))
    assert pixels.getpixel((320, 240)) == (251, 191, 36)
    assert pixels.getpixel((640, 320)) == (255, 255, 255)
    controller.follow(True)
    pixels = Image.open(io.BytesIO(selected_image(controller)["png"]))
    assert pixels.getpixel((640, 320)) == (251, 191, 36)


def test_comparison_keeps_init_and_gt_fixed_while_current_replays(tmp_path):
    import io
    from PIL import Image

    controller = image_replay(tmp_path)
    class References:
        def load_reference(self, session):
            return {"annotations": [{"id": "g1", "label": "dog", "bbox": [100, 100, 100, 100]}],
                    "review_status": "pending_human_review", "complete": False, "run_reference_verified": True}
    controller.reference_store = References()
    controller.seek(0)
    before = annotation_views(controller)
    assert [view["key"] for view in before] == ["init", "current", "gt"]
    assert "pending_human_review" in before[2]["preview"]["caption"]
    assert "completeness unverified" in before[2]["preview"]["caption"]
    assert "run reference verified" in before[2]["preview"]["caption"]
    controller.seek(2)
    after = annotation_views(controller)
    assert before[0] == after[0] and before[2] == after[2]
    assert before[1]["annotations"][0]["label"] == "cat"
    assert after[1]["annotations"][0]["label"] == "dog"
    assert before[1]["preview"]["png"] != after[1]["preview"]["png"]
    assert {Image.open(io.BytesIO(view["preview"]["png"])).size for view in after} == {(1024, 512)}
    assert controller.seq == 2 and not controller.live_follow
    assert json.loads(replay_exports(controller.snapshot())["annotations.json"]) == after[1]["annotations"]
    assert "g1" not in replay_exports(controller.snapshot())["replay.json"].decode()


def test_comparison_is_always_shown_and_preserves_live_follow_playback_and_position(tmp_path):
    controller = image_replay(tmp_path)
    position = controller.seq, controller.live_follow, controller.playing
    views = annotation_views(controller)
    assert [view["key"] for view in views] == ["init", "current", "gt"]
    assert views[0]["annotations"][0]["label"] == "cat"
    assert views[1]["annotations"][0]["label"] == "dog"
    assert "--dataset data/AnnotRepair" in views[2]["unavailable_reason"] and views[2]["preview"] is None
    assert (controller.seq, controller.live_follow, controller.playing) == position
    controller.toggle_play()
    position = controller.seq, controller.live_follow, controller.playing
    assert [view["key"] for view in annotation_views(controller)] == ["init", "current", "gt"]
    assert (controller.seq, controller.live_follow, controller.playing) == position


def test_gt_error_does_not_hide_other_comparison_views(tmp_path):
    controller = image_replay(tmp_path)
    class BrokenReferences:
        def load_reference(self, session):
            raise ValueError("reference fingerprint mismatch")
    controller.reference_store = BrokenReferences()
    views = annotation_views(controller)
    assert views[0]["preview"] and views[1]["preview"]
    assert views[2]["annotations"] is None and views[2]["preview"] is None
    assert "fingerprint mismatch" in views[2]["unavailable_reason"]


def test_historical_image_uses_only_prior_recorded_observation_and_discloses_revision(tmp_path):
    from annotrepair.dashboard import selected_image

    recorded = tmp_path / "observation.png"
    recorded.write_bytes(b"actual recorded PNG bytes")
    rows = [{"seq": 1, "kind": "result", "result": {"tool": "view_image", "status": "ok", "revision": 0,
             "data": {"asset_ref": "observations/obs1.png"}}},
            {"seq": 2, "kind": "result", "result": {"tool": "view_image", "status": "ok", "revision": 1,
             "data": {"asset_ref": "observations/obs2.png"}}}]
    class HistoricalStore(Store):
        def safe_artifact_path(self, sid, relative):
            assert relative == "observations/obs1.png"
            return recorded
    controller = ReplayController(HistoricalStore())
    controller.selected_id = "run/old"
    controller.session = ReplaySession(dict(NO_SEED), None, rows, [])
    controller.seek(0)
    assert selected_image(controller) is None
    controller.seek(1)
    image = selected_image(controller)
    assert image["png"] == b"actual recorded PNG bytes"
    assert image["recorded_seq"] == 1 and image["revision"] == 0
    assert "Source unavailable; this image is not redrawn" in image["caption"]


def test_source_preview_rejects_changed_dimensions_and_prefix_unavailable_source(tmp_path):
    from annotrepair.dashboard import selected_image

    controller = image_replay(tmp_path)
    snapshot = controller.snapshot()
    snapshot["image"] = {"width": 1, "height": 2}
    with pytest.raises(ValueError, match="dimensions changed"):
        selected_image(controller, snapshot)
    snapshot["image_artifact"] = "future/source.png"
    with pytest.raises(ValueError, match="not available"):
        selected_image(controller, snapshot)


def test_image_classification_label_changes_without_moving_the_bbox():
    import io
    from PIL import Image
    from annotrepair.dashboard import render_annotation_preview

    original = Image.new("RGB", (400, 300), "white")
    annotation = {"id": "a1", "label": "cat", "bbox": [100, 100, 80, 60]}
    cat = Image.open(io.BytesIO(render_annotation_preview(original, [annotation])))
    dog = Image.open(io.BytesIO(render_annotation_preview(original, [{**annotation, "label": "dog"}])))
    assert cat.crop((100, 110, 181, 160)).tobytes() == dog.crop((100, 110, 181, 160)).tobytes()
    assert cat.crop((100, 70, 200, 99)).tobytes() != dog.crop((100, 70, 200, 99)).tobytes()


def test_other_protocol_session_shows_its_recorded_observation_as_replay_unavailable(tmp_path):
    from PIL import Image
    from annotrepair.common import canonical_json, digest
    from annotrepair.dashboard import selected_image
    from annotrepair.observability import SessionStore
    from annotrepair.runner import run_episode
    from annotrepair.schemas import DEFAULT_CONFIG

    (tmp_path / "assets").mkdir()
    Image.new("RGB", (64, 48), "white").save(tmp_path / "assets" / "test.png")
    public = {"episode_id": "ep", "task": "Audit annotations",
              "image": {"id": "im", "file": "assets/test.png", "width": 64, "height": 48},
              "categories": ["red", "blue"], "documents": {},
              "state": {"annotations": [{"id": "a0", "label": "red", "bbox": [5, 5, 20, 20]}]}}

    from annotrepair.agents import BaseAgent

    class ViewThenFinish(BaseAgent):
        def act(self, last_result=None, image=None, *, observation=None):
            return {"tool": "finish", "arguments": {}}

    episode = tmp_path / "runs" / "run" / "ep"
    run_episode(public, deepcopy(DEFAULT_CONFIG), tmp_path, episode, ViewThenFinish())
    path = episode / "trajectory.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["protocol_version"] = "1.0"
    previous = "0" * 64
    for row in rows:
        row["previous_hash"] = previous
        row.pop("event_hash")
        row["event_hash"] = digest(row)
        previous = row["event_hash"]
    path.write_text("".join(canonical_json(row) + "\n" for row in rows))

    controller = ReplayController(SessionStore(tmp_path / "runs"))
    controller.refresh()
    assert controller.selected_id == "run/ep"
    assert controller.sessions[0]["replay_available"] is False
    snapshot = controller.snapshot()
    assert snapshot["state"] is None and "'1.0'" in snapshot["replay_unavailable_reason"]
    view = next(row for row in rows if row["kind"] == "observation")
    image = selected_image(controller)
    assert image["recorded_seq"] == view["seq"] and image["source"] == view["observation"]["image"]["asset_ref"]
    assert image["png"] == (episode / image["source"]).read_bytes()
    assert "Replay unavailable; this image is not redrawn for the selected state." in image["caption"]
    assert replay_status(snapshot) == "completed"
    assert "annotations.json" not in replay_exports(snapshot)


def test_protocol3_revert_prefix_exports_failed_action_and_budget(tmp_path):
    from PIL import Image
    from annotrepair.agents import BaseAgent
    from annotrepair.common import digest
    from annotrepair.observability import SessionStore
    from annotrepair.runner import run_episode
    from annotrepair.schemas import DEFAULT_CONFIG

    Image.new("RGB", (64, 48), "white").save(tmp_path / "source.png")
    public = {"episode_id": "ep", "task": "Audit annotations",
              "image": {"id": "im", "file": "source.png", "width": 64, "height": 48},
              "categories": ["cat", "dog"], "documents": {},
              "state": {"annotations": [{"id": "a0", "label": "cat", "bbox": [5, 5, 20, 20]}]}}

    class ScriptAgent(BaseAgent):
        def reset(self, public_input, tool_schemas=None):
            super().reset(public_input, tool_schemas)
            self.actions = iter([
                {"tool": "create_annotation", "arguments": {"label": "cat", "bbox": [1, 1, 3, 3]}},
                {"tool": "edit_annotation", "arguments": {"annotation_id": "a0", "label": "dog"}},
                {"tool": "delete_annotation", "arguments": {"annotation_id": "n_0001"}},
                {"tool": "edit_annotation", "arguments": {"annotation_id": "absent", "label": "dog"}},
                {"tool": "revert", "arguments": {"revision": 1}},
                {"tool": "create_annotation", "arguments": {"label": "dog", "bbox": [30, 30, 4, 4]}},
                {"tool": "finish", "arguments": {}},
            ])
        def act(self, last_result=None, image=None, *, observation=None):
            return next(self.actions)

    run_episode(public, deepcopy(DEFAULT_CONFIG), tmp_path, tmp_path / "runs" / "ep", ScriptAgent())
    controller = ReplayController(SessionStore(tmp_path / "runs"))
    controller.refresh()
    rows = controller.session.events
    results = [row for row in rows if row["kind"] == "result"]
    controller.seek(results[3]["seq"])
    failed = controller.snapshot()
    assert "- Action 4 (fail):" in action_history_lines(failed)[-1]
    assert len(failed["state_history"]) == 3
    assert budget_telemetry(failed)["tool_calls_used"] == 4
    assert budget_telemetry(failed)["termination"] is None
    assert json.loads(replay_exports(failed)["annotations.json"]) == failed["state"]
    controller.seek(results[4]["seq"])
    rewound = controller.snapshot()
    assert [entry["number"] for entry in rewound["action_history"]] == [1, 5]
    assert len(rewound["state_history"]) == 1 and len(rewound["action_audit"]) == 5
    controller.tick()
    assert controller.snapshot() == rewound
    future_asset = next(row["observation"]["image"]["asset_ref"] for row in rows
                        if row["kind"] == "observation" and row["seq"] > controller.seq)
    with pytest.raises(ValueError, match="not available"):
        controller.artifact_path(future_asset)
    controller.follow(True)
    assert budget_telemetry(controller.snapshot())["termination"] == "finished"
    assert controller.snapshot()["current_state"]["state_sha256"] == digest(controller.snapshot()["state"])


def test_missing_source_uses_prior_automatic_observation_and_checks_its_hash(tmp_path):
    from PIL import Image
    from annotrepair.agents import BaseAgent
    from annotrepair.dashboard import selected_image
    from annotrepair.observability import SessionStore
    from annotrepair.runner import run_episode
    from annotrepair.schemas import DEFAULT_CONFIG

    Image.new("RGB", (64, 48), "white").save(tmp_path / "source.png")
    public = {"episode_id": "ep", "task": "Audit annotations",
              "image": {"id": "im", "file": "source.png", "width": 64, "height": 48},
              "categories": ["cat"], "documents": {}, "state": {"annotations": []}}
    class Finish(BaseAgent):
        def act(self, last_result=None, image=None, *, observation=None):
            return {"tool": "finish", "arguments": {}}
    episode = tmp_path / "runs" / "ep"
    run_episode(public, deepcopy(DEFAULT_CONFIG), tmp_path, episode, Finish())
    (episode / "input_image").unlink()
    controller = ReplayController(SessionStore(tmp_path / "runs"))
    controller.refresh()
    controller.seek(0)
    assert selected_image(controller) is None
    observation = next(row for row in controller.session.events if row["kind"] == "observation")
    controller.seek(observation["seq"])
    preview = selected_image(controller)
    assert preview["recorded_seq"] == observation["seq"]
    assert "Source unavailable" in preview["caption"]
    initial = annotation_views(controller)[0]
    assert initial["annotations"] == [] and initial["preview"] is None
    (episode / preview["source"]).write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        selected_image(controller)


def test_budget_telemetry_uses_recorded_limits_and_counts_pending_calls():
    snapshot = {"events": events()[:2], "budget_limits": {"max_tool_calls": 2, "max_wall_time_s": 12},
                "budget": {"tool_calls_used": 0, "tool_calls_remaining": 2, "wall_time_remaining_s": 11.9}}
    telemetry = budget_telemetry(snapshot)
    assert telemetry == {"tool_calls_used": 1, "tool_calls_remaining": 1,
                         "max_tool_calls": 2, "max_wall_time_s": 12,
                         "wall_time_remaining_s": 11.9, "termination": None}
    unknown = budget_telemetry({**snapshot, "budget_limits": None})
    assert unknown["max_tool_calls"] is None and unknown["max_wall_time_s"] is None
    assert unknown["tool_calls_remaining"] is None
    assert unknown["tool_calls_used"] == 1
