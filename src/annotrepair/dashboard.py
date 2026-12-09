"""Optional, read-only NiceGUI session explorer and synchronized event replay.

The controller and presentation helpers have no NiceGUI dependency. Current state
uses one selected trajectory prefix; init and explicitly loaded GT stay fixed.
"""
from __future__ import annotations

import asyncio
import base64
import csv
import io
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
import difflib
import html
import json
import math
import re
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo


@dataclass
class ReplayController:
    """Per-browser replay position; refreshing never advances a paused replay."""

    store: Any
    sessions: list[dict] = field(default_factory=list)
    selected_id: str | None = None
    session: Any = None
    seq: int = 0
    live_follow: bool = True
    playing: bool = False
    query: str = ""
    status: str = "all"
    since: str | None = None
    until: str | None = None
    page: int = 1
    page_size: int = 40
    reference_store: Any = None

    @property
    def page_count(self) -> int:
        return max(1, math.ceil(len(self.sessions) / self.page_size))

    @property
    def visible_sessions(self) -> list[dict]:
        start = (self.page - 1) * self.page_size
        return self.sessions[start:start + self.page_size]

    def set_page(self, page: int) -> None:
        if not 1 <= page <= self.page_count:
            raise ValueError(f"Session page must be in 1..{self.page_count}, got {page}")
        self.page = page

    @property
    def last_seq(self) -> int:
        return len(self.session.events) if self.session else 0

    def refresh(self) -> None:
        sessions = self.store.list_sessions(query=self.query, status=self.status,
                                            since=self.since or None, until=self.until or None)
        # Keep only a complete successful read: malformed appends remain visible
        # errors without replacing the last valid replay in this browser.
        session = self.store.load_session(self.selected_id) if self.selected_id else None
        self.sessions, self.session = sessions, session
        self.page = min(self.page, self.page_count)
        if session is not None:
            self.seq = self.last_seq if self.live_follow else min(self.seq, self.last_seq)
        elif sessions:
            self.select(sessions[0]["id"])

    def select(self, session_id: str) -> None:
        session = self.store.load_session(session_id)
        self.selected_id, self.session = session_id, session
        self.seq = self.last_seq if self.live_follow else 0
        self.playing = False

    def seek(self, seq: int) -> None:
        if type(seq) is not int or not 0 <= seq <= self.last_seq:
            raise ValueError(f"Replay seq must be in 0..{self.last_seq}, got {seq!r}")
        self.seq, self.live_follow, self.playing = seq, False, False

    def follow(self, enabled: bool) -> None:
        self.live_follow, self.playing = enabled, False
        if enabled:
            self.seq = self.last_seq

    def toggle_play(self) -> None:
        self.live_follow = False
        if self.seq == self.last_seq:
            self.seq = 0
        self.playing = not self.playing and self.last_seq > 0

    def tick(self) -> None:
        self.refresh()
        if self.playing:
            self.seq = min(self.seq + 1, self.last_seq)
            if self.seq == self.last_seq:
                self.playing = False

    def snapshot(self) -> dict:
        if self.session is None:
            return {"seq": 0, "state": None, "diff": None, "events": [],
                    "resources": None, "model_turns": [], "artifacts": []}
        return self.session.snapshot(self.seq)

    def artifact_path(self, relative: str) -> Path:
        if not self.selected_id or relative not in self.snapshot()["artifacts"]:
            raise ValueError(f"Artifact {relative!r} is not available at replay seq {self.seq}")
        return self.store.safe_artifact_path(self.selected_id, relative)


def measured_telemetry(snapshot: dict) -> dict:
    """Compute only measured values, never a fabricated wall clock or token rate."""
    events = snapshot.get("events", [])
    elapsed = next((event["elapsed_s"] for event in reversed(events)
                    if _nonnegative_number(event.get("elapsed_s"))), None)
    usages = [event["usage"] for event in events
              if event.get("kind") == "model_usage" and isinstance(event.get("usage"), dict)]
    measured = [usage for usage in usages if type(usage.get("output_tokens")) is int
                and usage["output_tokens"] >= 0 and _nonnegative_number(usage.get("elapsed_s"))
                and usage["elapsed_s"] > 0]
    seconds = sum(usage["elapsed_s"] for usage in measured)
    tokens = sum(usage["output_tokens"] for usage in measured)
    # Partial usage is explicitly unavailable rather than reporting a partial
    # aggregate as the throughput of all model calls.
    throughput = tokens / seconds if measured and len(measured) == len(usages) else None
    return {"elapsed_s": elapsed, "tokens_per_s": throughput,
            "model_latency_s": measured[-1]["elapsed_s"] if measured else None}



def budget_telemetry(snapshot: dict) -> dict:
    """Report the selected recorded prefix's budget, including failed attempts."""
    events = snapshot.get("events", [])
    budget = snapshot.get("budget") or {}
    end = next((event for event in reversed(events) if event.get("kind") == "end"), None)
    used = sum(event.get("kind") == "call" for event in events)
    limits = snapshot.get("budget_limits") or {}
    max_calls, max_seconds = limits.get("max_tool_calls"), limits.get("max_wall_time_s")
    return {"tool_calls_used": used, "max_tool_calls": max_calls, "max_wall_time_s": max_seconds,
            "tool_calls_remaining": max(0, max_calls - used) if max_calls is not None else None,
            "wall_time_remaining_s": budget.get("wall_time_remaining_s"),
            "termination": end.get("termination") if end else None}


def action_history_lines(snapshot: dict) -> list[str]:
    """Active checkpoint history; action numbers retain append-only attempt identity."""
    lines = []
    for entry in snapshot.get("action_history", []):
        result = entry["result"]
        status = "success" if result.get("status") == "ok" else "fail"
        action = entry.get("action")
        arguments = action.get("arguments", {}) if isinstance(action, dict) else action
        detail = result.get("data") if status == "success" else result.get("error")
        lines.append(f"- Action {entry['number']} ({status}): {result.get('tool')} "
                     f"{json.dumps(arguments, ensure_ascii=False)} "
                     f"(revision {entry['from_revision']} -> {result.get('revision')}). "
                     f"{json.dumps(detail, ensure_ascii=False)}")
    return lines

def _nonnegative_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def format_kst(value: str | None) -> str:
    if not value:
        return "Time not recorded"
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"Session timestamp has no timezone: {value!r}")
    return parsed.astimezone(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d %H:%M:%S KST")


def event_title(event: dict) -> str:
    tool = (event.get("result") or {}).get("tool") if isinstance(event.get("result"), dict) else None
    if not tool and isinstance(event.get("action"), dict):
        tool = event["action"].get("tool")
    return str(tool or event.get("kind", "event"))


def workflow_nodes(events: list[dict], seq: int) -> list[dict]:
    """A sequential workflow of actual calls, with recorded result status only."""
    nodes = []
    prefix = [event for event in events if event["seq"] <= seq]
    results = {event.get("call_id"): event for event in prefix if event.get("kind") == "result"}
    for event in prefix:
        if event.get("kind") != "call":
            continue
        call_seq = event["seq"]
        result = results.get(event.get("call_id"))
        status = "running"
        if result:
            status = "failed" if result.get("result", {}).get("status") == "error" else "completed"
        nodes.append({"seq": call_seq, "label": event_title(event), "status": status})
    return nodes


def workflow_svg(nodes: list[dict], selected_seq: int) -> tuple[str, int, int]:
    """Escaped SVG overlay; node IDs encode a validated recorded sequence."""
    columns = 3
    width, height = 660, max(104, ((len(nodes) + columns - 1) // columns) * 100 + 20)
    colors = {"queued": "#71717a", "running": "#06b6d4", "completed": "#22c55e", "failed": "#f43f5e"}
    parts = []
    for index, node in enumerate(nodes):
        x, y = 12 + (index % columns) * 220, 12 + (index // columns) * 100
        if index:
            px, py = 12 + ((index - 1) % columns) * 220, 12 + ((index - 1) // columns) * 100
            if index % columns:
                parts.append(f'<path d="M {px + 196} {py + 34} H {x}" stroke="#b5b5b5" fill="none"/>')
            else:
                parts.append(f'<path d="M {px + 98} {py + 68} V {py + 84} H {x + 98} V {y}" stroke="#b5b5b5" fill="none"/>')
        seq = int(node["seq"])
        color = colors[node["status"]]
        chosen = seq == selected_seq
        parts.append(f'<g cursor="pointer">'
                     f'<rect id="step-{seq}" pointer-events="all" x="{x}" y="{y}" width="196" height="68" rx="8" fill="#f7f7f7" '
                     f'stroke="{color}" stroke-width="{2 if chosen else 1}"/>'
                     f'<circle pointer-events="none" cx="{x + 15}" cy="{y + 20}" r="4" fill="{color}"/>'
                     f'<text pointer-events="none" x="{x + 28}" y="{y + 24}" fill="#141414" font-size="13" '
                     f'font-family="system-ui">{html.escape(node["label"][:22])}</text>'
                     f'<text pointer-events="none" x="{x + 14}" y="{y + 49}" fill="#686868" font-size="11" '
                     f'font-family="monospace">seq {seq} · {node["status"]}</text></g>')
    return "".join(parts), width, height


def annotation_diff(initial: Any, current: Any) -> str | None:
    if initial is None or current is None:
        return None
    before = json.dumps(initial, ensure_ascii=False, indent=2, sort_keys=True).splitlines()
    after = json.dumps(current, ensure_ascii=False, indent=2, sort_keys=True).splitlines()
    return "\n".join(difflib.unified_diff(before, after, fromfile="initial annotations",
                                         tofile="selected annotations", lineterm=""))



def render_annotation_preview(original, annotations: list[dict]) -> bytes:
    """Use the benchmark's exact box transform with readable dashboard labels."""
    from PIL import Image, ImageDraw, ImageFont
    from .environment import render_observation

    png, metadata = render_observation(original, [], overlay=False, max_dimension=1024)
    preview = Image.open(io.BytesIO(png)).convert("RGB")
    draw = ImageDraw.Draw(preview)
    font = ImageFont.load_default(size=16)
    sx = metadata["display_to_original"]["scale_x"]
    sy = metadata["display_to_original"]["scale_y"]
    for annotation in annotations:
        label = f"{annotation['id']} | {annotation['label']}"
        bounds = draw.textbbox((0, 0), label, font=font)
        label_width, label_height = bounds[2] - bounds[0], bounds[3] - bounds[1]
        ax, ay, aw, ah = annotation["bbox"]
        left, top = math.ceil(ax / sx - .5), math.ceil(ay / sy - .5)
        right = max(left, math.ceil((ax + aw) / sx - .5) - 1)
        bottom = max(top, math.ceil((ay + ah) / sy - .5) - 1)
        draw.rectangle((left, top, right, bottom), outline="#fbbf24", width=2)
        x = max(0, min(left, preview.width - label_width - 8))
        y = max(0, min(top - label_height - 10, preview.height - label_height - 8))
        draw.rectangle((x, y, x + label_width + 8, y + label_height + 8), fill="#09090b")
        draw.text((x + 4 - bounds[0], y + 4 - bounds[1]), label, font=font, fill="#fbbf24")
    stream = io.BytesIO()
    preview.save(stream, format="PNG")
    return stream.getvalue()


def _source_annotation_image(controller: ReplayController, snapshot: dict, annotations: list[dict]) -> bytes | None:
    """Draw one annotation set on the verified original, without observation fallback."""
    from PIL import Image

    source = snapshot.get("image_artifact")
    if not source:
        return None
    try:
        path = controller.artifact_path(source)
    except ValueError as error:
        if not str(error).startswith("Recorded artifact is unavailable:"):
            raise
        return None
    with Image.open(path) as image:
        original = image.convert("RGB")
    dimensions = snapshot.get("image")
    if dimensions and original.size != (dimensions["width"], dimensions["height"]):
        raise ValueError(f"Source image dimensions changed for {controller.selected_id}: {original.size}")
    return render_annotation_preview(original, annotations)


def selected_image(controller: ReplayController, snapshot: dict | None = None) -> dict | None:
    """Render the selected state, or disclose the exact older recorded observation."""
    snapshot = controller.snapshot() if snapshot is None else snapshot
    source = snapshot.get("image_artifact")
    revision = snapshot.get("revision")
    source_missing = False
    if source and snapshot["state"] is not None:
        png = _source_annotation_image(controller, snapshot, snapshot["state"])
        if png is not None:
            return {"png": png,
                    "caption": f"Selected annotations · revision {revision} · event {snapshot['seq']} · pixel xywh",
                    "revision": revision, "source": source, "recorded_seq": None}
        source_missing = True
    for event in reversed(snapshot["events"]):
        if event.get("kind") == "observation":
            observation = event["observation"]
            data = observation.get("image", {})
            recorded_revision = observation.get("revision")
        else:
            result = event.get("result") or {}
            if (event.get("kind") != "result" or result.get("tool") != "view_image"
                    or result.get("status") != "ok"):
                continue
            data = result.get("data") or {}
            recorded_revision = result.get("revision")
        relative = data.get("asset_ref")
        if not isinstance(relative, str):
            continue
        missing = "Source unavailable" if source_missing or not source else "Replay unavailable"
        return {"png": controller.artifact_path(relative).read_bytes(),
                "caption": f"Recorded observation · revision {recorded_revision} · event {event['seq']}. {missing}; this image is not redrawn for the selected state.",
                "revision": recorded_revision, "source": relative, "recorded_seq": event["seq"]}
    return None


def annotation_views(controller: ReplayController, snapshot: dict | None = None) -> list[dict]:
    """Always compare init, current and GT without changing the replay position."""
    snapshot = controller.snapshot() if snapshot is None else snapshot
    views = []
    for mode in ("init", "current", "gt"):
        view = {"key": mode, "title": {"init": "Init", "current": "Current", "gt": "GT (reference)"}[mode],
                "annotations": None, "preview": None, "unavailable_reason": None}
        if mode == "current":
            view["annotations"] = snapshot["state"]
            view["preview"] = selected_image(controller, snapshot)
            if snapshot["state"] is None:
                view["unavailable_reason"] = snapshot.get("replay_unavailable_reason")
        elif mode == "init":
            view["annotations"] = snapshot.get("initial_state")
            view["caption"] = "Initial annotations · revision 0 · pixel xywh"
            if view["annotations"] is None:
                view["unavailable_reason"] = snapshot.get("replay_unavailable_reason")
        elif controller.reference_store is None:
            view["unavailable_reason"] = "GT unavailable. Start dashboard with --dataset data/AnnotRepair to load references."
        else:
            try:
                reference = controller.reference_store.load_reference(controller.session)
            except (ValueError, OSError) as error:
                view["unavailable_reason"] = f"GT unavailable: {error}"
            else:
                view["annotations"] = reference["annotations"]
                completeness = "scope complete" if reference["complete"] else "completeness unverified"
                binding = "run reference verified" if reference["run_reference_verified"] else "run reference not recorded"
                view["caption"] = f"{reference['review_status']} · {completeness} · {binding} · pixel xywh"
        if mode != "current" and view["annotations"] is not None:
            png = _source_annotation_image(controller, snapshot, view["annotations"])
            if png is not None:
                view["preview"] = {"png": png, "caption": view["caption"]}
        views.append(view)
    return views


def replay_status(snapshot: dict) -> str:
    end = next((event for event in reversed(snapshot["events"]) if event.get("kind") == "end"), None)
    if end:
        return "completed" if end.get("termination") == "finished" else "failed"
    if any(event.get("kind") == "abort" for event in snapshot["events"]):
        return "failed"
    return "running"


def replay_exports(snapshot: dict) -> dict[str, bytes]:
    """Downloads derived entirely from the selected event prefix."""
    def encoded(value):
        return json.dumps(value, ensure_ascii=False, indent=2).encode("utf-8")
    exports = {"replay.json": encoded(snapshot), "transcript.json": encoded(snapshot["model_turns"])}
    if snapshot["state"] is not None:
        exports["annotations.json"] = encoded(snapshot["state"])
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(["id", "label", "bbox"])
        for annotation in snapshot["state"]:
            writer.writerow([annotation["id"], annotation["label"], json.dumps(annotation["bbox"])])
        exports["annotations.csv"] = stream.getvalue().encode("utf-8")
    return exports


def status_label(status: str) -> str:
    return "Unfinished" if status == "running" else status.capitalize()


def event_summary(event: dict) -> str:
    """A terminal line made solely from fields on the recorded event."""
    kind = event.get("kind", "event")
    if kind == "call":
        return json.dumps(event.get("action"), ensure_ascii=False)
    if kind == "result":
        result = event.get("result", {})
        return json.dumps(result.get("error") or {"status": result.get("status"), "revision": result.get("revision")}, ensure_ascii=False)
    if kind == "abort":
        return f"{event.get('reason', '')}: {event.get('detail', '')}"
    if kind == "model_usage":
        return json.dumps(event.get("usage", {}), ensure_ascii=False)
    if kind == "end":
        return str(event.get("termination", ""))
    return str(kind)


_ANSI_SGR = re.compile(r"\x1b\[([0-9;]*)m")
_ANSI_COLORS = {30: "#71717a", 31: "#f43f5e", 32: "#22c55e", 33: "#fbbf24",
                34: "#60a5fa", 35: "#c084fc", 36: "#06b6d4", 37: "#e4e4e7"}


def ansi_html(text: str) -> str:
    """Render standard SGR foreground colors while escaping all recorded markup."""
    chunks, position, color = [], 0, None
    for match in _ANSI_SGR.finditer(text):
        segment = html.escape(text[position:match.start()])
        chunks.append(f'<span style="color:{color}">{segment}</span>' if color else segment)
        for code in (int(value or 0) for value in match.group(1).split(";")):
            if code in (0, 39):
                color = None
            elif code in _ANSI_COLORS:
                color = _ANSI_COLORS[code]
        position = match.end()
    segment = html.escape(text[position:])
    chunks.append(f'<span style="color:{color}">{segment}</span>' if color else segment)
    return "".join(chunks)


DASHBOARD_CSS = """
:root {color-scheme:light; --q-primary:#141414; --q-positive:#218346; --q-negative:#c82848;}
body {background:#ffdc00; color:#101010; font-family:Inter,system-ui,sans-serif;}
.q-page {background:transparent;}
.nicegui-content {padding:0;gap:0;margin:24px;width:calc(100% - 48px);min-height:calc(100vh - 48px);border:4px solid #fff;border-radius:20px;overflow:hidden;background:#f5f5f5;}
.dd-header {border-bottom:4px solid #fff;padding:18px 24px;background:#f5f5f5;}
.dd-brand {font-size:21px;font-weight:800;letter-spacing:-1px;}
.dd-brand-icon {background:#ffdc00;border-radius:50%;padding:6px;color:#0a0a0a;}
.dd-muted {color:#686868;font-size:12px;}
.dd-mono,pre,code {font-family:'JetBrains Mono','Fira Code',monospace;}
.dd-grid {display:grid;grid-template-columns:250px minmax(0,1fr) 270px;width:100%;align-items:start;gap:4px;background:#fff;}
.dd-sidebar {max-height:calc(100vh - 181px);overflow-y:auto;padding:20px 16px;min-height:0;background:#eee;}
.dd-center {padding:0;min-width:0;background:#f5f5f5;}
.dd-inspector {padding:0;min-width:0;min-height:0;background:#eee;}
.dd-panel {border:3px solid #fff;border-radius:5px;background:#f4f4f4;padding:18px;width:100%;margin-bottom:4px;}
.dd-image-panel {padding:16px;gap:12px;}
.dd-comparison {display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;width:100%;}
.dd-image-view {min-width:0;width:100%;}
.dd-headline {font-size:clamp(24px,calc(2.2vw - 2px),34px);font-weight:800;letter-spacing:-1.8px;line-height:1.1;margin:0;}
.dd-headline span {background:#ffdc00;padding:0 5px;}
.dd-annotation-image {background:#e7e7e7;border-radius:4px;}
.dd-annotation-row {padding:12px 0;border-bottom:2px solid #fff;}
.dd-execution-details .q-expansion-item__content {padding-top:16px;}
.dd-replay-panel {padding:8px 18px;background:#eaeaea;}
.dd-section {font-size:10px;font-weight:750;letter-spacing:1.1px;color:#626262;text-transform:uppercase;}
.dd-session {border:2px solid #fff;border-radius:5px;padding:13px;cursor:pointer;background:#f6f6f6;width:100%;gap:5px;}
.dd-session:hover {background:#fffbe0;}
.dd-selected {background:#ffdc00;border-color:#fff;}
.dd-selected .dd-muted {color:#4c461d;}
.dd-status {font-size:10px;letter-spacing:.5px;text-transform:uppercase;display:inline-flex;align-items:center;gap:6px;}
.dd-status::before {content:'';width:6px;height:6px;border-radius:50%;background:currentColor;}
.dd-running {color:#236c4c;} .dd-running::before {animation:dd-pulse 2s infinite;}
.dd-completed {color:#247440;} .dd-failed {color:#c82848;}
.dd-terminal {max-height:340px;overflow:auto;background:#eaeaea;border-radius:4px;padding:14px;width:100%;font-size:11px;line-height:1.8;color:#222;}
.dd-event {display:grid;grid-template-columns:42px 72px minmax(0,1fr);gap:7px;border-bottom:1px solid #d5d5d5;}
.dd-event-time {color:#737373;} .dd-event-tool {color:#00727a;}
.dd-event-error {color:#c82848;} .dd-event>span:last-child{overflow-wrap:anywhere;min-width:0;}
.dd-pre {white-space:pre-wrap;overflow-wrap:anywhere;margin:0;font-size:11px;line-height:1.7;}
.dd-diff-add {color:#17683a;background:#d8f1de;} .dd-diff-del {color:#a71e38;background:#f9dfe5;}
.dd-error {background:#f9dfe5;color:#a71e38;padding:12px 24px;width:100%;white-space:pre-wrap;}
.dd-empty {padding:24px 8px;color:#737373;font-size:13px;line-height:1.8;}
.dd-toolbar {border-bottom:4px solid #fff;background:#ededed;}
.q-field__control {background:#f8f8f8;} .q-field--outlined .q-field__control:before {border-color:#d0d0d0;}
.q-slider__track-container {color:#d5d5d5;} .q-slider__selection,.q-slider__thumb {color:#141414;}
@keyframes dd-pulse {50%{opacity:.45;}}
@media(min-width:1151px) {.dd-sidebar,.dd-center,.dd-inspector{height:calc(100vh - 181px);min-height:0;overflow-y:auto;}}
@media(max-width:1150px) {.dd-grid{grid-template-columns:230px minmax(0,1fr);} .dd-inspector{grid-column:2;min-height:auto;} .dd-sidebar{grid-row:span 2;} .dd-comparison{grid-template-columns:minmax(0,1fr);}}
@media(max-width:720px) {.nicegui-content{margin:8px;width:calc(100% - 16px);min-height:calc(100vh - 16px);border-width:3px;border-radius:14px;} .dd-grid{display:flex;flex-direction:column;gap:3px;} .dd-center{order:0;} .dd-inspector{order:1;} .dd-sidebar{order:2;max-height:500px;} .dd-sidebar,.dd-center,.dd-inspector{width:100%;min-height:0;} .dd-sidebar{padding:16px;} .dd-annotation-image{max-height:none !important;min-height:0 !important;} .dd-header{padding:14px;} .dd-brand{font-size:18px;} .dd-headline{font-size:28px;letter-spacing:-1.2px;} .dd-image-panel{padding:14px;} .dd-toolbar{padding:8px 14px !important;} }
"""


def serve_dashboard(runs_root: str | Path = "runs", *, host: str = "127.0.0.1",
                    port: int = 8080, refresh_interval: float = 1.0,
                    dataset: str | Path | None = None) -> None:
    """Start the local read-only UI. NiceGUI is imported only for this command."""
    if not 1 <= port <= 65535:
        raise ValueError(f"Dashboard port must be 1..65535, got {port}")
    if not _nonnegative_number(refresh_interval) or refresh_interval <= 0:
        raise ValueError(f"Dashboard refresh interval must be positive and finite, got {refresh_interval!r}")
    if not host.strip():
        raise ValueError("Dashboard host must not be empty")
    try:
        from nicegui import run, ui
    except ModuleNotFoundError as error:
        if error.name != "nicegui":
            raise
        raise RuntimeError("Dashboard requires the optional dependency: uv pip install -e '.[dashboard]'") from error
    from .observability import SessionStore
    from .dashboard_reference import ReferenceStore

    runs_dir = Path(runs_root)
    runs_dir.mkdir(parents=True, exist_ok=True)
    store = SessionStore(runs_dir)
    references = ReferenceStore(dataset) if dataset is not None else None

    @ui.page("/")
    def index():
        ui.add_css(DASHBOARD_CSS)
        ui.colors(primary="#141414", secondary="#ffdc00", positive="#218346", negative="#c82848")
        controller = ReplayController(SessionStore(store.root), reference_store=references)
        error_label = None
        action_lock = asyncio.Lock()
        history_signature = None
        disclosures = {"execution": False, "downloads": False}

        def report_error(error):
            error_label.set_text(f"{type(error).__name__}: {error}")
            error_label.set_visibility(True)

        def redraw():
            nonlocal history_signature
            header.refresh()
            signature = (controller.sessions, controller.selected_id, controller.page)
            if signature != history_signature:
                history.refresh()
                history_signature = signature
            details()
            live_switch.set_value(controller.live_follow)

        async def perform(action):
            async with action_lock:
                try:
                    await run.io_bound(action)
                    error_label.set_visibility(False)
                    redraw()
                except (ValueError, OSError, KeyError, TypeError, RuntimeError) as error:
                    report_error(error)

        @ui.refreshable
        def header():
            snapshot = controller.snapshot()
            with ui.row().classes("dd-header w-full items-center justify-between"):
                with ui.column().classes("gap-1"):
                    with ui.row().classes("items-center gap-3"):
                        ui.icon("crop_free", size="22px").classes("dd-brand-icon")
                        ui.label("DatasetDoctor").classes("dd-brand")
                        ui.label("/ Annotation replay").classes("dd-muted")
                    ui.label((controller.session.descriptor.get("task") or controller.session.descriptor["episode"]) if controller.session else "Execution history & event replay").classes("dd-muted")
                with ui.row().classes("items-center gap-5"):
                    if controller.session:
                        status = replay_status(snapshot)
                        ui.label(status_label(status)).classes(f"dd-status dd-{status}")
                    ui.button(icon="first_page", on_click=lambda: perform(lambda: controller.seek(0))).props('flat dense aria-label="Inspect initial state"').tooltip("Inspect initial state")
                    ui.button(icon="last_page", on_click=lambda: perform(lambda: controller.seek(controller.last_seq))).props('flat dense aria-label="Inspect latest state"').tooltip("Inspect latest state")
                    ui.button(icon="history", on_click=lambda: ui.run_javascript("document.querySelector('.dd-sidebar').scrollIntoView({behavior:'smooth',block:'start'})")).props('flat dense aria-label="Browse session history"').tooltip("Browse session history")

        @ui.refreshable
        def history():
            ui.label(f"{len(controller.sessions)} sessions").classes("dd-muted mb-3")
            if not controller.sessions:
                ui.label("No sessions match these filters. Run annotrepair against a dataset, or select a different runs root.").classes("dd-empty")
            for descriptor in controller.visible_sessions:
                selected = descriptor["id"] == controller.selected_id
                with ui.column().classes("dd-session mb-3" + (" dd-selected" if selected else "")).on("click", lambda _, sid=descriptor["id"]: perform(lambda: controller.select(sid))):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.label(descriptor["episode"]).classes("text-sm font-medium")
                        ui.label(status_label(descriptor["status"])).classes(f'dd-status dd-{descriptor["status"]}')
                    ui.label(descriptor.get("task") or descriptor["episode"]).classes("text-xs").style("overflow-wrap:anywhere")
                    ui.label(descriptor["run"]).classes("dd-muted dd-mono").style("font-size:10px;overflow-wrap:anywhere")
                    ui.label(format_kst(descriptor.get("started_at"))).classes("dd-muted").style("font-size:10px")
                    ui.label(f'{descriptor["event_count"]} recorded events').classes("dd-muted")
                    if not descriptor["replay_available"]:
                        ui.label(descriptor["replay_unavailable_reason"]).classes("dd-muted").style("font-size:10px;overflow-wrap:anywhere")

            if controller.page_count > 1:
                ui.pagination(min=1, max=controller.page_count, value=controller.page,
                              on_change=lambda event: perform(lambda: controller.set_page(int(event.value)))).props("max-pages=5 boundary-numbers").classes("w-full")

        def details():
            center.clear()
            inspector.clear()
            if controller.session is None:
                with center:
                    with ui.column().classes("dd-panel"):
                        ui.label("Waiting for a session").classes("text-lg")
                        ui.label(f"Watching {Path(runs_root).resolve()}").classes("dd-muted dd-mono")
                        ui.label("New runs appear automatically. Historical trajectories can be explored without changing their files.").classes("dd-empty")
                return
            snapshot = controller.snapshot()
            views = annotation_views(controller, snapshot)
            with center:
                with ui.column().classes("dd-panel dd-image-panel"):
                    with ui.row().classes("w-full items-center justify-between"):
                        ui.html('<h1 class="dd-headline"><span>Annotation</span></h1>')
                        ui.label(f"EVENT {controller.seq} / {controller.last_seq}").classes("dd-mono dd-muted")
                    with ui.element("div").classes("dd-comparison"):
                        for view in views:
                            with ui.column().classes("dd-image-view gap-2"):
                                ui.label(view["title"]).classes("text-sm font-medium")
                                preview = view["preview"]
                                if preview:
                                    source = "data:image/png;base64," + base64.b64encode(preview["png"]).decode("ascii")
                                    ui.image(source).props("fit=contain").classes("dd-annotation-image w-full").style("max-height:calc(100vh - 420px);min-height:180px")
                                    ui.label(preview["caption"]).classes("dd-muted")
                                else:
                                    ui.label(view["unavailable_reason"] or "Source image unavailable for this view.").classes("dd-empty")
                with ui.column().classes("dd-panel dd-replay-panel"):
                    ui.slider(min=0, max=max(1, controller.last_seq), step=1, value=controller.seq,
                              on_change=lambda event: perform(lambda: controller.seek(int(event.value)))).classes("w-full").props('label').set_enabled(controller.last_seq > 0)
                    with ui.row().classes("w-full items-center justify-between"):
                        with ui.row().classes("gap-1"):
                            for icon, label, action in (("first_page", "First event", lambda: controller.seek(0)),
                                                        ("chevron_left", "Previous event", lambda: controller.seek(max(0, controller.seq - 1))),
                                                        ("pause" if controller.playing else "play_arrow", "Pause replay" if controller.playing else "Play replay", controller.toggle_play),
                                                        ("chevron_right", "Next event", lambda: controller.seek(min(controller.last_seq, controller.seq + 1))),
                                                        ("last_page", "Last event", lambda: controller.seek(controller.last_seq))):
                                ui.button(icon=icon, on_click=lambda _, callback=action: perform(callback)).props(f'flat dense aria-label="{label}"').tooltip(label)
                        ui.label("Live follow" if controller.live_follow else "Replay").classes("dd-muted")
                with ui.expansion("Execution details", icon="terminal", value=disclosures["execution"], on_value_change=lambda event: disclosures.__setitem__("execution", event.value)).classes("dd-panel dd-execution-details"):
                    telemetry = measured_telemetry(snapshot)
                    with ui.row().classes("w-full gap-5 mb-4"):
                        for label, key, unit in (("Elapsed", "elapsed_s", "s"), ("Model latency", "model_latency_s", "s"),
                                                  ("Throughput", "tokens_per_s", "tok/s")):
                            value = telemetry[key]
                            ui.label(f"{label}: {value:.2f} {unit}" if value is not None else f"{label}: not recorded").classes("dd-muted dd-mono")
                    budget = budget_telemetry(snapshot)
                    max_calls = budget["max_tool_calls"]
                    max_seconds = budget["max_wall_time_s"]
                    call_limit = str(max_calls) if max_calls is not None else "limit not recorded"
                    time_limit = f"{max_seconds:g} s limit" if max_seconds is not None else "time limit not recorded"
                    ui.label(f"DatasetDoctor · {budget['tool_calls_used']} / {call_limit} tool calls · {time_limit}").classes("dd-muted dd-mono")
                    calls_remaining = budget["tool_calls_remaining"]
                    ui.label(f"Tool calls remaining: {calls_remaining}" if calls_remaining is not None else "Tool calls remaining: not recorded").classes("dd-muted dd-mono")
                    remaining = budget["wall_time_remaining_s"]
                    ui.label(f"Recorded time remaining: {remaining:.2f} s" if remaining is not None else "Time remaining: not recorded").classes("dd-muted dd-mono")
                    ui.label(f"Termination: {budget['termination'] or 'not recorded at selected event'}").classes("dd-muted")
                    ui.label("Action History · active model branch").classes("dd-section mt-4")
                    ui.label("Runtime arguments below use pixel xywh; model prompts use normalized 0–1000 xyxy.").classes("dd-muted")
                    ui.html('<pre class="dd-pre w-full">' + html.escape("\n".join(action_history_lines(snapshot)) or "No actions have been taken.") + '</pre>')
                    ui.label("State History · active branch · pixel xywh").classes("dd-section mt-4")
                    for state in snapshot.get("state_history", []):
                        with ui.expansion(f"Revision {state['revision']} · created at event {state['seq']}", icon="history").classes("w-full dd-muted"):
                            ui.code(json.dumps(state["annotations"], ensure_ascii=False, indent=2), language="json").classes("w-full")
                    if not snapshot.get("state_history"):
                        ui.label("There are no earlier states.").classes("dd-muted")
                    ui.label("Sequential tool workflow · append-only audit").classes("dd-section mt-4")
                    nodes = workflow_nodes(controller.session.events, controller.seq)
                    if nodes:
                        svg, width, height = workflow_svg(nodes, controller.seq)
                        async def node_click(event):
                            node_id = event.args.get("element_id", "")
                            if node_id.startswith("step-"):
                                await perform(lambda: controller.seek(int(node_id[5:])))
                        ui.interactive_image(size=(width, height), content=svg, sanitize=False).classes("w-full").on("svg:pointerdown", node_click)
                    else:
                        ui.label("No tool calls at this event.").classes("dd-muted")
                    ui.label("Model responses").classes("dd-section mt-4")
                    if not snapshot["model_turns"]:
                        ui.label("No model response recorded in this event prefix.").classes("dd-muted")
                    for entry in snapshot["model_turns"]:
                        turn = entry.get("turn", entry)
                        ui.label(str(turn.get("purpose", "Model turn"))).classes("text-xs font-medium")
                        if isinstance(turn.get("user_text"), str):
                            with ui.expansion(f"Recorded model input · {turn.get('observation_id', 'observation not recorded')} · normalized 0–1000 xyxy", icon="input").classes("w-full dd-muted"):
                                ui.html('<pre class="dd-pre">' + html.escape(turn["user_text"]) + '</pre>')
                        ui.html('<pre class="dd-pre">' + html.escape(str(turn.get("text", ""))) + '</pre>')
                        if turn.get("thinking_text") is not None:
                            with ui.expansion("Recorded thinking text", icon="psychology").classes("w-full dd-muted"):
                                ui.html('<pre class="dd-pre">' + html.escape(str(turn["thinking_text"])) + '</pre>')
                    ui.label("Event terminal · append-only audit").classes("dd-section mt-4")
                    rows = []
                    for event in snapshot["events"]:
                        elapsed = event.get("elapsed_s")
                        time_label = f"{elapsed:.3f}s" if _nonnegative_number(elapsed) else "—"
                        rows.append(f'<div class="dd-event"><span class="dd-event-time">#{event["seq"]}</span><span class="dd-event-time">{time_label}</span><span><span class="dd-event-tool">{html.escape(event_title(event))}</span> {ansi_html(event_summary(event))}</span></div>')
                    ui.html('<div class="dd-terminal dd-mono">' + ("".join(rows) or "No events before this position.") + '</div>').classes("w-full")
                    ui.label("Annotation diff").classes("dd-section mt-4")
                    initial = controller.session.snapshot(0)["state"]
                    diff = annotation_diff(initial, snapshot["state"])
                    if diff is None:
                        ui.label(snapshot["replay_unavailable_reason"]).classes("dd-muted")
                    elif not diff:
                        ui.label("No annotation changes.").classes("dd-muted")
                    else:
                        lines = []
                        for line in diff.splitlines():
                            cls = "dd-diff-add" if line.startswith("+") else "dd-diff-del" if line.startswith("-") else ""
                            lines.append(f'<div class="{cls}">{html.escape(line)}</div>')
                        ui.html('<pre class="dd-pre w-full">' + "".join(lines) + '</pre>').style("max-height:320px;overflow:auto")
                    with ui.expansion("Selected annotation JSON", icon="data_object").classes("w-full dd-muted"):
                        ui.code(json.dumps(snapshot["state"], ensure_ascii=False, indent=2), language="json").classes("w-full").style("max-height:320px;overflow:auto")
                    with ui.expansion("Raw event JSON", icon="data_object").classes("w-full dd-muted"):
                        ui.code(json.dumps(snapshot["events"], ensure_ascii=False, indent=2), language="json").classes("w-full").style("max-height:340px;overflow:auto")
            with inspector:
                for view in views:
                    with ui.column().classes("dd-panel"):
                        annotations = view["annotations"]
                        title = f"{view['title']} State"
                        if view["key"] == "current":
                            title += f" · revision {snapshot.get('revision')}"
                        if annotations is not None:
                            title += f" · {len(annotations)} annotations"
                        ui.label(title).classes("text-base font-medium")
                        if view["key"] == "gt" and annotations is not None:
                            ui.label(view["caption"]).classes("dd-muted")
                        if annotations is None:
                            ui.label(view["unavailable_reason"]).classes("dd-muted")
                        elif not annotations:
                            ui.label("No annotations in this view.").classes("dd-muted")
                        else:
                            counts = Counter(annotation["label"] for annotation in annotations)
                            ui.label(" · ".join(f"{label}: {count}" for label, count in sorted(counts.items()))).classes("dd-muted")
                            for annotation in annotations:
                                with ui.column().classes("dd-annotation-row w-full gap-1"):
                                    with ui.row().classes("w-full items-center justify-between"):
                                        ui.label(annotation["label"]).classes("text-sm font-medium").style("color:#111")
                                        ui.label(annotation["id"]).classes("dd-muted dd-mono")
                                    ui.label("pixel xywh " + ", ".join(f"{value:g}" for value in annotation["bbox"])).classes("dd-muted dd-mono").style("font-size:11px")
                with ui.expansion("Downloads", icon="download", value=disclosures["downloads"], on_value_change=lambda event: disclosures.__setitem__("downloads", event.value)).classes("dd-panel"):
                    ui.label(f"Selected event {controller.seq}").classes("dd-muted")
                    for name in replay_exports(snapshot):
                        def export_replay(_, export_name=name):
                            payload = replay_exports(controller.snapshot())[export_name]
                            stem, extension = export_name.rsplit(".", 1)
                            ui.download(payload, filename=f"{stem}-event-{controller.seq}.{extension}")
                        ui.button(f"Export {name}", icon="data_object", on_click=export_replay).props("flat no-caps align=left").classes("w-full text-xs")
                    for relative in snapshot["artifacts"]:
                        def download(_, path=relative):
                            try:
                                ui.download(controller.artifact_path(path))
                            except (ValueError, OSError) as error:
                                report_error(error)
                        ui.button(relative, icon="download", on_click=download).props("flat no-caps align=left").classes("w-full text-xs").style("word-break:break-all")
                ui.label("Unfinished means no termination event; process liveness is unknown.").classes("dd-muted")

        header()
        error_label = ui.label().classes("dd-error").set_visibility(False)
        with ui.row().classes("dd-toolbar w-full justify-between items-center px-6 py-2"):
            ui.label("IMAGE INSPECTOR").classes("dd-section")
            live_switch = ui.switch("Live follow", value=True, on_change=lambda event: perform(lambda: controller.follow(event.value))).props("dense").classes("text-xs")
        with ui.element("main").classes("dd-grid"):
            with ui.column().classes("dd-sidebar"):
                ui.label("Execution history").classes("text-base font-medium mb-2")
                async def set_filter(name, value):
                    def apply_filter():
                        setattr(controller, name, value)
                        controller.page = 1
                        controller.refresh()
                    await perform(apply_filter)
                ui.input("Search sessions", placeholder="Episode, run, task…", on_change=lambda event: set_filter("query", event.value or "")).props("outlined dense debounce=300 clearable").classes("w-full")
                ui.select({"all": "All statuses", "running": "Unfinished", "completed": "Completed", "failed": "Failed"}, value="all", on_change=lambda event: set_filter("status", event.value)).props("outlined dense").classes("w-full")
                with ui.row().classes("w-full gap-2"):
                    ui.input("From · KST", on_change=lambda event: set_filter("since", event.value or None)).props("type=date outlined dense").classes("w-full")
                    ui.input("Through · KST", on_change=lambda event: set_filter("until", event.value or None)).props("type=date outlined dense").classes("w-full")
                history()
            center = ui.column().classes("dd-center w-full gap-0")
            inspector = ui.column().classes("dd-inspector w-full gap-0")
        details()
        async def tick():
            async with action_lock:
                previous = (controller.seq, controller.playing, controller.session, controller.sessions)
                try:
                    await run.io_bound(controller.tick)
                    current = (controller.seq, controller.playing, controller.session, controller.sessions)
                    error_label.set_visibility(False)
                    if previous != current:
                        redraw()
                except (ValueError, OSError, KeyError, TypeError, RuntimeError) as error:
                    report_error(error)
        ui.timer(refresh_interval, tick, immediate=True)

    ui.run(host=host, port=port, title="DatasetDoctor · Annotation replay", dark=False,
           reload=False, show=False, show_welcome_message=False)
