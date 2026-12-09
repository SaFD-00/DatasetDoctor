"""Read-only session discovery and deterministic replay from Runner artifacts."""
from __future__ import annotations

import json
import os
from collections import OrderedDict
from copy import deepcopy
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from .common import PROTOCOL_VERSION, digest, file_sha256, load_json, state_diff

_EXCLUDED = {"data", "raw", "ground_truth", "build_metadata", "evaluator_private", "builder_private",
             ".git", ".venv", "__pycache__"}


def _jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    if path.is_symlink():
        raise ValueError(f"Symlink is not allowed: {path}")
    raw = path.read_bytes()
    rows = []
    lines = raw.splitlines(keepends=True)
    for number, line in enumerate(lines, 1):
        complete = line.endswith(b"\n")
        if not complete and number == len(lines):
            break
        try:
            value = json.loads(line)
        except (ValueError, UnicodeDecodeError) as exc:
            raise ValueError(f"Invalid JSONL at {path}:{number}: {exc}") from exc
        if not isinstance(value, dict):
            raise ValueError(f"Expected object at {path}:{number}")
        rows.append(value)
    return rows


def _last_event(path: Path) -> dict | None:
    """Read the last newline-terminated event without loading the trajectory."""
    if not path.exists():
        return None
    with path.open("rb") as stream:
        stream.seek(0, os.SEEK_END)
        position = stream.tell()
        suffix = b""
        while position:
            size = min(65536, position)
            position -= size
            stream.seek(position)
            suffix = stream.read(size) + suffix
            lines = suffix.split(b"\n")
            if len(lines) >= 3 or (position == 0 and len(lines) >= 2):
                line = lines[-2]
                try:
                    event = json.loads(line)
                    if not isinstance(event, dict) or type(event.get("seq")) is not int or event["seq"] < 1:
                        raise ValueError("expected an event object with a positive seq")
                    return event
                except (ValueError, UnicodeDecodeError) as exc:
                    raise ValueError(f"Invalid final complete JSONL event in {path}: {exc}") from exc
        return None


def _first_event(path: Path) -> dict | None:
    """Read the first newline-terminated event (the start event) without loading the trajectory."""
    if not path.exists():
        return None
    with path.open("rb") as stream:
        line = stream.readline()
    if not line.endswith(b"\n"):
        return None
    try:
        event = json.loads(line)
    except (ValueError, UnicodeDecodeError) as exc:
        raise ValueError(f"Invalid first JSONL event in {path}: {exc}") from exc
    if not isinstance(event, dict):
        raise ValueError(f"Expected an event object on the first line of {path}")
    return event


def _replay_unavailable(seed: dict | None, start: dict | None) -> str | None:
    """Why recorded annotation states cannot be replayed, or None when they can."""
    if seed is None:
        return "No session.json was recorded, so annotation states cannot be replayed."
    if start is not None and start.get("protocol_version") != PROTOCOL_VERSION:
        return (f"Trajectory protocol {start.get('protocol_version')!r} differs from the replayed protocol "
                f"{PROTOCOL_VERSION!r}, so annotation states are not replayed.")
    return None


def _safe_file(root: Path, relative: str) -> Path:
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise ValueError(f"Invalid relative path: {relative!r}")
    path = Path(relative)
    if path.is_absolute() or any(part in {"..", *_EXCLUDED} for part in path.parts):
        raise ValueError(f"Forbidden path: {relative!r}")
    current = root
    for part in path.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Symlink is not allowed: {current}")
    if not current.resolve().is_relative_to(root):
        raise ValueError(f"Path escapes session: {relative!r}")
    return current


def _read_json(path: Path) -> dict:
    if path.is_symlink():
        raise ValueError(f"Symlink is not allowed: {path}")
    try:
        result = load_json(path)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(result, dict):
        raise ValueError(f"Expected object in {path}")
    return result


def _apply_patch(state: list[dict], operations: list[dict]) -> list[dict]:
    items = {item["id"]: deepcopy(item) for item in state}
    for op in operations:
        identifier = op["annotation_id"]
        if op["op"] == "add_annotation":
            if identifier in items:
                raise ValueError(f"Duplicate added annotation: {identifier}")
            items[identifier] = {"id": identifier, "label": op["label"], "bbox": deepcopy(op["bbox"])}
        elif op["op"] == "delete_annotation":
            del items[identifier]
        elif op["op"] == "update_annotation":
            items[identifier].update(deepcopy(op["set"]))
        else:
            raise ValueError(f"Unknown patch operation: {op['op']!r}")
    return list(items.values())


class ReplaySession:
    """A read-only point-in-time view; reload it to observe new log records."""

    def __init__(self, descriptor: dict, seed: dict | None, events: list[dict], turns: list[dict]):
        self.descriptor = descriptor
        self.events = events
        self._seed = seed
        self._turns = turns

    @property
    def public_input(self) -> dict | None:
        """Recorded input for dashboard dataset binding, independent of replay position."""
        return deepcopy(self._seed["public_input"]) if self._seed else None

    def snapshot(self, seq: int) -> dict:
        if type(seq) is not int or not 0 <= seq <= len(self.events):
            raise ValueError(f"Invalid snapshot seq={seq!r}; expected 0..{len(self.events)}")
        replayable = self.descriptor["replay_available"]
        initial = deepcopy(self._seed["public_input"]["state"]["annotations"]) if replayable else None
        states = [{"revision": 0, "seq": 0, "state_sha256": digest(initial), "annotations": initial}] if initial is not None else []
        checkpoints = [[]] if states else []
        active_actions, audit_actions, calls, usage = [], [], {}, []
        image_artifact = self._seed.get("image_artifact") if self._seed else None
        source_image = self._seed["public_input"].get("image", {}) if self._seed else None
        image = {k: source_image[k] for k in ("width", "height")} if source_image else None
        artifacts = [image_artifact] if image_artifact else []
        observation, budget = None, None
        prefix = self.events[:seq]
        for event in prefix:
            kind = event["kind"]
            if kind == "model_usage":
                usage.append(deepcopy(event["usage"]))
            if kind == "observation":
                observation = deepcopy(event["observation"])
                budget = deepcopy(observation["budget"])
                relative = observation.get("image", {}).get("asset_ref")
                if isinstance(relative, str) and relative not in artifacts:
                    artifacts.append(relative)
                if states:
                    expected_history = [{"revision": state["revision"], "annotations": state["annotations"]}
                                        for state in states[:-1]]
                    if (observation["revision"] != len(states) - 1
                            or observation["state"]["annotations"] != states[-1]["annotations"]
                            or observation["state_history"] != expected_history
                            or event.get("state_sha256") != states[-1]["state_sha256"]):
                        raise ValueError(f"Observation state mismatch at event {event['seq']}")
            if kind == "call":
                calls[event.get("call_id")] = event
            if kind != "result":
                continue
            result = event["result"]
            if isinstance(result.get("budget"), dict):
                budget = deepcopy(result["budget"])
            data, tool = result.get("data") or {}, result.get("tool")
            # Legacy images remain inspectable without replaying legacy transitions.
            if tool == "view_image" and result.get("status") == "ok" and isinstance(data.get("asset_ref"), str):
                if data["asset_ref"] not in artifacts:
                    artifacts.append(data["asset_ref"])
            call = calls.get(event.get("call_id"), {})
            action = {"number": len(audit_actions) + 1, "seq": event["seq"],
                      "call_seq": call.get("seq"), "action": deepcopy(call.get("action")),
                      "from_revision": call.get("revision", len(states) - 1 if states else None),
                      "result": deepcopy(result)}
            audit_actions.append(action)
            if not states:
                continue
            if result.get("status") == "ok":
                if tool in {"create_annotation", "edit_annotation", "delete_annotation"}:
                    annotations = _apply_patch(states[-1]["annotations"], data["applied_operations"])
                    states.append({"revision": len(states), "seq": event["seq"],
                                   "state_sha256": digest(annotations), "annotations": annotations})
                elif tool == "revert":
                    target = result.get("revision")
                    if (type(target) is not int or not 0 <= target < len(states) - 1
                            or data.get("from_revision") != len(states) - 1):
                        raise ValueError(f"Invalid revert at event {event['seq']}")
                    states = states[:target + 1]
                    active_actions = deepcopy(checkpoints[target])
                    checkpoints = checkpoints[:target + 1]
            if (result.get("revision") != len(states) - 1
                    or digest(states[-1]["annotations"]) != event.get("state_sha256")):
                raise ValueError(f"State mismatch at event {event['seq']}")
            active_actions.append(action)
            if result.get("status") == "ok" and tool in {"create_annotation", "edit_annotation", "delete_annotation"}:
                checkpoints.append(deepcopy(active_actions))
        end = next((e for e in reversed(prefix) if e["kind"] == "end"), None)
        current = deepcopy(states[-1]["annotations"]) if states else None
        return {"seq": seq, "state": current, "initial_state": deepcopy(initial),
                "revision": len(states) - 1 if states else None,
                "state_history": deepcopy(states[:-1]), "current_state": deepcopy(states[-1]) if states else None,
                "action_history": active_actions, "action_audit": audit_actions,
                "observation": observation, "budget": budget,
                "budget_limits": deepcopy(self._seed["config"]["budget"]) if self._seed and "config" in self._seed else None,
                "diff": state_diff(initial, current) if states else None,
                "events": deepcopy(prefix), "logs": deepcopy(prefix),
                "resources": deepcopy(end["resources"]) if end else None,
                "model_usage": usage, "model_turns": [deepcopy(t["turn"]) for t in self._turns if t["seq"] <= seq],
                "artifacts": artifacts, "image_artifact": image_artifact, "image": image,
                "replay_available": replayable,
                "replay_unavailable_reason": self.descriptor["replay_unavailable_reason"]}



class SessionStore:
    """Discover episode directories below root without accessing dataset or private files."""

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        if any(part in _EXCLUDED for part in self.root.parts):
            raise ValueError(f"Private or dataset directory is not a session root: {self.root}")
        if not self.root.is_dir():
            raise ValueError(f"Session root is not a directory: {self.root}")
        self._cache: OrderedDict[str, tuple[tuple, ReplaySession]] = OrderedDict()
        self._descriptors: dict[str, tuple[tuple, dict]] = {}
        self._manifests: dict[Path, tuple[tuple | None, dict]] = {}

    @staticmethod
    def _signature(path: Path) -> tuple | None:
        if not path.exists():
            return None
        stat = path.stat()
        return stat.st_ino, stat.st_size, stat.st_mtime_ns

    def _manifest(self, directory: Path) -> tuple[tuple | None, dict]:
        if not directory.parent.is_relative_to(self.root):
            return None, {}
        path = _safe_file(directory.parent, "run_manifest.json")
        signature = self._signature(path)
        cached = self._manifests.get(path)
        if cached and cached[0] == signature:
            return cached
        result = (signature, _read_json(path) if signature else {})
        self._manifests[path] = result
        return result

    @staticmethod
    def _seed(path: Path) -> dict | None:
        if not path.exists():
            return None
        seed = _read_json(path)
        if seed.get("format") != "annotrepair-session-1" or not isinstance(seed.get("public_input"), dict):
            raise ValueError(f"Unrecognized session seed format in {path}")
        return seed

    @staticmethod
    def _descriptor(session_id: str, directory: Path, seed: dict | None, manifest: dict,
                    start: dict | None, last: dict | None) -> dict:
        termination = last.get("termination") if last and last.get("kind") == "end" else None
        public = seed.get("public_input", {}) if seed else {}
        episode = public.get("episode_id") or (last.get("episode_id") if last else directory.name)
        row = next((row for row in manifest.get("episodes", []) if row.get("episode_id") == episode), {})
        unavailable = _replay_unavailable(seed, start)
        return {"id": session_id, "run": directory.parent.name, "episode": episode,
                "task": public.get("task"), "status": ("completed" if termination == "finished" else "failed") if termination else "running",
                "started_at": seed.get("started_at") if seed else manifest.get("created_utc"),
                "event_count": last["seq"] if last else 0, "replay_available": unavailable is None,
                "replay_unavailable_reason": unavailable,
                "agent": (seed or {}).get("agent") or manifest.get("agent"), "termination": termination,
                "image_sha256": (seed or {}).get("image_sha256") or (start or {}).get("image_sha256"),
                "reference_fingerprint": row.get("reference_fingerprint"),
                "status_basis": "termination_event" if termination else "no_termination_event"}

    def _describe(self, directory: Path, session_id: str) -> dict:
        seed_path = _safe_file(directory, "session.json")
        log_path = _safe_file(directory, "trajectory.jsonl")
        manifest_signature, manifest = self._manifest(directory)
        signature = self._signature(seed_path), self._signature(log_path), manifest_signature
        cached = self._descriptors.get(session_id)
        if cached and cached[0] == signature:
            return cached[1]
        seed = self._seed(seed_path)
        item = self._descriptor(session_id, directory, seed, manifest, _first_event(log_path), _last_event(log_path))
        self._descriptors[session_id] = signature, item
        return item

    def _directories(self):
        for base, dirs, files in os.walk(self.root, followlinks=False):
            base = Path(base)
            dirs[:] = sorted(d for d in dirs if d not in _EXCLUDED and not (base / d).is_symlink())
            if "trajectory.jsonl" in files or "session.json" in files:
                yield base

    def load_session(self, session_id: str) -> ReplaySession:
        directory = _safe_file(self.root, session_id) if session_id != "." else self.root
        if not directory.is_dir():
            raise ValueError(f"Unknown session: {session_id!r}")
        paths = [_safe_file(directory, name) for name in
                 ("session.json", "trajectory.jsonl", "model_turns.jsonl", "agent_metadata.json")]
        if directory.parent.is_relative_to(self.root):
            paths.append(_safe_file(directory.parent, "run_manifest.json"))
        signature = tuple(self._signature(p) for p in paths)
        cached = self._cache.get(session_id)
        if cached and cached[0] == signature:
            self._cache.move_to_end(session_id)
            return cached[1]
        seed_path = _safe_file(directory, "session.json")
        seed = self._seed(seed_path)
        # Runner appends usage before its sidecar turns. Read the sidecar first
        # so a concurrent append cannot reference a trajectory event not yet read.
        turns = _jsonl(_safe_file(directory, "model_turns.jsonl"))
        events = _jsonl(_safe_file(directory, "trajectory.jsonl"))
        if seed is None and not events:
            raise ValueError(f"No session artifacts in {directory}")
        previous = "0" * 64
        for index, event in enumerate(events, 1):
            body = {k: v for k, v in event.items() if k != "event_hash"}
            if event.get("seq") != index or event.get("previous_hash") != previous or digest(body) != event.get("event_hash"):
                raise ValueError(f"Invalid hash chain at {directory / 'trajectory.jsonl'}:{index}")
            previous = event["event_hash"]
        if seed is not None:
            try:
                public = seed["public_input"]
                initial_hash = digest(public["state"]["annotations"])
                if events and (events[0]["kind"] != "start" or events[0]["input_sha256"] != digest(public)
                               or events[0]["initial_state_sha256"] != initial_hash):
                    raise ValueError("seed does not match trajectory start")
                if "config" in seed:
                    config = seed["config"]
                    if (not isinstance(config, dict) or not events
                            or digest(config) != events[0].get("config_sha256")):
                        raise ValueError("seed config does not match trajectory start")
                    if seed.get("budget") != config.get("budget"):
                        raise ValueError("seed budget does not match recorded config")
                if "image_artifact" in seed or "image_sha256" in seed:
                    if (seed.get("image_artifact") != "input_image" or not events
                            or not isinstance(seed.get("image_sha256"), str)
                            or len(seed["image_sha256"]) != 64
                            or seed.get("image_sha256") != events[0].get("image_sha256")):
                        raise ValueError("image artifact binding does not match trajectory start")
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Invalid session seed {seed_path}: {exc}") from exc
        for turn in turns:
            if (type(turn.get("seq")) is not int or not 1 <= turn["seq"] <= len(events)
                    or events[turn["seq"] - 1]["kind"] != "model_usage" or not isinstance(turn.get("turn"), dict)):
                raise ValueError(f"Invalid model turn binding in {directory / 'model_turns.jsonl'}: {turn!r}")
            if ("observation_id" in turn["turn"]
                    and turn["turn"]["observation_id"] != events[turn["seq"] - 1].get("observation_id")):
                raise ValueError(f"Invalid model observation binding in {directory / 'model_turns.jsonl'}: {turn!r}")
        if not turns and events and events[-1]["kind"] == "end":
            metadata_path = _safe_file(directory, "agent_metadata.json")
            if metadata_path.exists():
                metadata = _read_json(metadata_path)
                turns = [{"seq": len(events), "turn": turn} for turn in metadata.get("model_turns", [])]
        _, manifest = self._manifest(directory)
        descriptor = self._descriptor(session_id, directory, seed, manifest, events[0] if events else None,
                                      events[-1] if events else None)
        replay = ReplaySession(descriptor, seed, events, turns)
        self._cache[session_id] = (signature, replay)
        self._cache.move_to_end(session_id)
        while len(self._cache) > 8:
            self._cache.popitem(last=False)
        return replay

    def list_sessions(self, query: str = "", status: str = "all", since: str | None = None,
                      until: str | None = None) -> list[dict]:
        if status not in {"all", "running", "completed", "failed"}:
            raise ValueError(f"Unknown session status: {status!r}")
        lower = date.fromisoformat(since) if since else None
        upper = date.fromisoformat(until) if until else None
        found = []
        for directory in self._directories():
            session_id = directory.relative_to(self.root).as_posix()
            item = self._describe(directory, session_id)
            if status != "all" and item["status"] != status:
                continue
            if query.casefold() not in " ".join(str(item.get(k) or "") for k in ("id", "run", "episode", "task")).casefold():
                continue
            started = item["started_at"]
            day = datetime.fromisoformat(started.replace("Z", "+00:00")).astimezone(ZoneInfo("Asia/Seoul")).date() if started else None
            if (lower and (not day or day < lower)) or (upper and (not day or day > upper)):
                continue
            found.append(item)
        return sorted(found, key=lambda item: (item["started_at"] or "", item["id"]), reverse=True)

    def safe_artifact_path(self, session_id: str, relative: str) -> Path:
        session = self.load_session(session_id)
        if relative not in session.snapshot(len(session.events))["artifacts"]:
            raise ValueError(f"Artifact was not recorded in session {session_id!r}: {relative!r}")
        directory = _safe_file(self.root, session_id) if session_id != "." else self.root
        path = _safe_file(directory, relative)
        if not path.is_file():
            raise ValueError(f"Recorded artifact is unavailable: {relative!r}")
        if session._seed and relative == session._seed.get("image_artifact"):
            if file_sha256(path) != session._seed["image_sha256"]:
                raise ValueError(f"Image artifact SHA-256 mismatch in session {session_id!r}: {relative!r}")
        for event in session.events:
            if event.get("kind") == "observation":
                image = event.get("observation", {}).get("image", {})
                if image.get("asset_ref") == relative and file_sha256(path) != image.get("asset_sha256"):
                    raise ValueError(f"Observation artifact SHA-256 mismatch in session {session_id!r}: {relative!r}")
        return path
