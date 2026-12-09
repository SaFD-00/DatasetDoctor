"""Trusted, single-image transaction service.

Agents receive JSON results and pixels through Runner, never this object. The local
Python API is for trusted development. Run untrusted policies in a separate locked
down container; a Python object is not an operating-system security boundary.
"""
from __future__ import annotations

import hashlib
import hmac
import io
import math
import time
from copy import deepcopy
from pathlib import Path
from typing import Callable

import PIL
from PIL import Image, ImageDraw

from .common import PROTOCOL_VERSION, ProtocolError, canonical_json, contained_path, digest, state_diff, write_json
from .schemas import check_action_tree, parse_action, validate_annotations, validate_config, validate_input


def apply_operations(before: list[dict], operations: list[dict], new_ids: list[str]) -> tuple[list[dict], list[dict]]:
    """Apply one patch's operation list, preserving multiplicity and list order.

    The caller validates input fields. This function also guards conflicts and ID
    existence so the replay verifier can use it independently of the environment.
    """
    current = {a["id"]: deepcopy(a) for a in before}
    original_ids, targeted, allocated, resolved = set(current), set(), iter(new_ids), []
    for operation in operations:
        operation = deepcopy(operation)
        if operation["op"] == "add_annotation":
            try:
                new_id = next(allocated)
            except StopIteration as exc:
                raise ValueError("Not enough allocated IDs") from exc
            if new_id in current or new_id in original_ids:
                raise ValueError("Allocated annotation ID collision")
            operation["annotation_id"] = new_id
            current[new_id] = {"id": new_id, "label": operation["label"], "bbox": operation["bbox"]}
        else:
            identifier = operation["annotation_id"]
            if identifier not in original_ids:
                raise ValueError("Only existing current annotations can be updated/deleted")
            if identifier in targeted:
                raise ValueError("An existing annotation cannot be targeted twice in one patch")
            targeted.add(identifier)
            if operation["op"] == "delete_annotation":
                del current[identifier]
            elif operation["op"] == "update_annotation":
                current[identifier].update(operation["set"])
            else:
                raise ValueError("Unsupported operation")
        resolved.append(operation)
    if next(allocated, None) is not None:
        raise ValueError("Too many allocated IDs")
    return list(current.values()), resolved


def render_observation(original: Image.Image, annotations: list[dict], *, overlay: bool,
                       max_dimension: int = 1024) -> tuple[bytes, dict]:
    """Render the whole image's real pixels and disclose the exact display-to-original transform.

    Display pixel (u, v) covers original [u*scale, (u+1)*scale); the offsets are
    always 0. Downscaling uses Pillow's convolution resampler, which antialiases;
    each scale is the exact original/rendered size ratio. An overlay outline
    covers the first and last display pixel whose centre lies inside the box.
    """
    width, height = original.size
    scale = min(1.0, max_dimension / max(width, height))
    rw, rh = max(1, int(math.ceil(width * scale))), max(1, int(math.ceil(height * scale)))
    sx, sy = width / rw, height / rh
    rendered = original.resize((rw, rh), Image.Resampling.BICUBIC)
    if overlay:
        draw = ImageDraw.Draw(rendered)
        for annotation in annotations:
            ax, ay, aw, ah = annotation["bbox"]
            x1, y1, x2, y2 = ax/sx, ay/sy, (ax+aw)/sx, (ay+ah)/sy
            # Pixel i is inside [x1, x2) when its centre i + 0.5 is. A box too thin
            # to contain a pixel centre still marks the first centre after its start.
            left, top = math.ceil(x1 - 0.5), math.ceil(y1 - 0.5)
            right, bottom = max(left, math.ceil(x2 - 0.5) - 1), max(top, math.ceil(y2 - 0.5) - 1)
            colour = "#fbbf24"
            draw.rectangle((left, top, right, bottom), outline=colour, width=2)
            label = f"{annotation['id']} | {annotation['label']}"
            try:
                bounds = draw.textbbox((0, 0), label, stroke_width=2)
                tx = max(2, min(left, rw-bounds[2]-2))
                ty = max(2, min(top-14, rh-bounds[3]-2))
                draw.text((tx, ty), label, fill="white", stroke_width=2, stroke_fill="black")
            except UnicodeEncodeError:
                label = label.encode("ascii", "replace").decode()
                bounds = draw.textbbox((0, 0), label)
                tx, ty = max(0, min(left, rw-bounds[2])), max(0, min(top-12, rh-bounds[3]))
                draw.text((tx, ty), label, fill="white")
    buffer = io.BytesIO()
    rendered.save(buffer, format="PNG")
    data = {"original_size": [width, height], "rendered_size": [rw, rh], "full_image": True,
            "display_to_original": {"scale_x": sx, "scale_y": sy, "offset_x": 0, "offset_y": 0},
            "overlay": overlay, "annotations_complete": overlay}
    if overlay:
        data["annotations"] = deepcopy(annotations)
    return buffer.getvalue(), data


class EpisodeEnvironment:
    """One isolated episode; all mutable state belongs to this instance only."""

    def __init__(self, public_input: dict, config: dict, asset_root: str | Path, output_dir: str | Path,
                 *, clock: Callable[[], float] = time.monotonic, attestation_key: bytes | None = None,
                 max_render_dimension: int = 1024):
        validate_config(config)
        validate_input(public_input)
        self.input, self.config = deepcopy(public_input), deepcopy(config)
        self.episode_id, self.image_id = self.input["episode_id"], self.input["image"]["id"]
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.output_dir / "trajectory.jsonl"
        if self.log_path.exists():
            raise FileExistsError(f"Run already exists; choose a fresh directory: {self.output_dir}")
        self.asset_path = contained_path(asset_root, self.input["image"]["file"])
        self._asset_bytes = self.asset_path.read_bytes()
        self.image_sha256 = hashlib.sha256(self._asset_bytes).hexdigest()
        self._original = Image.open(io.BytesIO(self._asset_bytes)).convert("RGB")
        if self._original.size != (self.input["image"]["width"], self.input["image"]["height"]):
            raise ValueError("Image dimensions disagree with public input")
        self._clock, self._started = clock, clock()
        self._key = attestation_key
        self._max_render_dimension = max_render_dimension
        self.snapshots = [deepcopy(self.input["state"]["annotations"])]
        self.history: list[dict] = []
        self._ann_seq = 0
        self._observation_seq = 0
        self._observations: dict[str, dict] = {}
        self._delivered: set[str] = set()
        self._tool_calls = 0
        self.termination: str | None = None
        self.trace: list[dict] = []
        self._head = "0" * 64
        self._ended = False
        self._transition_elapsed_s = None
        self._model_usage = {"input_tokens": 0, "output_tokens": 0, "peak_vram_mb": None}
        self._record("start", input_sha256=digest(self.input), config_sha256=digest(self.config), image_sha256=self.image_sha256,
                     initial_state_sha256=digest(self.snapshots[0]), protocol_version=PROTOCOL_VERSION,
                     render={"max_dimension": max_render_dimension, "pillow": PIL.__version__}, execution_mode="trusted_runner")

    @property
    def revision(self) -> int:
        return len(self.snapshots) - 1

    @property
    def closed(self) -> bool:
        return self.termination is not None

    @property
    def annotations(self) -> list[dict]:
        return deepcopy(self.snapshots[-1])

    @property
    def deadline(self) -> float:
        return self._started + self.config["budget"]["max_wall_time_s"]

    def elapsed(self) -> float:
        return max(0.0, self._clock() - self._started)

    def budget(self) -> dict:
        elapsed = self.elapsed()
        return {"tool_calls_used": self._tool_calls,
                "tool_calls_remaining": max(0, self.config["budget"]["max_tool_calls"] - self._tool_calls),
                "elapsed_s": elapsed, "wall_time_remaining_s": max(0.0, self.config["budget"]["max_wall_time_s"] - elapsed)}

    def _record(self, kind: str, **fields) -> dict:
        record = {"seq": len(self.trace) + 1, "kind": kind, "episode_id": self.episode_id, "image_id": self.image_id,
                  "elapsed_s": self.elapsed(), **deepcopy(fields), "previous_hash": self._head}
        record["event_hash"] = digest(record)
        self._head = record["event_hash"]
        self.trace.append(record)
        with self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(canonical_json(record) + "\n")
        return record

    def _deadline_guard(self) -> float:
        elapsed = self.elapsed()
        if elapsed >= self.config["budget"]["max_wall_time_s"]:
            raise ProtocolError("BUDGET_EXCEEDED", "Episode wall-clock budget exhausted", False)
        return elapsed

    def observe(self) -> dict:
        """Capture the current full overlay and active state history for one turn."""
        if self.closed:
            raise ValueError("Cannot observe a closed episode")
        self._observation_seq += 1
        identifier = f"obs_{self._observation_seq:04d}"
        png, image = render_observation(self._original, self.snapshots[-1], overlay=True,
                                        max_dimension=self._max_render_dimension)
        asset_ref = f"observations/{identifier}.png"
        image.update(asset_ref=asset_ref, asset_sha256=hashlib.sha256(png).hexdigest())
        path = self.output_dir / asset_ref
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(png)
        observation = {"observation_id": identifier, "revision": self.revision,
                       "state": {"annotations": self.annotations},
                       "state_history": [{"revision": i, "annotations": deepcopy(annotations)}
                                         for i, annotations in enumerate(self.snapshots[:-1])],
                       "budget": self.budget(), "image": image}
        self._observations[identifier] = deepcopy(observation)
        self._record("observation", observation=observation, state_sha256=digest(self.snapshots[-1]))
        return deepcopy(observation)

    def deliver(self, observation: dict) -> Image.Image:
        if self.closed:
            raise ValueError("Cannot deliver a closed episode")
        identifier = observation.get("observation_id")
        if self._observations.get(identifier) != observation or identifier in self._delivered:
            raise ValueError("Only an unmodified, undelivered observation may be delivered")
        if (identifier != f"obs_{self._observation_seq:04d}" or observation["revision"] != self.revision
                or observation["state"]["annotations"] != self.snapshots[-1]
                or observation["budget"]["tool_calls_used"] != self._tool_calls):
            raise ValueError("Only the current observation may be delivered")
        image = observation["image"]
        data = contained_path(self.output_dir, image["asset_ref"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != image["asset_sha256"]:
            raise ValueError("Observation asset changed before delivery")
        pixels = Image.open(io.BytesIO(data)).convert("RGB")
        self._record("delivery", observation_id=identifier, observation_sha256=digest(observation),
                     revision=self.revision, asset_sha256=image["asset_sha256"], rendered_size=list(pixels.size))
        self._delivered.add(identifier)
        return pixels

    def call(self, action: str | dict) -> dict:
        """Execute one attempted call; failed attempts preserve state and ID counters."""
        if self.closed:
            return {"episode_id": self.episode_id, "image_id": self.image_id, "call_id": None,
                    "tool": None, "status": "error", "revision": self.revision,
                    "error": ProtocolError("EPISODE_CLOSED", "This episode is closed", False).as_dict(), "budget": self.budget()}
        self._tool_calls += 1
        call_id = f"c_{self._tool_calls:04d}"
        try:
            check_action_tree(action)
            attempted = deepcopy(action)
            digest(attempted)
        except (ValueError, TypeError):
            try:
                attempted = repr(action)
            except RecursionError:
                attempted = f"<{type(action).__name__} action nested beyond the recursion limit>"
        call_event = self._record("call", call_id=call_id, action=attempted, revision=self.revision)
        tool = None
        start = self._clock()
        self._transition_elapsed_s = None
        try:
            self._deadline_guard()
            parsed = parse_action(action)
            tool = parsed["tool"]
            data = self._dispatch(tool, parsed["arguments"], call_event["seq"])
            status, error = "ok", None
        except ProtocolError as exc:
            status, error, data = "error", exc.as_dict(), None
        except Exception as exc:
            status, error, data = "error", ProtocolError("TOOL_FAILURE", f"{type(exc).__name__}: {exc}").as_dict(), None
        if tool is None and isinstance(attempted, dict) and isinstance(attempted.get("tool"), str):
            tool = attempted["tool"]
        result = {"episode_id": self.episode_id, "image_id": self.image_id, "call_id": call_id, "tool": tool,
                  "status": status, "revision": self.revision, "budget": self.budget()}
        result["data" if status == "ok" else "error"] = data if status == "ok" else error
        self._record("result", call_id=call_id, result=result, duration_s=max(0.0, self._clock()-start),
                     state_sha256=digest(self.snapshots[-1]), transition_elapsed_s=self._transition_elapsed_s)
        if self.termination == "finished":
            self._end()
        elif self.elapsed() >= self.config["budget"]["max_wall_time_s"]:
            self.abort("timeout")
        elif self._tool_calls >= self.config["budget"]["max_tool_calls"]:
            self.abort("budget_exceeded")
        return deepcopy(result)

    def _dispatch(self, tool: str, args: dict, action_seq: int) -> dict:
        if tool in {"create_annotation", "edit_annotation", "delete_annotation"}:
            new_ids, next_seq = self._new_annotation_ids(1 if tool == "create_annotation" else 0)
            if tool == "create_annotation":
                operation = {"op": "add_annotation", "label": args["label"], "bbox": args["bbox"]}
            elif tool == "edit_annotation":
                operation = {"op": "update_annotation", "annotation_id": args["annotation_id"],
                             "set": {k: deepcopy(args[k]) for k in ("label", "bbox") if k in args}}
            else:
                operation = {"op": "delete_annotation", "annotation_id": args["annotation_id"]}
            try:
                candidate, resolved = apply_operations(self.snapshots[-1], [operation], new_ids)
                validate_annotations(candidate, self.input)
                if tool == "edit_annotation" and candidate == self.snapshots[-1]:
                    raise ValueError("Edit must change at least one field")
            except ValueError as exc:
                raise ProtocolError("INVALID_EDIT", str(exc)) from exc
            diff = state_diff(self.snapshots[-1], candidate)
            self._transition_elapsed_s = self._deadline_guard()
            self._ann_seq = next_seq
            self.snapshots.append(candidate)
            data = {"changed_annotation_ids": diff["changed_annotation_ids"], "new_annotation_ids": new_ids,
                    "semantic_changed": diff["semantic_changed"], "applied_operations": resolved}
            self.history.append({"revision": self.revision, "action_seq": action_seq, "tool": tool,
                                 "arguments": deepcopy(args), **deepcopy(data)})
            return data
        if tool == "revert":
            target = args["revision"]
            if target >= self.revision:
                raise ProtocolError("INVALID_ARGUMENT", f"Revision {target} is not an earlier active revision")
            from_revision = self.revision
            diff = state_diff(self.snapshots[-1], self.snapshots[target])
            discarded = deepcopy(self.history[target:])
            self._transition_elapsed_s = self._deadline_guard()
            self.snapshots = self.snapshots[:target+1]
            self.history = self.history[:target]
            return {"from_revision": from_revision, "discarded": discarded, "state_delta": diff,
                    "changed_annotation_ids": diff["changed_annotation_ids"], "semantic_changed": diff["semantic_changed"]}
        self._transition_elapsed_s = self._deadline_guard()
        self.termination = "finished"
        return {"termination": "finished", "final_revision": self.revision}

    def _new_annotation_ids(self, count: int) -> tuple[list[str], int]:
        reserved, ids, seq = {a["id"] for a in self.snapshots[0]}, [], self._ann_seq
        while len(ids) < count:
            seq += 1
            if f"n_{seq:04d}" not in reserved:
                ids.append(f"n_{seq:04d}")
        return ids, seq

    def record_model_usage(self, usage: dict, *, observation_id: str) -> None:
        if self.closed:
            return
        if (observation_id not in self._delivered or observation_id != f"obs_{self._observation_seq:04d}"
                or self._observations[observation_id]["budget"]["tool_calls_used"] != self._tool_calls):
            raise ValueError("Model usage must refer to the current delivered observation")
        safe = {k: usage.get(k) for k in ("input_tokens", "output_tokens", "elapsed_s", "peak_vram_mb")}
        for name in ("input_tokens", "output_tokens"):
            value = safe[name]
            if type(value) is int and value >= 0:
                self._model_usage[name] += value
        if type(safe["peak_vram_mb"]) in (float, int):
            self._model_usage["peak_vram_mb"] = max(self._model_usage["peak_vram_mb"] or 0, safe["peak_vram_mb"])
        self._record("model_usage", usage=safe, observation_id=observation_id)

    def abort(self, reason: str = "agent_error", detail: str = "") -> None:
        if self.closed:
            return
        if reason not in {"timeout", "budget_exceeded", "agent_error", "interrupted"}:
            raise ValueError("Unknown termination reason")
        self.termination = reason
        self._record("abort", reason=reason, detail=detail[:1000], revision=self.revision)
        self._end()

    def prediction(self) -> dict:
        if not self.closed:
            raise ValueError("Only a closed episode has an exportable prediction")
        return {"episode_id": self.episode_id, "image_id": self.image_id, "final_revision": self.revision,
                "state": {"annotations": self.annotations}, "termination": self.termination}

    def _end(self) -> None:
        if self._ended:
            return
        prediction = self.prediction()
        elapsed = self.elapsed()
        resources = {"wall_time_s": elapsed, "tool_calls": self._tool_calls, **deepcopy(self._model_usage)}
        self._record("end", termination=self.termination, final_revision=self.revision,
                     prediction_sha256=digest(prediction), resources=resources)
        self._ended = True
        write_json(self.output_dir / "prediction.json", prediction)
        write_json(self.output_dir / "resources.json", resources)
        receipt = {"protocol_version": PROTOCOL_VERSION, "episode_id": self.episode_id, "image_id": self.image_id,
                   "input_sha256": digest(self.input), "config_sha256": digest(self.config), "image_sha256": self.image_sha256,
                   "prediction_sha256": digest(prediction), "trajectory_head": self._head, "event_count": len(self.trace)}
        if self._key is not None:
            receipt["hmac_sha256"] = hmac.new(self._key, canonical_json(receipt).encode(), hashlib.sha256).hexdigest()
        write_json(self.output_dir / "receipt.json", receipt)

    def export(self) -> dict:
        if not self.closed:
            self.abort("interrupted", "Export requested before finish")
        return {"prediction": self.prediction(), "trajectory": deepcopy(self.trace),
                "prediction_path": str(self.output_dir / "prediction.json"),
                "trajectory_path": str(self.log_path), "receipt_path": str(self.output_dir / "receipt.json")}
