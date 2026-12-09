"""Single DatasetDoctor policy; the Runner owns state, pixels and accounting.

Only model-facing boxes use full-image integer norm1000 xyxy. Environment
requests, structured audit records and saved annotations retain pixel xywh.
"""
from __future__ import annotations

from collections import Counter
import copy
import json
import re
from typing import Any

from PIL import Image

from .models import ModelBackend, ModelResponse
from .prompts import build_system_prompt
from .schemas import TOOL_PARAMETERS, validate_schema


class AgentError(RuntimeError):
    pass


class ReplyError(ValueError):
    """A model reply cannot be turned into a valid request; the message is model-facing."""


class DegenerateBoxError(ReplyError):
    """A box is inverted or thinner than ``MIN_BOX_SIDE`` grid units on a side."""


def _unique_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"Non-finite JSON constant: {value}")


_DECODER = json.JSONDecoder(object_pairs_hook=_unique_pairs, parse_constant=_reject_constant)
_WRAPPERS = re.compile(r"```[A-Za-z]*|</?tool_call>")
_CLOSERS = {"{": "}", "[": "]"}


def _scan_brackets(text: str, start: int) -> tuple[int | None, list[str]]:
    """Scan the object at ``start``: (index of the first closer that does not match
    the innermost open bracket, or None if the object closes or the text ends; open stack)."""
    stack: list[str] = []
    in_string = escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in _CLOSERS:
            stack.append(char)
        elif char in "}]":
            if not stack or _CLOSERS[stack[-1]] != char:
                return index, stack
            stack.pop()
            if not stack:
                return None, stack
    return None, stack


def _insert_missing_closers(text: str, start: int) -> tuple[str, int] | None:
    """Insert the closers implied by mismatched ']' / '}' (e.g. '...}]' missing a '}').

    Returns (repaired text, inserted count), or None when there is no mismatch to
    repair. A reply cut off before its closers (truncation) is never completed.
    """
    inserted = 0
    for _ in range(16):
        index, stack = _scan_brackets(text, start)
        if index is None:
            return (text, inserted) if inserted else None
        opener = "{" if text[index] == "}" else "["
        if opener not in stack:
            return None
        missing = ""
        while stack[-1] != opener:
            missing += _CLOSERS[stack.pop()]
        text = text[:index] + missing + text[index:]
        inserted += len(missing)
    return None


def _decode_at(text: str, start: int) -> tuple[dict[str, Any], int, bool]:
    """Decode the object at ``start``; (value, end in ``text``, whether closers were inserted)."""
    try:
        value, end = _DECODER.raw_decode(text, start)
        return value, end, False
    except ValueError as exc:
        repaired = _insert_missing_closers(text, start)
        if repaired is not None:
            try:
                value, end = _DECODER.raw_decode(repaired[0], start)
                return value, end - repaired[1], True
            except ValueError:
                pass
        if not isinstance(exc, json.JSONDecodeError):  # duplicate key / non-finite constant
            raise ValueError(f"Invalid JSON ({exc}).") from exc
        near = text[max(start, exc.pos - 50):exc.pos + 10]
        unclosed = _scan_brackets(text, start)[1]
        cut = f" {len(unclosed)} bracket(s) are never closed." if unclosed else ""
        raise ValueError(f"Invalid JSON ({exc.msg} at char {exc.pos - start}) near ...{near!r}.{cut}") from exc


def extract_json_object(text: str) -> tuple[dict[str, Any], list[str]]:
    """Return the one JSON object in a reply and the normalizations that were needed.

    Accepted: the object alone, inside one code fence or ``<tool_call>`` tag, or
    with surrounding prose; a mismatched closer gets the missing closers inserted.
    Rejected with a model-facing ReplyError: no object, a malformed or truncated
    object, or several different objects.
    """
    found: list[tuple[dict[str, Any], int, int]] = []
    first_error: tuple[int, str] | None = None
    repaired = False
    position = 0
    while (start := text.find("{", position)) >= 0:
        try:
            value, end, closers_inserted = _decode_at(text, start)
        except ValueError as exc:
            if first_error is None:
                first_error = (start, str(exc))
            position = start + 1
            continue
        repaired = repaired or closers_inserted
        found.append((value, start, end))
        position = end
    if first_error is not None and (not found or first_error[0] < found[0][1]):
        raise ReplyError(f"{first_error[1]} Reply with exactly one complete JSON object.")
    if not found:
        raise ReplyError("No JSON object found. Reply with exactly one JSON object.")
    values = [value for value, _, _ in found]
    if any(value != values[0] for value in values[1:]):
        raise ReplyError(f"Reply contained {len(values)} different JSON objects; send exactly one per turn.")
    notes = ["repeated_object"] if len(values) > 1 else []
    if repaired:
        notes.append("inserted_missing_closer")
    if "```" in text:
        notes.append("code_fence")
    if "tool_call>" in text:
        notes.append("tool_call_tag")
    outside = text[:found[0][1]] + "".join(text[a[2]:b[1]] for a, b in zip(found, found[1:])) + text[found[-1][2]:]
    if _WRAPPERS.sub("", outside).strip():
        notes.append("surrounding_text")
    return values[0], notes


def action_parts(value: dict[str, Any]) -> tuple[str, dict[str, Any], list[str]]:
    """Split a reply object into (tool, arguments); accepts the ``name`` alias."""
    notes: list[str] = []
    if "tool" in value and "name" in value and value["tool"] != value["name"]:
        raise ReplyError('Use one "tool" key, not both "tool" and "name".')
    if "tool" in value:
        tool = value["tool"]
    elif "name" in value:
        tool = value["name"]
        notes.append("name_alias")
    else:
        raise ReplyError('Missing "tool". Reply as {"tool":"<name>","arguments":{...}}.')
    if not isinstance(tool, str) or not tool:
        raise ReplyError('"tool" must be a tool name string.')
    rest = {key: item for key, item in value.items() if key not in {"tool", "name", "arguments"}}
    if "arguments" not in value:
        if rest:
            notes.append("flat_arguments")
        return tool, rest, notes
    arguments = value["arguments"]
    if isinstance(arguments, str):
        try:
            arguments = _DECODER.decode(arguments)
        except ValueError as exc:
            raise ReplyError('"arguments" must be a JSON object.') from exc
        notes.append("string_arguments")
    if not isinstance(arguments, dict):
        raise ReplyError('"arguments" must be a JSON object.')
    if rest:
        notes.append("ignored_keys:" + ",".join(sorted(rest)))
    return tool, arguments, notes


def _is_box4(value: Any) -> bool:
    return (isinstance(value, list) and len(value) == 4
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value))


# Smallest accepted side of a model box, in 0-1000 grid units. Encoding rounds each
# edge by up to 0.5 unit, so a side under 2 units is within the grid's own rounding error.
MIN_BOX_SIDE = 2


class Norm1000Codec:
    """Model-facing box: integer [x1,y1,x2,y2] on a 0-1000 grid of the full image.

    Environment box: original-pixel [x,y,w,h]. Decoded values are rounded to
    0.01 px and always lie inside the image. A side under ``MIN_BOX_SIDE`` grid
    units (including x2 <= x1 or y2 <= y1) is rejected as degenerate.
    """

    name = "norm1000_xyxy"

    def __init__(self, width: int, height: int) -> None:
        self.width, self.height = width, height

    def encode(self, bbox: list[float]) -> list[int]:
        x, y, w, h = bbox
        return [round(1000 * x / self.width), round(1000 * y / self.height),
                round(1000 * (x + w) / self.width), round(1000 * (y + h) / self.height)]

    def decode(self, box: Any, field: str = "bbox") -> list[float]:
        if not _is_box4(box) or not all(type(v) is int for v in box):
            raise ReplyError(f"{field} must be [x1,y1,x2,y2] with 4 integers in 0-1000, got {box!r}.")
        if any(v < 0 or v > 1000 for v in box):
            raise ReplyError(f"{field} {box} is outside 0-1000; use full-image 0-1000 units, not pixels.")
        x1, y1, x2, y2 = box
        if x2 - x1 < MIN_BOX_SIDE or y2 - y1 < MIN_BOX_SIDE:
            raise DegenerateBoxError(f"{field} {box} is degenerate: it needs x2 - x1 >= {MIN_BOX_SIDE} "
                                     f"and y2 - y1 >= {MIN_BOX_SIDE}.")
        x, w = self._span(x1, x2, self.width)
        y, h = self._span(y1, y2, self.height)
        if w <= 0 or h <= 0:
            raise ReplyError(f"{field} {box} is smaller than 0.01 pixel.")
        return [x, y, w, h]

    @staticmethod
    def _span(low: float, high: float, size: int) -> tuple[float, float]:
        """Pixel (start, length) of a 0-1000 interval, kept inside [0, size]."""
        start = round(low * size / 1000, 2)
        length = round(round(high * size / 1000, 2) - start, 2)
        while length > 0 and start + length > size:
            length = round(length - 0.01, 2)
        return start, length


STALL_LIMIT = 8
MAX_RETAINED_IMAGES = 1
LOCAL_REPLY_ATTEMPTS = 2


def _text_message(role: str, text: str) -> dict[str, Any]:
    return {"role": role, "content": [{"type": "text", "text": text}]}


def _invalid_reply(text: str, error: str) -> str:
    return json.dumps({"invalid_model_reply": text, "agent_error": error}, ensure_ascii=False)


def _semantic_key(annotations: list[dict[str, Any]]) -> str:
    """Ignore IDs and order while retaining the multiplicity of equal objects."""
    return json.dumps(sorted(json.dumps([a["label"], [float(v) for v in a["bbox"]]], sort_keys=True)
                             for a in annotations))


class BaseAgent:
    """Minimal policy interface, also useful for explicit scripted test policies."""

    name = "DatasetDoctor"

    def reset(self, public_input: dict[str, Any], tool_schemas: Any = None) -> None:
        self.public_input = copy.deepcopy(public_input)
        self.tool_schemas = copy.deepcopy(tool_schemas or [])
        self.revision = 0
        self._usage: list[dict[str, Any]] = []
        self._deadline: float | None = None

    def set_deadline(self, deadline: float | None) -> None:
        self._deadline = deadline
        backend = getattr(self, "backend", None)
        if callable(getattr(backend, "set_deadline", None)):
            backend.set_deadline(deadline)

    def pop_model_usage(self) -> list[dict[str, Any]]:
        result, self._usage = self._usage, []
        return result

    def metadata(self) -> dict[str, Any]:
        return {"agent": self.name, "human_review": False, "external_access": False}


class DatasetDoctorAgent(BaseAgent):
    """Choose one action from an authoritative observation and complete histories."""

    def __init__(self, backend: ModelBackend) -> None:
        if getattr(backend, "box_format", None) != Norm1000Codec.name:
            raise ValueError(f"Unsupported backend box_format: {getattr(backend, 'box_format', None)!r}")
        self.backend = backend
        self.token_bounded = callable(getattr(backend, "count_tokens", None))
        self.output_reserve = self.token_budget = None
        if self.token_bounded:
            self.output_reserve = getattr(backend, "reserved_output_tokens", None)
            if self.output_reserve is None:
                self.output_reserve = backend.max_new_tokens
            if type(self.output_reserve) is not int or self.output_reserve < 1:
                raise ValueError(f"Backend output reserve must be positive: {self.output_reserve!r}")
            self.token_budget = backend.max_input_tokens - self.output_reserve
            if self.token_budget < 1:
                raise ValueError(f"Backend context {backend.max_input_tokens} cannot reserve {self.output_reserve} output tokens")

    def reset(self, public_input: dict[str, Any], tool_schemas: Any = None) -> None:
        super().reset(public_input, tool_schemas)
        self.system = build_system_prompt(tool_schemas or [])
        if callable(getattr(self.backend, "reset_episode", None)):
            self.backend.reset_episode()
        image = public_input["image"]
        self.codec = Norm1000Codec(image["width"], image["height"])
        self._turns: list[dict[str, Any]] = []
        self._history: list[dict[str, Any]] = []
        self._checkpoints: dict[int, list[dict[str, Any]]] = {0: []}
        self._seen = {_semantic_key(public_input["state"]["annotations"])}
        self._proposals: Counter[str] = Counter()
        self._edited_ids: Counter[str] = Counter()
        self._unsent: Counter[str] = Counter()
        self._pending: dict[str, Any] | str | None = None
        self._pending_error: str | None = None
        self._pending_notes: list[str] = []
        self._previous_annotations = copy.deepcopy(public_input["state"]["annotations"])
        self._action_count = self._stall = 0
        self.no_change_notes = self.degenerate_box_notes = self.repeat_notes = 0
        self.stall_guard_used = self.budget_guard_used = False
        self.max_context_tokens: int | None = None
        self.messages: list[dict[str, Any]] = []

    def _annotations(self, annotations: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{"id": a["id"], "label": a["label"], "bbox": self.codec.encode(a["bbox"])}
                for a in annotations]

    def _model_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        result = copy.deepcopy(arguments)
        if "bbox" in result:
            result["bbox"] = self.codec.encode(result["bbox"])
        return result

    def _receive(self, result: dict[str, Any] | None, observation: dict[str, Any]) -> None:
        if result is None:
            return
        if result.get("episode_id") != self.public_input["episode_id"]:
            raise AgentError("Result belongs to a different episode")
        if result.get("image_id") != self.public_input["image"]["id"]:
            raise AgentError("Result belongs to a different image")
        self._action_count += 1
        before = self.revision
        after = observation["revision"]
        ok = result.get("status") == "ok"
        tool = result.get("tool") or "invalid_reply"
        action = self._pending
        arguments = action.get("arguments", {}) if isinstance(action, dict) else {}
        rendered_args = self._model_arguments(arguments)
        detail = f"{tool} with arguments {json.dumps(rendered_args, ensure_ascii=False, separators=(',', ':'))}"
        data = result.get("data") or {}
        if ok:
            if tool == "create_annotation":
                detail += f" created {', '.join(data.get('new_annotation_ids', []))}"
            elif tool == "edit_annotation":
                old = next((a for a in self._previous_annotations if a["id"] == arguments.get("annotation_id")), None)
                if old is not None:
                    changes = []
                    for field in ("label", "bbox"):
                        if field in arguments and arguments[field] != old[field]:
                            previous = self.codec.encode(old[field]) if field == "bbox" else old[field]
                            changes.append(f"{old['id']}.{field} from {json.dumps(previous)} to {json.dumps(rendered_args[field])}")
                    detail += " changed " + (", ".join(changes) or "nothing")
            elif tool == "delete_annotation":
                detail += f" removed {arguments.get('annotation_id')}"
            elif tool == "revert":
                discarded = self._history[len(self._checkpoints.get(after, [])):]
                self._history = copy.deepcopy(self._checkpoints.get(after, []))
                detail = f"revert restored revision {after} from revision {before}."
                if discarded:
                    detail += " " + " ".join(f"Discarded action {entry['number']}: {entry['detail']}"
                                               for entry in discarded)
                detail += " Do not blindly repeat discarded edits."
                self._checkpoints = {revision: history for revision, history in self._checkpoints.items()
                                     if revision <= after}
            detail += f" (revision {before} -> {after})."
        else:
            error = result.get("error") or {}
            detail += f" failed (revision {before} -> {after}). The state is unchanged. Error: {error.get('code', 'INVALID_REPLY')}: {error.get('message', '')}"
            if self._pending_error:
                detail += f" Model reply was not executable: {self._pending_error} Raw reply: {action}"
        if self._pending_notes:
            detail += " " + " ".join(self._pending_notes)
        self._history.append({"number": self._action_count, "status": "success" if ok else "fail", "detail": detail})
        if ok and after > before:
            self._checkpoints[after] = copy.deepcopy(self._history)
        key = _semantic_key(observation["state"]["annotations"])
        progress = ok and tool in {"create_annotation", "edit_annotation", "delete_annotation"} and key not in self._seen
        self._stall = 0 if progress else self._stall + 1
        self._seen.add(key)
        self._pending_error = None
        self._pending_notes = []

    def _user_text(self, observation: dict[str, Any], local_feedback: list[str]) -> str:
        categories = [json.dumps(category, ensure_ascii=False) for category in self.public_input["categories"]]
        category_text = categories[0] if len(categories) == 1 else (" and ".join(categories) if len(categories) == 2
                        else ", ".join(categories[:-1]) + ", and " + categories[-1])
        parts = [self.public_input["task"], f"The allowed categories are {category_text}.",
                 f"You have {observation['budget']['tool_calls_remaining']} tool calls left.", "", "Action History"]
        parts += ([f"- Action {entry['number']} ({entry['status']}): {entry['detail']}" for entry in self._history]
                  or ["No actions have been taken."])
        parts += local_feedback
        parts += ["", "State History"]
        past = observation["state_history"]
        if not past:
            parts.append("There are no earlier states.")
        for state in past:
            parts += [f"Revision {state['revision']}:", json.dumps(self._annotations(state["annotations"]), ensure_ascii=False, indent=2), ""]
        parts += ["", "Current State", f"The current revision is {observation['revision']}.",
                  json.dumps(self._annotations(observation["state"]["annotations"]), ensure_ascii=False, indent=2)]
        return "\n".join(parts)

    def _bound_context(self) -> None:
        if not self.token_bounded:
            return
        tokens = self.backend.count_tokens(self.messages)
        self.max_context_tokens = max(self.max_context_tokens or 0, tokens)
        if tokens > self.token_budget:
            raise AgentError(f"Complete context has {tokens} tokens; limit {self.backend.max_input_tokens} minus output reserve {self.output_reserve} allows {self.token_budget}. Histories were not truncated.")

    def _to_env_action(self, value: dict[str, Any], current: dict[str, dict[str, Any]]) -> tuple[dict[str, Any], list[str]]:
        if set(value) - {"tool", "name", "arguments"}:
            raise ReplyError(f"Extra action fields: {sorted(set(value) - {'tool', 'name', 'arguments'})}")
        tool, arguments, notes = action_parts(value)
        if tool not in TOOL_PARAMETERS:
            raise ReplyError(f"Unknown tool: {tool}")
        try:
            validate_schema(arguments, TOOL_PARAMETERS[tool])
        except ValueError as exc:
            raise ReplyError(f"Invalid {tool} arguments: {exc}") from None
        action = {"tool": tool, "arguments": copy.deepcopy(arguments)}
        if "bbox" in arguments:
            known = current.get(arguments.get("annotation_id")) if tool == "edit_annotation" else None
            if (known is not None and _is_box4(arguments["bbox"])
                    and all(type(v) is int for v in arguments["bbox"])
                    and arguments["bbox"] == self.codec.encode(known["bbox"])):
                action["arguments"]["bbox"] = list(known["bbox"])
            else:
                action["arguments"]["bbox"] = self.codec.decode(arguments["bbox"])
        return action, notes

    def _return_action(self, action: dict[str, Any] | str) -> dict[str, Any] | str:
        self._pending = copy.deepcopy(action)
        return action

    def act(self, last_result: dict[str, Any] | None = None, image: Any = None, *,
            observation: dict[str, Any] | None = None) -> dict[str, Any] | str:
        if observation is None or not isinstance(image, Image.Image):
            raise AgentError("Every turn requires a Runner observation and its delivered PIL image")
        self._receive(last_result, observation)
        self.revision = observation["revision"]
        self._previous_annotations = copy.deepcopy(observation["state"]["annotations"])
        if observation["budget"]["tool_calls_remaining"] == 1:
            self.budget_guard_used = True
            return self._return_action({"tool": "finish", "arguments": {}})
        if self._stall >= STALL_LIMIT:
            self.stall_guard_used = True
            return self._return_action({"tool": "finish", "arguments": {}})
        current = {a["id"]: a for a in observation["state"]["annotations"]}
        local_feedback: list[str] = []
        for attempt in range(LOCAL_REPLY_ATTEMPTS):
            user = _text_message("user", self._user_text(observation, local_feedback))
            user["content"].append({"type": "image", "image": image})
            self.messages = [_text_message("system", self.system), user]
            self._bound_context()
            response = self.backend.generate(self.messages)
            if not isinstance(response, ModelResponse):
                raise AgentError(f"Model backend must return ModelResponse, got {type(response).__name__}")
            self._usage.append(response.usage())
            notes: list[str] = []
            error = None
            retryable = False
            key = response.text
            try:
                value, notes = extract_json_object(response.text)
                action, more = self._to_env_action(value, current)
                notes += more
                key = json.dumps(value, sort_keys=True, ensure_ascii=False)
                args = action["arguments"]
                known = current.get(args.get("annotation_id"))
                if action["tool"] == "edit_annotation" and known is not None and all(
                        args[field] == known[field] for field in ("label", "bbox") if field in args):
                    retryable = True
                    self.no_change_notes += 1
                    raise ReplyError(f"edit_annotation for {args['annotation_id']} changes nothing. At least one value must change.")
            except DegenerateBoxError as exc:
                error, retryable = str(exc), True
                self.degenerate_box_notes += 1
            except ReplyError as exc:
                error = str(exc)
            self._turns.append({"purpose": "action", "text": response.text, "parsed": error is None,
                                "normalizations": notes, "error": error, "observation_id": observation["observation_id"],
                                "user_text": user["content"][0]["text"],
                                "thinking_stripped": response.thinking_stripped, "thinking_text": response.thinking_text,
                                "input_tokens": response.input_tokens, "output_tokens": response.output_tokens,
                                "elapsed_s": response.elapsed_s})
            if error is not None:
                repeats = self._unsent[key]
                self._unsent[key] += 1
                feedback = f"Your last reply was not executed: {error} Keep the current state and return one valid action."
                if retryable and attempt + 1 < LOCAL_REPLY_ATTEMPTS and not repeats:
                    local_feedback.append(feedback)
                    continue
                self._pending_error = error
                self._pending_notes.extend(local_feedback)
                return self._return_action(_invalid_reply(response.text, error))
            self._pending_notes.extend(local_feedback)
            proposal = json.dumps(action, sort_keys=True, ensure_ascii=False)
            if self._proposals[proposal]:
                self.repeat_notes += 1
                self._pending_notes.append(f"This action was already proposed {self._proposals[proposal]} time(s); avoid repeated or speculative edits.")
            self._proposals[proposal] += 1
            if action["tool"] == "edit_annotation":
                identifier = action["arguments"]["annotation_id"]
                if self._edited_ids[identifier]:
                    self.repeat_notes += 1
                    self._pending_notes.append(f"Annotation {identifier} was already edited; revise it only to repair an error your own action introduced.")
                self._edited_ids[identifier] += 1
            return self._return_action(action)
        raise AgentError("Action regeneration exhausted without an outcome")

    def metadata(self) -> dict[str, Any]:
        model = self.backend.metadata() if callable(getattr(self.backend, "metadata", None)) else {"backend": type(self.backend).__name__}
        turns = getattr(self, "_turns", [])
        return {**super().metadata(), "model": model, "uses_vlm": True, "box_format": Norm1000Codec.name,
                "context_policy": "complete_active_histories_current_overlay_exact_token_check",
                "max_retained_images": MAX_RETAINED_IMAGES, "token_bounded": self.token_bounded,
                "token_budget": self.token_budget, "output_reserve_tokens": self.output_reserve,
                "max_context_tokens": getattr(self, "max_context_tokens", None),
                "budget_guard_used": getattr(self, "budget_guard_used", False), "stall_limit": STALL_LIMIT,
                "stall_guard_used": getattr(self, "stall_guard_used", False),
                "no_change_notes": getattr(self, "no_change_notes", 0),
                "degenerate_box_notes": getattr(self, "degenerate_box_notes", 0),
                "repeat_notes": getattr(self, "repeat_notes", 0),
                "replies": {"total": len(turns), "parsed": sum(t["parsed"] for t in turns),
                            "rejected": sum(not t["parsed"] for t in turns)},
                "model_turns": copy.deepcopy(turns)}


def create_agent(*, backend: ModelBackend | None = None) -> DatasetDoctorAgent:
    if backend is None:
        raise ValueError("DatasetDoctor requires an explicitly supplied model backend")
    return DatasetDoctorAgent(backend)
