"""One JSON-Schema contract for runtime validation and exported schemas.

The integer checker intentionally rejects booleans AND floating-point 1.0. JSON
Schema normally accepts integral floats, while this benchmark's contract does not.
"""
from __future__ import annotations

import json
from copy import deepcopy
from jsonschema import Draft202012Validator, validators
from .common import ProtocolError, reject_nonfinite

StrictValidator = validators.extend(Draft202012Validator, type_checker=Draft202012Validator.TYPE_CHECKER.redefine(
    "integer", lambda _checker, value: type(value) is int))


def obj(properties: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": properties, "required": required if required is not None else list(properties), "additionalProperties": False}


STRING = {"type": "string", "minLength": 1, "maxLength": 128}
REV = {"type": "integer", "minimum": 0}
BBOX = {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4}
ANN = obj({"id": STRING, "label": STRING, "bbox": BBOX})
STATE = obj({"annotations": {"type": "array", "items": ANN, "maxItems": 10000}})
DEFAULT_BENCHMARK_EPISODES = 60
SUBMISSION_FORMAT = "annotrepair-submission-v1"
SUBMISSION_SCHEMA = obj({
    "format": {"const": SUBMISSION_FORMAT},
    "dataset_fingerprint": {"type": "string", "pattern": "^[0-9a-f]{64}$", "maxLength": 64},
    "episodes": {"type": "array", "minItems": 1,
                 "items": obj({
                     "episode_id": STRING,
                     "image_id": STRING,
                     "annotations": STATE["properties"]["annotations"],
                     "termination": {"enum": ["finished", "timeout", "budget_exceeded", "agent_error", "interrupted"]},
                     "tool_calls": {"type": "integer", "minimum": 0},
                     "wall_time_s": {"type": "number", "minimum": 0},
                 })},
})
ADD = obj({"op": {"const": "add_annotation"}, "label": STRING, "bbox": BBOX})
UPDATE = obj({"op": {"const": "update_annotation"}, "annotation_id": STRING,
              "set": {**obj({"label": STRING, "bbox": BBOX}, []), "minProperties": 1}})
DELETE = obj({"op": {"const": "delete_annotation"}, "annotation_id": STRING})
TOOL_PARAMETERS = {
    "create_annotation": obj({"label": STRING, "bbox": BBOX}),
    "edit_annotation": {**obj({"annotation_id": STRING, "label": STRING, "bbox": BBOX}, ["annotation_id"]),
                        "anyOf": [{"required": ["label"]}, {"required": ["bbox"]}]},
    "delete_annotation": obj({"annotation_id": STRING}),
    "revert": obj({"revision": REV}),
    "finish": obj({}),
}

TOOL_DESCRIPTIONS = {
    "create_annotation": "Create one annotation.",
    "edit_annotation": "Change the label or box of one current annotation.",
    "delete_annotation": "Delete one current annotation.",
    "revert": "Restore an earlier active revision and discard later states.",
    "finish": "Finish with the current state.",
}

INPUT_SCHEMA = obj({
    "episode_id": STRING,
    "task": {"type": "string", "minLength": 1},
    "image": obj({"id": STRING, "file": {"type": "string", "minLength": 1},
        "width": {"type": "integer", "minimum": 1}, "height": {"type": "integer", "minimum": 1},
        "metadata": {"type": "object"}}, ["id", "file", "width", "height"]),
    "categories": {"type": "array", "items": STRING, "uniqueItems": True, "minItems": 1},
    "documents": {"type": "object", "additionalProperties": obj({"kind": {"enum": ["annotation_policy", "operational_record"]}, "text": {"type": "string"}})},
    "state": STATE,
})

DEFAULT_CONFIG = {
    "bbox_format": "xywh_pixel", "scale": {"id": "fixture", "num_episodes": 8, "images_per_episode": 1},
    "budget": {"max_tool_calls": 30, "max_wall_time_s": 500},
    "matching": {"iou_threshold": 0.75, "aux_iou_thresholds": [0.5, 0.9], "diagnostic_min_iou": 0.1,
                 "strategy": "max_cardinality_then_total_iou", "use_annotation_ids": False},
    "preservation_policy": "initial_true_positive_not_worse",
    "episode_isolation": True, "external_access": False, "tools": list(TOOL_PARAMETERS),
}


def validate_schema(value: object, schema: dict) -> None:
    reject_nonfinite(value)
    error = next(iter(StrictValidator(schema).iter_errors(value)), None)
    if error:
        path = ".".join(str(x) for x in error.absolute_path) or "$"
        raise ValueError(f"{path}: {error.message}")


def validate_annotations(items: list[dict], public_input: dict) -> None:
    validate_schema({"annotations": items}, STATE)
    ids = [a["id"] for a in items]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate annotation IDs")
    width, height = public_input["image"]["width"], public_input["image"]["height"]
    categories = public_input["categories"]
    for a in items:
        if a["label"] not in categories:
            raise ValueError(f"Unknown category: {a['label']}")
        x, y, w, h = a["bbox"]
        if min(x, y) < 0 or w <= 0 or h <= 0 or x + w > width or y + h > height:
            raise ValueError(f"Invalid original-pixel xywh box for annotation {a['id']}")


def validate_input(public_input: dict) -> None:
    validate_schema(public_input, INPUT_SCHEMA)
    validate_annotations(public_input["state"]["annotations"], public_input)
    doc_ids = public_input["image"].get("metadata", {}).get("document_ids", [])
    if not isinstance(doc_ids, list) or any(i not in public_input["documents"] for i in doc_ids):
        raise ValueError("image.metadata.document_ids must refer to allowlisted documents")


def validate_config(config: dict) -> None:
    reject_nonfinite(config)
    if type(config.get("scale", {}).get("images_per_episode")) is not int or config["scale"]["images_per_episode"] != 1:
        raise ValueError("Exactly one original image per episode is mandatory")
    if config.get("bbox_format") != "xywh_pixel" or config.get("episode_isolation") is not True or config.get("external_access") is not False:
        raise ValueError("Unsupported coordinate or isolation policy")
    if config.get("preservation_policy") != DEFAULT_CONFIG["preservation_policy"] or "recheck_policy" in config:
        raise ValueError("Unsupported preservation policy or obsolete recheck_policy")
    budget = config.get("budget", {})
    if type(budget.get("max_tool_calls")) is not int or budget["max_tool_calls"] < 1:
        raise ValueError("max_tool_calls must be a positive integer")
    if type(budget.get("max_wall_time_s")) not in (int, float) or budget["max_wall_time_s"] <= 0:
        raise ValueError("max_wall_time_s must be a positive finite number")
    matching = config.get("matching", {})
    if matching.get("strategy") != "max_cardinality_then_total_iou" or matching.get("use_annotation_ids") is not False:
        raise ValueError("Unsupported matching strategy")
    for value in [matching.get("iou_threshold"), matching.get("diagnostic_min_iou"), *matching.get("aux_iou_thresholds", [])]:
        if type(value) not in (int, float) or not 0 < value <= 1:
            raise ValueError("IoU thresholds must be finite numbers in (0,1]")
    if set(config.get("tools", [])) != set(TOOL_PARAMETERS) or len(config["tools"]) != 5:
        raise ValueError("The benchmark exposes exactly the five specified tools")


MAX_ACTION_DEPTH = 16


def check_action_tree(value: object) -> None:
    """Bound container nesting and require UTF-8 encodable strings, without recursion.

    Runs before any recursive validator, copier or hasher touches the value, so a
    deeply nested or cyclic action and a lone surrogate (e.g. ``"\\ud83d"``) both
    fail as ordinary format errors. Messages never echo the offending string.
    """
    stack = [(value, 1)]
    while stack:
        item, depth = stack.pop()
        if isinstance(item, str):
            try:
                item.encode("utf-8")
            except UnicodeEncodeError:
                raise ValueError("Strings must be valid Unicode; lone surrogate escapes are rejected") from None
        elif isinstance(item, (dict, list, tuple)):
            if depth > MAX_ACTION_DEPTH:
                raise ValueError(f"Action nesting exceeds the maximum depth of {MAX_ACTION_DEPTH}")
            children = [*item.keys(), *item.values()] if isinstance(item, dict) else item
            stack.extend((child, depth + 1) for child in children)


def parse_action(action: str | dict) -> dict:
    code = "INVALID_ARGUMENT"
    if isinstance(action, str):
        code = "MALFORMED_JSON"
        def pairs(items):
            result = {}
            for k, v in items:
                if k in result:
                    raise ValueError(f"Duplicate key {k!r}")
                result[k] = v
            return result
        try:
            action = json.loads(action, object_pairs_hook=pairs)
        except RecursionError as exc:
            raise ProtocolError("MALFORMED_JSON", f"Action nesting exceeds the maximum depth of {MAX_ACTION_DEPTH}") from exc
        except (ValueError, TypeError) as exc:
            raise ProtocolError("MALFORMED_JSON", str(exc)) from exc
    try:
        check_action_tree(action)
    except ValueError as exc:
        raise ProtocolError(code, str(exc)) from exc
    try:
        validate_schema(action, obj({"tool": STRING, "arguments": {"type": "object"}}))
    except (ValueError, TypeError) as exc:
        raise ProtocolError("INVALID_ARGUMENT", str(exc)) from exc
    if action["tool"] not in TOOL_PARAMETERS:
        raise ProtocolError("UNKNOWN_TOOL", f"Unknown tool: {action['tool']}")
    try:
        validate_schema(action["arguments"], TOOL_PARAMETERS[action["tool"]])
    except (ValueError, TypeError) as exc:
        raise ProtocolError("INVALID_ARGUMENT", str(exc)) from exc
    return deepcopy(action)


def tool_schemas() -> list[dict]:
    return [{"name": name, "description": TOOL_DESCRIPTIONS[name], "parameters": deepcopy(schema)}
            for name, schema in TOOL_PARAMETERS.items()]
