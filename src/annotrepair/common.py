"""Small, deterministic primitives shared by the runner and its independent audit.

No module in the execution or evaluation path imports the private dataset builder.
JSON is canonicalized with nonfinite values rejected, rather than silently clipped.
"""
from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from copy import deepcopy
from pathlib import Path
from typing import Any

# Trajectory and receipt protocol written by the environment and accepted by replay.
PROTOCOL_VERSION = "3.0"


class ProtocolError(ValueError):
    def __init__(self, code: str, message: str, retryable: bool = True):
        super().__init__(message)
        self.code, self.message, self.retryable = code, message, retryable

    def as_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "retryable": self.retryable}


def reject_nonfinite(value: Any) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("Non-finite numbers are not valid benchmark JSON")
    if isinstance(value, dict):
        if any(not isinstance(k, str) for k in value):
            raise ValueError("All JSON object keys must be strings")
        for item in value.values():
            reject_nonfinite(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            reject_nonfinite(item)


def canonical_json(value: Any) -> str:
    reject_nonfinite(value)
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: str | Path) -> Any:
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key: {key}")
            result[key] = value
        return result
    with open(path, encoding="utf-8") as f:
        value = json.load(f, object_pairs_hook=pairs, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"Invalid JSON number: {x}")))
    reject_nonfinite(value)
    return value


def write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    reject_nonfinite(value)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def semantic_key(annotation: dict) -> tuple:
    return annotation["label"], tuple(annotation["bbox"])


def semantic_counter(annotations: list[dict]) -> Counter:
    return Counter(semantic_key(a) for a in annotations)


def semantic_equal(left: list[dict], right: list[dict]) -> bool:
    return semantic_counter(left) == semantic_counter(right)


def state_diff(before: list[dict], after: list[dict]) -> dict:
    old, new = {a["id"]: a for a in before}, {a["id"]: a for a in after}
    added = [deepcopy(new[i]) for i in sorted(new.keys() - old.keys())]
    deleted = [deepcopy(old[i]) for i in sorted(old.keys() - new.keys())]
    updated = [{"annotation_id": i, "before": deepcopy(old[i]), "after": deepcopy(new[i])}
               for i in sorted(old.keys() & new.keys()) if old[i] != new[i]]
    return {"added": added, "deleted": deleted, "updated": updated,
            "changed_annotation_ids": sorted([a["id"] for a in added + deleted] + [u["annotation_id"] for u in updated]),
            "semantic_changed": not semantic_equal(before, after)}


def contained_path(root: str | Path, relative: str) -> Path:
    """Disallow absolute paths, traversal and symlink escapes for public assets."""
    root = Path(root).resolve()
    p = Path(relative)
    if p.is_absolute() or ".." in p.parts or not relative or "\\" in relative:
        raise ValueError("Asset paths must be relative paths inside the supplied public root")
    full = (root / p).resolve()
    if not full.is_relative_to(root):
        raise ValueError("Asset path escapes the allowed root")
    return full

