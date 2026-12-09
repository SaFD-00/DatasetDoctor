"""Native source vocabulary, independent of the collected sample."""
from __future__ import annotations

import json


def native_key(native_id, name):
    return json.dumps([type(native_id).__name__, native_id, name], ensure_ascii=False, sort_keys=True)


def is_control_class(source, native_id, name):
    """Explicit publisher control vocabulary; difficulty flags do not define classes."""
    return (source == "kitti" and name == "DontCare") or (
        source == "visdrone" and type(native_id) is int and native_id in (0, 11))


def make_catalog(source, version, entries):
    names = {}
    for entry in entries:
        names.setdefault(entry["name"], set()).add(native_key(entry["native_category_id"], entry["name"]))
    classes, seen, id_names = [], set(), {}
    for entry in entries:
        name, native_id = entry["name"], entry["native_category_id"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{source}: empty native category name: {entry!r}")
        if native_id is not None:
            id_key = json.dumps([type(native_id).__name__, native_id], ensure_ascii=False)
            if id_key in id_names and id_names[id_key] != name:
                raise ValueError(f"{source}: native category ID has conflicting names: {native_id!r}")
            id_names[id_key] = name
        key = native_key(native_id, name)
        if key in seen:
            raise ValueError(f"{source}: duplicate native category: {key}")
        seen.add(key)
        label = f"{source}:{name}"
        if len(names[name]) > 1:
            label += f" [{type(native_id).__name__}:{json.dumps(native_id, ensure_ascii=False)}]"
        classes.append({"native_category_id": native_id, "name": name, "label": label,
                        "is_control": is_control_class(source, native_id, name),
                        "original": entry.get("category_definition", entry.get("original", {}))})
    if not classes:
        raise ValueError(f"{source}: full native class catalog is empty")
    return {"source_dataset": source, "source_version": version, "classes": classes,
            "target_agent_labels": [entry["label"] for entry in classes if not entry["is_control"]],
            "mapping_policy": "native namespace; no inferred cross-source equivalence"}
