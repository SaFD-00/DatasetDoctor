"""Independent replay and evidence verification for Runner-owned trajectories.

Hash chains detect edits but do not authenticate their author. Official use also
requires a receipt HMAC verified with an operator-held key that is never available
to the evaluated policy. No generation manifest or injection history is accepted.
"""
from __future__ import annotations

import hashlib
import hmac
import io
from copy import deepcopy
from pathlib import Path

import PIL
from PIL import Image

from .common import PROTOCOL_VERSION, ProtocolError, canonical_json, contained_path, digest, load_json, state_diff
from .environment import apply_operations, render_observation
from .schemas import parse_action, validate_annotations, validate_config, validate_input


def load_trajectory(path: str | Path) -> list[dict]:
    import json
    def pairs(items):
        output = {}
        for key, value in items:
            if key in output:
                raise ValueError(f"Duplicate trajectory JSON key: {key}")
            output[key] = value
        return output
    with open(path, encoding="utf-8") as f:
        return [json.loads(line, object_pairs_hook=pairs) for line in f if line.strip()]


class ReplayFailure(ValueError):
    pass


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ReplayFailure(message)


def verify_trajectory(config: dict, public_input: dict, prediction: dict, trajectory: list[dict], *,
                      run_dir: str | Path | None = None, asset_root: str | Path | None = None,
                      attestation_key: bytes | None = None) -> dict:
    """Independently reconstruct active revisions, delivered pixels and resource accounting."""
    result = {"valid_trajectory": False, "semantic_changed": False, "finished": False,
              "within_budget": False, "attestation_verified": False, "pixel_evidence_verified": False,
              "errors": [], "edit_count": 0, "revert_count": 0, "tool_error_count": 0,
              "last_semantic_revision": None, "resources": {}, "termination": None}
    try:
        validate_config(config)
        validate_input(public_input)
        require(isinstance(trajectory, list) and len(trajectory) >= 2, "Missing runner trajectory")
        first = trajectory[0]
        require(first.get("kind") == "start", "Trajectory must start with a start event")
        require(first.get("input_sha256") == digest(public_input), "Input fingerprint mismatch")
        require(first.get("config_sha256") == digest(config), "Configuration fingerprint mismatch")
        require(first.get("protocol_version") == PROTOCOL_VERSION,
                f"Unsupported trajectory protocol version {first.get('protocol_version')!r}; this replay verifies protocol {PROTOCOL_VERSION!r} only")
        require(first.get("initial_state_sha256") == digest(public_input["state"]["annotations"]), "Initial state mismatch")
        original = None
        if asset_root is not None:
            raw = contained_path(asset_root, public_input["image"]["file"]).read_bytes()
            require(hashlib.sha256(raw).hexdigest() == first.get("image_sha256"), "Original asset checksum mismatch")
            original = Image.open(io.BytesIO(raw)).convert("RGB")
            require(original.size == (public_input["image"]["width"], public_input["image"]["height"]), "Original dimensions mismatch")
        snapshots = [deepcopy(public_input["state"]["annotations"])]
        history, observations, delivered = [], {}, set()
        reserved = {a["id"] for a in snapshots[0]}
        ann_seq = used = observation_seq = 0
        pending = None
        previous_hash, previous_elapsed = "0" * 64, -1.0
        termination, ended, visual_count = None, False, 0
        metered = {"input_tokens": 0, "output_tokens": 0, "peak_vram_mb": None}
        for seq, event in enumerate(trajectory, 1):
            require(not ended, "Events after terminal end event")
            require(type(event.get("seq")) is int and event["seq"] == seq, "Noncontiguous event sequence")
            require(event.get("episode_id") == public_input["episode_id"] and event.get("image_id") == public_input["image"]["id"], "Cross-episode/image event")
            require(event.get("previous_hash") == previous_hash, "Broken hash-chain linkage")
            require(event.get("event_hash") == digest({k: v for k, v in event.items() if k != "event_hash"}), "Event hash mismatch")
            previous_hash = event["event_hash"]
            elapsed = event.get("elapsed_s")
            require(type(elapsed) in (int, float) and elapsed >= 0 and elapsed >= previous_elapsed, "Invalid/nonmonotonic elapsed time")
            previous_elapsed = elapsed
            kind, revision = event.get("kind"), len(snapshots)-1
            if kind == "start":
                require(seq == 1, "Duplicate start event")
                continue
            if kind == "observation":
                require(termination is None and pending is None, "Observation outside active episode")
                observation_seq += 1
                observation = event.get("observation", {})
                identifier = f"obs_{observation_seq:04d}"
                require(observation.get("observation_id") == identifier and observation.get("revision") == revision, "Observation ID/revision mismatch")
                require(observation.get("state") == {"annotations": snapshots[-1]}, "Observation state mismatch")
                require(observation.get("state_history") == [{"revision": i, "annotations": state} for i, state in enumerate(snapshots[:-1])], "Observation active state history mismatch")
                require(event.get("state_sha256") == digest(snapshots[-1]), "Observation state hash mismatch")
                budget = observation.get("budget", {})
                require(budget.get("tool_calls_used") == used and budget.get("tool_calls_remaining") == max(0, config["budget"]["max_tool_calls"]-used), "Observation budget mismatch")
                require(type(budget.get("elapsed_s")) in (int, float) and 0 <= budget["elapsed_s"] <= elapsed, "Observation time mismatch")
                require(abs(budget.get("wall_time_remaining_s", -1)-max(0, config["budget"]["max_wall_time_s"]-budget["elapsed_s"])) < 1e-6, "Observation remaining time mismatch")
                require(original is not None and run_dir is not None, "Visual observations require original asset and observation files")
                require(first.get("render", {}).get("pillow") == PIL.__version__, "Renderer version mismatch")
                png, metadata = render_observation(original, snapshots[-1], overlay=True, max_dimension=first.get("render", {}).get("max_dimension", 1024))
                metadata.update(asset_ref=f"observations/{identifier}.png", asset_sha256=hashlib.sha256(png).hexdigest())
                require(observation.get("image") == metadata, "Visual metadata or rendered pixels mismatch")
                saved = contained_path(run_dir, metadata["asset_ref"]).read_bytes()
                require(saved == png, "Observation pixels missing/modified")
                observations[identifier] = deepcopy(observation)
                continue
            if kind == "delivery":
                require(termination is None and pending is None, "Delivery outside active episode")
                identifier = event.get("observation_id")
                require(identifier == f"obs_{observation_seq:04d}" and identifier in observations and identifier not in delivered, "Unknown, stale or repeated observation delivery")
                observation = observations[identifier]
                require(observation["revision"] == revision and observation["state"]["annotations"] == snapshots[-1] and observation["budget"]["tool_calls_used"] == used, "Delivery state mismatch")
                require(event.get("observation_sha256") == digest(observation) and event.get("revision") == revision, "Delivery binding mismatch")
                require(event.get("asset_sha256") == observation["image"]["asset_sha256"] and event.get("rendered_size") == observation["image"]["rendered_size"], "Delivered pixels mismatch")
                delivered.add(identifier)
                visual_count += 1
                continue
            if kind == "model_usage":
                require(termination is None and pending is None, "Usage outside active inference")
                identifier = event.get("observation_id")
                require(identifier == f"obs_{observation_seq:04d}" and identifier in delivered and observations[identifier]["revision"] == revision and observations[identifier]["budget"]["tool_calls_used"] == used, "Model usage observation binding mismatch")
                usage = event.get("usage", {})
                for name in ("input_tokens", "output_tokens"):
                    value = usage.get(name)
                    if type(value) is int and value >= 0:
                        metered[name] += value
                if type(usage.get("peak_vram_mb")) in (int, float):
                    metered["peak_vram_mb"] = max(metered["peak_vram_mb"] or 0, usage["peak_vram_mb"])
                continue
            if kind == "call":
                require(termination is None and pending is None, "Call after termination or before previous result")
                require(event.get("revision") == revision, "Call revision mismatch")
                identifier = f"obs_{observation_seq:04d}"
                require(identifier in delivered and observations[identifier]["revision"] == revision
                        and observations[identifier]["budget"]["tool_calls_used"] == used,
                        "Call lacks the current delivered observation")
                used += 1
                require(event.get("call_id") == f"c_{used:04d}", "Call ID sequence mismatch")
                pending = event
                continue
            if kind == "result":
                require(pending is not None and event.get("call_id") == pending["call_id"], "Result without outstanding call")
                response = event.get("result", {})
                require(response.get("episode_id") == public_input["episode_id"] and response.get("image_id") == public_input["image"]["id"] and response.get("call_id") == pending["call_id"], "Cross-bound result")
                budget = response.get("budget", {})
                require(budget.get("tool_calls_used") == used and budget.get("tool_calls_remaining") == max(0, config["budget"]["max_tool_calls"]-used), "Call accounting mismatch")
                require(type(budget.get("elapsed_s")) in (int, float) and pending["elapsed_s"] <= budget["elapsed_s"] <= elapsed, "Result wall-clock mismatch")
                require(abs(budget.get("wall_time_remaining_s", -1)-max(0, config["budget"]["max_wall_time_s"]-budget["elapsed_s"])) < 1e-6, "Remaining wall time mismatch")
                try:
                    action = parse_action(pending["action"])
                except ProtocolError:
                    action = None
                status, data = response.get("status"), response.get("data", {})
                if status == "error":
                    require(response.get("revision") == revision, "Failed call changed revision")
                    require(isinstance(response.get("error"), dict) and isinstance(response["error"].get("code"), str), "Malformed tool error")
                    require(event.get("transition_elapsed_s") is None, "Failed call claims a transition")
                    result["tool_error_count"] += 1
                else:
                    require(status == "ok" and action is not None and used <= config["budget"]["max_tool_calls"], "Invalid successful result")
                    tool, args = action["tool"], action["arguments"]
                    require(response.get("tool") == tool, "Tool/result name mismatch")
                    transition_time = event.get("transition_elapsed_s")
                    require(type(transition_time) in (int, float) and pending["elapsed_s"] <= transition_time <= budget["elapsed_s"] and transition_time < config["budget"]["max_wall_time_s"], "Late or untimed transition")
                    if tool in {"create_annotation", "edit_annotation", "delete_annotation"}:
                        new_ids = []
                        if tool == "create_annotation":
                            while True:
                                ann_seq += 1
                                identifier = f"n_{ann_seq:04d}"
                                if identifier not in reserved:
                                    break
                            new_ids = [identifier]
                            operation = {"op": "add_annotation", "label": args["label"], "bbox": args["bbox"]}
                        elif tool == "edit_annotation":
                            operation = {"op": "update_annotation", "annotation_id": args["annotation_id"], "set": {k: deepcopy(args[k]) for k in ("label", "bbox") if k in args}}
                        else:
                            operation = {"op": "delete_annotation", "annotation_id": args["annotation_id"]}
                        candidate, resolved = apply_operations(snapshots[-1], [operation], new_ids)
                        validate_annotations(candidate, public_input)
                        require(tool != "edit_annotation" or candidate != snapshots[-1], "No-op edit accepted")
                        diff = state_diff(snapshots[-1], candidate)
                        expected = {"changed_annotation_ids": diff["changed_annotation_ids"], "new_annotation_ids": new_ids,
                                    "semantic_changed": diff["semantic_changed"], "applied_operations": resolved}
                        require(data == expected and response.get("revision") == revision+1, "Edit result mismatch")
                        snapshots.append(candidate)
                        history.append({"revision": revision+1, "action_seq": pending["seq"], "tool": tool, "arguments": deepcopy(args), **deepcopy(data)})
                        result["edit_count"] += 1
                    elif tool == "revert":
                        target = args["revision"]
                        require(target < revision, "Invalid revert target")
                        diff = state_diff(snapshots[-1], snapshots[target])
                        expected = {"from_revision": revision, "discarded": history[target:], "state_delta": diff,
                                    "changed_annotation_ids": diff["changed_annotation_ids"], "semantic_changed": diff["semantic_changed"]}
                        require(data == expected and response.get("revision") == target, "Revert result mismatch")
                        snapshots, history = snapshots[:target+1], history[:target]
                        result["revert_count"] += 1
                    else:
                        require(data == {"termination": "finished", "final_revision": revision} and response.get("revision") == revision, "Finish result mismatch")
                        termination = "finished"
                    if tool != "finish" and diff["semantic_changed"]:
                        result["semantic_changed"] = True
                        result["last_semantic_revision"] = len(snapshots)-1
                require(event.get("state_sha256") == digest(snapshots[-1]), "State changed outside legal transitions")
                pending = None
                continue
            if kind == "abort":
                require(termination is None and pending is None, "Invalid abort ordering")
                require(event.get("reason") in {"timeout", "budget_exceeded", "agent_error", "interrupted"} and event.get("revision") == revision, "Invalid abort reason/revision")
                termination = event["reason"]
                continue
            if kind == "end":
                require(pending is None and termination is not None and seq == len(trajectory), "Incomplete/early end event")
                require(event.get("termination") == termination and event.get("final_revision") == revision, "End state mismatch")
                expected_prediction = {"episode_id": public_input["episode_id"], "image_id": public_input["image"]["id"],
                    "final_revision": revision, "state": {"annotations": snapshots[-1]}, "termination": termination}
                require(prediction == expected_prediction and event.get("prediction_sha256") == digest(prediction), "Prediction mismatch")
                resources = event.get("resources", {})
                require(resources.get("tool_calls") == used, "End call accounting mismatch")
                require(type(resources.get("wall_time_s")) in (int, float) and trajectory[seq-2]["elapsed_s"] <= resources["wall_time_s"] <= elapsed, "Invalid end wall time")
                for name, value in metered.items():
                    require(resources.get(name) == value, f"Model resource accounting mismatch: {name}")
                result["resources"] = deepcopy(resources)
                ended = True
                continue
            raise ReplayFailure(f"Unknown event kind: {kind}")
        require(ended, "Trajectory was not finalized by the Runner")
        result.update(valid_trajectory=True, finished=termination == "finished", termination=termination,
                      within_budget=used <= config["budget"]["max_tool_calls"] and result["resources"]["wall_time_s"] <= config["budget"]["max_wall_time_s"],
                      pixel_evidence_verified=visual_count > 0)
        if attestation_key is not None:
            require(run_dir is not None, "Attestation verification requires receipt.json")
            receipt = load_json(Path(run_dir) / "receipt.json")
            signature = receipt.pop("hmac_sha256", None)
            expected_receipt = {"protocol_version": PROTOCOL_VERSION, "episode_id": public_input["episode_id"], "image_id": public_input["image"]["id"],
                "input_sha256": digest(public_input), "config_sha256": digest(config), "image_sha256": first["image_sha256"],
                "prediction_sha256": digest(prediction), "trajectory_head": trajectory[-1]["event_hash"], "event_count": len(trajectory)}
            require(receipt == expected_receipt, "Receipt does not bind this input/config/result/trace")
            expected = hmac.new(attestation_key, canonical_json(receipt).encode(), hashlib.sha256).hexdigest()
            require(isinstance(signature, str) and hmac.compare_digest(signature, expected), "Runner receipt signature verification failed")
            result["attestation_verified"] = True
    except (ValueError, TypeError, KeyError, IndexError, OSError, AttributeError, RecursionError) as exc:
        result["valid_trajectory"] = False
        result["errors"].append(f"{type(exc).__name__}: {exc}")
    return result
