"""Reproducible command-line workflows for public execution and private scoring.

This coordinator is trusted operator code. Agent policies receive only deep-copied
public inputs and bound tool observations. Before any episode executes, a scored run
checks every selected reference once (review gate, metadata, initial-state counts)
so that a rejected reference never costs model time; agents never receive these
values. Full-tree verification hashes reference and metadata bytes, while
``--no-evaluate`` execution never parses references. No generator log is parsed
by execution/scoring. Preparation downloads are explicit and precede all
episode timers.
"""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import html
import importlib.metadata
import json
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory
import time
from typing import Any

from PIL import Image

from . import __version__
from .agents import create_agent
from .common import digest, file_sha256, load_json, write_json
from .evaluation import evaluate_episode, reference_preflight
from .dataset_verification import DatasetVerificationError, MANIFEST_NAME, verify_dataset
from .path_contract import layout, safe_path
from .integrity import load_trajectory
from .matching import DIAGNOSTIC_KINDS
from .metrics import aggregate_results, operation_columns, paired_comparison, reference_metadata
from .models import THINKING_BUDGET, QwenVLMBackend, prefetch_model
from .runner import run_episode
from .schemas import (DEFAULT_BENCHMARK_EPISODES, INPUT_SCHEMA, STATE, SUBMISSION_SCHEMA, tool_schemas,
                      validate_annotations, validate_config, validate_input)

SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")
RUN_FORMAT = "annotrepair-run-v1"
DEFAULT_MODEL_ID = "Qwen/Qwen3.5-4B"
RECORDED_PACKAGES = ("torch", "transformers", "accelerate", "torchvision", "Pillow", "numpy", "scipy")
# Shard manifest fields that legitimately differ between the shards of one pooled run;
# every other field must be identical. The backend's torch device string, load time
# and memory probes are per-process placement/measurements (the GPU model is compared).
SHARD_LOCAL_FIELDS = ("created_utc", "finished_utc", "preparation_time_s", "status", "completed_episodes",
                      "episodes", "shard", "last_evaluated_utc")
SHARD_LOCAL_MODEL_FIELDS = ("device", "model_load_time_s", "memory")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _episode_count(value: str) -> int | str:
    if value == "all":
        return value
    try:
        number = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("episodes must be a positive integer or all") from error
    if number < 1:
        raise argparse.ArgumentTypeError("episodes must be a positive integer or all")
    return number


def _invalidate_evaluation(output: Path, report: dict) -> None:
    """Publish invalid status before withdrawing all formerly successful scores."""
    write_json(output / "verification_report.json", report)
    manifest_path = output / "run_manifest.json"
    if manifest_path.is_file():
        manifest = load_json(manifest_path)
        manifest.update(evaluation_status="invalid", status="verification_failed")
        write_json(manifest_path, manifest)
    for path in [output / name for name in ("summary.json", "summary.csv", "index.html")]:
        path.unlink(missing_ok=True)
    for path in output.glob("*/evaluation.json"):
        path.unlink()


def _verify_dataset(dataset: Path, output: Path | None = None, manifest: dict | None = None) -> dict:
    try:
        report = verify_dataset(dataset)
        if manifest is not None and manifest.get("dataset_binding") != report["binding"]:
            raise DatasetVerificationError("Dataset manifest/tree/source policy does not match run binding", report)
        if manifest is not None and report["mode"] == "collected_benchmark":
            try:
                _verify_collected_selection(dataset, output, manifest)
            except (ValueError, OSError, KeyError, TypeError) as error:
                raise DatasetVerificationError(f"Run binding failed: {error}", report) from error
        if output is not None:
            write_json(output / "verification_report.json", {**report, "checked_utc": _utc_now()})
        return report
    except DatasetVerificationError as error:
        if output is not None:
            _invalidate_evaluation(output, error.report)
        raise


def _verify_collected_selection(dataset: Path, output: Path, manifest: dict) -> None:
    source, pool = _public_pool(dataset)
    config = load_json(output / "benchmark.json")
    if digest(source) != manifest["source_config_fingerprint"] or digest(config) != manifest["config_fingerprint"]:
        raise ValueError("Frozen source/run benchmark configuration changed")
    if source["budget"] != config["budget"]:
        raise ValueError("Collected benchmark run must preserve its frozen execution budget")
    selection = manifest["selection"]
    expected_config, selected = _selected(source, pool, selection["split"], selection["limit"])
    if digest(expected_config) != manifest["config_fingerprint"]:
        raise ValueError("Frozen configuration does not match the selected dataset subset")
    expected = [{k: v for k, v in row.items() if k != "public_input"} for row in selected]
    if "shard" in manifest:
        index, count = manifest["shard"]["index"], manifest["shard"]["count"]
        if type(index) is not int or type(count) is not int or not 0 <= index < count:
            raise ValueError("Invalid shard index/count in run manifest")
        if manifest["pool"]["episodes"] != expected or manifest["pool"]["fingerprint"] != digest(expected):
            raise ValueError("Shard pool does not match the selected dataset subset")
        expected = expected[index::count]
    elif "aggregation" in manifest and manifest["aggregation"]["pool_fingerprint"] != digest(expected):
        raise ValueError("Aggregated pool does not match the selected dataset subset")
    if not expected:
        raise ValueError("Run selection has no dataset episodes")
    actual = [{k: row.get(k) for k in expected[0]} for row in manifest["episodes"]]
    if actual != expected:
        raise ValueError("Run episodes do not match their selected dataset inputs and assets")


def _require_verified_run(run: Path, manifest: dict) -> None:
    if manifest.get("evaluation_status") != "verified":
        raise ValueError(f"Run {run} has no current verified evaluation")
    report = load_json(run / "verification_report.json")
    if report.get("status") != "passed" or report.get("binding") != manifest.get("dataset_binding"):
        raise ValueError(f"Run {run} verification report does not match its dataset binding")


def evaluate_command(args) -> int:
    try:
        return _evaluate_command(args)
    except (ValueError, OSError, KeyError, TypeError) as error:
        report = getattr(error, "report", {"status": "failed", "error": f"{type(error).__name__}: {error}"})
        _invalidate_evaluation(args.run.resolve(), report)
        raise


def _implementation() -> dict:
    root = Path(__file__).resolve().parent
    files = {p.name: file_sha256(p) for p in sorted(root.glob("*.py"))}
    return {"package_version": __version__, "files": files, "sha256": digest(files)}


def _package_versions() -> dict:
    """Installed versions of the packages that affect results; ``None`` = not installed."""
    versions = {}
    for name in RECORDED_PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _key(path: Path | None) -> bytes | None:
    if path is None:
        return None
    raw = path.read_bytes()
    if len(raw) < 32:
        raise ValueError("Attestation key must contain at least 32 random bytes; keep it outside agent-visible files")
    return raw


def _safe_id(value: Any) -> str:
    if not isinstance(value, str) or not SAFE_ID.fullmatch(value):
        raise ValueError("episode_id must be a safe 1..128-character filename token")
    return value


def _shard_spec(value: str) -> tuple[int, int]:
    match = re.fullmatch(r"(\d+)/(\d+)", value)
    if not match or not int(match[1]) < int(match[2]):
        raise argparse.ArgumentTypeError(f"shard must be i/n with 0 <= i < n, got {value!r}")
    return int(match[1]), int(match[2])


def _public_pool(dataset: Path) -> tuple[dict, list[dict]]:
    config = load_json(dataset / "benchmark.json")
    validate_config(config)
    input_root = dataset / layout(dataset)["input"]
    manifest_path = input_root / "episodes.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset {dataset} has no {manifest_path.relative_to(dataset)} (the public episode manifest)")
    raw = load_json(manifest_path)
    entries = raw.get("episodes")
    if not isinstance(entries, list):
        raise ValueError("public/episodes.json must contain an episodes list")
    if not entries:
        raise ValueError("The dataset has no public episodes")
    expected = config.get("scale", {}).get("num_episodes")
    if type(expected) is not int or expected != len(entries):
        raise ValueError("benchmark.scale.num_episodes must equal the full public episode manifest length")
    result, seen = [], set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Malformed episode manifest entry")
        eid = _safe_id(entry.get("episode_id"))
        if eid in seen:
            raise ValueError("Duplicate episode_id in public manifest")
        seen.add(eid)
        relative = entry.get("input")
        if not isinstance(relative, str):
            raise ValueError("Manifest input must be a relative path")
        p = safe_path(dataset, relative)
        if not p.is_relative_to((input_root / "episodes").resolve()):
            raise ValueError("Manifest input must be inside public/episodes")
        public = load_json(p)
        validate_input(public)
        if public["episode_id"] != eid:
            raise ValueError("Episode manifest/input binding mismatch")
        asset = safe_path(input_root, public["image"]["file"])
        with Image.open(asset) as image:
            image.load()
            if image.size != (public["image"]["width"], public["image"]["height"]):
                raise ValueError(f"Image dimensions mismatch for {eid}")
        result.append({"episode_id": eid, "input": relative, "split": entry.get("split", "unspecified"),
                       "input_fingerprint": digest(public), "asset_sha256": file_sha256(asset),
                       "image_id": public["image"]["id"], "public_input": public})
    return config, result


def _public_export_files(dataset: Path) -> tuple[dict[str, str], int]:
    verification = verify_dataset(dataset)
    if verification["mode"] != "collected_benchmark" or layout(dataset)["input"] != "input":
        raise ValueError(f"Public export requires a collected benchmark with the input/ layout: {dataset}")
    manifest_files = load_json(dataset / MANIFEST_NAME)["files"]
    if digest(manifest_files) != verification["binding"]["tree_sha256"]:
        raise ValueError(f"Dataset manifest file list changed during public export: {dataset}")
    _, episodes = _public_pool(dataset)
    paths = {"benchmark.json", "input/episodes.json"}
    for episode in episodes:
        paths.add(episode["input"])
        paths.add(f"input/{episode['public_input']['image']['file']}")
    return {path: manifest_files[path] for path in sorted(paths)}, len(episodes)


def export_public(dataset: Path, output: Path) -> dict:
    dataset = dataset.resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Public export output must be a new directory: {output}")
    output = output.resolve()
    if output.is_relative_to(dataset):
        raise ValueError(f"Public export output must be outside the source dataset: {output}")
    files, episodes = _public_export_files(dataset)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="annotrepair-public-", dir=output.parent) as scratch:
        staged = Path(scratch) / "bundle"
        for relative, expected in files.items():
            target = staged / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(safe_path(dataset, relative), target)
            if file_sha256(target) != expected:
                raise ValueError(f"Dataset file changed during public export: {relative}")
        staged.rename(output)
    return {"output": str(output), "episodes": episodes, "files": len(files)}


def verify_public_export(dataset: Path, public: Path) -> int:
    files, _ = _public_export_files(dataset.resolve())
    members = set(files)
    for name in files:
        members.update(parent.as_posix() for parent in Path(name).parents if parent != Path("."))
    paths = list(public.rglob("*"))
    if public.is_symlink() or any(path.is_symlink() for path in paths):
        raise ValueError(f"Inference bundle contains a symbolic link: {public}")
    if {path.relative_to(public).as_posix() for path in paths} != members:
        raise ValueError(f"Inference bundle contents differ from the official input list: {public}")
    for path, expected in files.items():
        if file_sha256(public / path) != expected:
            raise ValueError(f"Inference bundle {public} has different contents for {path}")
    return len(files)


def _selected(config: dict, pool: list[dict], split: str, limit: int | None,
              max_tool_calls: int | None = None, max_wall_time_s: float | None = None) -> tuple[dict, list[dict]]:
    selected = [r for r in pool if split == "all" or r["split"] == split]
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        selected = selected[:limit]
    if not selected:
        raise ValueError("No episodes match the selected split/limit")
    frozen = copy.deepcopy(config)
    if len(selected) != len(pool) or split != "all" or limit is not None:
        pool_id = digest([{k: r[k] for k in ("episode_id", "input_fingerprint", "asset_sha256")} for r in selected])[:12]
        frozen["scale"] = {"id": f"{config['scale']['id']}-{split}-n{len(selected)}-{pool_id}",
                           "num_episodes": len(selected), "images_per_episode": 1}
    if max_tool_calls is not None and max_tool_calls != frozen["budget"]["max_tool_calls"]:
        frozen["budget"]["max_tool_calls"] = max_tool_calls
    if max_wall_time_s is not None and max_wall_time_s != frozen["budget"]["max_wall_time_s"]:
        frozen["budget"]["max_wall_time_s"] = max_wall_time_s
    validate_config(frozen)
    return frozen, selected


def _verify_input(dataset: Path, row: dict) -> dict:
    public = load_json(safe_path(dataset, row["input"]))
    validate_input(public)
    if public["episode_id"] != row["episode_id"] or digest(public) != row["input_fingerprint"]:
        raise ValueError("Public input changed since the run manifest was frozen")
    if file_sha256(safe_path(dataset / layout(dataset)["input"], public["image"]["file"])) != row["asset_sha256"]:
        raise ValueError("Image bytes changed since the run manifest was frozen")
    return public


def _reference_path(dataset: Path, row: dict) -> Path:
    return safe_path(dataset, f"{layout(dataset)['ground_truth']}/episodes/{_safe_id(row['episode_id'])}/reference.json")


def _reference(dataset: Path, row: dict) -> dict:
    reference = load_json(_reference_path(dataset, row))
    if row.get("reference_fingerprint") is not None and digest(reference) != row["reference_fingerprint"]:
        raise ValueError("Reference changed since this run was evaluated; create a new benchmark/run")
    return reference


def _reference_preflight(dataset: Path, config: dict, rows: list[dict], allow_unreviewed: bool) -> dict[str, dict]:
    """Check every selected reference before any episode is executed or scored.

    Fails fast (review gate, missing file or metadata, invalid reference) so no
    model time is spent on episodes whose scores would be rejected. Returns, per
    episode, the metadata and initial counts that a failure row carries. Input
    bytes must match the frozen manifest; reference drift is detected per row
    when scoring.
    """
    infos = {}
    for row in rows:
        eid = row["episode_id"]
        try:
            public = row["public_input"] if "public_input" in row else _verify_input(dataset, row)
            reference = load_json(_reference_path(dataset, row))
            infos[eid] = reference_preflight(config, public, reference, allow_unreviewed=allow_unreviewed)
        except (ValueError, OSError, KeyError, TypeError) as error:
            raise ValueError(f"Reference preflight failed for episode {eid}: {type(error).__name__}: {error}.") from error
    return infos


def _failure(config: dict, row: dict, agent: str, error: Exception, *, info: dict | None,
             resources: dict | None = None) -> dict:
    """Failed-episode row; ``info`` is the reference preflight (``None`` only without evaluation)."""
    return {"episode_id": row["episode_id"], "image_id": row["image_id"],
            "scale_id": config["scale"]["id"], "agent": agent, **(info or {}),
            "config_fingerprint": digest(config), "input_fingerprint": row["input_fingerprint"],
            "episode_success": False, "ranking_eligible": False, "outcome": None,
            "process": {"valid_trajectory": False, "finished": False,
                        "within_budget": False, "errors": [f"{type(error).__name__}: {error}"]},
            "resources": resources or {}, "evaluation_error": {"type": type(error).__name__, "message": str(error)}}


def _scored(dataset: Path, episode_dir: Path, config: dict, row: dict, agent: str,
            attestation_key: bytes | None, allow_unreviewed: bool, info: dict) -> dict:
    """Replay and score one episode directory without writing; errors become a failure row."""
    resources = load_json(episode_dir / "resources.json") if (episode_dir / "resources.json").exists() else {}
    try:
        public = _verify_input(dataset, row)
        reference = _reference(dataset, row)
        prediction = load_json(episode_dir / "prediction.json")
        trajectory = load_trajectory(episode_dir / "trajectory.jsonl")
        result = evaluate_episode(config, public, reference, prediction, trajectory,
                                  run_dir=episode_dir, asset_root=dataset / layout(dataset)["input"],
                                  attestation_key=attestation_key, allow_unreviewed=allow_unreviewed)
        row["reference_fingerprint"] = digest(reference)
    except (ValueError, OSError, KeyError, TypeError) as error:
        result = _failure(config, row, agent, error, info=info, resources=resources)
    return result


def _score_row(dataset: Path, output: Path, config: dict, row: dict, agent: str,
               attestation_key: bytes | None, allow_unreviewed: bool, info: dict) -> dict:
    episode_dir = output / _safe_id(row["episode_id"])
    result = _scored(dataset, episode_dir, config, row, agent, attestation_key, allow_unreviewed, info)
    write_json(episode_dir / "evaluation.json", result)
    return result


def _flatten(result: dict, aux_keys: list[str]) -> dict:
    outcome = result.get("outcome") or {}
    process, resources = result.get("process", {}), result.get("resources", {})
    initial, final = outcome.get("initial") or result.get("initial") or {}, outcome.get("final", {})
    preservation = outcome.get("clean_content_preservation", {})
    auxiliary = outcome.get("auxiliary", {})
    diagnostics = (outcome.get("diagnostics") or {}).get("final", {}).get("counts", {})
    clean = initial.get("fp") == 0 and initial.get("fn") == 0 if initial else None
    return {
        "episode_id": result["episode_id"], "agent": result.get("agent"),
        "evaluation_mode": result.get("evaluation_mode", "error"),
        "source_dataset": result.get("source_dataset"), "domain": result.get("domain"),
        **{field: result.get(field) for field in ("source_split", "density_bin", "size_bin")},
        "original_group": result.get("original_group"),
        "initial_tp": initial.get("tp"), "initial_fp": initial.get("fp"), "initial_fn": initial.get("fn"),
        "initial_clean": clean, "initial_q": initial.get("q"),
        "final_q": final.get("q"), "delta_q": outcome.get("delta_q"),
        "tp": final.get("tp"), "fp": final.get("fp"), "fn": final.get("fn"),
        **{f"final_q_at_{key}": auxiliary.get(key, {}).get("final", {}).get("q") for key in aux_keys},
        "clean_content_preservation": preservation.get("rate"),
        "new_fn": outcome.get("new_fn"),
        "final_state_correct": outcome.get("final_state_correct"),
        **{f"final_{kind}": diagnostics.get(kind) for kind in DIAGNOSTIC_KINDS},
        "valid_trajectory": process.get("valid_trajectory", False),
        "episode_success": result.get("episode_success", False), "ranking_eligible": result.get("ranking_eligible", False),
        "wall_time_s": resources.get("wall_time_s"), "tool_calls": resources.get("tool_calls"),
        "input_tokens": resources.get("input_tokens"), "output_tokens": resources.get("output_tokens"),
        "peak_vram_mb": resources.get("peak_vram_mb"),
        **operation_columns(result.get("operations")),
        "error": (result.get("evaluation_error") or {}).get("message", ""),
    }


def _write_report(output: Path, manifest: dict, results: list[dict]) -> dict:
    summary = aggregate_results(results, expected_episode_ids=[r["episode_id"] for r in manifest["episodes"]],
                                expected_config_fingerprint=manifest["config_fingerprint"])
    summary.update(run_format=RUN_FORMAT, agent=manifest["agent"],
                   dataset_binding=manifest.get("dataset_binding"), verification_status="passed",
                   evaluation_modes=sorted({r.get("evaluation_mode", "error") for r in results}),
                   preparation_time_s=manifest.get("preparation_time_s"),
                   requested_episode_count=len(manifest["episodes"]),
                   attestation_enabled=manifest.get("attestation_enabled", False))
    if "shard" in manifest:
        shard, pool_size = manifest["shard"], len(manifest["pool"]["episodes"])
        summary.update(shard={"index": shard["index"], "count": shard["count"], "pool_episode_count": pool_size,
                              "pool_fingerprint": manifest["pool"]["fingerprint"], "full_pool_result": False},
                       ranking_eligible=False,
                       ineligibility_reasons=[*summary["ineligibility_reasons"],
                                              f"shard {shard['index']}/{shard['count']} covers {len(manifest['episodes'])} "
                                              f"of {pool_size} pool episodes; merge every shard with `annotrepair aggregate`"])
        summary["ranking"].update(eligible=False, sort_key=None)
    write_json(output / "summary.json", summary)
    aux_keys = sorted({key for r in results for key in (r.get("outcome") or {}).get("auxiliary", {})})
    rows = [_flatten(r, aux_keys) for r in results]
    if rows:
        with (output / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    # Self-contained local report. It does not start a server, fetch assets, or
    # publish a website. Human-readable links point to the actual run artifacts.
    def format_number(v):
        return "—" if v is None else (f"{v:.4f}" if isinstance(v, float) else str(v))
    table = []
    for row in rows:
        eid = html.escape(row["episode_id"])
        cells = [f'<a href="{eid}/evaluation.json">{eid}</a>', html.escape(str(row["evaluation_mode"])),
                 format_number(row["initial_q"]), format_number(row["final_q"]),
                 format_number(row["delta_q"]), f"{row['tp']}/{row['fp']}/{row['fn']}",
                 str(row["episode_success"]), format_number(row["wall_time_s"])]
        table.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
    modes = ", ".join(summary["evaluation_modes"])
    notice = ("Official eligibility requirements satisfied for this local report." if summary["ranking_eligible"] else
              "Not an official ranked result. " + "; ".join(summary["ineligibility_reasons"]))
    page = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>DatasetDoctor run report</title><style>
body{max-width:1200px;margin:40px auto;padding:0 24px;font:15px/1.55 system-ui,sans-serif;color:#182c38;background:#f5f7f9}
h1{font-size:32px;letter-spacing:-.8px}h2{margin-top:30px}.notice{padding:16px 20px;border-left:4px solid #a46a12;background:#fff5df}
.cards{display:flex;gap:16px;flex-wrap:wrap}.card{background:white;border:1px solid #dce3e8;border-radius:10px;padding:18px 22px;min-width:170px}
.card strong{display:block;font-size:28px;color:#126b70}table{border-collapse:collapse;width:100%;background:white;font-size:13px}
th,td{border-bottom:1px solid #dce3e8;padding:11px 12px;text-align:left}th{background:#e9f0f3}a{color:#096c8a}code{background:#e8eef2;padding:2px 5px}
</style><h1>DatasetDoctor — run report</h1>"""
    page += f"<p>Agent <strong>{html.escape(manifest['agent'])}</strong> · {len(rows)} episodes · {html.escape(modes)}</p>"
    page += f'<p class="notice">{html.escape(notice)}</p><div class="cards">'
    for title, value in [("Episode success", summary["episode_success_rate"]),
                         ("Episode macro final Q", summary["episode_macro"]["final_q"]),
                         ("Micro final Q", summary["micro"]["final"]["q"])]:
        page += f'<div class="card">{title}<strong>{format_number(value)}</strong></div>'
    page += '</div><h2>Per-episode evidence</h2><div style="overflow:auto"><table><thead><tr>'
    page += "".join(f"<th>{x}</th>" for x in ["Episode", "Mode", "Initial Q", "Final Q", "ΔQ", "TP/FP/FN", "Success", "Seconds"])
    page += "</tr></thead><tbody>" + "".join(table) + "</tbody></table></div>"
    page += '<p><a href="summary.json">Full summary JSON</a> · <a href="summary.csv">CSV rows</a> · <a href="run_manifest.json">Frozen run manifest</a></p>'
    page += '<p>Q is annotation-set F1, not mAP. Null means unmeasured or a zero denominator. Model preparation time is separate from episode wall-clock.</p></html>'
    (output / "index.html").write_text(page, encoding="utf-8")
    return summary


def _check_episode_list(manifest: dict, config: dict) -> None:
    """A run covers its frozen pool; a shard run covers exactly its round-robin slice of the recorded pool."""
    if manifest.get("agent") != "DatasetDoctor":
        raise ValueError("Run manifest agent must be DatasetDoctor")
    if not isinstance(manifest.get("agent_metadata"), dict):
        raise ValueError("Run manifest agent_metadata must be an object")
    ids = [_safe_id(row["episode_id"]) for row in manifest["episodes"]]
    pool = manifest["pool"]["episodes"] if "shard" in manifest else manifest["episodes"]
    if not ids or len(ids) != len(set(ids)) or len(pool) != config["scale"]["num_episodes"]:
        raise ValueError("Run manifest episode list is incomplete, duplicated or inconsistent")
    if "shard" in manifest:
        shard = manifest["shard"]
        if digest(pool) != manifest["pool"]["fingerprint"]:
            raise ValueError("Shard manifest pool does not match its recorded pool fingerprint")
        expected = pool[shard["index"]::shard["count"]]
        if (ids != [row["episode_id"] for row in expected] or shard["episode_ids"] != ids
                or any({k: row.get(k) for k in entry} != entry for row, entry in zip(manifest["episodes"], expected))):
            raise ValueError(f"Shard {shard['index']}/{shard['count']} episodes are not its round-robin slice "
                             "(position % count == index) of the recorded pool")


def validate_dataset(dataset: Path) -> dict:
    config, pool = _public_pool(dataset)
    statuses, groups, missing = {}, {}, []
    complete_reviewed = 0
    for row in pool:
        try:
            reference = _reference(dataset, row)
        except FileNotFoundError:
            missing.append(row["episode_id"])
            continue
        if reference.get("episode_id") != row["episode_id"] or reference.get("image_id") != row["image_id"]:
            raise ValueError("Reference episode/image binding mismatch")
        validate_annotations(reference.get("state", {}).get("annotations"), row["public_input"])
        scope = reference.get("scope", {})
        source_relative = reference.get("evaluation_basis") == "source_annotation_reconstruction"
        if scope.get("ignore_policy", "none") != "none" and not source_relative:
            raise ValueError("Unsupported source ignore policy")
        if source_relative:
            reference_preflight(config, row["public_input"], reference, allow_unreviewed=False)
        status = scope.get("review_status", "unspecified")
        statuses[status] = statuses.get(status, 0) + 1
        complete_reviewed += int(status == "human_reviewed" and scope.get("complete") is True)
        if scope.get("complete") is True and status not in {"human_reviewed", "synthetic_by_construction"}:
            raise ValueError("Completeness is claimed without declared review/procedural provenance")
        groups.setdefault(reference_metadata(reference)["original_group"], set()).add(row["split"])
    leaked = [g for g, splits in groups.items() if len(splits) > 1]
    if leaked:
        raise ValueError("Original groups cross public splits")
    return {"valid_public_inputs": len(pool), "scale_id": config["scale"]["id"],
            "config_fingerprint": digest(config), "review_status_counts": statuses,
            "reference_files_missing": missing, "group_split_leaks": len(leaked),
            "official_reference_ready": not missing and complete_reviewed == len(pool),
            "note": "Structural validation does not perform human annotation review or establish model quality."}


def run_command(args) -> int:
    dataset = args.dataset.resolve()
    output = (args.output or Path("runs")).resolve()
    if output.exists() and any(output.iterdir()):
        if args.output in (None, Path("runs")):
            output = (Path("runs") / f"run_{datetime.now(timezone.utc).strftime('%Y-%m-%d_%H-%M-%S')}").resolve()
        else:
            raise FileExistsError("Run output must be new/empty; use a separate directory for every trial/profile")
    verification = _verify_dataset(dataset)
    source_config, pool = _public_pool(dataset)
    if verification["mode"] == "collected_benchmark":
        if args.max_tool_calls not in (None, source_config["budget"]["max_tool_calls"]):
            raise ValueError("Collected benchmark run must preserve max_tool_calls")
        if any(row["split"] != "test" for row in pool):
            raise ValueError("Collected benchmark episodes must all use split=test")
        if args.max_wall_time_s not in (None, source_config["budget"]["max_wall_time_s"]):
            raise ValueError("Collected benchmark run must preserve max_wall_time_s")
    config, selected = _selected(source_config, pool, args.split, args.limit,
                                 args.max_tool_calls, args.max_wall_time_s)
    frozen_pool = [{k: v for k, v in row.items() if k != "public_input"} for row in selected]
    if args.shard is not None:
        shard_index, shard_count = args.shard
        selected = selected[shard_index::shard_count]
        if not selected:
            raise ValueError(f"Shard {shard_index}/{shard_count} of the {len(frozen_pool)}-episode pool is empty; "
                             f"use at most {len(frozen_pool)} shards")
    try:
        infos = {} if args.no_evaluate else _reference_preflight(dataset, config, selected, args.allow_unreviewed)
    except ValueError as error:
        raise ValueError(f"{error} No episode was executed; use --no-evaluate for public execution only.") from error
    key = _key(args.key_file)
    manifest = {"format": RUN_FORMAT, "package_version": __version__, "created_utc": _utc_now(),
                "agent": "DatasetDoctor", "source_config_fingerprint": digest(source_config),
                "config_fingerprint": digest(config), "dataset_name_hint": dataset.name,
                "selection": {"split": args.split, "limit": args.limit},
                "dataset_binding": verification["binding"], "evaluation_status": "not_evaluated",
                "attestation_enabled": key is not None, "allow_unreviewed": args.allow_unreviewed,
                "thinking_budget": THINKING_BUDGET,
                "implementation": _implementation(), "packages": _package_versions(), "status": "preparing",
                "episodes": [{k: v for k, v in row.items() if k != "public_input"} for row in selected]}
    if args.shard is not None:
        manifest.update(shard={"index": shard_index, "count": shard_count,
                               "episode_ids": [row["episode_id"] for row in selected]},
                        pool={"fingerprint": digest(frozen_pool), "episodes": frozen_pool})
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "benchmark.json", config)
    write_json(output / "run_manifest.json", manifest)
    _verify_dataset(dataset, output, manifest)
    preparation_start = time.perf_counter()
    try:
        backend = QwenVLMBackend(args.model_id, revision=args.model_revision, device=args.device,
                                 dtype=args.dtype, min_pixels=args.min_pixels, max_pixels=args.max_pixels,
                                 max_new_tokens=args.max_new_tokens, max_input_tokens=args.max_input_tokens,
                                 local_files_only=not args.allow_download, attn_implementation=args.attn_implementation)
        agent = create_agent(backend=backend)
    except Exception as error:
        manifest.update(status="preparation_failed", preparation_time_s=time.perf_counter() - preparation_start,
                        preparation_error={"type": type(error).__name__, "message": str(error)})
        write_json(output / "run_manifest.json", manifest)
        raise
    manifest.update(status="running", preparation_time_s=time.perf_counter() - preparation_start,
                    agent_metadata=agent.metadata())
    write_json(output / "run_manifest.json", manifest)
    results = []
    interrupted = False
    for index, row in enumerate(manifest["episodes"], 1):
        eid = row["episode_id"]
        print(f"[{index}/{len(manifest['episodes'])}] {eid} {manifest['agent']}", flush=True)
        try:
            public = _verify_input(dataset, row)
            execution = run_episode(public, config, dataset / layout(dataset)["input"], output / eid, agent,
                                    attestation_key=key)
            row["termination"] = execution["prediction"]["termination"]
            if not args.no_evaluate:
                _verify_dataset(dataset, output, manifest)
                result = _score_row(dataset, output, config, row, "DatasetDoctor", key, args.allow_unreviewed,
                                    infos[eid])
                results.append(result)
            if row["termination"] == "interrupted":
                interrupted = True
        except DatasetVerificationError:
            raise
        except (ValueError, OSError, KeyError, TypeError) as error:
            row["termination"] = "coordinator_error"
            result = _failure(config, row, "DatasetDoctor", error, info=infos.get(eid))
            write_json(output / eid / "evaluation.json", result)
            results.append(result)
        write_json(output / "run_manifest.json", manifest)
        if interrupted:
            break
    manifest.update(status="interrupted" if interrupted else ("completed_no_evaluation" if args.no_evaluate else "completed"),
                    finished_utc=_utc_now(), completed_episodes=sum("termination" in r for r in manifest["episodes"]))
    write_json(output / "run_manifest.json", manifest)
    if not args.no_evaluate:
        _verify_dataset(dataset, output, manifest)
        manifest["evaluation_status"] = "verified"
        write_json(output / "run_manifest.json", manifest)
        summary = _write_report(output, manifest, results)
        print(json.dumps({"output": str(output), "episodes": summary["num_episodes"],
                          "episode_success_rate": summary["episode_success_rate"],
                          "final_q_macro": summary["episode_macro"]["final_q"],
                          "all_episodes_final_q_macro": summary["all_episodes"]["episode_macro"]["final_q"],
                          "trusted_fraction": summary["trusted_fraction"],
                          "ranking_eligible": summary["ranking_eligible"],
                          "evaluation_modes": summary["evaluation_modes"]}, ensure_ascii=False, indent=2))
        return 2 if summary["invalid_outcome_episodes"] or interrupted else 0
    print(json.dumps({"output": str(output), "status": manifest["status"]}, indent=2))
    return 130 if interrupted else (2 if results else 0)


def _evaluate_command(args) -> int:
    dataset, output = args.dataset.resolve(), args.run.resolve()
    manifest = load_json(output / "run_manifest.json")
    _verify_dataset(dataset, output, manifest)
    if manifest.get("format") != RUN_FORMAT:
        raise ValueError("Unrecognized run manifest format")
    config = load_json(output / "benchmark.json")
    validate_config(config)
    if digest(config) != manifest["config_fingerprint"]:
        raise ValueError("Frozen benchmark configuration changed")
    if digest(load_json(dataset / "benchmark.json")) != manifest["source_config_fingerprint"]:
        raise ValueError("Dataset benchmark differs from this run's frozen source configuration")
    _check_episode_list(manifest, config)
    infos = _reference_preflight(dataset, config, manifest["episodes"], args.allow_unreviewed)
    key = _key(args.key_file)
    results = []
    for row in manifest["episodes"]:
        results.append(_score_row(dataset, output, config, row, manifest["agent"], key, args.allow_unreviewed,
                                  infos[row["episode_id"]]))
    _verify_dataset(dataset, output, manifest)
    manifest["evaluation_status"] = "verified"
    manifest["status"] = "completed"
    manifest["last_evaluated_utc"] = _utc_now()
    manifest["evaluation_implementation"] = _implementation()
    manifest["last_evaluation_allow_unreviewed"] = args.allow_unreviewed
    write_json(output / "run_manifest.json", manifest)
    summary = _write_report(output, manifest, results)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 2 if summary["invalid_outcome_episodes"] else 0


def _evaluated_rows(run: Path) -> tuple[dict, list[dict]]:
    manifest = load_json(run / "run_manifest.json")
    if manifest.get("format") != RUN_FORMAT:
        raise ValueError(f"Unrecognized run manifest format in {run}")
    _require_verified_run(run, manifest)
    config = load_json(run / "benchmark.json")
    validate_config(config)
    if digest(config) != manifest["config_fingerprint"]:
        raise ValueError(f"Run {run} frozen benchmark configuration changed")
    _check_episode_list(manifest, config)
    if manifest.get("agent") != "DatasetDoctor":
        raise ValueError("Run manifest agent must be DatasetDoctor")
    rows = []
    for entry in manifest["episodes"]:
        path = run / _safe_id(entry["episode_id"]) / "evaluation.json"
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing; evaluate the run before comparing")
        row = load_json(path)
        if (row.get("episode_id") != entry["episode_id"]
                or row.get("config_fingerprint") != manifest["config_fingerprint"]
                or row.get("input_fingerprint") != entry["input_fingerprint"]
                or row.get("agent") != manifest["agent"]):
            raise ValueError(f"{path} does not belong to this run's frozen manifest/configuration")
        rows.append(row)
    return manifest, rows


def compare_command(args) -> int:
    if len(args.run) != 2:
        raise ValueError("compare requires exactly two --run directories (A then B)")
    runs = [run.resolve() for run in args.run]
    (manifest_a, rows_a), (manifest_b, rows_b) = (_evaluated_rows(run) for run in runs)
    if manifest_a.get("dataset_binding") != manifest_b.get("dataset_binding"):
        raise ValueError("Runs use different dataset manifests or source policies")
    if manifest_a["config_fingerprint"] != manifest_b["config_fingerprint"]:
        raise ValueError("Runs use different frozen benchmark configurations; paired comparison is undefined")
    if args.dataset is not None:
        source = digest(load_json(args.dataset.resolve() / "benchmark.json"))
        for run, manifest in zip(runs, (manifest_a, manifest_b)):
            _verify_dataset(args.dataset.resolve(), run, manifest)
        for run, manifest in zip(runs, (manifest_a, manifest_b)):
            if manifest["source_config_fingerprint"] != source:
                raise ValueError(f"Run {run} was not produced from dataset {args.dataset}")
    result = paired_comparison(rows_a, rows_b)
    files_a, files_b = manifest_a["implementation"]["files"], manifest_b["implementation"]["files"]
    differing = sorted(name for name in files_a.keys() | files_b.keys() if files_a.get(name) != files_b.get(name))
    result.update(runs={"a": str(runs[0]), "b": str(runs[1])},
                  agents={"a": manifest_a["agent"], "b": manifest_b["agent"]},
                  implementation={"identical": not differing, "differing_files": differing,
                                  "sha256": {"a": manifest_a["implementation"]["sha256"],
                                             "b": manifest_b["implementation"]["sha256"]}})
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _shared_fields(manifest: dict) -> dict:
    """Manifest content every shard of one pooled run must share."""
    shared = {k: v for k, v in manifest.items() if k not in SHARD_LOCAL_FIELDS}
    model = (shared.get("agent_metadata") or {}).get("model")
    if isinstance(model, dict):
        shared["agent_metadata"] = {**shared["agent_metadata"],
                           "model": {k: v for k, v in model.items() if k not in SHARD_LOCAL_MODEL_FIELDS}}
    return shared


def _differing_paths(a: Any, b: Any, path: str = "") -> list[str]:
    """Dotted paths at which two JSON values differ (a list is compared as one value)."""
    if isinstance(a, dict) and isinstance(b, dict):
        paths = []
        for key in sorted(a.keys() | b.keys()):
            sub = f"{path}.{key}" if path else key
            paths.extend([sub] if key not in a or key not in b else _differing_paths(a[key], b[key], sub))
        return paths
    return [] if digest(a) == digest(b) else [path]


def aggregate_command(args) -> int:
    """Merge the shards of one frozen pool into a normal run directory.

    Every check runs before the output is created. Episode directories are hard
    links to the shard files, so the result is self-contained and a later
    ``evaluate`` (which replaces files) never writes into a shard.
    """
    output = args.output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Aggregate output must be new/empty")
    if args.key_file is not None and args.dataset is None:
        raise ValueError("--key-file is only used by --dataset re-verification")
    shards = []
    for run in (run.resolve() for run in args.run):
        manifest = load_json(run / "run_manifest.json")
        if manifest.get("format") != RUN_FORMAT:
            raise ValueError(f"Unrecognized run manifest format in {run}")
        _require_verified_run(run, manifest)
        if "shard" not in manifest:
            raise ValueError(f"{run} is not a shard run (its run_manifest.json has no shard field)")
        if manifest.get("status") != "completed":
            raise ValueError(f"Shard {run} has status={manifest.get('status')!r}; every shard must be a completed, "
                             "evaluated run")
        config = load_json(run / "benchmark.json")
        validate_config(config)
        if digest(config) != manifest["config_fingerprint"]:
            raise ValueError(f"Frozen benchmark.json of {run} does not match its config_fingerprint")
        shards.append((run, manifest))
    first_run, first = shards[0]
    for run, manifest in shards[1:]:
        differing = _differing_paths(_shared_fields(first), _shared_fields(manifest))
        if differing:
            raise ValueError(f"Shards {first_run} and {run} differ in {', '.join(differing)}; "
                             "they are not shards of one run")
    counts = sorted({manifest["shard"]["count"] for _, manifest in shards})
    if len(counts) > 1:
        raise ValueError(f"Shards differ in shard.count: {counts}")
    count = counts[0]
    indices = [manifest["shard"]["index"] for _, manifest in shards]
    duplicates = sorted({i for i in indices if indices.count(i) > 1})
    missing, unexpected = sorted(set(range(count)) - set(indices)), sorted(set(indices) - set(range(count)))
    if duplicates or missing or unexpected:
        raise ValueError(f"Shard indices must be exactly 0..{count - 1} once each: duplicate {duplicates}, "
                         f"missing {missing}, unexpected {unexpected}")
    shards.sort(key=lambda item: item[1]["shard"]["index"])
    first_run, first = shards[0]
    pool = first["pool"]["episodes"]
    owner: dict[str, Path] = {}
    for run, manifest in shards:
        for row in manifest["episodes"]:
            eid = row["episode_id"]
            if eid in owner:
                raise ValueError(f"Episode {eid} appears in shards {owner[eid]} and {run}; "
                                 "shard episode sets must be disjoint")
            owner[eid] = run
    pool_ids = [row["episode_id"] for row in pool]
    if set(owner) != set(pool_ids):
        raise ValueError(f"Shard episodes do not cover the pool: missing {sorted(set(pool_ids) - set(owner))}, "
                         f"unexpected {sorted(set(owner) - set(pool_ids))}")
    config = load_json(first_run / "benchmark.json")
    rows, results = {}, {}
    for run, manifest in shards:
        try:
            _check_episode_list(manifest, config)
        except ValueError as error:
            raise ValueError(f"{run}: {error}") from error
        for row in manifest["episodes"]:
            eid = row["episode_id"]
            if "termination" not in row:
                raise ValueError(f"Episode {eid} of shard {run} has no termination; the shard did not complete")
            path = run / eid / "evaluation.json"
            if not path.is_file():
                raise FileNotFoundError(f"{path} is missing; every shard episode needs its evaluation")
            result = load_json(path)
            for field, expected in (("episode_id", eid), ("config_fingerprint", first["config_fingerprint"]),
                                    ("input_fingerprint", row["input_fingerprint"]), ("agent", first["agent"])):
                if result.get(field) != expected:
                    raise ValueError(f"{path} does not belong to this run: {field}={result.get(field)!r}, "
                                     f"expected {expected!r}")
            rows[eid], results[eid] = row, result
    if args.dataset is not None:
        dataset = args.dataset.resolve()
        for run, shard_manifest in shards:
            _verify_dataset(dataset, run, shard_manifest)
        if digest(load_json(dataset / "benchmark.json")) != first["source_config_fingerprint"]:
            raise ValueError(f"Dataset {dataset} differs from the shards' frozen source configuration")
        key = _key(args.key_file)
        if first["attestation_enabled"] != (key is not None):
            raise ValueError(f"Shards have attestation_enabled={first['attestation_enabled']}; pass --key-file "
                             "exactly when the shards were attested")
        allow_unreviewed = first.get("last_evaluation_allow_unreviewed", first["allow_unreviewed"])
        infos = _reference_preflight(dataset, config, [rows[eid] for eid in pool_ids], allow_unreviewed)
        for eid in pool_ids:
            rescored = _scored(dataset, owner[eid] / eid, config, copy.deepcopy(rows[eid]), first["agent"], key,
                               allow_unreviewed, infos[eid])
            differing = _differing_paths(results[eid], rescored)
            if differing:
                raise ValueError(f"Stored evaluation of {eid} in {owner[eid]} differs from its replay and re-scoring "
                                 f"in {', '.join(differing)}; re-run `annotrepair evaluate` on that shard")
    existing = next(path for path in (output, *output.parents) if path.exists())
    for run, _ in shards:
        if os.stat(run).st_dev != os.stat(existing).st_dev:
            raise ValueError(f"Aggregate output {output} must be on the same filesystem as shard {run}; "
                             "episode files are hard-linked")
    output.mkdir(parents=True, exist_ok=True)
    for eid in pool_ids:
        shutil.copytree(owner[eid] / eid, output / eid, copy_function=os.link)
    write_json(output / "benchmark.json", config)
    manifest = {**{k: v for k, v in first.items() if k not in SHARD_LOCAL_FIELDS + ("pool",)},
                "created_utc": _utc_now(), "status": "completed",
                "preparation_time_s": sum(m["preparation_time_s"] for _, m in shards),
                "completed_episodes": len(pool_ids),
                "aggregation": {"implementation": _implementation(), "shard_count": count,
                                "pool_fingerprint": first["pool"]["fingerprint"],
                                "reverified_against_dataset": args.dataset is not None,
                                "episode_files": "hard links to the shard episode files",
                                "shards": [{"index": m["shard"]["index"], "run": str(run),
                                            "manifest_sha256": file_sha256(run / "run_manifest.json"),
                                            "created_utc": m["created_utc"], "finished_utc": m.get("finished_utc"),
                                            "preparation_time_s": m["preparation_time_s"],
                                            "episode_ids": m["shard"]["episode_ids"]} for run, m in shards]},
                "episodes": [rows[eid] for eid in pool_ids]}
    write_json(output / "run_manifest.json", manifest)
    write_json(output / "verification_report.json", {"status": "passed", "mode": "verified_shard_aggregation",
               "binding": manifest["dataset_binding"]})
    summary = _write_report(output, manifest, [results[eid] for eid in pool_ids])
    print(json.dumps({"output": str(output), "shards": count, "episodes": summary["num_episodes"],
                      "episode_success_rate": summary["episode_success_rate"],
                      "final_q_macro": summary["episode_macro"]["final_q"],
                      "all_episodes_final_q_macro": summary["all_episodes"]["episode_macro"]["final_q"],
                      "trusted_fraction": summary["trusted_fraction"],
                      "ranking_eligible": summary["ranking_eligible"],
                      "reverified_against_dataset": args.dataset is not None}, ensure_ascii=False, indent=2))
    return 2 if summary["invalid_outcome_episodes"] else 0


def _export_schemas(output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    schemas = {"input.schema.json": INPUT_SCHEMA, "state.schema.json": STATE,
               "submission.schema.json": SUBMISSION_SCHEMA, "tools.json": tool_schemas()}
    for name, value in schemas.items():
        write_json(output / name, value)
    return {"output": str(output), "schemas": len(schemas), "tools": 5,
            "note": "Runtime additionally rejects nonfinite values, boolean/inexact integers, invalid boxes, bindings and stale revisions."}


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="AnnotRepair-Bench / DatasetDoctor single-image agent benchmark")
    p.add_argument("--version", action="version", version=__version__)
    commands = p.add_subparsers(dest="command", required=True)
    dashboard = commands.add_parser("dashboard", help="Explore recorded sessions in a local read-only dashboard")
    dashboard.add_argument("--runs-root", type=Path, default=Path("runs"))
    dashboard.add_argument("--dataset", type=Path, help="Dataset for session-bound GT display (read-only)")
    dashboard.add_argument("--host", default="127.0.0.1")
    dashboard.add_argument("--port", type=int, default=8080)
    dashboard.add_argument("--refresh-interval", type=float, default=1.0, help="File refresh and replay step interval in seconds")
    build = commands.add_parser("build-fixture", help="Create procedural CPU test data, not natural-image performance data")
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--episodes", type=int, default=8)
    build.add_argument("--seed", type=int, default=20261031)
    build.add_argument("--force", action="store_true")
    collect = commands.add_parser("collect", help="Collect source splits and automatically verify the snapshot")
    collect.add_argument("--config", type=Path, default=Path("configs/collection.yaml"))
    collect.add_argument("--output", type=Path, required=True)
    collect.add_argument("--only", help="Comma-separated source keys")
    collect.add_argument("--total-images", type=int)
    collect.add_argument("--offline", action="store_true", help="Use local source fixtures without downloads")
    prepare = commands.add_parser("prepare-benchmark", help="Collect and build an exact number of valid episodes")
    prepare.add_argument("--config", type=Path, default=Path("configs/collection.yaml"))
    prepare.add_argument("--snapshot", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--episodes", type=int, default=DEFAULT_BENCHMARK_EPISODES)
    prepare.add_argument("--seed", type=int, default=20261031)
    prepare.add_argument("--offline", action="store_true")
    build = commands.add_parser("build", help="Build test episodes from a verified collection snapshot")
    build.add_argument("--snapshot", type=Path, required=True)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--episodes", type=_episode_count, default="all", metavar="N|all")
    build.add_argument("--seed", type=int, default=20261031)
    baseline = commands.add_parser("extract-baseline", help="Extract the stratified 60-episode baseline from a verified benchmark")
    baseline.add_argument("--from-dataset", type=Path, required=True)
    baseline.add_argument("--snapshot", type=Path, default=Path("data/raw"))
    baseline.add_argument("--output", type=Path, required=True)
    public = commands.add_parser("export-public", help="Export the files required for public inference")
    public.add_argument("--dataset", type=Path, required=True)
    public.add_argument("--output", type=Path, required=True)
    validate = commands.add_parser("validate", help="Validate files, coordinates, scope declarations and group split consistency")
    validate.add_argument("--dataset", type=Path, required=True)
    run = commands.add_parser("run", help="Execute isolated episodes, then evaluate trusted artifacts")
    run.add_argument("--dataset", type=Path, required=True)
    run.add_argument("--output", type=Path, default=Path("runs"), help="Run output directory (default: runs)")
    run.add_argument("--split", choices=["dev", "test", "all"], default="all")
    run.add_argument("--limit", type=int)
    run.add_argument("--allow-unreviewed", action="store_true", help="Provisional source-label diagnostics only; never review or ranking eligibility")
    run.add_argument("--no-evaluate", action="store_true", help="Run using only public data; use evaluate separately with references")
    run.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    run.add_argument("--model-revision")
    run.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    run.add_argument("--attn-implementation", choices=["sdpa", "eager", "flash_attention_2"], default="sdpa")
    run.add_argument("--device", default="cuda:0",
                     help="Torch device for the VLM; select the physical GPU with CUDA_VISIBLE_DEVICES")
    run.add_argument("--allow-download", action="store_true", help="Allow preparation downloads BEFORE episode clocks start")
    run.add_argument("--min-pixels", type=int, default=65536)
    run.add_argument("--max-pixels", type=int, default=1003520)
    run.add_argument("--max-input-tokens", type=int, default=32768)
    run.add_argument("--max-new-tokens", type=int, default=1024,
                     help=f"Answer token budget per model call, after up to {THINKING_BUDGET} thinking tokens")
    run.add_argument("--max-tool-calls", type=int)
    run.add_argument("--max-wall-time-s", type=float)
    run.add_argument("--key-file", type=Path, help="Operator-only raw HMAC key; never copied into artifacts")
    run.add_argument("--shard", type=_shard_spec, metavar="I/N",
                     help="Run only the pool positions p with p %% N == I (after --split/--limit); merge with aggregate")
    evaluate = commands.add_parser("evaluate", help="Replay and score an existing frozen run")
    evaluate.add_argument("--dataset", type=Path, required=True)
    evaluate.add_argument("--run", type=Path, required=True)
    evaluate.add_argument("--allow-unreviewed", action="store_true")
    evaluate.add_argument("--key-file", type=Path)
    submission = commands.add_parser("evaluate-submission", help="Validate and score a JSON submission against the official benchmark")
    submission.add_argument("--dataset", type=Path, required=True)
    submission.add_argument("--submission", type=Path, required=True)
    compare = commands.add_parser("compare", help="Paired per-episode comparison of two evaluated runs (B minus A) with original-group bootstrap CIs")
    compare.add_argument("--run", type=Path, action="append", required=True, help="Evaluated run directory; give exactly two (A, then B)")
    compare.add_argument("--dataset", type=Path, help="Optionally verify that both runs were produced from this dataset")
    aggregate = commands.add_parser("aggregate", help="Merge the completed shards of one run into a single result directory")
    aggregate.add_argument("--run", type=Path, action="append", required=True, help="Shard run directory; give every shard once")
    aggregate.add_argument("--output", type=Path, required=True)
    aggregate.add_argument("--dataset", type=Path,
                           help="Replay and re-score every episode against this dataset; refuse if a stored evaluation differs")
    aggregate.add_argument("--key-file", type=Path, help="Operator HMAC key; required with --dataset for attested shards")
    schemas = commands.add_parser("schemas", help="Export the JSON schemas used by runtime validation")
    schemas.add_argument("--output", type=Path, required=True)
    prepare = commands.add_parser("prepare-model", help="Explicit model-weight download, outside episode execution")
    prepare.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    prepare.add_argument("--model-revision")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    try:
        if args.command == "dashboard":
            from .dashboard import serve_dashboard
            serve_dashboard(args.runs_root, host=args.host, port=args.port, refresh_interval=args.refresh_interval,
                            dataset=args.dataset)
        elif args.command == "build-fixture":
            from .data import build_fixture
            print(json.dumps(build_fixture(args.output, args.episodes, args.seed, force=args.force), indent=2))
        elif args.command == "collect":
            from .collection import collect
            only = args.only.split(",") if args.only else None
            print(json.dumps(collect(args.config, args.output, only=only, total=args.total_images,
                                     offline=args.offline), indent=2))
        elif args.command == "prepare-benchmark":
            from .prepare_benchmark import prepare_benchmark
            print(json.dumps(prepare_benchmark(args.config, args.snapshot, args.output,
                                               episodes=args.episodes, seed=args.seed, offline=args.offline), indent=2))
        elif args.command == "build":
            from .collected_data import build
            print(json.dumps(build(args.snapshot, args.output, episodes=args.episodes, seed=args.seed), indent=2))
        elif args.command == "extract-baseline":
            from .baseline import extract_baseline
            print(json.dumps(extract_baseline(args.from_dataset, args.snapshot, args.output), indent=2))
        elif args.command == "export-public":
            print(json.dumps(export_public(args.dataset, args.output), ensure_ascii=False, indent=2))
        elif args.command == "validate":
            print(json.dumps(validate_dataset(args.dataset.resolve()), ensure_ascii=False, indent=2))
        elif args.command == "run":
            return run_command(args)
        elif args.command == "evaluate":
            return evaluate_command(args)
        elif args.command == "evaluate-submission":
            from .submission import evaluate_submission
            print(json.dumps(evaluate_submission(args.dataset, args.submission), ensure_ascii=False, indent=2))
        elif args.command == "compare":
            return compare_command(args)
        elif args.command == "aggregate":
            return aggregate_command(args)
        elif args.command == "schemas":
            print(json.dumps(_export_schemas(args.output), indent=2))
        elif args.command == "prepare-model":
            print(json.dumps({"model_id": args.model_id, "cache_path": prefetch_model(args.model_id, revision=args.model_revision),
                              "preparation_only": True}, indent=2))
        return 0
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as error:
        print(f"annotrepair: {type(error).__name__}: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
