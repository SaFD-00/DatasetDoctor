#!/usr/bin/env python3
"""CPU integration checks using DatasetDoctor and literal procedural action scripts.

Scripted responses test software plumbing only. References remain outside the
backend, and every scored fixture must declare synthetic_by_construction.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from annotrepair.agents import create_agent
from annotrepair.cli import RUN_FORMAT, _implementation, _public_pool, _write_report
from annotrepair.common import digest, load_json, write_json
from annotrepair.data import build_fixture
from annotrepair.evaluation import evaluate_episode
from annotrepair.metrics import evaluate_outcome
from annotrepair.models import ScriptedBackend
from annotrepair.runner import run_episode
from annotrepair.schemas import DEFAULT_CONFIG


class FixtureScriptedBackend(ScriptedBackend):
    """Script-local backend; receives actions and model messages, never references."""

    def generate(self, messages):
        images = [part for message in messages for part in message.get("content", [])
                  if isinstance(part, dict) and part.get("type") == "image"]
        assert len(images) == 1, "Every turn must provide exactly one current image"
        return super().generate(messages)


def _evaluate(public, reference, config, asset_root, output, actions):
    if reference.get("scope", {}).get("review_status") != "synthetic_by_construction":
        raise ValueError("CPU smoke accepts synthetic_by_construction fixtures only")
    backend = FixtureScriptedBackend(actions)
    agent = create_agent(backend=backend)
    execution = run_episode(public, config, asset_root, output, agent)
    result = evaluate_episode(config, public, reference, execution["prediction"], execution["trajectory"],
                              run_dir=output, asset_root=asset_root)
    assert result["agent"] == "DatasetDoctor"
    assert result["process"]["valid_trajectory"], result["process"]["errors"]
    assert result["process"]["finished"] and result["process"]["within_budget"]
    assert not result["ranking_eligible"]
    assert not {"summary", "unresolved", "report"}.intersection(execution["prediction"])
    assert "rechecked" not in result["process"]
    write_json(output / "evaluation.json", result)
    return result, execution, agent.metadata()


def _procedural_checks(output):
    """Literal geometry and actions are fixed independently of evaluator targets."""
    assets = output / "assets"
    assets.mkdir(parents=True)
    image = Image.new("RGB", (1000, 1000), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((100, 100, 299, 299), fill="blue")
    draw.ellipse((400, 100, 599, 299), fill="red")
    draw.polygon([(700, 300), (800, 100), (900, 300)], fill="green")
    image.save(assets / "geometry.png")
    annotation = lambda identifier, label, box: {"id": identifier, "label": label, "bbox": box}
    public = {"episode_id": "geometry", "task": "Repair these procedural annotations.",
              "image": {"id": "geometry", "file": "assets/geometry.png", "width": 1000, "height": 1000},
              "categories": ["rectangle", "circle", "triangle"], "documents": {}, "state": {"annotations": [
                  annotation("a1", "circle", [100, 100, 200, 200]),
                  annotation("a2", "circle", [400, 100, 200, 200]),
                  annotation("a3", "rectangle", [10, 700, 100, 100])]}}
    reference = {"episode_id": "geometry", "image_id": "geometry",
                 "scope": {"complete": True, "ignore_policy": "none", "review_status": "synthetic_by_construction"},
                 "metadata": {"source_dataset": "literal_geometry", "domain": "software_fixture", "original_group": "geometry"},
                 "state": {"annotations": [annotation("g1", "rectangle", [100, 100, 200, 200]),
                     annotation("g2", "circle", [400, 100, 200, 200]),
                     annotation("g3", "triangle", [700, 100, 200, 200])]}}
    # These commands are predeclared, not generated from the reference.
    actions = [
        {"tool": "delete_annotation", "arguments": {"annotation_id": "a2"}},
        {"tool": "revert", "arguments": {"revision": 0}},
        {"tool": "edit_annotation", "arguments": {"annotation_id": "a1", "label": "rectangle"}},
        {"tool": "delete_annotation", "arguments": {"annotation_id": "a3"}},
        {"tool": "create_annotation", "arguments": {"label": "triangle", "bbox": [700, 100, 900, 300]}},
        {"tool": "finish", "arguments": {}}]
    config = copy.deepcopy(DEFAULT_CONFIG)
    result, execution, _ = _evaluate(public, reference, config, output, output / "geometry", actions)
    assert result["episode_success"] and result["outcome"]["final"]["q"] == 1
    assert result["outcome"]["initial_correct_object_retention"]["rate"] == 1
    assert result["operations"]["applied_ops"] == 5
    assert result["operations"]["harm_repaired"] is True
    assert {event["action"]["tool"] for event in execution["trajectory"] if event["kind"] == "call"} == {
        "create_annotation", "edit_annotation", "delete_annotation", "revert", "finish"}
    for empty in (False, True):
        clean_public, clean_reference = copy.deepcopy(public), copy.deepcopy(reference)
        clean_public["state"] = {"annotations": []} if empty else copy.deepcopy(reference["state"])
        if empty:
            clean_reference["state"] = {"annotations": []}
        clean, _, _ = _evaluate(clean_public, clean_reference, config, output,
                               output / ("empty" if empty else "clean"), [{"tool": "finish", "arguments": {}}])
        assert clean["episode_success"] and clean["outcome"]["clean_episode_preserved"]
    return {"all_five_tools": True, "revert_repairs_harm": True, "clean_and_empty_finish": True}


def smoke(dataset: Path, output: Path) -> dict:
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Smoke output must be a new directory")
    if not dataset.exists():
        build_fixture(dataset)
    config, pool = _public_pool(dataset)
    from annotrepair.path_contract import layout
    paths = layout(dataset)
    references = [load_json(dataset / paths["ground_truth"] / "episodes" / row["episode_id"] / "reference.json") for row in pool]
    if any(reference.get("scope", {}).get("review_status") != "synthetic_by_construction" for reference in references):
        raise ValueError("CPU smoke accepts synthetic_by_construction fixtures only")
    output.mkdir(parents=True, exist_ok=True)
    run = output / "datasetdoctor"
    manifest = {"format": RUN_FORMAT, "agent": "DatasetDoctor", "created_utc": datetime.now(timezone.utc).isoformat(),
                "source_config_fingerprint": digest(config), "config_fingerprint": digest(config),
                "implementation": _implementation(), "attestation_enabled": False, "preparation_time_s": 0.0,
                "selection": {"split": "all", "limit": None},
                "episodes": [{k: v for k, v in row.items() if k != "public_input"} for row in pool]}
    results = []
    for row, source, reference in zip(manifest["episodes"], pool, references):
        public, eid = source["public_input"], row["episode_id"]
        result, execution, metadata = _evaluate(public, reference, config, dataset / paths["input"], run / eid,
                                                [{"tool": "finish", "arguments": {}}])
        expected = evaluate_outcome(config, public, reference, {"episode_id": eid, "image_id": public["image"]["id"],
                                                               "state": public["state"]})["outcome"]
        assert result["outcome"] == expected
        assert result["episode_success"] == expected["final_state_correct"]
        row.update(reference_fingerprint=digest(reference), termination=execution["prediction"]["termination"])
        manifest["agent_metadata"] = metadata
        results.append(result)
    manifest.update(status="completed", completed_episodes=len(results))
    write_json(run / "benchmark.json", config)
    write_json(run / "run_manifest.json", manifest)
    summary = _write_report(run, manifest, results)
    checks = {"fixture_episodes": len(results), "valid_trajectories": summary["valid_trajectory_episodes"],
              "agent": "DatasetDoctor", **_procedural_checks(output / "procedural"),
              "all_official_ranking_ineligible": not summary["ranking_eligible"],
              "model_inference_performed": False, "natural_image_review_performed": False,
              "purpose": "CPU software integration checks, not VLM benchmark results"}
    write_json(output / "smoke_checks.json", checks)
    print(json.dumps(checks, ensure_ascii=False, indent=2))
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/fixture"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    smoke(args.dataset.resolve(), args.output.resolve())
