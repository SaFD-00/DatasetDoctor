"""CLI composition checks: frozen selections, missing results and review boundaries."""
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import shutil

import pytest

from annotrepair import cli
from annotrepair.cli import main
from annotrepair.common import digest, file_sha256
from annotrepair.data import build_fixture
from annotrepair.models import ScriptedBackend


@pytest.fixture(autouse=True)
def scripted_cli_backend(monkeypatch):
    """Exercise the real DatasetDoctor agent without loading model weights."""
    monkeypatch.setattr(cli, "QwenVLMBackend", lambda *args, **kwargs: ScriptedBackend([
        {"tool": "finish", "arguments": {}}]))


def load(path):
    return json.loads(Path(path).read_text())


def edit_references(data, mutate):
    for path in sorted((data / "evaluator_private/episodes").glob("*/reference.json")):
        reference = load(path)
        mutate(reference)
        path.write_text(json.dumps(reference))


def test_subset_run_has_distinct_frozen_config_and_replays(tmp_path):
    data, run = tmp_path / "data", tmp_path / "run"
    build_fixture(data, num_episodes=8)
    assert main(["run", "--dataset", str(data), "--output", str(run), "--split", "dev", "--limit", "2"]) == 0
    config = load(run / "benchmark.json")
    manifest = load(run / "run_manifest.json")
    assert config["scale"]["num_episodes"] == 2
    assert config["scale"]["id"] != "fixture"
    assert len(manifest["episodes"]) == 2
    assert (run / "summary.csv").is_file() and (run / "index.html").is_file()
    assert main(["evaluate", "--dataset", str(data), "--run", str(run)]) == 0
    assert load(run / "summary.json")["valid_trajectory_episodes"] == 2
    # Reference drift must be retained as an invalid row, not silently rescored.
    reference_path = data / "evaluator_private/episodes" / manifest["episodes"][0]["episode_id"] / "reference.json"
    ref = load(reference_path)
    ref["state"]["annotations"] = []
    reference_path.write_text(json.dumps(ref))
    assert main(["evaluate", "--dataset", str(data), "--run", str(run)]) == 2
    summary = load(run / "summary.json")
    assert summary["num_episodes"] == 2 and summary["invalid_outcome_episodes"] == 1
    assert summary["ranking_eligible"] is False
    # The failure row keeps its reference metadata and initial counts (SC-02).
    failed = load(run / manifest["episodes"][0]["episode_id"] / "evaluation.json")
    assert failed["outcome"] is None
    assert failed["source_dataset"] == "procedural_shapes" and failed["domain"] == "software_fixture"
    assert failed["original_group"] == ref["metadata"]["original_group"]
    assert set(failed["initial"]) == {"tp", "fp", "fn", "q"}
    assert list(summary["by_source"]) == ["procedural_shapes"]
    assert summary["by_source"]["procedural_shapes"]["episodes"] == 2
    assert summary["trusted_fraction"] == 0.5
    assert summary["all_episodes"]["episode_macro"]["final_q"] < 1


def test_public_execution_defers_reference_loading(tmp_path):
    data, run = tmp_path / "data", tmp_path / "run"
    build_fixture(data, num_episodes=2)
    shutil.rmtree(data / "evaluator_private")
    assert main(["run", "--dataset", str(data), "--output", str(run), "--no-evaluate"]) == 0
    manifest = load(run / "run_manifest.json")
    assert manifest["status"] == "completed_no_evaluation"
    assert all((run / e["episode_id"] / "prediction.json").is_file() for e in manifest["episodes"])
    # Without references nothing can be scored: evaluation fails before scoring any row.
    assert main(["evaluate", "--dataset", str(data), "--run", str(run)]) == 2
    assert not (run / "summary.json").exists()
    assert not any(run.glob("*/evaluation.json"))


def test_review_gate_checks_references_before_any_episode(tmp_path, capsys):
    # Review repro DC-12: without dataset_manifest.json the gate was skipped and
    # every episode executed before evaluation rejected all of them.
    data, run = tmp_path / "data", tmp_path / "run"
    build_fixture(data, num_episodes=2)
    (data / "dataset_manifest.json").unlink()
    edit_references(data, lambda r: r["scope"].update(review_status="pending_human_review", complete=False))
    # A nonexistent model id makes a gate regression fail fast instead of loading weights.
    no_model = str(tmp_path / "no-model")
    assert main(["run", "--dataset", str(data), "--output", str(run), "--model-id", no_model]) == 2
    assert not run.exists()  # No model load/download, no episode, no output created.
    error = capsys.readouterr().err
    assert "--allow-unreviewed" in error and "No episode was executed" in error
    assert main(["run", "--dataset", str(data), "--output", str(run), "--allow-unreviewed"]) == 0
    assert load(run / "summary.json")["evaluation_modes"] == ["exploratory_unreviewed"]
    assert main(["run", "--dataset", str(data), "--output", str(tmp_path / "public"), "--no-evaluate"]) == 0


def test_missing_reference_metadata_fails_before_execution(tmp_path, capsys):
    data, run = tmp_path / "data", tmp_path / "run"
    build_fixture(data, num_episodes=2)
    edit_references(data, lambda r: r["metadata"].pop("original_group"))
    assert main(["run", "--dataset", str(data), "--output", str(run)]) == 2
    assert not run.exists()
    assert "metadata.original_group" in capsys.readouterr().err
    with pytest.raises(ValueError, match="metadata.original_group"):
        cli.validate_dataset(data)


def test_dataset_without_public_episode_manifest_is_rejected(tmp_path, capsys):
    data, run = tmp_path / "data", tmp_path / "run"
    build_fixture(data, num_episodes=2)
    (data / "public/episodes.json").unlink()
    with pytest.raises(FileNotFoundError, match=r"public/episodes\.json"):
        cli._public_pool(data)
    for command in (["run", "--dataset", str(data), "--output", str(run)], ["validate", "--dataset", str(data)]):
        assert main(command) == 2
        assert "public/episodes.json" in capsys.readouterr().err
    assert not run.exists()


def test_csv_rows_manifest_packages_and_summary_sections(tmp_path):
    data, run = tmp_path / "data", tmp_path / "run"
    build_fixture(data, num_episodes=4)
    assert main(["run", "--dataset", str(data), "--output", str(run)]) == 0
    with (run / "summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 4
    for column in ("domain", "original_group", "initial_tp", "initial_fp", "initial_fn", "initial_clean",
                   "final_q_at_0.50", "final_q_at_0.90", "clean_content_preservation", "final_missing_annotation",
                   "applied_ops", "reverts"):
        assert column in rows[0], column
    assert "clean_content_preserved" not in rows[0]
    assert all(row["original_group"] for row in rows)
    assert {row["applied_ops"] for row in rows} == {"0"}, "The scripted agent finishes without edits"
    packages = load(run / "run_manifest.json")["packages"]
    assert set(packages) == {"torch", "transformers", "accelerate", "torchvision", "Pillow", "numpy", "scipy"}
    assert packages["numpy"] == importlib.metadata.version("numpy")
    summary = load(run / "summary.json")
    for key in ("all_episodes", "auxiliary", "diagnostics", "strata", "bootstrap", "trusted_fraction"):
        assert key in summary, key
    assert summary["strata"]["initially_clean"]["episodes"] + summary["strata"]["initially_corrupted"]["episodes"] == 4


def test_compare_reports_paired_differences(tmp_path, capsys):
    data = tmp_path / "data"
    build_fixture(data, num_episodes=4)
    first, second, subset = tmp_path / "a", tmp_path / "b", tmp_path / "subset"
    assert main(["run", "--dataset", str(data), "--output", str(first)]) == 0
    assert main(["run", "--dataset", str(data), "--output", str(second)]) == 0
    capsys.readouterr()
    assert main(["compare", "--run", str(first), "--run", str(second), "--dataset", str(data)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["episodes"] == 4 and result["agents"] == {"a": "DatasetDoctor", "b": "DatasetDoctor"}
    assert result["all_episodes_final_q"]["difference"] == 0
    assert result["episode_success"]["ci"] == {"low": 0.0, "high": 0.0, "undefined_resamples": 0}
    assert main(["run", "--dataset", str(data), "--output", str(subset), "--limit", "2"]) == 0
    assert main(["compare", "--run", str(first), "--run", str(subset)]) == 2
    assert main(["compare", "--run", str(first)]) == 2


def test_model_flags_reach_backend_constructor(tmp_path, monkeypatch):
    data = tmp_path / "data"
    build_fixture(data, num_episodes=2)
    captured = {}

    class RecordingBackend:
        def __init__(self, model_id, **kwargs):
            captured.update(model_id=model_id, **kwargs)
            raise RuntimeError("stop before any model load")

    monkeypatch.setattr(cli, "QwenVLMBackend", RecordingBackend)
    assert main(["run", "--dataset", str(data), "--output", str(tmp_path / "run")]) == 2
    assert captured == {"model_id": "Qwen/Qwen3.5-4B", "revision": None, "device": "cuda:0", "dtype": "bfloat16",
                        "min_pixels": 65536, "max_pixels": 1003520, "max_new_tokens": 1024,
                        "max_input_tokens": 32768, "local_files_only": True, "attn_implementation": "sdpa"}
    manifest = load(tmp_path / "run/run_manifest.json")
    assert (manifest["status"], manifest["thinking_budget"]) == ("preparation_failed", 1024)
    args = cli.parser().parse_args(["run", "--dataset", "d", "--output", "o", "--dtype", "float16",
                                    "--attn-implementation", "flash_attention_2"])
    assert (args.dtype, args.attn_implementation) == ("float16", "flash_attention_2")
    assert cli.parser().parse_args(["prepare-model"]).model_id == "Qwen/Qwen3.5-4B"


def test_b4_context_caps_are_not_cli_flags(capsys):
    for flag in ("--max-history-messages", "--max-retained-images"):
        with pytest.raises(SystemExit) as stopped:
            cli.parser().parse_args(["run", "--dataset", "d", "--output", "o", flag, "2"])
        assert stopped.value.code == 2
        assert f"unrecognized arguments: {flag} 2" in capsys.readouterr().err


def test_run_parser_default_output():
    args = cli.parser().parse_args(["run", "--dataset", "d"])
    assert args.output == Path("runs")


def test_attestation_key_not_copied_and_unsigned_model_scores_not_implied(tmp_path):
    data, run = tmp_path / "data", tmp_path / "run"
    build_fixture(data, num_episodes=2)
    secret = b"private-operator-test-key-0123456789"
    key = tmp_path / "operator.key"
    key.write_bytes(secret)
    assert main(["run", "--dataset", str(data), "--output", str(run), "--key-file", str(key)]) == 0
    manifest = load(run / "run_manifest.json")
    for path in run.rglob("*.json"):
        assert secret.decode() not in path.read_text()
        assert str(key) not in path.read_text()
    for row in manifest["episodes"]:
        result = load(run / row["episode_id"] / "evaluation.json")
        assert result["process"]["attestation_verified"] is True
        assert result["ranking_eligible"] is False  # Synthetic data are not official results.


def test_run_has_no_baseline_selection(capsys):
    with pytest.raises(SystemExit):
        cli.parser().parse_args(["run", "--dataset", "d", "--output", "o", "--baseline", "B0"])
    assert "unrecognized arguments: --baseline B0" in capsys.readouterr().err


def test_reference_readiness_requires_declared_completeness(tmp_path):
    from annotrepair.cli import validate_dataset
    data = tmp_path / "data"
    build_fixture(data, num_episodes=2)
    for p in (data / "evaluator_private/episodes").glob("*/reference.json"):
        reference = load(p)
        reference["scope"].update(review_status="human_reviewed", complete=False)
        p.write_text(json.dumps(reference))
    result = validate_dataset(data)
    assert result["review_status_counts"] == {"human_reviewed": 2}
    assert result["official_reference_ready"] is False


def run_shards(data, root, count, *extra, prefix="shard"):
    runs = []
    for index in range(count):
        output = root / f"{prefix}{index}"
        assert main(["run", "--dataset", str(data), "--output", str(output), "--shard", f"{index}/{count}", *extra]) == 0
        runs.append(output)
    return runs


def aggregate(output, runs, *extra):
    return main(["aggregate", "--output", str(output), *[x for run in runs for x in ("--run", str(run))], *extra])


def scores(summary_path):
    """Summary without timing (episode wall-clock and model preparation differ between executions)."""
    return {k: v for k, v in load(summary_path).items() if k not in ("resources", "preparation_time_s")}


def csv_scores(run):
    with (run / "summary.csv").open() as stream:
        return [{k: v for k, v in row.items() if k != "wall_time_s"} for row in csv.DictReader(stream)]


def test_sharded_run_aggregates_to_the_full_run(tmp_path, capsys):
    data, full, merged = tmp_path / "data", tmp_path / "full", tmp_path / "merged"
    build_fixture(data, num_episodes=8)
    assert main(["run", "--dataset", str(data), "--output", str(full), "--limit", "7"]) == 0
    shards = run_shards(data, tmp_path, 3, "--limit", "7")
    full_manifest = load(full / "run_manifest.json")
    pool_ids = [row["episode_id"] for row in full_manifest["episodes"]]
    for index, shard in enumerate(shards):
        manifest = load(shard / "run_manifest.json")
        # The shard freezes the whole pool exactly as the full run does, then runs positions p % 3 == index.
        assert load(shard / "benchmark.json") == load(full / "benchmark.json")
        assert manifest["config_fingerprint"] == full_manifest["config_fingerprint"]
        assert manifest["pool"]["episodes"] == [{k: v for k, v in row.items() if k not in ("termination", "reference_fingerprint")}
                                                for row in full_manifest["episodes"]]
        assert manifest["pool"]["fingerprint"] == digest(manifest["pool"]["episodes"])
        assert manifest["shard"] == {"index": index, "count": 3, "episode_ids": pool_ids[index::3]}
        assert [row["episode_id"] for row in manifest["episodes"]] == pool_ids[index::3]
        summary = load(shard / "summary.json")
        assert summary["num_episodes"] == len(pool_ids[index::3])
        assert summary["shard"] == {"index": index, "count": 3, "pool_episode_count": 7,
                                    "pool_fingerprint": manifest["pool"]["fingerprint"], "full_pool_result": False}
        assert summary["ranking_eligible"] is False and "annotrepair aggregate" in summary["ineligibility_reasons"][-1]

    assert aggregate(merged, [shards[2], shards[0], shards[1]], "--dataset", str(data)) == 0
    assert scores(merged / "summary.json") == scores(full / "summary.json")
    assert csv_scores(merged) == csv_scores(full)
    manifest = load(merged / "run_manifest.json")
    assert "shard" not in manifest and "pool" not in manifest and manifest["status"] == "completed"
    assert manifest["episodes"] == full_manifest["episodes"]
    assert {k: manifest[k] for k in ("agent", "config_fingerprint", "source_config_fingerprint", "selection",
                                     "implementation", "packages", "agent_metadata")} == \
        {k: full_manifest[k] for k in ("agent", "config_fingerprint", "source_config_fingerprint", "selection",
                                       "implementation", "packages", "agent_metadata")}
    provenance = manifest["aggregation"]
    assert provenance["reverified_against_dataset"] is True and provenance["shard_count"] == 3
    assert [(s["index"], s["run"], s["manifest_sha256"]) for s in provenance["shards"]] == \
        [(i, str(shard), file_sha256(shard / "run_manifest.json")) for i, shard in enumerate(shards)]
    for index, shard in enumerate(shards):
        for eid in pool_ids[index::3]:  # Episode files are hard links, not copies or symlinks.
            assert not (merged / eid).is_symlink()
            assert os.path.samefile(merged / eid / "trajectory.jsonl", shard / eid / "trajectory.jsonl")
            assert os.path.samefile(merged / eid / "evaluation.json", shard / eid / "evaluation.json")

    capsys.readouterr()
    assert main(["compare", "--run", str(full), "--run", str(merged), "--dataset", str(data)]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["episodes"] == 7 and result["all_episodes_final_q"]["difference"] == 0
    assert result["implementation"]["identical"] is True and result["implementation"]["differing_files"] == []

    # Re-evaluating the merged run replays its own files and replaces (never rewrites) the linked evaluation.
    first = shards[0] / pool_ids[0] / "evaluation.json"
    stored = first.read_bytes()
    assert main(["evaluate", "--dataset", str(data), "--run", str(merged)]) == 0
    assert not os.path.samefile(merged / pool_ids[0] / "evaluation.json", first)
    assert first.read_bytes() == stored == (merged / pool_ids[0] / "evaluation.json").read_bytes()
    assert scores(merged / "summary.json") == scores(full / "summary.json")
    # A shard can be re-evaluated on its own; its summary still covers only its slice.
    assert main(["evaluate", "--dataset", str(data), "--run", str(shards[1])]) == 0
    assert load(shards[1] / "summary.json")["shard"]["index"] == 1


def test_shard_spec_is_validated_and_empty_shards_are_refused(tmp_path, capsys):
    for bad in ("3/3", "1-3", "-1/2", "a/b"):
        with pytest.raises(SystemExit):
            cli.parser().parse_args(["run", "--dataset", "d", "--output", "o", "--shard", bad])
    assert cli.parser().parse_args(["run", "--dataset", "d", "--output", "o", "--shard", "2/5"]).shard == (2, 5)
    data, run = tmp_path / "data", tmp_path / "run"
    build_fixture(data, num_episodes=2)
    assert main(["run", "--dataset", str(data), "--output", str(run), "--shard", "2/3"]) == 2
    assert "is empty" in capsys.readouterr().err and not run.exists()


def test_compare_reports_differing_implementation_files(tmp_path, capsys):
    data, first, second = tmp_path / "data", tmp_path / "a", tmp_path / "b"
    build_fixture(data, num_episodes=2)
    assert main(["run", "--dataset", str(data), "--output", str(first)]) == 0
    assert main(["run", "--dataset", str(data), "--output", str(second)]) == 0
    manifest = load(second / "run_manifest.json")
    manifest["implementation"]["files"]["cli.py"] = "0" * 64
    (second / "run_manifest.json").write_text(json.dumps(manifest))
    capsys.readouterr()
    assert main(["compare", "--run", str(first), "--run", str(second)]) == 0
    implementation = json.loads(capsys.readouterr().out)["implementation"]
    assert implementation["identical"] is False and implementation["differing_files"] == ["cli.py"]


def test_aggregate_refuses_shards_that_are_not_one_complete_run(tmp_path, capsys, monkeypatch):
    data, merged = tmp_path / "data", tmp_path / "merged"
    build_fixture(data, num_episodes=6)
    s0, s1, s2 = run_shards(data, tmp_path, 3)
    s0_ids = load(s0 / "run_manifest.json")["shard"]["episode_ids"]

    def refused(runs, message, *extra):
        capsys.readouterr()
        assert aggregate(merged, runs, *extra) == 2
        error = capsys.readouterr().err
        assert message in error, error
        assert not merged.exists()  # Every check runs before the output is created.

    def variant(source, name, edit=None):
        target = tmp_path / name
        shutil.copytree(source, target)
        if edit is not None:
            manifest = load(target / "run_manifest.json")
            edit(manifest)
            (target / "run_manifest.json").write_text(json.dumps(manifest))
        return target

    def single(name, *extra):
        output = tmp_path / name
        main(["run", "--dataset", str(data), "--output", str(output), *extra])
        assert load(output / "run_manifest.json")["status"] == "completed"
        return output

    refused([s0, s1], "missing [2]")
    refused([s0, single("again0", "--shard", "0/3"), s1, s2], "duplicate [0]")
    refused([s0, s1, s2, single("half1", "--shard", "1/2")], "shard.count")
    refused([s0, single("budget1", "--shard", "1/3", "--max-tool-calls", "10"), s2], "config_fingerprint")
    refused([s0, s1, single("limit2", "--shard", "2/3", "--limit", "5")], "selection.limit")
    refused([s0, variant(s1, "metadata", lambda m: m["agent_metadata"].update(policy="different")), s2], "agent_metadata.policy")
    refused([s0, variant(s1, "agent", lambda m: m.update(agent="Other")), s2], "agent")
    refused([single("full")], "is not a shard run")
    refused([s0, s1, variant(s2, "interrupted", lambda m: m.update(status="interrupted"))], "status='interrupted'")

    def add_s0_episode(manifest):
        manifest["episodes"].insert(0, load(s0 / "run_manifest.json")["episodes"][0])
        manifest["shard"]["episode_ids"].insert(0, s0_ids[0])
    overlap = variant(s1, "overlap", add_s0_episode)
    shutil.copytree(s0 / s0_ids[0], overlap / s0_ids[0])
    refused([s0, overlap, s2], f"Episode {s0_ids[0]} appears in shards")

    unevaluated = variant(s2, "unevaluated")
    (unevaluated / load(s2 / "run_manifest.json")["shard"]["episode_ids"][0] / "evaluation.json").unlink()
    refused([s0, s1, unevaluated], "evaluation.json is missing")

    rebound = variant(s0, "rebound")
    evaluation = load(rebound / s0_ids[0] / "evaluation.json")
    (rebound / s0_ids[0] / "evaluation.json").write_text(json.dumps({**evaluation, "config_fingerprint": "0" * 64}))
    refused([rebound, s1, s2], "config_fingerprint='" + "0" * 64)

    # A tampered score with intact bindings is caught by replay and re-scoring (--dataset) ...
    tampered = variant(s0, "tampered")
    evaluation["episode_success"] = not evaluation["episode_success"]
    (tampered / s0_ids[0] / "evaluation.json").write_text(json.dumps(evaluation))
    refused([tampered, s1, s2], f"Stored evaluation of {s0_ids[0]}", "--dataset", str(data))
    # ... while without --dataset the stored evaluations are trusted after the binding checks.
    assert aggregate(tmp_path / "trusting", [tampered, s1, s2]) == 0
    assert load(tmp_path / "trusting/run_manifest.json")["aggregation"]["reverified_against_dataset"] is False
    refused([s0, s1, s2], "--key-file is only used", "--key-file", str(tmp_path / "unused.key"))
    assert aggregate(merged, [s0, s1, s2], "--dataset", str(data)) == 0


def test_single_agent_identity_and_metadata_are_separate(tmp_path, capsys):
    data, run = tmp_path / "data", tmp_path / "run"
    build_fixture(data, num_episodes=2)
    assert main(["run", "--dataset", str(data), "--output", str(run)]) == 0
    manifest = load(run / "run_manifest.json")
    assert manifest["agent"] == "DatasetDoctor"
    assert isinstance(manifest["agent_metadata"], dict)
    assert load(run / "summary.json")["agent"] == "DatasetDoctor"
    for row in manifest["episodes"]:
        result = load(run / row["episode_id"] / "evaluation.json")
        assert result["agent"] == "DatasetDoctor" and "baseline" not in result
        assert "rechecked" not in result["process"]
    manifest["agent"] = manifest.pop("agent_metadata")
    (run / "run_manifest.json").write_text(json.dumps(manifest))
    assert main(["evaluate", "--dataset", str(data), "--run", str(run)]) == 2
    assert "agent must be DatasetDoctor" in capsys.readouterr().err


def test_cpu_smoke_uses_datasetdoctor_for_five_tools_and_clean_empty_finish(tmp_path):
    import runpy
    smoke = runpy.run_path(str(Path(__file__).parents[1] / "scripts/smoke.py"))["smoke"]
    checks = smoke(tmp_path / "fixture", tmp_path / "smoke")
    assert checks["agent"] == "DatasetDoctor"
    assert checks["all_five_tools"] and checks["revert_repairs_harm"] and checks["clean_and_empty_finish"]
    assert checks["valid_trajectories"] == checks["fixture_episodes"]
    assert checks["all_official_ranking_ineligible"]


def test_cpu_smoke_rejects_nonprocedural_references_before_execution(tmp_path):
    import runpy
    smoke = runpy.run_path(str(Path(__file__).parents[1] / "scripts/smoke.py"))["smoke"]
    data = tmp_path / "fixture"
    build_fixture(data, num_episodes=2)
    edit_references(data, lambda reference: reference["scope"].update(review_status="human_reviewed"))
    with pytest.raises(ValueError, match="synthetic_by_construction"):
        smoke(data, tmp_path / "smoke")
    assert not (tmp_path / "smoke").exists()


def test_compare_refuses_evaluation_with_different_agent_identity(tmp_path, capsys):
    data = tmp_path / "data"
    build_fixture(data, num_episodes=2)
    runs = [tmp_path / "first", tmp_path / "second"]
    for run in runs:
        assert main(["run", "--dataset", str(data), "--output", str(run)]) == 0
    entry = load(runs[1] / "run_manifest.json")["episodes"][0]
    path = runs[1] / entry["episode_id"] / "evaluation.json"
    result = load(path)
    result["agent"] = "Other"
    path.write_text(json.dumps(result))
    assert main(["compare", "--run", str(runs[0]), "--run", str(runs[1])]) == 2
    assert "does not belong" in capsys.readouterr().err


def test_operating_commands_replace_independent_build_and_verify(capsys):
    args = cli.parser().parse_args(["build", "--snapshot", "raw", "--output", "benchmark", "--episodes", "500"])
    assert args.episodes == 500 and not hasattr(args, "clean_fraction")
    for command in ("build-coco", "verify"):
        with pytest.raises(SystemExit) as stopped:
            cli.parser().parse_args([command])
        assert stopped.value.code == 2
    capsys.readouterr()


def test_build_cli_forwards_snapshot_and_episode_count(monkeypatch, capsys):
    from annotrepair import collected_data
    captured = {}

    def builder(snapshot, output, **kwargs):
        captured.update(snapshot=snapshot, output=output, **kwargs)
        return {"episodes": 500}

    monkeypatch.setattr(collected_data, "build", builder)
    assert main(["build", "--snapshot", "raw", "--output", "benchmark", "--episodes", "500", "--seed", "42"]) == 0
    assert captured == {"snapshot": Path("raw"), "output": Path("benchmark"), "episodes": 500, "seed": 42}
    assert json.loads(capsys.readouterr().out) == {"episodes": 500}
