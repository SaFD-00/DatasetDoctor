"""CLI verification boundaries for the self-contained benchmark format."""
from pathlib import Path

import pytest

from annotrepair import cli
from annotrepair.common import digest, file_sha256, load_json, write_json
from annotrepair.data import build_fixture
from annotrepair.dataset_verification import DatasetVerificationError, MANIFEST_FORMAT, verify_dataset
from annotrepair.models import ScriptedBackend


@pytest.fixture
def dataset(tmp_path):
    """Put procedural CPU images under the operational byte/hash contract."""
    root = tmp_path / "benchmark"
    build_fixture(root, num_episodes=2)
    for old, new in (("public", "input"), ("evaluator_private", "ground_truth"), ("builder_private", "build_metadata")):
        (root / old).rename(root / new)
    config = load_json(root / "benchmark.json")
    config["scale"]["id"] = "collected"
    write_json(root / "benchmark.json", config)
    episodes = load_json(root / "input/episodes.json")
    for entry in episodes["episodes"]:
        entry["input"] = entry["input"].replace("public/", "input/")
        entry["split"] = "test"
    write_json(root / "input/episodes.json", episodes)
    seal(root)
    return root


def seal(root):
    files = {p.relative_to(root).as_posix(): file_sha256(p) for p in sorted(root.rglob("*"))
             if p.is_file() and p.name != "dataset_manifest.json"}
    write_json(root / "dataset_manifest.json", {"format": MANIFEST_FORMAT, "files": files,
               "tree_sha256": digest(files), "source_policy_fingerprint": "a" * 64,
               "collection_fingerprint": "b" * 64})


@pytest.fixture(autouse=True)
def backend(monkeypatch):
    monkeypatch.setattr(cli, "QwenVLMBackend", lambda *a, **k: ScriptedBackend([
        {"tool": "finish", "arguments": {}}]))


def run(dataset, output, *extra):
    return cli.main(["run", "--dataset", str(dataset), "--output", str(output), *extra])


def test_prepare_benchmark_defaults_to_sixty_episodes():
    args = cli.parser().parse_args(["prepare-benchmark", "--snapshot", "raw", "--output", "dataset"])
    assert args.episodes == 60


def test_export_public_copies_only_referenced_inference_files(dataset, tmp_path, capsys):
    write_json(dataset / "ATTRIBUTION.json", {"source": "fixture"})
    write_json(dataset / "input/provenance.json", {"source": "fixture"})
    write_json(dataset / "submission.schema.json", {})
    write_json(dataset / "dataset_fingerprint.json", {})
    asset = next((dataset / "input/assets").iterdir())
    (asset.parent / f"unused{asset.suffix}").write_bytes(asset.read_bytes())
    seal(dataset)
    entries = load_json(dataset / "input/episodes.json")["episodes"]
    expected = {"benchmark.json", "input/episodes.json"}
    for entry in entries:
        expected.add(entry["input"])
        expected.add(f"input/{load_json(dataset / entry['input'])['image']['file']}")

    output = tmp_path / "public"
    assert cli.main(["export-public", "--dataset", str(dataset), "--output", str(output)]) == 0
    assert str(output) in capsys.readouterr().out
    assert {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()} == expected
    for name in expected:
        assert (output / name).read_bytes() == (dataset / name).read_bytes()
    assert len(cli._public_pool(output)[1]) == 2
    assert cli.verify_public_export(dataset, output) == len(expected)
    write_json(output / "input/provenance.json", {})
    with pytest.raises(ValueError, match="contents differ from the official input list"):
        cli.verify_public_export(dataset, output)


def test_export_public_requires_new_external_output(dataset, tmp_path):
    existing = tmp_path / "existing"
    existing.mkdir()
    (existing / "keep.txt").write_text("keep")
    nested = dataset / "public-export"
    for output in (existing, nested):
        assert cli.main(["export-public", "--dataset", str(dataset), "--output", str(output)]) == 2
    assert list(existing.iterdir()) == [existing / "keep.txt"]
    assert not nested.exists()


def test_export_public_does_not_publish_after_copy_mismatch(dataset, tmp_path, monkeypatch):
    copyfile = cli.shutil.copyfile

    def changed_copy(source, target):
        copyfile(source, target)
        if source.name == "episodes.json":
            target.write_bytes(target.read_bytes() + b" ")

    monkeypatch.setattr(cli.shutil, "copyfile", changed_copy)
    output = tmp_path / "public"
    assert cli.main(["export-public", "--dataset", str(dataset), "--output", str(output)]) == 2
    assert not output.exists()
    assert not list(tmp_path.glob("annotrepair-public-*"))


def test_new_layout_runs_replays_and_binds_entire_manifest(dataset, tmp_path):
    output = tmp_path / "run"
    assert run(dataset, output, "--limit", "1") == 0
    manifest = load_json(output / "run_manifest.json")
    binding = manifest["dataset_binding"]
    assert binding["manifest_sha256"] == file_sha256(dataset / "dataset_manifest.json")
    assert binding["tree_sha256"] == load_json(dataset / "dataset_manifest.json")["tree_sha256"]
    assert binding["source_policy_fingerprint"] == "a" * 64
    assert cli.main(["evaluate", "--dataset", str(dataset), "--run", str(output)]) == 0
    assert load_json(output / "verification_report.json")["status"] == "passed"


@pytest.mark.parametrize('budget', [{'max_tool_calls': 30, 'max_wall_time_s': 500},
                                    {'max_tool_calls': 20, 'max_wall_time_s': 300}])
def test_collected_run_preserves_source_frozen_budget(dataset, tmp_path, budget):
    config = load_json(dataset / "benchmark.json")
    config['budget'] = budget
    write_json(dataset / "benchmark.json", config)
    seal(dataset)
    output = tmp_path / "run"
    assert run(dataset, output, "--limit", "1", "--max-tool-calls", str(budget['max_tool_calls']),
               "--max-wall-time-s", str(budget['max_wall_time_s'])) == 0
    assert load_json(output / "benchmark.json")['budget'] == budget
    assert cli.main(["evaluate", "--dataset", str(dataset), "--run", str(output)]) == 0
    assert run(dataset, tmp_path / "changed-calls", "--max-tool-calls", str(budget['max_tool_calls'] + 1)) == 2
    assert run(dataset, tmp_path / "changed-time", "--max-wall-time-s", str(budget['max_wall_time_s'] + 1)) == 2


def test_csv_keeps_source_split_and_density_size_for_failures():
    row = cli._flatten({"episode_id": "ep", "source_dataset": "coco", "source_split": "train2017",
                        "density_bin": "5-15", "size_bin": "mixed", "evaluation_error": {"message": "failed"}}, [])
    assert (row["source_split"], row["density_bin"], row["size_bin"]) == ("train2017", "5-15", "mixed")
    assert row["error"] == "failed"


@pytest.mark.parametrize("mutation", ["changed_input", "changed_reference", "changed_private", "missing", "unexpected", "symlink", "manifest", "binding"])
def test_evaluate_verification_failure_withdraws_old_scores(dataset, tmp_path, mutation):
    output = tmp_path / "run"
    assert run(dataset, output, "--limit", "1") == 0
    entries = load_json(dataset / "input/episodes.json")["episodes"]
    if mutation == "changed_input":
        # A non-selected episode is part of the same immutable corpus.
        path = dataset / entries[1]["input"]
        path.write_bytes(path.read_bytes() + b" ")
    elif mutation == "changed_reference":
        path = next((dataset / "ground_truth/episodes").glob("*/reference.json"))
        path.write_bytes(path.read_bytes() + b" ")
    elif mutation == "changed_private":
        path = dataset / "build_metadata/build_config.json"
        path.write_bytes(path.read_bytes() + b" ")
    elif mutation == "missing":
        (dataset / "build_metadata/build_report.json").unlink()
    elif mutation == "unexpected":
        (dataset / "build_metadata/extra.json").write_text("{}")
    elif mutation == "symlink":
        (dataset / "build_metadata/link").symlink_to(dataset / "benchmark.json")
    elif mutation == "manifest":
        path = dataset / "dataset_manifest.json"
        path.write_bytes(path.read_bytes() + b" ")
    else:
        manifest = load_json(output / "run_manifest.json")
        manifest["dataset_binding"]["source_policy_fingerprint"] = "c" * 64
        write_json(output / "run_manifest.json", manifest)
    assert cli.main(["evaluate", "--dataset", str(dataset), "--run", str(output)]) == 2
    assert load_json(output / "verification_report.json")["status"] == "failed"
    assert load_json(output / "run_manifest.json")["evaluation_status"] == "invalid"
    assert not (output / "summary.json").exists()
    assert not (output / "summary.csv").exists()
    assert not (output / "index.html").exists()
    assert not list(output.glob("*/evaluation.json"))
    assert cli.main(["compare", "--run", str(output), "--run", str(output)]) == 2


def test_run_limit_and_no_evaluate_cannot_bypass_full_tree_verification(dataset, tmp_path, monkeypatch):
    (dataset / "build_metadata/unexpected").write_text("bad")
    def no_model(*a, **k):
        pytest.fail("Invalid dataset must be rejected before backend construction")
    monkeypatch.setattr(cli, "QwenVLMBackend", no_model)
    for extra in ([], ["--no-evaluate"]):
        assert run(dataset, tmp_path / ("run" + str(len(extra))), "--limit", "1", *extra) == 2


def test_dataset_changed_during_execution_cannot_be_automatically_scored(dataset, tmp_path, monkeypatch):
    original = cli.run_episode
    def execute(*a, **k):
        result = original(*a, **k)
        (dataset / "build_metadata/late").write_text("changed")
        return result
    monkeypatch.setattr(cli, "run_episode", execute)
    output = tmp_path / "run"
    assert run(dataset, output, "--limit", "1") == 2
    assert load_json(output / "verification_report.json")["status"] == "failed"
    assert not (output / "summary.json").exists()
    assert not list(output.glob("*/evaluation.json"))


def test_budget_and_manifest_path_escape_are_rejected(dataset, tmp_path):
    assert run(dataset, tmp_path / "run", "--max-tool-calls", "21") == 2
    manifest = load_json(dataset / "dataset_manifest.json")
    manifest["files"]["../escape"] = "0" * 64
    manifest["tree_sha256"] = digest(manifest["files"])
    write_json(dataset / "dataset_manifest.json", manifest)
    with pytest.raises(DatasetVerificationError, match="Unsafe"):
        verify_dataset(dataset)


def test_input_asset_cannot_reach_ground_truth_even_with_valid_manifest(dataset, tmp_path):
    entry = load_json(dataset / "input/episodes.json")["episodes"][0]
    path = dataset / entry["input"]
    public = load_json(path)
    public["image"]["file"] = "../ground_truth/episodes.json"
    write_json(path, public)
    seal(dataset)
    assert run(dataset, tmp_path / "run") == 2


def test_collect_cli_forwards_config_and_automatic_verification(monkeypatch, capsys):
    from annotrepair import collection
    captured = {}
    def collect(config, output, **kwargs):
        captured.update(config=config, output=output, **kwargs)
        return {"validation_status": "passed"}
    monkeypatch.setattr(collection, "collect", collect)
    assert cli.main(["collect", "--config", "config.yaml", "--output", "raw", "--total-images", "500", "--only", "coco,kitti", "--offline"]) == 0
    assert captured == {"config": Path("config.yaml"), "output": Path("raw"), "total": 500,
                        "only": ["coco", "kitti"], "offline": True}
