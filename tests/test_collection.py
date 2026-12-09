"""CPU checks for ready publication, source identity and fail-closed validation."""
from copy import deepcopy
import importlib
import json
from pathlib import Path

from PIL import Image
import pytest

from annotrepair.collection import CollectionError, collect, load_collection, verify_collection
from annotrepair.collection.catalog import make_catalog
from annotrepair.collection.adapters.common import Candidate, CandidateUnavailable, Object, SourceError

collector = importlib.import_module("annotrepair.collection.collect")


@pytest.fixture
def fake_sources(tmp_path, monkeypatch):
    import yaml
    import annotrepair.collection.adapters as adapters

    images = {}
    for index, split in enumerate(("train2017", "val2017", "test2017")):
        image = tmp_path / f"{split}.png"
        Image.new("RGB", (32, 24), (index * 70, 20, 30)).save(image)
        images[split] = image
    state = {"bad_box": False, "bad_extent": False, "native_id": 42, "missing_catalog": False}

    class FakeAdapter:
        def __init__(self, ctx):
            self.ctx = ctx

        def load(self):
            split = self.ctx.options["split"]
            objects = [] if split == "test2017" else [Object("dog", 1, [1, 2, 0 if state["bad_extent"] else 40 if state["bad_box"] else 10, 8], "xywh_pixels",
                {"id": None, "category_id": 1, "iscrowd": 1}, None, "annotations[0]", {"iscrowd": "1", "difficult": "0"})]
            return [Candidate("locator_42", images[split].name, objects, {"id": state["native_id"]},
                (32, 24), native_image_id=state["native_id"],
                annotation_availability="not_public" if split == "test2017" else "public",
                build_eligible=split != "test2017", split_evidence={"observed_split": split})]

        def catalog(self):
            return [] if state["missing_catalog"] else [
                {"native_category_id": 1, "name": "dog", "category_definition": {"id": 1, "name": "dog"}},
                {"native_category_id": "2", "name": "absent sampled class", "category_definition": {"id": "2"}},
                {"native_category_id": None, "name": "null native class", "category_definition": {"id": None}}]

        def prepare_candidate(self, candidate):
            return candidate

        def prefetch(self, candidates):
            pass

        def image(self, candidate):
            return images[self.ctx.options["split"]]

        def provenance(self):
            return {"native_archive": "fixture", "policy": "source-relative"}

        def image_provenance(self, candidate, path):
            return {"sha256": collector._sha(path), "original_member": candidate.file_name}

    monkeypatch.setattr(adapters, "create", lambda name, ctx: FakeAdapter(ctx))
    monkeypatch.setattr(adapters, "expand_splits", lambda name, options, ctx: [{**options, "split": split} for split in images])
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump({"total_images": 3, "settings": {"cache_dir": str(tmp_path / "cache")},
        "datasets": {"coco": {"version": "2017", "splits": "all"}}}))
    return config, state


def test_collection_partitions_catalog_and_native_types(fake_sources, tmp_path):
    config, _ = fake_sources
    output = tmp_path / "raw"
    manifest = collect(config, output, offline=True)
    assert manifest["validation_status"] == "passed"
    assert verify_collection(output)["passed"]
    records = manifest["records"]
    assert [record["source_split"] for record in records] == ["train2017", "val2017", "test2017"]
    assert len({record["image_id"] for record in records}) == 3
    assert all(record["native_image_id"] == 42 and type(record["native_image_id"]) is int for record in records)
    assert records[0]["annotations"][0]["native_annotation_id"] is None
    assert records[0]["annotations"][0]["role"] == "crowd"
    assert records[0]["annotations"][0]["flags"]["iscrowd"] == "1"
    catalog = json.loads((output / "coco/class_catalog.json").read_text())
    assert [entry["native_category_id"] for entry in catalog["classes"]] == [1, "2", None]
    assert catalog["classes"][1]["label"] == "coco:absent sampled class"
    assert records[2]["build_eligible"] is False
    assert records[2]["annotations"] == []
    assert list((output / "coco/test2017/annotations").iterdir()) == []
    assert all(path.startswith("coco/") or path == collector.REPORT for path in manifest["files"])
    assert load_collection(output) == manifest


@pytest.mark.parametrize("native_id", [None, "42", 42])
def test_native_identity_preserved(fake_sources, tmp_path, native_id):
    config, state = fake_sources
    state["native_id"] = native_id
    manifest = collect(config, tmp_path / "raw", total=1, offline=True)
    assert type(manifest["records"][0]["native_image_id"]) is type(native_id)
    assert manifest["records"][0]["native_image_id"] == native_id


def test_stable_identity_and_prefix_with_more_collected_images(fake_sources, tmp_path):
    config, _ = fake_sources
    first = collect(config, tmp_path / "one", total=1, offline=True)
    full = collect(config, tmp_path / "three", total=3, offline=True)
    assert first["records"][0] == full["records"][0]
    assert [partition["requested"] for partition in first["partitions"]] == [1, 0, 0]
    report = json.loads((tmp_path / "one" / collector.REPORT).read_text())
    assert report["all_splits_sampled"] is False


@pytest.mark.parametrize("failure", ["missing", "rights", "transient", "invalid"])
def test_candidate_replacement_only_for_explicit_permanent_or_rights_rejections(fake_sources, tmp_path, monkeypatch, failure):
    from dataclasses import replace
    import annotrepair.collection.adapters as adapters

    config, _ = fake_sources
    create = adapters.create
    tried = []

    def make_adapter(name, ctx):
        adapter = create(name, ctx)
        original = adapter.load
        def load():
            candidate = original()[0]
            return [replace(candidate, source_id=str(i), native_image_id=i) for i in range(3)]
        adapter.load = load
        image = adapter.image
        def selected(candidate):
            tried.append(candidate.native_image_id)
            if len(tried) == 1:
                if failure == "missing":
                    raise CandidateUnavailable("remote_not_found", "https://example.test/image", 404)
                if failure == "rights":
                    raise CandidateUnavailable("current_license_outside_cc_by_policy", "https://example.test/license", "https://creativecommons.org/licenses/by-sa/2.0/")
                raise SourceError("transient network failure" if failure == "transient" else "bad annotation")
            return image(candidate)
        adapter.image = selected
        return adapter

    monkeypatch.setattr(adapters, "create", make_adapter)
    output = tmp_path / "raw"
    if failure in ("transient", "invalid"):
        with pytest.raises(CollectionError, match="no ready manifest"):
            collect(config, output, total=1, offline=True)
        assert len(tried) == 1
        assert not (output / collector.MANIFEST).exists()
    else:
        manifest = collect(config, output, total=1, offline=True)
        receipts = manifest["selection_receipts"]
        assert [r["status"] for r in receipts] == ["rejected", "accepted"]
        assert [r["candidate_rank"] for r in receipts] == [1, 2]
        assert [r["native_image_id"] for r in receipts] == tried
        assert receipts[0]["url"].startswith("https://example.test/")
        assert receipts[0]["source_status"]
        assert manifest["records"][0]["native_image_id"] == tried[1]
        assert verify_collection(output)["passed"]


def test_rejected_candidates_stop_at_explicit_attempt_limit(fake_sources, tmp_path, monkeypatch):
    from dataclasses import replace
    import annotrepair.collection.adapters as adapters
    import yaml

    config, _ = fake_sources
    data = yaml.safe_load(config.read_text())
    data["settings"]["max_candidate_attempts"] = 2
    config.write_text(yaml.safe_dump(data))
    create = adapters.create
    def make_adapter(name, ctx):
        adapter = create(name, ctx)
        original = adapter.load
        adapter.load = lambda: [replace(original()[0], source_id=str(i), native_image_id=i) for i in range(3)]
        def missing(candidate):
            raise CandidateUnavailable("remote_not_found", "https://example.test/image", 404)
        adapter.image = missing
        return adapter
    monkeypatch.setattr(adapters, "create", make_adapter)
    output = tmp_path / "raw"
    with pytest.raises(CollectionError, match="no ready manifest"):
        collect(config, output, total=1, offline=True)
    report = json.loads((output / collector.REPORT).read_text())
    assert len(report["selection_receipts"]) == 2
    assert "attempted=2, max_candidate_attempts=2" in str(report["errors"])


@pytest.mark.parametrize("mutation", ["bad_extent", "missing_catalog"])
def test_invalid_source_blocks_ready_manifest(fake_sources, tmp_path, mutation):
    config, state = fake_sources
    state[mutation] = True
    output = tmp_path / "raw"
    with pytest.raises(CollectionError, match="no ready manifest"):
        collect(config, output, offline=True)
    assert not (output / collector.MANIFEST).exists()
    assert json.loads((output / collector.REPORT).read_text())["passed"] is False
    with pytest.raises(CollectionError, match="Invalid collection"):
        load_collection(output)


@pytest.mark.parametrize("tamper", [None, "eligible", "details", "missing"])
def test_outside_native_geometry_is_preserved_excluded_and_verified(fake_sources, tmp_path, tamper):
    config, state = fake_sources
    state["bad_box"] = True
    output = tmp_path / "raw"
    manifest = collect(config, output, offline=True)
    record = manifest["records"][0]
    assert record["annotations"][0]["bbox"] == [1.0, 2.0, 40.0, 8.0]
    assert record["annotations"][0]["source_bbox"]["values"] == [1, 2, 40, 8]
    assert record["build_eligible"] is False
    assert record["build_exclusion"] == {"code": "invalid_native_geometry", "errors": [{
        "annotation_id": record["annotations"][0]["id"], "bbox": [1.0, 2.0, 40.0, 8.0], "image_dimensions": [32, 24]}]}
    assert manifest["invalid_native_geometry_total"] == 2
    assert manifest["hidden_gt_total"] == 1
    assert verify_collection(output)["passed"]
    if tamper is None:
        return
    if tamper == "eligible":
        record["build_eligible"] = True
    elif tamper == "details":
        record["build_exclusion"]["errors"][0]["bbox"][0] += 1
    else:
        del record["build_exclusion"]
    collector._write(output / record["metadata_path"], record)
    manifest["files"] = collector._tree(output)
    manifest["content_fingerprint"] = collector._fingerprint(manifest["files"])
    collector._write(output / collector.MANIFEST, manifest)
    assert not verify_collection(output)["passed"]


@pytest.mark.parametrize("change", ["image", "extra", "remove", "catalog", "report"])
def test_every_snapshot_file_is_bound(fake_sources, tmp_path, change):
    config, _ = fake_sources
    output = tmp_path / "raw"
    manifest = collect(config, output, offline=True)
    if change == "image":
        (output / manifest["records"][0]["image_path"]).write_bytes(b"broken")
    elif change == "extra":
        (output / "unlisted.txt").write_text("unexpected")
    elif change == "remove":
        (output / manifest["records"][0]["metadata_path"]).unlink()
    elif change == "report":
        (output / collector.REPORT).write_text("{}")
    else:
        (output / "coco/class_catalog.json").write_text("{}")
    assert verify_collection(output)["passed"] is False
    with pytest.raises(CollectionError):
        load_collection(output)


def test_symlink_and_parent_escape_rejected(fake_sources, tmp_path):
    config, _ = fake_sources
    output = tmp_path / "raw"
    collect(config, output, offline=True)
    (output / "external").symlink_to(config)
    assert not verify_collection(output)["passed"]
    with pytest.raises(CollectionError, match="Unsafe snapshot path"):
        collector._path(output, "../config.yaml")
    with pytest.raises(CollectionError, match="Unsafe snapshot path"):
        collector._path(output, "/etc/passwd")


def test_cache_cannot_enter_ready_tree(fake_sources, tmp_path):
    import yaml
    config, _ = fake_sources
    data = yaml.safe_load(config.read_text())
    output = tmp_path / "raw"
    data["settings"]["cache_dir"] = str(output / "cache")
    config.write_text(yaml.safe_dump(data))
    with pytest.raises(CollectionError, match="must be separate"):
        collect(config, output)


def test_native_filename_and_unspecified_exif_preserved(fake_sources, tmp_path):
    config, _ = fake_sources
    source = tmp_path / "train2017.png"
    exif = Image.Exif()
    exif[274] = 0
    Image.new("RGB", (32, 24), "blue").save(source, format="JPEG", exif=exif)
    original = source.read_bytes()
    output = tmp_path / "raw"
    manifest = collect(config, output, offline=True)
    record = manifest["records"][0]
    assert record["source_file_name"] == "train2017.png"
    assert record["image_path"].endswith(".png")
    assert (output / record["image_path"]).read_bytes() == original
    assert record["encoded_image_format"] == "JPEG"
    assert record["filename_matches_encoded_format"] is False
    assert record["exif_orientation"] == 0 and record["exif_orientation_status"] == "unspecified"
    assert verify_collection(output)["passed"]
    record["encoded_image_format"] = "PNG"
    collector._write(output / record["metadata_path"], record)
    manifest["files"] = collector._tree(output)
    manifest["content_fingerprint"] = collector._fingerprint(manifest["files"])
    collector._write(output / collector.MANIFEST, manifest)
    assert "encoded image format mismatch" in str(verify_collection(output)["errors"])


def test_catalog_namespaces_duplicate_names_by_native_type():
    catalog = make_catalog("source", "1", [
        {"native_category_id": 1, "name": "same"}, {"native_category_id": "1", "name": "same"}])
    assert len({entry["label"] for entry in catalog["classes"]}) == 2
    assert [type(entry["native_category_id"]) for entry in catalog["classes"]] == [int, str]


def test_verifier_checks_conversion_after_hashes_are_rebound(fake_sources, tmp_path):
    config, _ = fake_sources
    output = tmp_path / "raw"
    manifest = collect(config, output, offline=True)
    record = manifest["records"][0]
    record["annotations"][0]["bbox"][0] += 1
    collector._write(output / record["metadata_path"], record)
    manifest["files"] = collector._tree(output)
    manifest["content_fingerprint"] = collector._fingerprint(manifest["files"])
    collector._write(output / collector.MANIFEST, manifest)
    report = verify_collection(output)
    assert not report["passed"]
    assert "native bbox conversion mismatch" in str(report["errors"])


def test_snapshot_root_symlink_is_rejected(fake_sources, tmp_path):
    config, _ = fake_sources
    output = tmp_path / "raw"
    collect(config, output, offline=True)
    alias = tmp_path / "snapshot_alias"
    alias.symlink_to(output, target_is_directory=True)
    assert not verify_collection(alias)["passed"]


def test_duplicate_source_configuration_is_rejected(fake_sources, tmp_path):
    config, _ = fake_sources
    config.write_text("datasets:\n  coco: {version: '2017', splits: all}\n  coco: {version: '2017', splits: all}\n")
    with pytest.raises(CollectionError, match="duplicate configuration key"):
        collect(config, tmp_path / "raw")


@pytest.mark.parametrize("total", [0, -1, True, "all"])
def test_invalid_collection_total_is_explicit(fake_sources, tmp_path, total):
    config, _ = fake_sources
    with pytest.raises(CollectionError, match="positive integer"):
        collect(config, tmp_path / "raw", total=total)


def test_catalog_conflicting_native_names_rejected():
    with pytest.raises(ValueError, match="conflicting names"):
        make_catalog("source", "1", [{"native_category_id": 1, "name": "one"}, {"native_category_id": 1, "name": "two"}])


def test_unavailable_official_partition_prevents_ready_even_when_zero_requested(fake_sources, tmp_path, monkeypatch):
    import annotrepair.collection.adapters as adapters
    config, _ = fake_sources
    monkeypatch.setattr(adapters, "expand_splits", lambda name, options, ctx: [
        {**options, "split": "train2017"},
        {**options, "split": "test2017", "availability": "unavailable", "availability_reason": "publisher restriction"}])
    output = tmp_path / "raw"
    with pytest.raises(CollectionError, match="no ready manifest"):
        collect(config, output, total=1, offline=True)
    report = json.loads((output / collector.REPORT).read_text())
    assert report["partitions"][1]["status"] == "unavailable"
    assert report["partitions"][1]["requested"] == 0
    assert not (output / collector.MANIFEST).exists()


@pytest.mark.parametrize("source,entries,control_labels,target_labels", [
    ("kitti", [{"native_category_id": None, "name": "Car"}, {"native_category_id": None, "name": "DontCare"}],
     ["kitti:DontCare"], ["kitti:Car"]),
    ("visdrone", [{"native_category_id": 0, "name": "ignored regions"}, {"native_category_id": 1, "name": "pedestrian"},
                  {"native_category_id": 11, "name": "others"}],
     ["visdrone:ignored regions", "visdrone:others"], ["visdrone:pedestrian"]),
    ("coco", [{"native_category_id": 0, "name": "DontCare"}, {"native_category_id": 11, "name": "others"}],
     [], ["coco:DontCare", "coco:others"]),
])
def test_control_catalog_is_retained_but_not_generative(source, entries, control_labels, target_labels):
    catalog = make_catalog(source, "1", entries)
    assert len(catalog["classes"]) == len(entries)
    assert [entry["label"] for entry in catalog["classes"] if entry["is_control"]] == control_labels
    assert catalog["target_agent_labels"] == target_labels
    assert [entry["native_category_id"] for entry in catalog["classes"]] == [entry["native_category_id"] for entry in entries]


@pytest.mark.parametrize("mutation", ["missing_target", "duplicate_target", "wrong_control"])
def test_catalog_target_contract_is_independently_verified(fake_sources, tmp_path, mutation):
    config, _ = fake_sources
    output = tmp_path / "raw"
    manifest = collect(config, output, offline=True)
    catalog_path = output / "coco/class_catalog.json"
    catalog = json.loads(catalog_path.read_text())
    if mutation == "missing_target":
        catalog["target_agent_labels"].pop()
    elif mutation == "duplicate_target":
        catalog["target_agent_labels"].append(catalog["target_agent_labels"][0])
    else:
        catalog["classes"][0]["is_control"] = True
        catalog["target_agent_labels"].pop(0)
    collector._write(catalog_path, catalog)
    manifest["files"] = collector._tree(output)
    manifest["content_fingerprint"] = collector._fingerprint(manifest["files"])
    collector._write(output / collector.MANIFEST, manifest)
    assert not verify_collection(output)["passed"]
