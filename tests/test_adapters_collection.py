"""Offline source-native ingestion fixtures; no network or GPU required."""
import json
from pathlib import Path
import zipfile

from PIL import Image
import pytest

from annotrepair.collection.adapters import NAMES, create, expand_splits
from annotrepair.collection.adapters.common import Candidate, Context, SourceError
from annotrepair.collection.adapters.open_images import POLICY_REVISION


def put(root, name, content):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content if isinstance(content, str) else json.dumps(content), encoding="utf-8")
    return str(path)


def image(root, name, size=(12, 10)):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, "red").save(path)
    return path


def context(root, **options):
    return Context(root / "cache", options, {}, offline=True)


def coco_doc(native_image_id=7):
    return {"images": [{"id": native_image_id, "file_name": "image.jpg", "width": 12, "height": 10}],
            "annotations": [{"id": "box-native", "image_id": native_image_id, "category_id": 3,
                             "bbox": [1, 2, 4, 3], "iscrowd": 1, "difficult": "0"}],
            "categories": [{"id": 3, "name": "thing", "supercategory": "objects"},
                           {"id": "unused", "name": "unobserved"}]}


def test_factory_supports_all_twelve_without_top_level_adapters_package(tmp_path):
    assert len(NAMES) == 12
    for name in NAMES:
        assert create(name, context(tmp_path)).__class__.__module__ == f"annotrepair.collection.adapters.{name}"


@pytest.mark.parametrize("name", ["coco", "taco", "dfg"])
@pytest.mark.parametrize("native_id", [7, "7", None])
def test_coco_family_preserves_native_types_flags_and_full_catalog(tmp_path, name, native_id):
    annotation = put(tmp_path, "annotation.json", coco_doc(native_id))
    image(tmp_path, "images/image.jpg")
    adapter = create(name, context(tmp_path, annotation=annotation, images_dir=str(tmp_path / "images"), split="train"))
    candidate, = adapter.load()
    assert candidate.native_image_id == native_id
    assert type(candidate.native_image_id) is type(native_id)
    assert candidate.source_id == str(native_id)
    assert candidate.objects[0].source_id == "box-native"
    assert candidate.objects[0].flags["iscrowd"] == 1
    assert candidate.objects[0].flags["difficult"] == "0"
    assert [entry["native_category_id"] for entry in adapter.catalog()] == [3, "unused"]
    assert adapter.image(candidate).read_bytes() == (tmp_path / "images/image.jpg").read_bytes()


def test_candidate_explicit_null_is_distinct_from_default():
    assert Candidate("locator", "image.jpg", []).native_image_id == "locator"
    assert Candidate("locator", "image.jpg", [], native_image_id=None).native_image_id is None


def test_coco_hidden_ground_truth_preserves_catalog_without_inventing_annotations(tmp_path):
    catalog = put(tmp_path, "catalog.json", coco_doc())
    annotation = put(tmp_path, "test.json", {"images": coco_doc()["images"]})
    adapter = create("coco", context(tmp_path, annotation=annotation, catalog_annotation=catalog,
                                    raw_only=True, split="test2017"))
    candidate, = adapter.load()
    assert candidate.objects == []
    assert candidate.annotation_availability == "not_public" and not candidate.build_eligible
    assert len(adapter.catalog()) == 2


def test_kitti_and_visdrone_preserve_ignore_and_native_flags(tmp_path):
    put(tmp_path, "kitti/training/label_2/000001.txt", "DontCare 0.25 2 -1 1 2 8 9 0 0 0 0 0 0 0\n")
    image(tmp_path, "kitti/training/image_2/000001.png")
    adapter = create("kitti", context(tmp_path, annotation=str(tmp_path / "kitti"), images_dir=str(tmp_path / "kitti"), split="training"))
    candidate, = adapter.load()
    assert candidate.objects[0].flags == {"ignore": True, "truncated": 0.25, "occluded": 2}
    assert candidate.objects[0].category_id is None and len(adapter.catalog()) == 9
    assert adapter.image(candidate).exists()
    put(tmp_path, "visdrone/annotations/000001.txt", "1,2,4,3,0,0,2,1\n")
    image(tmp_path, "visdrone/images/000001.jpg")
    adapter = create("visdrone", context(tmp_path, annotation=str(tmp_path / "visdrone"), split="train"))
    candidate, = adapter.load()
    assert candidate.objects[0].category_id == 0
    assert candidate.objects[0].flags == {"ignore": True, "truncated": 2, "occluded": 1}
    assert len(adapter.catalog()) == 12 and adapter.image(candidate).exists()


@pytest.mark.parametrize("name,split,path", [("kitti", "testing", "testing/image_2/000001.png"),
                                             ("rdd", "test", "Czech/test/images/Czech_000001.jpg"),
                                             ("visdrone", "test-challenge", "images/000001.jpg")])
def test_hidden_native_image_partitions_are_raw_only(tmp_path, name, split, path):
    image(tmp_path, path)
    adapter = create(name, context(tmp_path, images_dir=str(tmp_path), split=split, raw_only=True))
    candidate, = adapter.load()
    assert candidate.annotation_availability == "not_public" and not candidate.build_eligible
    assert candidate.objects == [] and candidate.split_evidence["observed_split"] == split
    assert adapter.catalog()
    assert adapter.image(candidate).exists()


def test_deepfruits_and_gwhd_keep_native_null_category_ids(tmp_path):
    annotation = put(tmp_path, "test_RGB.txt", "001.png 1 1.5 2.5 6.5 7.5\n")
    image(tmp_path, "deepFruits_dataset/datasets/capsicum/001.png")
    adapter = create("deepfruits", context(tmp_path, annotation=annotation, images_dir=str(tmp_path), split="test_RGB"))
    candidate, = adapter.load()
    assert candidate.objects[0].values == [1.5, 2.5, 6.5, 7.5]
    assert candidate.objects[0].fmt == "xyxy_matlab_intrinsic"
    assert adapter.catalog()[0]["native_category_id"] is None
    assert adapter.image(candidate).exists()
    annotation = put(tmp_path, "competition_val.csv", "image_name,BoxesString,domain\nhead,[1 2 4 5],native-domain\n")
    image(tmp_path, "head.png", (1024, 1024))
    adapter = create("gwhd", context(tmp_path, annotation=annotation, images_dir=str(tmp_path), split="competition_val"))
    candidate, = adapter.load()
    assert candidate.objects[0].original["domain"] == "native-domain"
    assert candidate.objects[0].category_id is None
    assert adapter.catalog()[0]["name"] == "wheat_head"


def test_pet_test_membership_missing_xml_and_full_breed_catalog(tmp_path):
    annotation = tmp_path / "pet"
    put(annotation, "annotations/trainval.txt", "Breed_A_1 1 1 1\n")
    put(annotation, "annotations/test.txt", "Breed_B_2 2 2 1\nBreed_B_3 2 2 1\n")
    put(annotation, "annotations/xmls/Breed_B_2.xml", '<annotation><size><width>12</width><height>10</height></size><object><name>dog</name><difficult>1</difficult><bndbox><xmin>1</xmin><ymin>2</ymin><xmax>7</xmax><ymax>8</ymax></bndbox></object></annotation>')
    for sid in ("Breed_B_2", "Breed_B_3"):
        image(tmp_path, f"images/{sid}.jpg")
    adapter = create("pet", context(tmp_path, annotation=str(annotation), images_dir=str(tmp_path), split="test"))
    candidates = adapter.load()
    assert [c.source_id for c in candidates] == ["Breed_B_2", "Breed_B_3"]
    assert candidates[0].objects[0].flags["difficult"] == "1"
    assert candidates[1].objects == [] and not candidates[1].build_eligible
    assert candidates[1].annotation_availability == "not_public"
    assert [c["native_category_id"] for c in adapter.catalog()] == [1, 2]
    assert all(c.split_evidence["observed_split"] == "test" for c in candidates)


def test_wgisd_and_fruits_full_yolo_catalog_and_lazy_native_labels(tmp_path):
    classes = put(tmp_path, "classes.txt", "uva\nunobserved\n")
    labels = tmp_path / "labels"
    put(labels, "001.txt", "0 0.5 0.5 0.4 0.6\n")
    split = put(tmp_path, "test.txt", "001\n")
    image(tmp_path, "data/001.jpg")
    adapter = create("wgisd", context(tmp_path, annotation=split, classes=classes, images_dir=str(tmp_path),
                                     labels_dir=str(labels), split="test"))
    candidate, = adapter.load()
    adapter.prepare_candidate(candidate)
    assert candidate.objects[0].category_id == 0 and candidate.objects[0].label == "uva"
    assert len(adapter.catalog()) == 2
    assert candidate.split_evidence["observed_split"] == "test"
    inventory = put(tmp_path, "inventory.json", [{"path": "fruitsData/images/001.jpg"}, {"path": "fruitsData/labels/001.txt"}])
    adapter = create("fruits", context(tmp_path, annotation=inventory, classes=classes, labels_dir=str(labels),
                                      split="unsplit", yolo_format="cxcywh_normalized_exif"))
    candidate, = adapter.load()
    adapter.prepare_candidate(candidate)
    assert candidate.objects[0].fmt == "cxcywh_normalized_exif"
    assert candidate.split_evidence["observed_split"] == "unsplit"
    assert len(adapter.catalog()) == 2


def test_rdd_train_xml_native_codes_and_flags(tmp_path):
    member = "Czech/train/annotations/xmls/Czech_000001.xml"
    put(tmp_path, member, '<annotation><size><width>12</width><height>10</height></size><object><name>D20</name><difficult>1</difficult><truncated>0</truncated><bndbox><xmin>1</xmin><ymin>2</ymin><xmax>7</xmax><ymax>8</ymax></bndbox></object></annotation>')
    image(tmp_path, "Czech/train/images/Czech_000001.jpg")
    adapter = create("rdd", context(tmp_path, annotation=str(tmp_path), images_dir=str(tmp_path), split="train"))
    candidate, = adapter.load()
    adapter.prepare_candidate(candidate)
    assert candidate.objects[0].category_id == "D20"
    assert candidate.objects[0].flags["difficult"] == "1"
    assert len(adapter.catalog()) == 4 and adapter.image(candidate).exists()


def oi_context(tmp_path, split="test"):
    annotation = put(tmp_path, "boxes.csv", "ImageID,LabelName,XMin,XMax,YMin,YMax,IsGroupOf,IsOccluded\nabc,/m/child,0.1,0.6,0.2,0.8,1,0\n")
    classes = put(tmp_path, "classes.csv", "/m/parent,Parent\n/m/child,Child\n/m/unused,Unused\n")
    info = put(tmp_path, "info.csv", "ImageID,Author,License,Rotation\nabc,Native author,https://creativecommons.org/licenses/by/2.0/,0\n")
    verified = put(tmp_path, "verified.csv", "ImageID,Source,LabelName,Confidence\nabc,verification,/m/child,1\nabc,verification,/m/parent,1\nabc,verification,/m/unused,0\n")
    hierarchy = put(tmp_path, "hierarchy.json", {"LabelName": "/m/root", "Subcategory": [{"LabelName": "/m/parent", "Subcategory": [{"LabelName": "/m/child"}]}]})
    return context(tmp_path, annotation=annotation, classes=classes, image_info=info, verified_labels=verified,
                   hierarchy=hierarchy, coverage_policy_revision=POLICY_REVISION, split=split)


@pytest.mark.parametrize("split", ["train", "validation", "test"])
def test_open_images_native_split_full_vocabulary_verified_coverage_and_hierarchy(tmp_path, split):
    adapter = create("open_images", oi_context(tmp_path, split))
    candidate, = adapter.load()
    assert candidate.image_url.endswith(f"/{split}/abc.jpg")
    assert len(adapter.catalog()) == 3
    assert candidate.objects[0].flags["IsGroupOf"] == "1"
    assert candidate.coverage["positive_labels"] == ["/m/child", "/m/parent"]
    assert candidate.coverage["negative_labels"] == ["/m/unused"]
    assert candidate.coverage["hierarchy"]["/m/child"] == ["/m/parent"]
    assert "/m/root" not in candidate.coverage["hierarchy"]
    assert candidate.original_image["native_hierarchy"]["LabelName"] == "/m/root"


@pytest.mark.parametrize("rotation", ["0", "90.0", "180.0", "270.0", "nan", ""])
def test_open_images_official_pixels_and_boxes_preserve_sensor_orientation(tmp_path, rotation):
    ctx = oi_context(tmp_path)
    Path(ctx.options["image_info"]).write_text(
        "ImageID,Author,License,Rotation\nabc,Native author,https://creativecommons.org/licenses/by/2.0/," + rotation + "\n")
    candidate, = create("open_images", ctx).load()
    assert candidate.error is None
    assert candidate.original_image["Rotation"] == rotation
    assert candidate.objects[0].values == ["0.1", "0.2", "0.6", "0.8"]
    assert candidate.objects[0].fmt == "xyxy_normalized"


def test_open_images_unverified_local_orientation_fails_closed(tmp_path):
    ctx = oi_context(tmp_path)
    Path(ctx.options["image_info"]).write_text("ImageID,Author,License,Rotation\nabc,author,license,180.0\n")
    ctx.options["images_dir"] = str(tmp_path)
    candidate, = create("open_images", ctx).load()
    assert "Cannot verify local image orientation" in candidate.error


def test_open_images_unknown_rotation_fails_closed(tmp_path):
    ctx = oi_context(tmp_path)
    Path(ctx.options["image_info"]).write_text("ImageID,Author,License,Rotation\nabc,author,license,45\n")
    candidate, = create("open_images", ctx).load()
    assert "Unsupported native Rotation" in candidate.error


@pytest.mark.parametrize("key", ["verified_labels", "hierarchy", "coverage_policy_revision"])
def test_open_images_missing_auxiliary_or_unknown_policy_fails_closed(tmp_path, key):
    ctx = oi_context(tmp_path)
    ctx.options.pop(key)
    with pytest.raises(SourceError):
        create("open_images", ctx).load()


def test_archive_split_discovery_uses_real_members_only_and_excludes_augmentation(tmp_path):
    for source, members in [("dfg", ["native/train.json", "native/test.json", "augmented/train.json"]),
                            ("gwhd", ["competition_train.csv", "competition_val.csv", "competition_test.csv"])]:
        archive = tmp_path / f"{source}.zip"
        with zipfile.ZipFile(archive, "w") as handle:
            for member in members:
                handle.writestr(member, "{}")
        options = {"annotation": str(archive), "splits": "all"}
        result = expand_splits(source, options, context(tmp_path / source, **options))
        assert [entry["annotation_member"] for entry in result] == [member for member in sorted(members) if not member.startswith("augmented/")]
        assert ("val" not in [entry["split"] for entry in result]) if source == "dfg" else len(result) == 3


def test_split_assets_are_independent_and_unavailable_is_explicit(tmp_path):
    options = {"annotation": {"path": "archives/VisDrone2019-DET-val.zip"}, "splits": "all"}
    parts = expand_splits("visdrone", options)
    assert [p["split"] for p in parts] == ["train", "val", "test-dev", "test-challenge"]
    assert all("availability" not in part for part in parts)
    assert "1a2oHjcEcwXP8oUF95qiwrqzACb2YlUhn" in parts[0]["annotation"]["url"]
    assert parts[0]["annotation"]["path"] != parts[1]["annotation"]["path"]
    assert "drive.google.com/file/d/" in parts[2]["publisher_archive_url"]
    assert parts[-1]["raw_only"]
    options["split_assets"] = {"train": {"availability": "unavailable", "availability_reason": "Publisher access blocked"}}
    assert expand_splits("visdrone", options)[0]["availability"] == "unavailable"
    options["split_assets"] = {"train": {"annotation": "local-train.zip"}}
    assert "availability" not in expand_splits("visdrone", options)[0]
    coco = expand_splits("coco", {"annotation": {"path": "annotations.zip"}})
    assert [p["split"] for p in coco] == ["train2017", "val2017", "test2017"]
    assert coco[2]["raw_only"] and coco[2]["catalog_annotation"]["path"] == "annotations.zip"
    assert expand_splits("taco", {})[0]["split"] == "unsplit"
    assert expand_splits("fruits", {})[0]["split"] == "unsplit"
    oi = expand_splits("open_images", {})
    assert "/v6/oidv6-train" in oi[0]["annotation"]["url"]
    assert "/2018_04/train/" in oi[0]["image_info"]["url"]
    assert len({p["verified_labels"]["path"] for p in oi}) == 3


def test_open_images_nonboxable_verified_rows_are_preserved_and_explicitly_scoped(tmp_path):
    ctx = oi_context(tmp_path)
    path = Path(ctx.options["verified_labels"])
    with path.open("a", encoding="utf-8") as handle:
        handle.write("abc,verification,/m/nonboxable,1\n")
    candidate, = create("open_images", ctx).load()
    assert "/m/nonboxable" not in candidate.coverage["positive_labels"]
    assert candidate.original_image["human_verified_labels"][-1]["LabelName"] == "/m/nonboxable"
    assert candidate.original_image["coverage_scope"]["excluded_nonboxable_native_labels"] == ["/m/nonboxable"]


def test_archive_store_caches_are_namespaced_by_asset_not_context_role(tmp_path):
    archives = []
    for partition in ("train", "test"):
        archive = tmp_path / f"{partition}.zip"
        with zipfile.ZipFile(archive, "w") as handle:
            handle.writestr("same-name.txt", partition)
        archives.append(archive)
    stores = [context(tmp_path, annotation=str(archive)).store("annotation") for archive in archives]
    assert stores[0].cache != stores[1].cache
    assert [store.fetch("same-name.txt").read_text() for store in stores] == ["train", "test"]


def test_remote_archive_role_cache_namespaces_do_not_collide(tmp_path, monkeypatch):
    from annotrepair.collection.adapters import network
    observed = []

    class FakeRemoteZip:
        def __init__(self, spec, path, cache, ctx):
            self.path, self.cache = path, cache
            observed.append(cache)

    monkeypatch.setattr(network, "RemoteZipStore", FakeRemoteZip)
    for partition in ("trainval", "test-info"):
        ctx = context(tmp_path, version="2017", annotation={"path": f"{partition}.zip", "url": f"https://example.invalid/{partition}.zip", "remote_zip": True})
        ctx.store("annotation")
    assert observed[0] != observed[1]


def test_remote_image_cache_isolated_for_native_id_shared_across_splits(tmp_path, monkeypatch):
    from annotrepair.collection.adapters import common
    observed = []

    def fake_download(url, path, **kwargs):
        observed.append(path)
        return path

    monkeypatch.setattr(common, "download", fake_download)
    for partition in ("train", "test"):
        adapter = create("kitti", context(tmp_path, version="v1", split=partition, subset="subset"))
        adapter.image(Candidate("001", "001.jpg", [], image_url=f"https://example.invalid/{partition}/001.jpg"))
    assert observed[0] != observed[1]


def test_fruits_images_without_native_labels_are_collected_as_raw_only(tmp_path):
    classes = put(tmp_path, "classes.txt", "apple\n")
    inventory = put(tmp_path, "inventory.json", [{"path": "fruitsData/images/no-label.jpg"}])
    adapter = create("fruits", context(tmp_path, annotation=inventory, classes=classes, split="unsplit"))
    candidate, = adapter.load()
    adapter.prepare_candidate(candidate)
    assert not candidate.build_eligible and candidate.annotation_availability == "not_public"
    assert candidate.objects == []


def test_dfg_full_catalog_is_independent_of_split_observations(tmp_path):
    archive = tmp_path / "dfg.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        for partition, category in (("train", {"id": 1, "name": "train-only"}), ("test", {"id": "2", "name": "test-only"})):
            doc = {"images": [], "annotations": [], "categories": [category]}
            handle.writestr(f"{partition}.json", json.dumps(doc))
    options = {"annotation": str(archive), "version": "1.02"}
    parts = expand_splits("dfg", options, context(tmp_path, **options))
    catalogs = []
    for part in parts:
        adapter = create("dfg", context(tmp_path, **part))
        assert adapter.load() == []
        catalogs.append(adapter.catalog())
    assert catalogs[0] == catalogs[1]
    assert {entry["name"] for entry in catalogs[0]} == {"train-only", "test-only"}


def test_drive_publisher_confirmation_downloads_binary_archive(tmp_path, monkeypatch):
    import io
    from annotrepair.collection.adapters import common
    requests = []

    class Response(io.BytesIO):
        status = 200
        def __init__(self, value, content_type):
            super().__init__(value)
            self.headers = {"Content-Type": content_type, "Content-Length": str(len(value))}

    html = b'<form id="download-form" action="https://drive.usercontent.google.com/download" method="get"><input type="hidden" name="id" value="native-id"><input type="hidden" name="confirm" value="t"><input type="hidden" name="uuid" value="publisher-token"></form>'
    def open_request(request, **kwargs):
        requests.append(request.full_url)
        return Response(html, "text/html") if len(requests) == 1 else Response(b"PK-native-source", "application/zip")

    monkeypatch.setattr(common.urllib.request, "urlopen", open_request)
    target = tmp_path / "source.zip"
    assert common.download("https://drive.usercontent.google.com/uc?id=native-id&export=download", target).read_bytes() == b"PK-native-source"
    assert "confirm=t" in requests[1] and "uuid=publisher-token" in requests[1]


def test_drive_confirmation_missing_archive_fails_without_publishing_html(tmp_path, monkeypatch):
    import io
    from annotrepair.collection.adapters import common

    class Response(io.BytesIO):
        status = 200
        headers = {"Content-Type": "text/html"}

    monkeypatch.setattr(common.urllib.request, "urlopen", lambda *args, **kwargs: Response(b"publisher quota exceeded"))
    target = tmp_path / "source.zip"
    with pytest.raises(SourceError, match="no publisher download confirmation"):
        common.download("https://drive.usercontent.google.com/uc?id=native-id", target)
    assert not target.exists()


def test_stream_tar_prefetch_keeps_exact_coordinator_selection(tmp_path, monkeypatch):
    import io
    import tarfile
    from annotrepair.collection.adapters import network
    payload = io.BytesIO()
    with tarfile.open(fileobj=payload, mode="w") as archive:
        for sid in ("first", "selected", "last"):
            data = sid.encode()
            member = tarfile.TarInfo(f"JPEGImages/{sid}.jpg")
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))

    class Response(io.BytesIO):
        status = 200

    monkeypatch.setattr(network.urllib.request, "urlopen", lambda *args, **kwargs: Response(payload.getvalue()))
    ctx = Context(tmp_path / "context", {}, {}, offline=False)
    store = network.StreamTarStore({"url": "https://example.invalid/images.tar"}, tmp_path / "source.tar", tmp_path / "cache", ctx)
    store.prefetch(["selected.jpg"])
    assert set(store.resolved) == {"selected.jpg"}
    assert store.fetch("selected.jpg").read_bytes() == b"selected"
    with pytest.raises(SourceError, match="absent"):
        store.prefetch(["missing.jpg"])
