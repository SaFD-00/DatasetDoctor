from PIL import Image

from annotrepair.collection.adapters import create
from annotrepair.collection.adapters.common import Context


def test_deepfruits_publisher_six_field_boxes_preserve_every_field(tmp_path):
    annotation = tmp_path / "test_RGB.txt"
    annotation.write_text("TRAIN_RGB/native.png 2 176 344 288 456 1 1.000 546 358 747 532 1 1.000\n")
    ctx = Context(tmp_path, {"annotation": str(annotation), "images_dir": str(tmp_path),
        "image_creator": "Publisher contributors", "official_url": "https://zenodo.org/records/2682636",
        "image_license": "CC-BY-4.0", "image_license_url": "https://creativecommons.org/licenses/by/4.0/",
        "license_evidence_url": "https://zenodo.org/api/records/2682636"}, {})
    adapter = create("deepfruits", ctx)
    candidate, = adapter.load()
    assert candidate.error is None
    assert [obj.values for obj in candidate.objects] == [[176., 344., 288., 456.], [546., 358., 747., 532.]]
    assert all(obj.original["trailing_fields"] == ["1", "1.000"] for obj in candidate.objects)
    assert all(obj.category_id is None for obj in candidate.objects)
    assert all(obj.original["annotation_record_class_id"] == 1 for obj in candidate.objects)
    assert all(obj.original["annotation_record_confidence"] == 1.0 for obj in candidate.objects)
    assert all(obj.flags["native_class_id"] == 1 for obj in candidate.objects)
    assert [entry["native_category_id"] for entry in adapter.catalog()] == [None]
    assert candidate.native_image_id == "TRAIN_RGB/native.png"
    assert candidate.original_image["annotation_line"] == annotation.read_text().strip()
    assert candidate.author == "Publisher contributors"
    assert candidate.license["name"] == "CC-BY-4.0"
    assert candidate.license["license_basis"] == "https://zenodo.org/api/records/2682636"


def test_deepfruits_malformed_record_does_not_silently_drop_boxes(tmp_path):
    annotation = tmp_path / "train_RGB.txt"
    annotation.write_text("native.png 2 1 2 3 4 1 1.000\n")
    adapter = create("deepfruits", Context(tmp_path, {"annotation": str(annotation), "images_dir": str(tmp_path)}, {}))
    candidate, = adapter.load()
    assert candidate.error is not None


def test_deepfruits_test_list_native_path_resolves_publisher_test_directory(tmp_path):
    annotation = tmp_path / "test_RGB.txt"
    annotation.write_text("TRAIN_RGB/native.png 1 1 2 3 4 1 1.000\n")
    image_path = tmp_path / "deepFruits_dataset/datasets/capsicum/TEST_RGB/native.png"
    image_path.parent.mkdir(parents=True)
    Image.new("RGB", (10, 10)).save(image_path)
    adapter = create("deepfruits", Context(tmp_path,
        {"annotation": str(annotation), "images_dir": str(tmp_path), "split": "test_RGB"}, {}))
    candidate, = adapter.load()
    assert adapter.image(candidate) == image_path
    assert candidate.native_image_id == "TRAIN_RGB/native.png"
    assert candidate.original_image["annotation_image_path"] == candidate.native_image_id
    assert candidate.split_evidence["observed_split"] == "test_RGB"
    assert candidate.split_evidence["membership_verified"] is True


def test_gwhd_native_png_name_with_jpeg_payload_preserves_native_identity(tmp_path):
    annotation = tmp_path / "competition_test.csv"
    annotation.write_text("image_name,BoxesString,domain\nnative.png,1 2 4 5,native-domain\n")
    image_path = tmp_path / "native.png"
    Image.new("RGB", (1024, 1024)).save(image_path, format="JPEG")
    original_bytes = image_path.read_bytes()
    adapter = create("gwhd", Context(tmp_path,
        {"annotation": str(annotation), "images_dir": str(tmp_path), "split": "competition_test",
         "image_creator": "GWHD contributors", "image_license": "CC-BY-4.0"}, {}))
    candidate, = adapter.load()
    assert adapter.image(candidate) == image_path
    assert candidate.original_extension is None
    assert candidate.native_image_id == candidate.file_name == "native.png"
    assert candidate.split_evidence["observed_split"] == "competition_test"
    assert candidate.split_evidence["csv_line"] == 2
    assert candidate.author == "GWHD contributors"
    assert candidate.license["name"] == "CC-BY-4.0"
    assert image_path.read_bytes() == original_bytes
