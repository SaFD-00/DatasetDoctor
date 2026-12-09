import json

import pytest
from PIL import Image

from annotrepair.collection.adapters.common import Candidate, Context, SourceError, convert_box
from annotrepair.collection.adapters.taco import Dataset


def adapter(tmp_path):
    return Dataset(Context(tmp_path, {
        "resolve_photo_author": True, "image_license": "CC-BY-4.0",
        "image_license_url": "https://creativecommons.org/licenses/by/4.0/",
        "license_evidence_url": "https://zenodo.org/records/3587843"}, {}, offline=True))


def test_taco_openlittermap_preserves_native_license_and_collective_credit(tmp_path):
    native = {"license": "ODBL (c) OpenLitterMap & Contributors",
              "flickr_url": "https://olm-s3.s3.eu-west-1.amazonaws.com/2018/photo.jpeg"}
    candidate = Candidate("668", "batch_15/000067.jpg", [], original_image=native)
    adapter(tmp_path).prepare_candidate(candidate)
    assert candidate.original_image == native
    assert candidate.author == "OpenLitterMap & Contributors"
    assert candidate.license["name"] == "ODbL"
    assert candidate.license["native_declaration"] == native["license"]
    assert candidate.license["dataset_release_license"]["name"] == "CC-BY-4.0"
    assert candidate.license["attribution_status"] == "source_collective_credit"


def test_taco_flickr_uses_photo_license_separately_from_release(tmp_path):
    attribution = tmp_path / "attribution" / "123.json"
    attribution.parent.mkdir()
    attribution.write_text(json.dumps({"author_name": "Photographer", "web_page": "https://www.flickr.com/photos/user/123/",
        "license": "CC BY 2.0", "license_url": "https://creativecommons.org/licenses/by/2.0/"}))
    candidate = Candidate("1", "image.jpg", [], original_image={"license": "CC",
        "flickr_url": "https://farm66.staticflickr.com/65535/123_abcd_o.png"})
    adapter(tmp_path).prepare_candidate(candidate)
    assert candidate.author == "Photographer"
    assert candidate.license["name"] == "CC BY 2.0"
    assert candidate.license["native_declaration"] == "CC"
    assert candidate.license["dataset_release_license"]["name"] == "CC-BY-4.0"
    assert candidate.license["verification"] == "current_public_oembed"


def test_taco_does_not_invent_credit_for_unknown_nonflickr_source(tmp_path):
    candidate = Candidate("bad", "image.jpg", [], original_image={"license": "CC",
        "flickr_url": "https://example.com/photo.jpg"})
    with pytest.raises(SourceError, match="No traceable Flickr photo ID"):
        adapter(tmp_path).prepare_candidate(candidate)


@pytest.mark.parametrize("orientation,display_size,expected", [
    (3, (12, 10), [7, 5, 4, 3]),
    (6, (10, 12), [2, 5, 3, 4]),
    (8, (10, 12), [7, 1, 3, 4]),
])
def test_taco_publisher_display_boxes_map_to_encoded_pixels(tmp_path, orientation, display_size, expected):
    path = tmp_path / "image.jpg"
    exif = Image.Exif()
    exif[274] = orientation
    Image.new("RGB", (12, 10), "red").save(path, exif=exif)
    original_bytes = path.read_bytes()
    native = {"images": [{"id": 850, "file_name": path.name,
                          "width": display_size[0], "height": display_size[1]}],
              "categories": [{"id": 1, "name": "thing"}],
              "annotations": [{"id": 2, "image_id": 850, "category_id": 1, "bbox": [1, 2, 4, 3]}]}
    annotation = tmp_path / "annotations.json"
    annotation.write_text(json.dumps(native))
    dataset = Dataset(Context(tmp_path / "cache", {"annotation": str(annotation),
        "images_dir": str(tmp_path)}, {}, offline=True))
    candidate, = dataset.load()
    dataset.image(candidate)
    dataset.image(candidate)
    obj, = candidate.objects
    assert candidate.expected_size == (12, 10)
    assert obj.fmt == "xywh_pixels_exif"
    assert obj.values == native["annotations"][0]["bbox"]
    assert convert_box(obj.values, obj.fmt, 12, 10, orientation) == expected
    assert candidate.original_image["width"] == display_size[0]
    assert path.read_bytes() == original_bytes
