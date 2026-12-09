"""Native source rows retain their bytes through coordinate policy construction."""
from copy import deepcopy

import pytest

from annotrepair.collection.adapters.common import Context, annotation_policy, convert_box
from annotrepair.collection.adapters.wgisd import Dataset
from annotrepair.collection.collect import CollectionError, _box


@pytest.mark.parametrize("coordinate_format", ["cxcywh_normalized", "cxcywh_normalized_exif"])
def test_wgisd_native_decimal_boundary_row_has_complete_provenance(tmp_path, coordinate_format):
    native_line = "0 0.979043 0.605820 0.041915 0.128968"
    (tmp_path / "train.txt").write_text("CFR_20180427_141239085\n")
    (tmp_path / "classes.txt").write_text("uva\n")
    labels = tmp_path / "labels"
    labels.mkdir()
    (labels / "CFR_20180427_141239085.txt").write_text(native_line + "\n")
    options = {"annotation": str(tmp_path / "train.txt"), "classes": str(tmp_path / "classes.txt"),
               "labels_dir": str(labels), "split": "train", "yolo_format": coordinate_format}
    adapter = Dataset(Context(tmp_path / "cache", options, {}, offline=True))
    candidate, = adapter.load()
    adapter.prepare_candidate(candidate)
    original = deepcopy(candidate.objects[0])
    policy = annotation_policy("wgisd", options, candidate.objects)
    assert policy["source_bbox_formats"] == [coordinate_format + "_6dp"]
    assert policy["source_bbox_conventions"][coordinate_format + "_6dp"]
    box = convert_box(original.values, original.fmt, 2048, 1536)
    _box(box, 2048, 1536)
    assert box[0] + box[2] == 2048
    assert candidate.objects[0] == original
    assert original.original == {"line": native_line, "fields": native_line.split()}
    assert candidate.original_image["native_annotation_text"] == native_line + "\n"
    assert original.values == [0.979043, 0.605820, 0.041915, 0.128968]
    assert candidate.native_image_id == "CFR_20180427_141239085"


def test_wgisd_boundary_excess_beyond_source_decimal_uncertainty_remains_invalid():
    box = convert_box([0.979044, 0.605820, 0.041915, 0.128968], "cxcywh_normalized_6dp", 2048, 1536)
    assert box[0] + box[2] > 2048
    assert _box(box, 2048, 1536)
