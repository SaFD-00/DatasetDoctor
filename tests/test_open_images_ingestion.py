import json

import pytest

from annotrepair.collection.adapters import create
from annotrepair.collection.adapters.common import Context
from annotrepair.collection.adapters.open_images import POLICY_REVISION


@pytest.mark.parametrize("header", ["LabelName,DisplayName\n", ""])
def test_open_images_class_catalog_accepts_official_header_and_preserves_all_classes(tmp_path, header):
    files = {
        "annotation": "ImageID,LabelName,XMin,XMax,YMin,YMax\nabc,/m/one,0.1,0.6,0.2,0.8\n",
        "classes": header + "/m/one,One\n/m/two,Two\n",
        "image_info": "ImageID,License,Rotation\nabc,https://creativecommons.org/licenses/by/2.0/,0\n",
        "verified_labels": "ImageID,Source,LabelName,Confidence\nabc,verification,/m/one,1\n",
        "hierarchy": json.dumps({"LabelName": "/m/root", "Subcategory": [{"LabelName": "/m/one"}]}),
    }
    options = {"split": "train", "coverage_policy_revision": POLICY_REVISION}
    for name, contents in files.items():
        path = tmp_path / name
        path.write_text(contents, encoding="utf-8")
        options[name] = str(path)
    adapter = create("open_images", Context(tmp_path / "cache", options, {}, offline=True))
    candidate, = adapter.load()
    assert [(entry["native_category_id"], entry["name"]) for entry in adapter.catalog()] == [
        ("/m/one", "One"), ("/m/two", "Two")
    ]
    assert candidate.objects[0].category_id == "/m/one"
