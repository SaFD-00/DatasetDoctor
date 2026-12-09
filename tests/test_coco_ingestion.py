"""Official COCO test image-info preserves missing attribution without inventing it."""
import json

import pytest

from annotrepair.collection.adapters.coco import Dataset
from annotrepair.collection.adapters.common import CandidateUnavailable, Context, SourceError


def adapter(tmp_path, *, raw_only, flickr_url=None, license_id=4):
    image = {"id": 527826, "file_name": "000000527826.jpg", "width": 640,
             "height": 480, "license": license_id,
             "coco_url": "http://images.cocodataset.org/test2017/000000527826.jpg"}
    if flickr_url is not None:
        image["flickr_url"] = flickr_url
    licenses = [{"id": 4, "name": "Attribution License",
                 "url": "http://creativecommons.org/licenses/by/2.0/"},
                {"id": 1, "name": "Attribution-NonCommercial-ShareAlike License",
                 "url": "http://creativecommons.org/licenses/by-nc-sa/2.0/"}]
    data = {"images": [image], "licenses": licenses,
            "categories": [{"id": 1, "name": "person"}]}
    if not raw_only:
        data["annotations"] = []
    (tmp_path / "source.json").write_text(json.dumps(data))
    return Dataset(Context(tmp_path, {"annotation": "source.json", "cc_by_only": True,
                                     "require_attribution": True, "raw_only": raw_only}, {}, offline=True))


def test_coco_raw_only_records_source_attribution_unavailability(tmp_path):
    source = adapter(tmp_path, raw_only=True)
    candidate = source.load()[0]
    original = dict(candidate.original_image)
    result = source.prepare_candidate(candidate)
    assert result is candidate
    assert result.author is None
    assert result.source_url == original["coco_url"]
    assert result.original_image == original
    assert result.objects == []
    assert result.annotation_availability == "not_public"
    assert result.build_eligible is False
    assert result.license == {
        "id": 4, "name": "Attribution License",
        "url": "http://creativecommons.org/licenses/by/2.0/",
        "attribution_status": "unavailable_in_source",
        "verification": "dataset_declared_license_only",
        "rights_clearance": "not_established"}


def test_coco_raw_only_retains_cc_by_filter(tmp_path):
    assert adapter(tmp_path, raw_only=True, license_id=1).load() == []


def test_coco_build_eligible_missing_photo_locator_stays_strict(tmp_path):
    source = adapter(tmp_path, raw_only=False)
    with pytest.raises(SourceError, match="No traceable Flickr photo ID"):
        source.prepare_candidate(source.load()[0])


@pytest.mark.parametrize("raw_only", [False, True])
def test_coco_native_flickr_locator_always_uses_strict_enrichment(tmp_path, monkeypatch, raw_only):
    import annotrepair.collection.adapters.coco as coco
    source = adapter(tmp_path, raw_only=raw_only,
                     flickr_url="http://farm3.staticflickr.com/2769/4295573044_example_z.jpg")
    candidate = source.load()[0]
    def reject(adapter, selected):
        assert adapter is source
        assert selected is candidate
        raise SourceError("Photo is outside the selected CC BY license policy")
    monkeypatch.setattr(coco, "enrich", reject)
    with pytest.raises(SourceError, match="outside the selected CC BY"):
        source.prepare_candidate(candidate)


@pytest.mark.parametrize("status", [404, 410, 500])
def test_download_classifies_only_permanent_http_absence(tmp_path, monkeypatch, status):
    import urllib.error
    from annotrepair.collection.adapters import common

    calls = []
    def fail(url, timeout):
        calls.append(url)
        raise urllib.error.HTTPError(url, status, "failure", {}, None)
    monkeypatch.setattr(common, "_open_download", fail)
    monkeypatch.setattr(common.time, "sleep", lambda _: None)
    error = CandidateUnavailable if status in (404, 410) else SourceError
    with pytest.raises(error) as raised:
        common.download("https://example.test/photo", tmp_path / "photo.jpg", candidate_asset=True)
    if status in (404, 410):
        assert raised.value.status == status
        assert raised.value.url == "https://example.test/photo"
        assert len(calls) == 1
    else:
        assert not isinstance(raised.value, CandidateUnavailable)
        assert len(calls) == 2


def test_annotation_asset_404_is_not_a_candidate_rejection(tmp_path, monkeypatch):
    import urllib.error
    from annotrepair.collection.adapters import common
    def fail(url, timeout):
        raise urllib.error.HTTPError(url, 404, "failure", {}, None)
    monkeypatch.setattr(common, "_open_download", fail)
    monkeypatch.setattr(common.time, "sleep", lambda _: None)
    with pytest.raises(SourceError) as raised:
        common.download("https://example.test/annotation", tmp_path / "annotation.json")
    assert not isinstance(raised.value, CandidateUnavailable)


@pytest.mark.parametrize("license_url", ["", "https://creativecommons.org/licenses/by-sa/2.0/"])
def test_flickr_missing_rights_evidence_fails_and_known_disallowed_rights_rejects(tmp_path, monkeypatch, license_url):
    from annotrepair.collection.adapters import flickr
    source = adapter(tmp_path, raw_only=False,
                     flickr_url="http://farm3.staticflickr.com/2769/4295573044_example_z.jpg")
    record = tmp_path / "oembed.json"
    record.write_text(json.dumps({"license_url": license_url}))
    monkeypatch.setattr(flickr, "download", lambda *args, **kwargs: record)
    with pytest.raises(SourceError) as raised:
        source.prepare_candidate(source.load()[0])
    assert isinstance(raised.value, CandidateUnavailable) == bool(license_url)


def test_flickr_explicit_all_rights_reserved_is_disallowed(tmp_path, monkeypatch):
    from annotrepair.collection.adapters import flickr
    source = adapter(tmp_path, raw_only=False,
                     flickr_url="http://farm3.staticflickr.com/2769/4295573044_example_z.jpg")
    record = tmp_path / "oembed.json"
    record.write_text(json.dumps({"license": "All Rights Reserved", "license_id": 0}))
    monkeypatch.setattr(flickr, "download", lambda *args, **kwargs: record)
    with pytest.raises(CandidateUnavailable, match="All Rights Reserved"):
        source.prepare_candidate(source.load()[0])
