"""Publisher coordinate precision is explicit and does not alter source fields."""
import pytest
import io
from types import SimpleNamespace

from annotrepair.collection.adapters.common import convert_box
from annotrepair.collection.collect import CollectionError, _box
from annotrepair.collection.adapters import network
from annotrepair.collection.adapters.common import SourceError


def test_six_decimal_yolo_edge_rounding_is_bounded():
    values = [0.979043, 0.605820, 0.041915, 0.128968]
    box = convert_box(values, "cxcywh_normalized_6dp", 2048, 1536)
    assert box[0] + box[2] == 2048
    assert values == [0.979043, 0.605820, 0.041915, 0.128968]
    assert not _box(box, 2048, 1536)
    unrounded = convert_box(values, "cxcywh_normalized", 2048, 1536)
    assert unrounded[0] + unrounded[2] > 2048
    assert _box(unrounded, 2048, 1536)
    invalid = convert_box([0.979044, *values[1:]], "cxcywh_normalized_6dp", 2048, 1536)
    assert invalid[0] + invalid[2] > 2048
    assert _box(invalid, 2048, 1536)


@pytest.mark.parametrize("box", [[0, 0, 0, 1], [0, 0, -1, 1], [0, 0, 1, float("nan")]])
def test_malformed_boxes_fail_instead_of_entering_geometry_quarantine(box):
    with pytest.raises(CollectionError):
        _box(box, 2048, 1536)


def test_unspecified_exif_keeps_encoded_axes_for_normalized_labels():
    values = [0.5, 0.5, 0.2, 0.4]
    assert convert_box(values, "cxcywh_normalized_exif_6dp", 100, 80, 0) == convert_box(
        values, "cxcywh_normalized_exif_6dp", 100, 80, 1)


@pytest.mark.parametrize("wrong_range", [False, True])
def test_http_range_retries_short_body_but_rejects_wrong_identity(tmp_path, monkeypatch, wrong_range):
    calls = []

    class Response(io.BytesIO):
        status = 206
        headers = {"Content-Range": "bytes 1-4/5" if wrong_range else "bytes 0-3/4", "ETag": "fixed"}

    def opened(*args, **kwargs):
        calls.append(args)
        return Response(b"x" if len(calls) == 1 else b"data")

    remote = network.HTTPRangeFile.__new__(network.HTTPRangeFile)
    remote.url, remote.cache, remote.size = "https://example.org/source.zip", tmp_path, 4
    remote.info = {"etag": "fixed"}
    remote.ctx = SimpleNamespace(offline=False, settings={"timeout_seconds": 1})
    monkeypatch.setattr(network.urllib.request, "urlopen", opened)
    monkeypatch.setattr(network.time, "sleep", lambda _: None)
    if wrong_range:
        with pytest.raises(SourceError, match="Wrong HTTP range"):
            remote._range(0, 3)
        assert len(calls) == 1
        assert not (tmp_path / "0-3.bin").exists()
    else:
        assert remote._range(0, 3) == b"data"
        assert len(calls) == 2
        assert (tmp_path / "0-3.bin").read_bytes() == b"data"
