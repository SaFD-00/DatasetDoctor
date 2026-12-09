"""Public Flickr oEmbed attribution. No account or API key is used."""
import json
import re
from urllib.parse import quote
from .common import CandidateUnavailable, download, SourceError


def enrich(adapter, candidate, *, require_cc_by=True):
    url = (candidate.original_image or {}).get("flickr_url") or candidate.source_url or ""
    patterns = [r"/(\d+)_[^/]+\.(?:jpe?g|png)(?:\?|$)", r"/photos/[^/]+/(\d+)", r"[?&]id=(\d+)"]
    match = next((m for p in patterns if (m := re.search(p, url, re.I))), None)
    if not match:
        raise SourceError("No traceable Flickr photo ID")
    photo_id = match.group(1)
    endpoint = "https://www.flickr.com/services/oembed/?format=json&url=" + quote("https://www.flickr.com/photos/any/"+photo_id, safe="")
    ctx = adapter.ctx
    path = download(endpoint, ctx.root / "attribution" / (photo_id+".json"), offline=ctx.offline,
                    timeout=ctx.settings.get("timeout_seconds",60), max_gb=1, candidate_asset=True)
    record = json.loads(path.read_text(encoding="utf-8"))
    license_url = str(record.get("license_url", "")).replace("http://", "https://")
    if require_cc_by and record.get("license") == "All Rights Reserved" and record.get("license_id") in (0, "0"):
        raise CandidateUnavailable("current_license_outside_cc_by_policy", endpoint, "All Rights Reserved (Flickr license_id=0)")
    if require_cc_by and not license_url:
        raise SourceError(f"Photo license missing from Flickr oEmbed: {endpoint}")
    if require_cc_by and license_url not in ("https://creativecommons.org/licenses/by/2.0/", "https://creativecommons.org/licenses/by/4.0/"):
        raise CandidateUnavailable("current_license_outside_cc_by_policy", endpoint, license_url)
    if not record.get("author_name") or not record.get("web_page"):
        raise SourceError("Photo author/source page missing")
    candidate.author, candidate.source_url = record["author_name"], record["web_page"]
    if require_cc_by:
        candidate.license = {"name": record.get("license"), "url": license_url}
    candidate.license.update({"title":record.get("title"), "author_url":record.get("author_url"),
        "flickr_photo_id":photo_id,
        "flickr_record":record, "flickr_record_sha256":ctx.fingerprint(path)["sha256"],
        "verification": "current_public_oembed" if require_cc_by else "author_from_oembed_dataset_license_from_official_zenodo"})
