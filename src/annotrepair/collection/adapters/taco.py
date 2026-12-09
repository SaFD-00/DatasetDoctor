from urllib.parse import urlparse

from PIL import Image

from .common import CocoAdapter, SourceError
from .flickr import enrich


class Dataset(CocoAdapter):
    def image(self, c):
        path = super().image(c)
        with Image.open(path) as image:
            width, height = image.size
            orientation = image.getexif().get(274, 1)
        # TACO's publisher loader rotates EXIF 3/6/8 before using the labels.
        if orientation in (3, 6, 8):
            display_size = (height, width) if orientation in (6, 8) else (width, height)
            native_size = (c.original_image["width"], c.original_image["height"])
            if native_size != display_size:
                raise SourceError(f"TACO image {c.source_id}: native dimensions={native_size}, "
                    f"EXIF-oriented dimensions={display_size}, orientation={orientation}")
            c.expected_size = (width, height)
            for obj in c.objects:
                obj.fmt = "xywh_pixels_exif"
        return path

    def prepare_candidate(self, c):
        if self.ctx.options.get("resolve_photo_author"):
            native_license = (c.original_image or {}).get("license")
            url = (c.original_image or {}).get("flickr_url") or ""
            if (urlparse(url).hostname == "olm-s3.s3.eu-west-1.amazonaws.com"
                    and native_license == "ODBL (c) OpenLitterMap & Contributors"):
                c.author = "OpenLitterMap & Contributors"
                c.source_url = "https://openlittermap.com/"
                c.license = {"name": "ODbL", "url": "https://opendatacommons.org/licenses/odbl/",
                    "license_basis": self.ctx.options["license_evidence_url"],
                    "verification": "publisher_native_image_record",
                    "attribution_status": "source_collective_credit"}
            else:
                enrich(self, c, require_cc_by=False)
                photo = c.license["flickr_record"]
                if not photo.get("license") or not photo.get("license_url"):
                    raise SourceError(f"TACO image {c.source_id}: Flickr photo license missing")
                c.license.update(name=photo["license"], url=photo["license_url"],
                    verification="current_public_oembed")
            c.license["native_declaration"] = native_license
            c.license["dataset_release_license"] = {
                "name": self.ctx.options.get("image_license"),
                "url": self.ctx.options.get("image_license_url"),
                "license_basis": self.ctx.options["license_evidence_url"]}
        return c
