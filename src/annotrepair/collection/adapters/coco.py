from .common import CocoAdapter
from .flickr import enrich


class Dataset(CocoAdapter):
    def load(self):
        result = super().load()
        if self.ctx.options.get("cc_by_only"):
            result = [c for c in result if (c.original_image or {}).get("license") == 4]
        return result

    def prepare_candidate(self, c):
        if self.ctx.options.get("cc_by_only"):
            if self.ctx.options.get("raw_only") and not (c.original_image or {}).get("flickr_url"):
                # Official test image-info publishes license IDs but no author/photo locator.
                c.license = {**c.license,
                    "attribution_status": "unavailable_in_source",
                    "verification": "dataset_declared_license_only",
                    "rights_clearance": "not_established"}
            else:
                enrich(self,c)
        return c
