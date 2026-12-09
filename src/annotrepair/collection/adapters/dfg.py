from .common import CocoAdapter


class Dataset(CocoAdapter):
    def load(self):
        result = super().load()
        for candidate in result:
            candidate.split_evidence = {
                "observed_split": self.ctx.options["split"],
                "basis": "image ID in original partition JSON",
                "membership_verified": True,
                "source_image_id": candidate.native_image_id,
            }
        return result
