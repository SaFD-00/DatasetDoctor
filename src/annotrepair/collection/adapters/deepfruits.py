from .common import Adapter, Candidate, Object, SourceError


class Dataset(Adapter):
    def load(self):
        self._catalog = [{"native_category_id": None, "name": "capsicum", "category_definition":
                          {"name": "capsicum", "scope": "capsicum subset",
                           "native_id_policy": "No universal category ID across coordinate-only and labelled native records; record class IDs preserved separately"}}]
        self.annotation_path = self.ctx.annotation()
        self.store = self.ctx.images()
        prefix = "deepFruits_dataset/datasets/capsicum/"
        result = []
        for line, row in enumerate(self.annotation_path.read_text(encoding="utf-8-sig").splitlines(), 1):
            parts = row.split()
            if not parts:
                continue
            objects, error = [], None
            try:
                count = int(parts[1])
                if count < 0 or len(parts) not in (2 + count * 4, 2 + count * 6):
                    raise ValueError("객체 수와 TXT 필드 수 불일치")
                stride = (len(parts) - 2) // count if count else 4
                for index in range(count):
                    fields = parts[2 + stride * index:2 + stride * (index + 1)]
                    category_id = int(fields[4]) if stride == 6 else None
                    if category_id not in (None, 1):
                        raise ValueError(f"capsicum subset의 native class ID가 아님: {category_id}")
                    objects.append(Object("capsicum", None, [float(v) for v in fields[:4]], "xyxy_matlab_intrinsic",
                        {"fields": fields, "trailing_fields": fields[4:], "subset": "capsicum", "line": row,
                         "annotation_record_class_id": category_id,
                         "annotation_record_confidence": float(fields[5]) if stride == 6 else None}, None,
                        f"csv_line:{line}:box:{index}",
                        {"ignore": False, "native_class_id": category_id, "native_class_id_available": stride == 6},
                        {"name": "capsicum", "scope": "capsicum subset"}))
            except (ValueError, IndexError) as exc:
                error = f"DeepFruits line {line}: {exc}"
            image_path = parts[0]
            if self.ctx.options.get("split") == "test_RGB" and image_path.startswith("TRAIN_RGB/"):
                # The publisher's test list retains TRAIN_RGB, while those
                # exact images are stored in the archive's TEST_RGB directory.
                image_path = "TEST_RGB/" + image_path.removeprefix("TRAIN_RGB/")
            name = prefix + image_path
            result.append(Candidate(parts[0], name, objects,
                {"annotation_line": row, "subset": "capsicum", "annotation_image_path": parts[0],
                 "resolved_image_member": name}, error=error,
                author=self.ctx.options.get("image_creator"), source_url=self.ctx.options.get("official_url"),
                license={"name": self.ctx.options.get("image_license"),
                    "url": self.ctx.options.get("image_license_url"),
                    "license_basis": self.ctx.options.get("license_evidence_url")},
                split_evidence={"observed_split": self.ctx.options.get("split"),
                    "basis": "native_annotation_list", "membership_verified": True,
                    "annotation_member": self.ctx.options.get("annotation_member"), "line": line}))
        return result
