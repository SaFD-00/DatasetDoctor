import csv
import json
from .common import Adapter, Candidate, Object, SourceError
from .flickr import enrich

POLICY_REVISION = "open-images-v7-human-verified-boxable-v1"


class Dataset(Adapter):
    def load(self):
        self.annotation_path = self.ctx.get("annotation")
        classes_path = self.ctx.get("classes")
        info_path = self.ctx.get("image_info")
        labels_path = self.ctx.get("verified_labels")
        hierarchy_path = self.ctx.get("hierarchy")
        revision = self.ctx.options.get("coverage_policy_revision")
        if revision != POLICY_REVISION:
            raise SourceError(f"Open Images coverage policy revision unsupported: {revision!r}; required={POLICY_REVISION}")
        split = self.ctx.options.get("split")
        if split not in ("train", "validation", "test"):
            raise SourceError(f"Open Images invalid native split: {split!r}")
        with classes_path.open(encoding="utf-8-sig", newline="") as f:
            classes = {}
            for line, row in enumerate(csv.reader(f), 1):
                if line == 1 and row == ["LabelName", "DisplayName"]:
                    continue
                if len(row) != 2 or not all(row) or row[0] in classes:
                    raise SourceError(f"Invalid/duplicate Open Images class definition: {row}")
                classes[row[0]] = row[1]
        self._catalog = [{"native_category_id": mid, "name": name, "category_definition": {"id": mid, "name": name}}
                         for mid, name in classes.items()]
        with info_path.open(encoding="utf-8-sig", newline="") as f:
            infos = {row["ImageID"]: row for row in csv.DictReader(f)}
        grouped = {}
        with self.annotation_path.open(encoding="utf-8-sig", newline="") as f:
            for line, row in enumerate(csv.DictReader(f), 2):
                grouped.setdefault(row["ImageID"], []).append((line, row))
        verified = {}
        with labels_path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not {"ImageID", "LabelName", "Confidence"}.issubset(reader.fieldnames or []):
                raise SourceError("Open Images human-verified labels require ImageID,LabelName,Confidence")
            for line, row in enumerate(reader, 2):
                image_id = row["ImageID"]
                if image_id not in grouped:
                    continue
                if not row["LabelName"]:
                    raise SourceError(f"Open Images empty verified label: line={line}, {row}")
                if row["Confidence"] not in ("0", "1", "0.0", "1.0"):
                    raise SourceError(f"Open Images invalid verified label confidence: line={line}, {row}")
                verified.setdefault(image_id, []).append(row)
        hierarchy = json.loads(hierarchy_path.read_text(encoding="utf-8-sig"))
        parents = {}

        def walk(node, ancestors=()):
            if not isinstance(node, dict) or not isinstance(node.get("LabelName"), str):
                raise SourceError("Malformed Open Images source hierarchy")
            mid = node["LabelName"]
            if mid in ancestors:
                raise SourceError(f"Cyclic Open Images hierarchy: {mid}")
            if mid in classes:
                parents.setdefault(mid, set()).update(parent for parent in ancestors if parent in classes)
            for child in node.get("Subcategory", []):
                walk(child, (*ancestors, mid))
        walk(hierarchy)
        parent_map = {mid: sorted(values) for mid, values in sorted(parents.items())}
        self.store = self.ctx.images()
        result = []
        for image_id, rows in grouped.items():
            info = infos.get(image_id, {})
            if self.ctx.options.get("cc_by_only") and info.get("License", "").replace("http://", "https://") != "https://creativecommons.org/licenses/by/2.0/":
                continue
            objects, error = [], None
            if image_id not in infos:
                error = f"ImageID absent in source image_info: {image_id}"
            label_rows = verified.get(image_id)
            if label_rows is None:
                raise SourceError(f"Open Images image has no human-verified coverage rows: {image_id}")
            positive = sorted({row["LabelName"] for row in label_rows if row["LabelName"] in classes and float(row["Confidence"]) == 1})
            negative = sorted({row["LabelName"] for row in label_rows if row["LabelName"] in classes and float(row["Confidence"]) == 0})
            if set(positive) & set(negative):
                raise SourceError(f"Open Images contradictory verified labels: {image_id}")
            rotation = info.get("Rotation", "")
            # CVDF pixels and boxes share the unrotated sensor orientation.
            # Rotation is optional metadata for recovering Flickr's intended orientation.
            normalized_rotation = str(rotation).strip().lower() if rotation is not None else ""
            if normalized_rotation not in ("", "nan", "0", "0.0", "90", "90.0", "180", "180.0", "270", "270.0"):
                error = f"Unsupported native Rotation={rotation}; image={image_id}"
            elif self.store and normalized_rotation not in ("0", "0.0"):
                error = f"Cannot verify local image orientation for native Rotation={rotation}; image={image_id}"
            for line, row in rows:
                mid = row["LabelName"]
                if mid not in classes:
                    error = f"Missing source class definition: {mid}"
                    continue
                flags = {k: row[k] for k in ("IsOccluded", "IsTruncated", "IsGroupOf", "IsDepiction", "IsInside") if k in row}
                flags["ignore"] = False
                objects.append(Object(classes[mid], mid,
                    [row["XMin"], row["YMin"], row["XMax"], row["YMax"]],
                    "xyxy_normalized", row, None, f"csv_line:{line}", flags,
                    {"id": mid, "name": classes[mid]}))
            original = {**info, "human_verified_labels": label_rows, "native_hierarchy": hierarchy,
                        "coverage_scope": {"target": "boxable_class_catalog",
                            "excluded_nonboxable_native_labels": sorted({row["LabelName"] for row in label_rows if row["LabelName"] not in classes}),
                            "policy": "Preserve every raw verified row; normalize target coverage only for boxable source classes."}}
            result.append(Candidate(image_id, image_id + ".jpg", objects, original,
                image_url=f"https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg",
                source_url=info.get("OriginalLandingURL") or info.get("OriginalURL"),
                author=info.get("Author"), license={"url": info.get("License"), "title": info.get("Title")}, error=error,
                split_evidence={"observed_split": split, "basis": "native_split_annotation_and_image_info_ID",
                    "membership_verified": image_id in infos, "image_info": self.ctx.fingerprint(info_path)},
                coverage={"positive_labels": positive, "negative_labels": negative,
                    "hierarchy": parent_map, "policy_revision": revision}))
        return result

    def prepare_candidate(self, c):
        if self.ctx.options.get("cc_by_only"):
            enrich(self, c)
        return c

    def provenance(self):
        return {"annotation": super().provenance(),
                **{key: self.ctx.fingerprint(self.ctx.get(key))
                   for key in ("classes", "image_info", "verified_labels", "hierarchy")},
                "coverage_policy_revision": self.ctx.options["coverage_policy_revision"]}
