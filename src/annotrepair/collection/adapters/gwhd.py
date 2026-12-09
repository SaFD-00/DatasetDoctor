import csv
import re
from .common import Adapter, Candidate, Object, SourceError


class Dataset(Adapter):
    def load(self):
        self._catalog = [{"native_category_id": None, "name": "wheat_head", "category_definition":
                          {"name": "wheat_head", "definition": "GWHD 2021 wheat-head detection target"}}]
        self.annotation_path = self.ctx.annotation()
        self.store = self.ctx.images()
        result, by_id = [], {}
        self.quality_notes={"conflicting_duplicate_image_ids":[],"identical_duplicate_rows_collapsed":[]}
        with self.annotation_path.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            if not {"image_name", "BoxesString"}.issubset(set(reader.fieldnames or [])):
                raise SourceError("GWHD 2021 image_name/BoxesString CSV가 아닙니다. 2020 형식과 혼용하지 않습니다.")
            for line, row in enumerate(reader, 2):
                image_id = row["image_name"]
                if image_id in by_id:
                    previous, first_row, source_rows = by_id[image_id]
                    source_rows.append({"csv_line":line,"record":row})
                    previous.original_image={"source_rows":source_rows,"duplicate_image_id":image_id}
                    if row != first_row:
                        previous.error=f"Conflicting GWHD records for one image ID; source CSV lines {[v['csv_line'] for v in source_rows]}"
                        self.quality_notes["conflicting_duplicate_image_ids"].append({"image_id":image_id,"source_rows":source_rows})
                    else:
                        self.quality_notes["identical_duplicate_rows_collapsed"].append({"image_id":image_id,"csv_line":line})
                    continue
                name = image_id if image_id.lower().endswith(".png") else image_id + ".png"
                value = row["BoxesString"].strip()
                objects, error = [], None
                if value and value.lower() != "no_box":
                    for index, part in enumerate(value.split(";")):
                        if not part.strip():
                            continue
                        numbers = re.findall(r"[-+]?(?:\d*\.)?\d+(?:[eE][-+]?\d+)?", part)
                        if len(numbers) != 4:
                            error = f"GWHD line {line}: 상자당 좌표가 4개가 아님"
                            continue
                        objects.append(Object("wheat_head", None, [float(v) for v in numbers], "xyxy_pixels",
                            {"BoxesString_item": part, "domain": row.get("domain")}, None,
                            f"csv_line:{line}:box:{index}", {"ignore": False},
                            {"name": "wheat_head", "definition": "GWHD 2021 wheat-head detection target"}))
                candidate=Candidate(image_id, name, objects, row, (1024, 1024), error=error,
                    author=self.ctx.options.get("image_creator"), source_url=self.ctx.options.get("official_url"),
                    license={"name": self.ctx.options.get("image_license"),
                        "url": self.ctx.options.get("image_license_url"),
                        "license_basis": self.ctx.options.get("license_evidence_url")},
                    split_evidence={"observed_split": self.ctx.options.get("split"),
                        "basis": "native_annotation_csv", "membership_verified": True,
                        "annotation_member": self.ctx.options.get("annotation_member"), "csv_line": line})
                by_id[image_id]=(candidate,row,[{"csv_line":line,"record":row}])
                result.append(candidate)
        return result
