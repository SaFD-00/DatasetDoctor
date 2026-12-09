import csv
from pathlib import PurePosixPath
from .common import Adapter, Candidate, Object, SourceError, Store

CLASSES = {0: "ignored regions", 1: "pedestrian", 2: "people", 3: "bicycle", 4: "car", 5: "van",
           6: "truck", 7: "tricycle", 8: "awning-tricycle", 9: "bus", 10: "motor", 11: "others"}


class Dataset(Adapter):
    def load(self):
        self._catalog = [{"native_category_id": key, "name": name, "category_definition": {"id": key, "name": name}}
                         for key, name in CLASSES.items()]
        if self.ctx.options.get("unavailable_reason"):
            raise SourceError(self.ctx.options["unavailable_reason"])
        if self.ctx.options.get("raw_only"):
            if not self.ctx.options.get("images_archive") and not self.ctx.options.get("images_dir"):
                self.ctx.options["images_archive"] = self.ctx.options["annotation"]
            return self.raw_candidates()
        self.annotation_path = self.ctx.get("annotation")
        store = Store(self.annotation_path, self.ctx.root / "cache" / "labels")
        self.store = self.ctx.images() or store
        result = []
        names = [n for n in store.list(".txt") if "/annotations/" in "/"+n]
        store.prefetch(names)
        for name in names:
            if "/annotations/" not in "/" + name:
                continue
            image_id = PurePosixPath(name).stem
            objects, error = [], None
            text = store.fetch(name).read_text(encoding="utf-8-sig")
            for line, row in enumerate(csv.reader(text.splitlines()), 1):
                if not row:
                    continue
                try:
                    if len(row) < 8:
                        raise ValueError("VisDrone 8개 필드 미만")
                    cat = int(row[5])
                    if cat not in CLASSES:
                        raise ValueError(f"알 수 없는 category={cat}")
                    objects.append(Object(CLASSES[cat], cat, [float(v) for v in row[:4]], "xywh_pixels",
                        {"fields": row}, None, f"{name}:line:{line}",
                        {"ignore": cat in (0, 11) or float(row[4]) == 0,
                         "truncated": int(row[6]), "occluded": int(row[7])},
                        {"id": cat, "name": CLASSES[cat]}))
                except ValueError as exc:
                    error = f"VisDrone line {line}: {exc}"
            result.append(Candidate(image_id, f"images/{image_id}.jpg", objects,
                {"annotation_member": name}, error=error))
        if not result:
            raise SourceError("VisDrone 원본의 annotations/*.txt가 없습니다.")
        return result
