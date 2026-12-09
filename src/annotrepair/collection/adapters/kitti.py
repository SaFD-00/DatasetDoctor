from pathlib import PurePosixPath
from .common import Adapter, Candidate, Object, SourceError, Store


class Dataset(Adapter):
    def load(self):
        self._catalog = [{"native_category_id": None, "name": name, "category_definition": {"name": name}}
                         for name in ("Car", "Van", "Truck", "Pedestrian", "Person_sitting", "Cyclist", "Tram", "Misc", "DontCare")]
        if self.ctx.options.get("raw_only"):
            return self.raw_candidates("/testing/image_2/")
        self.annotation_path = self.ctx.get("annotation")
        labels = Store(self.annotation_path, self.ctx.root / "cache" / "labels")
        self.store = self.ctx.images()
        result = []
        names = [n for n in labels.list(".txt") if "/label_2/" in "/"+n]
        labels.prefetch(names)
        for name in names:
            if "/label_2/" not in "/" + name:
                continue
            image_id = PurePosixPath(name).stem
            text = labels.fetch(name).read_text(encoding="utf-8-sig")
            objects, error = [], None
            for line, value in enumerate(text.splitlines(), 1):
                if not value.strip():
                    continue
                parts = value.split()
                try:
                    if len(parts) < 15:
                        raise ValueError("KITTI 15개 필드 미만")
                    cls = parts[0]
                    objects.append(Object(cls, None, [float(x) for x in parts[4:8]], "xyxy_pixels",
                        {"line": value}, None, f"{name}:line:{line}",
                        {"ignore": cls == "DontCare", "truncated": float(parts[1]), "occluded": int(parts[2])},
                        {"name": cls}))
                except ValueError as exc:
                    error = f"KITTI line {line}: {exc}"
            result.append(Candidate(image_id, f"training/image_2/{image_id}.png", objects,
                {"annotation_member": name}, error=error))
        if not result:
            raise SourceError("ZIP/폴더에 training/label_2/*.txt가 없습니다.")
        return result
