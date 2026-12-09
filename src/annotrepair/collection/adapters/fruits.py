import json
from pathlib import PurePosixPath
from .common import Candidate
from .yolo import YoloAdapter


class Dataset(YoloAdapter):
    def load(self):
        self.annotation_path=self.ctx.annotation()
        self.classes_path=self.ctx.get("classes")
        self.classes=dict(enumerate(self.classes_path.read_text(encoding="utf-8-sig").splitlines()))
        self.store=self.ctx.images()
        inventory=json.loads(self.annotation_path.read_text(encoding="utf-8"))
        paths={r["path"] for r in inventory}
        result=[]
        for row in inventory:
            name=row["path"]
            if not name.startswith("fruitsData/images/") or not name.lower().endswith(".jpg"):continue
            sid=PurePosixPath(name).stem
            has_annotation = f"fruitsData/labels/{sid}.txt" in paths
            c=Candidate(sid,name,[],{"native_repository_file_record":row},
                image_url=self.ctx.options.get("image_url_template","").format(image_id=sid),
                annotation_availability="public" if has_annotation else "not_public",
                build_eligible=has_annotation)
            c.split_evidence={"observed_split":"unsplit","basis":"original repository has no published split",
                              "membership_verified":False}
            result.append(c)
        return result
