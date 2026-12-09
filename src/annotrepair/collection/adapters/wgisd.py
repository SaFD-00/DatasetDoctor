from .common import Candidate
from .yolo import YoloAdapter


class Dataset(YoloAdapter):
    def load(self):
        self.annotation_path=self.ctx.annotation()
        self.classes_path=self.ctx.get("classes")
        self.classes=dict(enumerate(self.classes_path.read_text(encoding="utf-8-sig").splitlines()))
        self.store=self.ctx.images()
        result=[]
        for name in self.annotation_path.read_text(encoding="utf-8-sig").splitlines():
            if not name.strip():continue
            sid=name.strip()
            c=Candidate(sid,f"data/{sid}.jpg",[],{"source_split_entry":name},
                image_url=self.ctx.options.get("image_url_template","").format(image_id=sid))
            c.split_evidence={"observed_split":self.ctx.options["split"],"basis":"original native partition image ID list",
                "membership_verified":True,"source_image_id":sid,"split_list":self.ctx.fingerprint(self.annotation_path)}
            result.append(c)
        return result
