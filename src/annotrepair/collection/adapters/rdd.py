from pathlib import PurePosixPath
import xml.etree.ElementTree as ET
from .common import Adapter, Candidate, Object

DESCRIPTIONS={"D00":"longitudinal crack","D10":"transverse crack","D20":"alligator crack","D40":"pothole"}


class Dataset(Adapter):
    def load(self):
        self._catalog = [{"native_category_id": key, "name": key, "category_definition":
                          {"id": key, "name": key, "source_description": value}}
                         for key, value in DESCRIPTIONS.items()]
        if self.ctx.options.get("raw_only"):
            return self.raw_candidates("/test/images/")
        self.labels=self.ctx.store("annotation")
        self.annotation_path=self.labels.index_path if hasattr(self.labels,"index_path") else self.labels.path
        self.ctx.annotation_origin={"container":self.ctx.store_asset(self.labels),"kind":"native XML members; index is derived"}
        self.store=self.ctx.images() or self.labels
        result=[]
        for name in self.labels.list(".xml"):
            if "/train/annotations/xmls/" not in "/"+name:continue
            sid=PurePosixPath(name).stem
            c=Candidate(sid,name.replace("/annotations/xmls/","/images/").replace(".xml",".jpg"),[],
                        {"annotation_member":name})
            c.split_evidence={"observed_split":"train","basis":"native country/train XML path",
                              "membership_verified":True,"annotation_member":name}
            result.append(c)
        return result

    def prepare_candidate(self,c):
        if c.objects or not c.build_eligible:return c
        name=c.original_image["annotation_member"]
        path=self.labels.fetch(name);text=path.read_text(encoding="utf-8-sig");root=ET.fromstring(text)
        c.expected_size=(int(root.findtext("size/width")),int(root.findtext("size/height")))
        c.original_image.update(native_xml=text,annotation_sha256=self.ctx.fingerprint(path)["sha256"])
        for index,obj in enumerate(root.findall("object")):
            box=obj.find("bndbox");cat=obj.findtext("name")
            c.objects.append(Object(cat,cat,[float(box.findtext(k)) for k in ("xmin","ymin","xmax","ymax")],
                "xyxy_pixels",{"xml_object":ET.tostring(obj,encoding="unicode")},None,
                f"{name}:object:{index}",{"ignore":False,"difficult":obj.findtext("difficult"),"truncated":obj.findtext("truncated")},
                {"id":cat,"name":cat,"source_description":DESCRIPTIONS.get(cat)}))
        return c

    def image(self,c):
        self.prepare_candidate(c)
        return super().image(c)
