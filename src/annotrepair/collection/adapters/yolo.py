"""Shared lazy native YOLO label reader; no label predictions or generated boxes."""
import hashlib
import json
import re
from pathlib import PurePosixPath
from .common import Adapter, Object, SourceError, download, safe_relative


class YoloAdapter(Adapter):
    def catalog(self):
        return [{"native_category_id": key, "name": name, "category_definition":
                 {"id": key, "name": name, "classes_file_sha256": self.ctx.fingerprint(self.classes_path)["sha256"]}}
                for key, name in self.classes.items()]

    def prepare_candidate(self,c):
        if c.objects or not c.build_eligible:
            return c
        sid=safe_relative(c.source_id)
        identity = [self.ctx.options.get("version"), self.ctx.options.get("split"),
                    self.ctx.options.get("subset"), c.native_image_id]
        cache_id = hashlib.sha256(json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
        if self.ctx.options.get("labels_dir"):
            path=self.ctx.path(self.ctx.options["labels_dir"])/f"{sid}.txt"
        else:
            url=self.ctx.options["label_url_template"].format(image_id=sid)
            path=download(url,self.ctx.root/"labels"/(cache_id+".txt"),offline=self.ctx.offline,
                          timeout=self.ctx.settings.get("timeout_seconds",60),max_gb=1)
        text=path.read_text(encoding="utf-8-sig")
        objects=[]
        for index,line in enumerate(text.splitlines(),1):
            if not line.strip():continue
            fields=line.split()
            if len(fields)!=5:raise SourceError("Native YOLO label must have 5 fields")
            cat=int(fields[0]);values=[float(x) for x in fields[1:]]
            if cat not in self.classes:raise SourceError("Unknown native YOLO class ID")
            fmt = self.ctx.options.get("yolo_format", "cxcywh_normalized")
            if fmt in ("cxcywh_normalized", "cxcywh_normalized_exif") and all(re.fullmatch(r"-?\d+\.\d{6}", value) for value in fields[1:]):
                fmt += "_6dp"
            objects.append(Object(self.classes[cat],cat,values,fmt,
                {"line":line,"fields":fields},None,f"{sid}.txt:line:{index}",{"ignore":False},
                {"id":cat,"name":self.classes[cat],"classes_file_sha256":self.ctx.fingerprint(self.classes_path)["sha256"]}))
        c.objects=objects
        c.original_image={**(c.original_image or {}),"native_annotation_text":text,
            "annotation_file_sha256":self.ctx.fingerprint(path)["sha256"],
            "annotation_url":self.ctx.options.get("label_url_template","").format(image_id=sid)}
        return c

    def provenance(self):
        return {"split_or_inventory":super().provenance(),"classes":self.ctx.fingerprint(self.classes_path),
                "annotation_url_template":self.ctx.options.get("label_url_template"),
                "note":"Individual native label text and SHA256 are retained in original_image_record."}

    def image(self,c):
        self.prepare_candidate(c)
        return super().image(c)
