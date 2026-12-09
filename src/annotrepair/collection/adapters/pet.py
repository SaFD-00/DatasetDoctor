from pathlib import PurePosixPath
import xml.etree.ElementTree as ET
from .common import Adapter, Candidate, Object, SourceError, Store


class Dataset(Adapter):
    def load(self):
        self.annotation_path = self.ctx.get("annotation")
        store = Store(self.annotation_path, self.ctx.root / "cache" / "annotations")
        split = self.ctx.options.get("split", "trainval")
        member = f"annotations/{split}.txt"
        label_path = store.fetch(member)

        def parse_labels(path):
            rows = {}
            for value in path.read_text(encoding="utf-8-sig").splitlines():
                if not value.strip() or value.startswith("#"):
                    continue
                name, class_id, species, breed_id = value.split()
                rows[name] = {"line": value, "class_id": int(class_id), "species": int(species),
                              "breed_id": int(breed_id), "breed_name": name.rsplit("_", 1)[0]}
            return rows

        labels = parse_labels(label_path)
        inventory_members = [n for n in store.list(".txt") if PurePosixPath(n).name == "list.txt"]
        if inventory_members:
            inventory = parse_labels(store.fetch(Store.resolve(inventory_members, "annotations/list.txt")))
        else:
            inventory = {}
            for partition in ("trainval", "test"):
                inventory.update(parse_labels(store.fetch(f"annotations/{partition}.txt")))
        categories = {}
        for info in inventory.values():
            definition = {"id": info["class_id"], "name": info["breed_name"],
                          "species": info["species"], "bbox_target": "head"}
            if info["class_id"] in categories and categories[info["class_id"]] != definition:
                raise SourceError(f"Pet class definition conflict: {definition}")
            categories[info["class_id"]] = definition
        self._catalog = [{"native_category_id": key, "name": value["name"], "category_definition": value}
                         for key, value in sorted(categories.items())]
        xml_names = {}
        for name in store.list(".xml"):
            stem = PurePosixPath(name).stem
            if stem in xml_names:
                raise SourceError(f"Pet duplicate native XML image ID: {stem}")
            xml_names[stem] = name
        self.store = self.ctx.images()
        result = []
        store.prefetch([xml_names[k] for k in labels if k in xml_names])
        for image_id, info in labels.items():
            if image_id not in xml_names:
                result.append(Candidate(image_id, f"images/{image_id}.jpg", [], {"image_label": info},
                    annotation_availability="not_public", build_eligible=False))
                continue
            text = store.fetch(xml_names[image_id]).read_text(encoding="utf-8-sig")
            try:
                root = ET.fromstring(text)
                objects = []
                for index, obj in enumerate(root.findall("object")):
                    box = obj.find("bndbox")
                    values = [float(box.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
                    original = {"xml_object": ET.tostring(obj, encoding="unicode"), "image_label": info}
                    objects.append(Object(info["breed_name"], info["class_id"], values,
                        "xyxy_voc_1based_inclusive", original, None, f"{xml_names[image_id]}:object:{index}",
                        {"ignore": False, "difficult": obj.findtext("difficult"),
                         "truncated": obj.findtext("truncated"), "source_species_name": obj.findtext("name")},
                        categories[info["class_id"]]))
                size = (int(root.findtext("size/width")), int(root.findtext("size/height")))
                result.append(Candidate(image_id, f"images/{image_id}.jpg", objects,
                    {"xml": text, "image_label": info}, size))
            except (ValueError, TypeError, AttributeError, ET.ParseError) as exc:
                result.append(Candidate(image_id, f"images/{image_id}.jpg", [],
                    {"xml": text, "image_label": info}, error=f"Pet XML {image_id}: {exc}"))
        proof = {"observed_split": split, "basis": "source_split_id_list",
                 "membership_verified": True, "list_file": self.ctx.fingerprint(label_path),
                 "list_member": store.members[member], "container": self.ctx.asset(self.annotation_path)}
        for candidate in result:
            candidate.split_evidence = dict(proof, source_image_id=candidate.native_image_id)
        return result
