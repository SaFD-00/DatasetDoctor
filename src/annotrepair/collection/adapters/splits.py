"""Pinned source partitions and their separate, source-native asset locators."""
from copy import deepcopy
from pathlib import PurePosixPath
from .common import SourceError


def _asset(path, url):
    return {"path": path, "url": url}


def expand_splits(name, options, ctx=None):
    """Return independent options for every official partition of a source release.

    split_assets maps native split names to explicit asset overrides (e.g. local
    mirrors). Archive partition names are discovered from the original index;
    no train/val/test annotation member is guessed for DFG or GWHD.
    """
    overrides = options.get("split_assets", {})
    if not isinstance(overrides, dict):
        raise SourceError(f"{name}: split_assets must be a mapping")
    parts = {}
    if name == "coco":
        ann = options.get("annotation")
        for split in ("train2017", "val2017"):
            parts[split] = {"annotation_member": f"annotations/instances_{split}.json"}
        parts["test2017"] = {
            "annotation": {**_asset("archives/image_info_test2017.zip", "http://images.cocodataset.org/annotations/image_info_test2017.zip"), "remote_zip": True},
            "annotation_member": "annotations/image_info_test2017.json",
            "catalog_annotation": ann,
            "catalog_annotation_member": "annotations/instances_val2017.json",
            "raw_only": True,
        }
    elif name == "open_images":
        base = "https://storage.googleapis.com/openimages"
        for split in ("train", "validation", "test"):
            bbox = f"v6/oidv6-{split}-annotations-bbox.csv" if split == "train" else f"v5/{split}-annotations-bbox.csv"
            info = "train-images-boxable-with-rotation.csv" if split == "train" else f"{split}-images-with-rotation.csv"
            parts[split] = {
                "annotation": _asset(f"annotations/{PurePosixPath(bbox).name}", f"{base}/{bbox}"),
                "image_info": _asset(f"annotations/{info}", f"{base}/2018_04/{split}/{info}"),
                "verified_labels": _asset(f"annotations/{split}-annotations-human-imagelabels-boxable.csv", f"{base}/v5/{split}-annotations-human-imagelabels-boxable.csv"),
                "hierarchy": _asset("annotations/bbox_labels_600_hierarchy.json", f"{base}/2018_04/bbox_labels_600_hierarchy.json"),
                "coverage_policy_revision": "open-images-v7-human-verified-boxable-v1",
            }
    elif name == "kitti":
        parts = {"training": {}, "testing": {"raw_only": True}}
    elif name == "pet":
        parts = {"trainval": {}, "test": {}}
    elif name == "visdrone":
        # IDs are the publisher's Task 1 archive links. Download URLs are
        # exposed by the corresponding official Google Drive file pages.
        drive_ids = {"train": "1a2oHjcEcwXP8oUF95qiwrqzACb2YlUhn",
                     "val": "1bxK5zgLn0_L8x276eKkuYA_FzwCIjb59",
                     "test-dev": "1PFdW_VFSCfZ_sTSZAGjQdifF_Xd5mf0V",
                     "test-challenge": "1KN8R3oioOvSXH492GEVk-Hx74nWHAcXT"}
        original = options.get("annotation", {})
        for split, drive_id in drive_ids.items():
            spec = _asset(f"archives/VisDrone2019-DET-{split}.zip",
                          f"https://drive.usercontent.google.com/uc?id={drive_id}&export=download")
            if isinstance(original, dict) and f"DET-{split}." in original.get("path", ""):
                spec = deepcopy(original)
            parts[split] = {"annotation": spec, "images_archive": deepcopy(spec),
                            "source_split_evidence_url": "https://github.com/VisDrone/VisDrone-Dataset#download",
                            "publisher_archive_url": f"https://drive.google.com/file/d/{drive_id}/view"}
            if split == "test-challenge":
                parts[split]["raw_only"] = True
    elif name in ("dfg", "gwhd"):
        if ctx is None:
            raise SourceError(f"{name}: Context required for official archive partition discovery")
        store = ctx.store("annotation")
        suffix = ".json" if name == "dfg" else ".csv"
        for member in sorted(store.list(suffix)):
            stem = PurePosixPath(member).stem
            accepted = ("train", "val", "test") if name == "dfg" else ("competition_train", "competition_val", "competition_test")
            if stem not in accepted:
                continue
            if any("augment" in piece.lower() for piece in PurePosixPath(member).parts[:-1]):
                continue
            if stem in parts:
                raise SourceError(f"{name}: ambiguous original partition {stem}: {parts[stem]['annotation_member']}, {member}")
            parts[stem] = {"annotation_member": member}
        if not parts:
            raise SourceError(f"{name}: no native partition annotation members in {store.path}")
        if name == "dfg":
            members = [part["annotation_member"] for part in parts.values()]
            for part in parts.values():
                part["catalog_annotation_members"] = members
    elif name == "deepfruits":
        parts = {split: {"annotation_member": f"deepFruits_dataset/datasets/capsicum/{split}.txt"}
                 for split in ("train_RGB", "test_RGB")}
    elif name == "wgisd":
        annotation = options.get("annotation")
        if isinstance(annotation, str):
            annotation = {"path": annotation}
        if not annotation:
            raise SourceError("wgisd: annotation asset is required")
        for split in ("train", "test"):
            spec = deepcopy(annotation)
            for key in ("path", "url"):
                if key in spec:
                    spec[key] = spec[key].replace("train.txt", f"{split}.txt")
            parts[split] = {"annotation": spec}
    elif name == "rdd":
        parts = {"train": {}, "test": {"raw_only": True}}
    elif name in ("taco", "fruits"):
        parts = {"unsplit": {}}
    else:
        raise SourceError(f"Unknown dataset for split discovery: {name}")
    unknown = set(overrides) - set(parts)
    if unknown:
        raise SourceError(f"{name}: unknown official split override: {sorted(unknown)}")
    result = []
    for split, assets in parts.items():
        value = {**deepcopy(options), **assets, **deepcopy(overrides.get(split, {})), "split": split}
        if split in overrides:
            value.pop("unavailable_reason", None)
        if value.get("unavailable_reason"):
            value["availability"] = "unavailable"
            value["availability_reason"] = value["unavailable_reason"]
        value["annotation_availability"] = "not_public" if value.get("raw_only") else "public"
        result.append(value)
    return result
