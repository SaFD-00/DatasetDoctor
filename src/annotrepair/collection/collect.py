"""Collect immutable source snapshots and validate them before publishing readiness."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import re
from pathlib import Path, PurePosixPath
import shutil

from PIL import Image, ImageOps

from .catalog import is_control_class, make_catalog, native_key

SCHEMA_VERSION = "1.0"
MANIFEST = "collection_manifest.json"
REPORT = "collection_validation_report.json"


class CollectionError(ValueError):
    """A collection is incomplete, invalid, or has changed since validation."""


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _path(root, relative):
    if not isinstance(relative, str) or "\\" in relative:
        raise CollectionError(f"Invalid snapshot path: {relative!r}")
    pure = PurePosixPath(relative)
    if pure.is_absolute() or not pure.parts or any(p in (".", "..") for p in relative.split("/")) or ":" in pure.parts[0]:
        raise CollectionError(f"Unsafe snapshot path: {relative!r}")
    path = root.joinpath(*pure.parts)
    if any(parent.is_symlink() for parent in [path, *path.parents] if parent != root.parent):
        raise CollectionError(f"Snapshot symlink is forbidden: {relative}")
    if not path.resolve().is_relative_to(root.resolve()):
        raise CollectionError(f"Snapshot path escapes root: {relative}")
    return path


def _tree(root):
    result = {}
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            raise CollectionError(f"Snapshot symlink is forbidden: {relative}")
        if path.is_file() and relative != MANIFEST:
            result[relative] = _sha(path)
    return result


def _fingerprint(files):
    return hashlib.sha256(_json(files).encode()).hexdigest()


def _inspect(path):
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        image.load()
        width, height = image.size
        orientation = int(image.getexif().get(274, 1))
        if orientation not in range(0, 9):
            raise CollectionError(f"Invalid EXIF orientation={orientation}: {path}")
        pixels = ImageOps.exif_transpose(image).convert("RGB")
        pixel_hash = hashlib.sha256(f"{pixels.width},{pixels.height}:".encode() + pixels.tobytes()).hexdigest()
        return width, height, orientation, pixel_hash, image.format


def _box(box, width, height):
    if not isinstance(box, list) or len(box) != 4 or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in box):
        raise CollectionError(f"bbox must contain four finite numbers: {box!r}")
    x, y, w, h = box
    if w <= 0 or h <= 0:
        raise CollectionError(f"bbox={box} has non-positive extent for image={width}x{height}")
    return x < 0 or y < 0 or x + w > width + 1e-6 or y + h > height + 1e-6


def allocate_counts(keys, total):
    keys = list(keys)
    if not keys or isinstance(total, bool) or not isinstance(total, int) or total < 0:
        raise CollectionError(f"Invalid total_images={total!r} or empty collection targets")
    quotient, remainder = divmod(total, len(keys))
    return {key: quotient + int(index < remainder) for index, key in enumerate(keys)}


def _record_errors(root, manifest):
    errors, ids, counts, hashes, pixel_hashes = [], set(), Counter(), {}, {}
    for record in manifest.get("records", []):
        try:
            image_id = record["image_id"]
            if image_id in ids:
                raise CollectionError(f"duplicate image identity: {image_id}")
            ids.add(image_id)
            source = record["source_dataset"]
            for required in ("source_version", "source_split", "source_subset", "native_image_id"):
                if required not in record:
                    raise CollectionError(f"{image_id}: missing {required}")
            catalog = json.loads(_path(root, record["catalog_path"]).read_text(encoding="utf-8"))
            if catalog["source_dataset"] != source or catalog["source_version"] != record["source_version"]:
                raise CollectionError(f"{image_id}: catalog source identity mismatch")
            classes = {native_key(c["native_category_id"], c["name"]): c for c in catalog["classes"]}
            if not classes or len(classes) != len(catalog["classes"]):
                raise CollectionError(f"{image_id}: missing or duplicate class catalog")
            labels = [entry["label"] for entry in catalog["classes"]]
            if len(labels) != len(set(labels)):
                raise CollectionError(f"{image_id}: duplicate catalog labels")
            for entry in catalog["classes"]:
                expected_control = is_control_class(source, entry["native_category_id"], entry["name"])
                if type(entry.get("is_control")) is not bool or entry["is_control"] != expected_control:
                    raise CollectionError(f"{image_id}: invalid native control class marker: {entry['label']}")
            targets = [entry["label"] for entry in catalog["classes"] if not entry["is_control"]]
            if catalog.get("target_agent_labels") != targets:
                raise CollectionError(f"{image_id}: target agent labels must equal non-control source vocabulary")
            metadata = json.loads(_path(root, record["metadata_path"]).read_text(encoding="utf-8"))
            if metadata != record:
                raise CollectionError(f"{image_id}: manifest/metadata mismatch")
            path = _path(root, record["image_path"])
            width, height, orientation, pixels, encoded_format = _inspect(path)
            sha = _sha(path)
            if (width, height, orientation, pixels, sha) != (record["width"], record["height"], record["exif_orientation"], record["decoded_rgb_sha256"], record["image_sha256"]):
                raise CollectionError(f"{image_id}: image dimensions/hash mismatch")
            if record.get("encoded_image_format", encoded_format) != encoded_format:
                raise CollectionError(f"{image_id}: encoded image format mismatch")
            if record["annotation_availability"] == "not_public":
                if record["build_eligible"] or record["annotations"]:
                    raise CollectionError(f"{image_id}: hidden GT split cannot be build eligible or carry invented annotations")
            elif record["annotation_availability"] != "public":
                raise CollectionError(f"{image_id}: unsupported annotation availability")
            annotation_ids, outside = set(), []
            for annotation in record["annotations"]:
                if annotation["id"] in annotation_ids:
                    raise CollectionError(f"{image_id}: duplicate annotation ID")
                annotation_ids.add(annotation["id"])
                category = classes.get(native_key(annotation["native_category_id"], annotation["native_class_name"]))
                if category is None or annotation["label"] != category["label"]:
                    raise CollectionError(f"{image_id}: annotation not in full source catalog")
                if annotation["role"] not in ("instance", "group", "crowd", "ignore"):
                    raise CollectionError(f"{image_id}: invalid annotation role")
                if _box(annotation["bbox"], width, height):
                    outside.append({"annotation_id": annotation["id"], "bbox": annotation["bbox"], "image_dimensions": [width, height]})
                from .adapters.common import convert_box
                expected = convert_box(annotation["source_bbox"]["values"], annotation["source_bbox"]["format"], width, height, orientation)
                if any(not math.isclose(a, b, abs_tol=1e-6, rel_tol=1e-9) for a, b in zip(annotation["bbox"], expected)):
                    raise CollectionError(f"{image_id}: native bbox conversion mismatch")
            exclusion = record.get("build_exclusion")
            if outside:
                if record["build_eligible"] or exclusion != {"code": "invalid_native_geometry", "errors": outside}:
                    raise CollectionError(f"{image_id}: invalid native geometry exclusion mismatch")
            elif exclusion is not None:
                raise CollectionError(f"{image_id}: invalid native geometry exclusion without outside boxes")
            if source == "open_images" and record["build_eligible"]:
                coverage = record.get("coverage", {})
                if not all(key in coverage for key in ("positive_labels", "negative_labels", "hierarchy", "policy_revision")) or not coverage["policy_revision"]:
                    raise CollectionError(f"{image_id}: Open Images verified labels/hierarchy/policy revision required")
            if record.get("source_profile", {}).get("source_key") != source or not record.get("source_profile", {}).get("revision"):
                raise CollectionError(f"{image_id}: source profile revision missing")
            counts[(source, record["source_split"], record["source_subset"])] += 1
            hashes.setdefault(sha, []).append(image_id)
            pixel_hashes.setdefault(pixels, []).append(image_id)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            errors.append({"image_id": record.get("image_id"), "error": str(exc)})
    for partition in manifest.get("partitions", []):
        key = (partition["source_dataset"], partition["source_split"], partition["source_subset"])
        if partition["status"] not in ("passed", "zero_requested") or counts[key] != partition["requested"]:
            errors.append({"partition": list(key), "error": "partition incomplete or requested count mismatch"})
    if len(manifest.get("records", [])) != manifest.get("requested_total"):
        errors.append({"error": "total count mismatch"})
    for key, actual in (
        ("invalid_native_geometry_total", sum(r.get("build_exclusion", {}).get("code") == "invalid_native_geometry" for r in manifest.get("records", []))),
        ("hidden_gt_total", sum(r.get("annotation_availability") == "not_public" for r in manifest.get("records", []))),
    ):
        if key in manifest and manifest[key] != actual:
            errors.append({"error": f"{key} mismatch: recorded={manifest[key]}, actual={actual}"})
    duplicates = [{"kind": "bytes", "sha256": sha, "image_ids": values} for sha, values in hashes.items() if len(values) > 1]
    duplicates.extend({"kind": "decoded_pixels", "sha256": sha, "image_ids": values} for sha, values in pixel_hashes.items() if len(values) > 1)
    return errors, duplicates


def verify_collection(snapshot):
    """Verify all snapshot bytes and normalized source records without downloading."""
    root = Path(snapshot)
    try:
        if root.is_symlink():
            raise CollectionError(f"Collection snapshot cannot be a symlink: {snapshot}")
        root = root.resolve()
        if (root / MANIFEST).is_symlink():
            raise CollectionError("Collection manifest cannot be a symlink")
        manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
        if manifest.get("schema_version") != SCHEMA_VERSION or manifest.get("validation_status") != "passed":
            raise CollectionError("Collection manifest is not a ready snapshot")
        files = _tree(root)
        if files != manifest.get("files"):
            raise CollectionError("Collection file hashes differ (missing, unexpected, or changed files)")
        fingerprint = _fingerprint(files)
        if fingerprint != manifest.get("content_fingerprint"):
            raise CollectionError("Collection content fingerprint mismatch")
        errors, duplicates = _record_errors(root, manifest)
        return {"passed": not errors, "errors": errors, "content_fingerprint": fingerprint,
                "actual_total": len(manifest["records"]), "duplicate_images": duplicates}
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        return {"passed": False, "errors": [{"error": str(exc)}]}


def load_collection(snapshot):
    """Load records only after the entire ready snapshot has passed verification."""
    result = verify_collection(snapshot)
    if not result["passed"]:
        raise CollectionError(f"Invalid collection snapshot {snapshot}: {result['errors']}")
    return json.loads((Path(snapshot) / MANIFEST).read_text(encoding="utf-8"))


def _partition_key(value):
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value) and value not in (".", ".."):
        return value
    return _safe_key(value)


def _safe_key(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()[:16]


def collect(config_path, output, *, only=None, total=None, offline=False, _cohort_check=None):
    """Collect configured official splits; publish a ready manifest after validation."""
    try:
        import yaml
    except ImportError as exc:
        raise CollectionError("collect requires the collector extra: uv pip install -e '.[collector]'") from exc
    from .adapters import NAMES, create, expand_splits
    from .adapters.common import CandidateUnavailable, Context, convert_box, flag_value, annotation_policy

    config_path, root = Path(config_path).resolve(), Path(output).resolve()
    class UniqueKeysLoader(yaml.SafeLoader):
        pass

    def unique_mapping(loader, node, deep=False):
        result = {}
        for key_node, value_node in node.value:
            key = loader.construct_object(key_node, deep=deep)
            if key in result:
                raise CollectionError(f"{config_path}: duplicate configuration key: {key!r}")
            result[key] = loader.construct_object(value_node, deep=deep)
        return result

    UniqueKeysLoader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, unique_mapping)
    try:
        config = yaml.load(config_path.read_text(encoding="utf-8-sig"), Loader=UniqueKeysLoader)
    except yaml.YAMLError as exc:
        raise CollectionError(f"{config_path}: invalid YAML: {exc}") from exc
    if not isinstance(config, dict) or not isinstance(config.get("datasets"), dict):
        raise CollectionError(f"{config_path}: datasets mapping required")
    selected = {name: options for name, options in config["datasets"].items() if only is None or name in only}
    if only and set(only) - set(selected):
        raise CollectionError(f"Unknown source selection: {set(only) - set(selected)}")
    if set(selected) - set(NAMES):
        raise CollectionError(f"Unknown sources: {set(selected) - set(NAMES)}")
    settings = config.get("settings", {})
    cache = Path(settings.get("cache_dir", settings.get("raw_dir", "../data/.collector_cache")))
    cache = cache if cache.is_absolute() else config_path.parent / cache
    cache = cache.resolve()
    if cache == root or cache.is_relative_to(root) or root.is_relative_to(cache):
        raise CollectionError(f"Downloader cache={cache} must be separate from ready output={root}")
    if root.exists() and any(root.iterdir()):
        raise CollectionError(f"Collection output must be new or empty: {root}")
    requested_total = config.get("total_images", 500) if total is None else total
    if isinstance(requested_total, bool) or not isinstance(requested_total, int) or requested_total <= 0:
        raise CollectionError(f"total_images must be a positive integer: {requested_total!r}")
    max_attempts = settings.get("max_candidate_attempts", 200)
    if isinstance(max_attempts, bool) or not isinstance(max_attempts, int) or max_attempts <= 0:
        raise CollectionError(f"max_candidate_attempts must be a positive integer: {max_attempts!r}")
    quotas = allocate_counts(selected, requested_total)
    root.mkdir(parents=True, exist_ok=True)
    manifest = {"schema_version": SCHEMA_VERSION, "validation_status": "pending", "records": [], "partitions": [],
                "requested_total": sum(quotas.values()), "requested_counts": quotas, "seed": settings.get("seed", 42),
                "manual_annotation_review": "not_reviewed", "selection_receipts": []}
    if _cohort_check is not None:
        manifest["benchmark_selection"] = {"requested_total": requested_total, "requested_counts": quotas,
                                           "image_ids": []}
    failures = []
    for source, options in selected.items():
        try:
            if options.get("splits", "all") != "all" or "split" in options:
                raise CollectionError(f"{source}: use splits: all; individual source split restriction is unsupported")
            if not options.get("version"):
                raise CollectionError(f"{source}: pinned version required")
            ctx = Context(cache / source, options, settings, offline)
            partitions = expand_splits(source, options, ctx)
            if not partitions:
                raise CollectionError(f"{source}: no official source partitions discovered")
            split_keys = [(p["split"], p.get("subset")) for p in partitions]
            if len(split_keys) != len(set(split_keys)):
                raise CollectionError(f"{source}: duplicate source partition identities")
            split_quotas = allocate_counts(range(len(partitions)), quotas[source])
            # Pet publishes image labels for both splits, but XML availability is
            # per image. Inspect its native candidate inventory before assigning
            # quotas, so a split without public boxes does not consume a quota.
            loaded = {}
            if _cohort_check is not None and source == "pet":
                for i, part in enumerate(partitions):
                    adapter = create(source, Context(cache / source, part, {**settings, "target_count": 1}, offline))
                    candidates = adapter.load()
                    loaded[i] = (adapter, candidates)
            public_indices = [i for i, p in enumerate(partitions) if not p.get("raw_only", False)
                              and p.get("annotation_availability", "public") == "public"
                              and (i not in loaded or any(c.build_eligible and c.annotation_availability == "public"
                                                          for c in loaded[i][1]))]
            if _cohort_check is not None and not public_indices:
                raise CollectionError(f"{source}: no public annotation partitions available for benchmark")
            source_selected = 0
            catalog = None
            for index, split_options in enumerate(partitions):
                source_split, subset = split_options["split"], split_options.get("subset")
                requested = split_quotas[index] if _cohort_check is None else 1
                remaining_public = sum(i >= index for i in public_indices)
                cohort_target = (math.ceil((quotas[source] - source_selected) / remaining_public)
                                 if _cohort_check is not None and index in public_indices else 0)
                cohort_collected = 0
                partition = {"source_dataset": source, "source_version": options["version"], "source_split": source_split,
                             "source_subset": subset, "split_key": _partition_key(source_split), "subset_key": _partition_key(subset) if subset is not None else None,
                             "requested": requested, "collected": 0, "status": "pending"}
                manifest["partitions"].append(partition)
                prefix = f"{source}/{partition['split_key']}" + (f"/{partition['subset_key']}" if subset is not None else "")
                for directory in ("images", "annotations", "source_metadata"):
                    (root / prefix / directory).mkdir(parents=True, exist_ok=True)
                _write(root / prefix / "source_metadata" / "partition.json", split_options)
                if split_options.get("availability") == "unavailable":
                    partition["status"] = "unavailable"
                    partition["error"] = split_options.get("availability_reason", "official partition unavailable")
                    failures.append({"source_dataset": source, "source_split": source_split, "error": partition["error"]})
                    if _cohort_check is not None:
                        break
                    continue
                if not requested:
                    partition["status"] = "zero_requested"
                    continue
                try:
                    if index in loaded:
                        adapter, candidates = loaded.pop(index)
                    else:
                        adapter = create(source, Context(cache / source, split_options, {**settings, "target_count": requested}, offline))
                        candidates = adapter.load()
                    entries = adapter.catalog()
                    current_catalog = make_catalog(source, options["version"], entries)
                    if catalog is None:
                        catalog = current_catalog
                        _write(root / source / "class_catalog.json", catalog)
                    elif catalog != current_catalog:
                        raise CollectionError(f"{source}/{source_split}: full vocabulary differs between source partitions")
                    labels = {native_key(c["native_category_id"], c["name"]): c["label"] for c in catalog["classes"]}
                    identities = [_json([c.native_image_id, c.source_id if c.native_image_id is None else None]) for c in candidates]
                    if len(identities) != len(set(identities)):
                        raise CollectionError(f"{source}/{source_split}: duplicate native image IDs")
                    candidates.sort(key=lambda c: _safe_key([settings.get("seed", 42), source, options["version"], source_split, subset, c.native_image_id, c.source_id if c.native_image_id is None else None]))
                    if len(candidates) < requested:
                        raise CollectionError(f"{source}/{source_split}: requested={requested}, available={len(candidates)}")
                    if requested > max_attempts:
                        raise CollectionError(f"{source}/{source_split}: requested={requested} exceeds max_candidate_attempts={max_attempts}")
                    selected_candidates = candidates[:requested]
                    if _cohort_check is None:
                        adapter.prefetch(selected_candidates)
                    provenance = adapter.provenance()
                    _write(root / prefix / "source_metadata" / "provenance.json", provenance)
                    if source == "open_images":
                        for asset_key in ("verified_labels", "hierarchy", "classes", "image_info"):
                            asset = adapter.ctx.get(asset_key)
                            if not asset.is_file():
                                raise CollectionError(f"{source}/{source_split}: required auxiliary file missing: {asset_key}")
                            destination = root / prefix / "source_metadata" / "auxiliary" / (asset_key + asset.suffix)
                            destination.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(asset, destination)
                    for rank, candidate in enumerate(candidates[:max_attempts], 1):
                        if partition["collected"] >= requested and (_cohort_check is None or cohort_collected >= cohort_target):
                            break
                        batch_size = 16 if index in public_indices else 1
                        if _cohort_check is not None and (rank - 1) % batch_size == 0:
                            adapter.prefetch(candidates[rank - 1:min(rank - 1 + batch_size, max_attempts)])
                        elif _cohort_check is None and rank > requested:
                            adapter.prefetch([candidate])
                        if candidate.error:
                            raise CollectionError(f"{source}/{source_split}/{candidate.source_id}: {candidate.error}")
                        receipt = {"source_dataset": source, "source_split": source_split, "source_subset": subset,
                                   "native_image_id": candidate.native_image_id, "native_image_locator": candidate.source_id,
                                   "candidate_rank": rank}
                        try:
                            adapter.prepare_candidate(candidate)
                            image = adapter.image(candidate)
                        except CandidateUnavailable as exc:
                            manifest["selection_receipts"].append({**receipt, "status": "rejected", "reason": exc.reason,
                                                                    "url": exc.url, "source_status": exc.status})
                            continue
                        width, height, orientation, pixel_sha, image_format = _inspect(image)
                        if candidate.expected_size and tuple(candidate.expected_size) != (width, height):
                            raise CollectionError(f"{candidate.source_id}: native dimensions={candidate.expected_size}, actual={(width,height)}")
                        identity = [source, options["version"], source_split, subset, candidate.native_image_id, candidate.source_id if candidate.native_image_id is None else None]
                        image_id = source + "_" + _safe_key(identity)
                        extension = candidate.original_extension or PurePosixPath(candidate.file_name).suffix
                        allowed = {"JPEG": (".jpg", ".jpeg"), "PNG": (".png",), "BMP": (".bmp",), "TIFF": (".tif", ".tiff"), "WEBP": (".webp",)}
                        if image_format not in allowed or extension.lower() not in {suffix for suffixes in allowed.values() for suffix in suffixes}:
                            raise CollectionError(f"{image_id}: extension={extension}, image format={image_format}")
                        record = {"image_id": image_id, "source_dataset": source, "source_version": options["version"],
                                  "source_split": source_split, "source_subset": subset, "native_image_id": candidate.native_image_id,
                                  "native_image_locator": candidate.source_id, "source_file_name": candidate.file_name, "image_path": f"{prefix}/images/{image_id}{extension}",
                                  "image_sha256": _sha(image), "decoded_rgb_sha256": pixel_sha, "width": width, "height": height,
                                  "exif_orientation": orientation, "annotations": [], "catalog_path": f"{source}/class_catalog.json",
                                  "encoded_image_format": image_format,
                                  "filename_matches_encoded_format": extension.lower() in allowed[image_format],
                                  "exif_orientation_status": "unspecified" if orientation == 0 else "specified",
                                  "metadata_path": f"{prefix}/source_metadata/{image_id}.json", "build_eligible": candidate.build_eligible,
                                  "annotation_availability": candidate.annotation_availability, "coverage": candidate.coverage,
                                  "source_profile": {"source_key": source, "revision": "1.0", "annotation_scope": options.get("annotation_scope", "source_defined_objects")},
                                  "original_image": candidate.original_image, "image_provenance": adapter.image_provenance(candidate, image),
                                  "source_provenance": provenance, "split_evidence": candidate.split_evidence,
                                  "annotation_policy": annotation_policy(source, split_options, candidate.objects),
                                  "attribution": {"author": candidate.author, "native_license": candidate.license,
                                      "source_url": candidate.source_url, "image_url": candidate.image_url,
                                      "declared_image_license": split_options.get("image_license"),
                                      "declared_annotation_license": split_options.get("annotation_license"),
                                      "license_evidence_url": split_options.get("license_evidence_url", split_options.get("official_url"))},
                                  "manual_annotation_review": "not_reviewed"}
                        if source == "open_images":
                            native_labels = {str(c["native_category_id"]): c["label"] for c in catalog["classes"]}
                            coverage = candidate.coverage
                            def mapped(label):
                                if label in native_labels.values():
                                    return label
                                if str(label) not in native_labels:
                                    raise CollectionError(f"{image_id}: coverage class missing from boxable catalog: {label}")
                                return native_labels[str(label)]
                            record["coverage"] = {
                                "positive_labels": [mapped(value) for value in coverage["positive_labels"]],
                                "negative_labels": [mapped(value) for value in coverage["negative_labels"]],
                                "hierarchy": {mapped(child): [mapped(parent) for parent in parents] for child, parents in coverage["hierarchy"].items()},
                                "policy_revision": coverage["policy_revision"],
                            }
                        outside = []
                        for number, obj in enumerate(candidate.objects):
                            box = convert_box(obj.values, obj.fmt, width, height, orientation)
                            annotation_id = f"{image_id}_{number:05d}"
                            if _box(box, width, height):
                                outside.append({"annotation_id": annotation_id, "bbox": box, "image_dimensions": [width, height]})
                            key = native_key(obj.category_id, obj.label)
                            if key not in labels:
                                raise CollectionError(f"{image_id}: native class absent from catalog: {key}")
                            role = "ignore" if flag_value(obj.flags.get("ignore")) is True else "group" if flag_value(obj.flags.get("IsGroupOf")) is True else "crowd" if flag_value(obj.flags.get("iscrowd")) is True else "instance"
                            record["annotations"].append({"id": annotation_id, "native_annotation_id": obj.source_id,
                                "native_category_id": obj.category_id, "native_class_name": obj.label, "label": labels[key], "bbox": box,
                                "role": role, "flags": obj.flags, "original": obj.original,
                                "source_bbox": {"format": obj.fmt, "values": obj.values}, "native_record_locator": obj.locator})
                        if outside:
                            record["build_eligible"] = False
                            record["build_exclusion"] = {"code": "invalid_native_geometry", "errors": outside}
                        shutil.copyfile(image, root / record["image_path"])
                        if record["annotation_availability"] == "public":
                            _write(root / prefix / "annotations" / f"{image_id}.json", {"annotation_availability": "public", "annotations": record["annotations"]})
                        _write(root / record["metadata_path"], record)
                        manifest["records"].append(record)
                        partition["collected"] += 1
                        selection = {**receipt, "status": "accepted", "image_id": image_id}
                        if _cohort_check is not None:
                            reason = _cohort_check(record, root)
                            selection["benchmark_status"] = reason["code"] if reason else "selected"
                            if reason:
                                selection["benchmark_detail"] = reason
                            if reason is None and cohort_collected < cohort_target:
                                manifest["benchmark_selection"]["image_ids"].append(image_id)
                                cohort_collected += 1
                                source_selected += 1
                            elif reason is None:
                                selection["benchmark_status"] = "not_needed"
                        manifest["selection_receipts"].append(selection)
                    if _cohort_check is not None:
                        partition["requested"] = partition["collected"]
                        partition["benchmark_selected"] = cohort_collected
                    if partition["collected"] < requested:
                        raise CollectionError(f"{source}/{source_split}: requested={requested}, eligible_available={partition['collected']}, attempted={min(len(candidates), max_attempts)}, max_candidate_attempts={max_attempts}")
                    partition["status"] = "passed"
                    partition["annotation_availability"] = split_options.get("annotation_availability", "public")
                except Exception as exc:
                    partition["status"], partition["error"] = "failed", str(exc)
                    failures.append({"source_dataset": source, "source_split": source_split, "error": str(exc)})
                    if _cohort_check is not None:
                        break
            if _cohort_check is not None and failures:
                break
            if _cohort_check is not None and source_selected != quotas[source]:
                failures.append({"source_dataset": source, "error": f"benchmark candidate exhaustion: requested={quotas[source]}, selected={source_selected}, max_candidate_attempts={max_attempts} per partition"})
                break
        except Exception as exc:
            failures.append({"source_dataset": source, "error": str(exc)})
            if _cohort_check is not None:
                break
    if _cohort_check is not None:
        manifest["requested_counts"] = dict(Counter(r["source_dataset"] for r in manifest["records"]))
        manifest["requested_total"] = len(manifest["records"])
    errors, duplicates = _record_errors(root, manifest)
    failures.extend(errors)
    report = {"passed": not failures, "errors": failures, "partitions": manifest["partitions"], "duplicate_images": duplicates,
              "requested_total": manifest["requested_total"], "actual_total": len(manifest["records"]),
              "all_splits_sampled": bool(manifest["partitions"]) and not failures and all(p["collected"] > 0 for p in manifest["partitions"]),
              "build_eligible_total": sum(record["build_eligible"] for record in manifest["records"]),
              "raw_only_total": sum(not record["build_eligible"] for record in manifest["records"]),
              "invalid_native_geometry_total": sum(record.get("build_exclusion", {}).get("code") == "invalid_native_geometry" for record in manifest["records"]),
              "hidden_gt_total": sum(record["annotation_availability"] == "not_public" for record in manifest["records"]),
              "manual_annotation_review": "not_reviewed", "selection_receipts": manifest["selection_receipts"]}
    _write(root / REPORT, report)
    if failures:
        raise CollectionError(f"Collection failed; no ready manifest published. See {root / REPORT}: {failures}")
    manifest["actual_total"] = len(manifest["records"])
    manifest["build_eligible_total"] = sum(record["build_eligible"] for record in manifest["records"])
    manifest["invalid_native_geometry_total"] = report["invalid_native_geometry_total"]
    manifest["hidden_gt_total"] = report["hidden_gt_total"]
    manifest["validation_status"] = "passed"
    manifest["files"] = _tree(root)
    manifest["content_fingerprint"] = _fingerprint(manifest["files"])
    _write(root / MANIFEST, manifest)
    result = verify_collection(root)
    if not result["passed"]:
        (root / MANIFEST).unlink()
        _write(root / REPORT, result)
        raise CollectionError(f"Collection read-back validation failed: {result['errors']}")
    return manifest
