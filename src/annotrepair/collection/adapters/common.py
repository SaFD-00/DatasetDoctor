"""Shared IO and coordinate conversion; no prediction or label repair."""
from __future__ import annotations

import hashlib
from html.parser import HTMLParser
import io
import json
import math
import shutil
import tarfile
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
import struct
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath


class SourceError(RuntimeError):
    pass


class CandidateUnavailable(SourceError):
    """A specific remote candidate is permanently missing or outside the rights policy."""

    def __init__(self, reason, url, status):
        self.reason, self.url, self.status = reason, url, status
        super().__init__(f"{reason}: {url} (status={status})")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    temporary.replace(path)


def safe_relative(value: str) -> str:
    value = str(value).replace("\\", "/")
    p = PurePosixPath(value)
    if p.is_absolute() or ".." in p.parts or not p.parts or ":" in p.parts[0]:
        raise SourceError(f"Unsafe relative source path: {value}")
    return str(p)


class _DriveDownloadForm(HTMLParser):
    def __init__(self):
        super().__init__()
        self.action = None
        self.fields = {}
        self.active = False

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if tag == "form" and attributes.get("id") == "download-form":
            self.action = attributes.get("action")
            self.active = True
        elif self.active and tag == "input" and attributes.get("type") == "hidden":
            self.fields[attributes.get("name")] = attributes.get("value", "")

    def handle_endtag(self, tag):
        if tag == "form":
            self.active = False


def _open_download(url, timeout):
    headers = {"User-Agent": "AnnotRepairCollector/1.0"}
    response = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout)
    if urllib.parse.urlparse(url).hostname != "drive.usercontent.google.com" or "text/html" not in response.headers.get("Content-Type", ""):
        return response
    with response:
        page = response.read(65537)
    if len(page) > 65536:
        raise SourceError(f"Google Drive download response is not an archive or a supported confirmation page: {url}")
    form = _DriveDownloadForm()
    form.feed(page.decode("utf-8", errors="replace"))
    parsed = urllib.parse.urlparse(form.action or "")
    if parsed.scheme != "https" or parsed.hostname != "drive.usercontent.google.com" or parsed.path != "/download" or not form.fields.get("id"):
        raise SourceError(f"Google Drive archive unavailable (no publisher download confirmation form): {url}")
    confirmed = form.action + "?" + urllib.parse.urlencode(form.fields)
    response = urllib.request.urlopen(urllib.request.Request(confirmed, headers=headers), timeout=timeout)
    if "text/html" in response.headers.get("Content-Type", ""):
        response.close()
        raise SourceError(f"Google Drive archive unavailable after download confirmation: {url}")
    return response


def download(url: str, target: Path, *, offline=False, timeout=45, max_gb=20, candidate_asset=False):
    if target.is_file() and target.stat().st_size:
        return target
    if offline or not url:
        raise SourceError(f"Cached source missing / 캐시 없음: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    print(f"  download: {url} -> {target}", flush=True)
    last = None
    for attempt in range(2):
        try:
            with _open_download(url, timeout) as response:
                length = int(response.headers.get("Content-Length", 0))
                if response.status == 206:
                    raise SourceError("Unexpected partial response to full download; refusing truncated source.")
                if length and length > max_gb * 1024**3:
                    raise SourceError(f"파일 크기가 max_download_gb={max_gb} 한도를 넘습니다.")
                if length and length + 512 * 1024**2 > shutil.disk_usage(target.parent).free:
                    raise SourceError("다운로드를 위한 디스크 공간이 부족합니다.")
                total = 0
                checkpoint = 0
                with partial.open("wb") as f:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
                        total += len(chunk)
                        if total > max_gb * 1024**3:
                            raise SourceError("다운로드 크기 한도를 넘었습니다.")
                        if total - checkpoint >= 128 * 1024**2:
                            print(f"    {total / 1024**3:.2f} GiB", flush=True)
                            checkpoint = total
                if not total or (length and total != length):
                    raise SourceError(f"불완전 다운로드: {total}/{length} bytes")
            partial.replace(target)
            return target
        except (OSError, ValueError, SourceError) as exc:
            last = exc
            partial.unlink(missing_ok=True)
            if candidate_asset and isinstance(exc, urllib.error.HTTPError) and exc.code in (404, 410):
                raise CandidateUnavailable("remote_not_found", url, exc.code) from exc
            if isinstance(exc, SourceError):
                break
            if attempt == 0:
                time.sleep(1)
    raise SourceError(f"Download failed / 다운로드 실패: {url}\n{last}")


class Context:
    def __init__(self, root: Path, options: dict, settings: dict, offline=False):
        self.root = root
        self.options = options
        self.settings = settings
        self.offline = offline
        root.mkdir(parents=True, exist_ok=True)
        self._hashes = {}
        self.annotation_origin = None
        self._stores = {}

    def path(self, value):
        p = Path(value)
        return p if p.is_absolute() else self.root / p

    def get(self, key, *, required=True):
        spec = self.options.get(key)
        if not spec:
            if required:
                raise SourceError(f"config.yaml: {key} 설정이 필요합니다.")
            return None
        if isinstance(spec, str):
            spec = {"path": spec}
        path = self.path(spec["path"])
        if path.is_dir():
            return path
        return download(spec.get("url"), path, offline=self.offline,
                        timeout=self.settings.get("timeout_seconds", 45),
                        max_gb=self.settings.get("max_download_gb", 20))

    def fingerprint(self, path):
        key = str(path)
        if key not in self._hashes:
            if path.is_dir():
                h = hashlib.sha256()
                for child in sorted(p for p in path.rglob("*") if p.is_file()):
                    h.update(child.relative_to(path).as_posix().encode())
                    h.update(bytes.fromhex(digest(child)))
                self._hashes[key] = h.hexdigest()
            else:
                self._hashes[key] = digest(path)
        try:
            name = path.relative_to(self.root).as_posix()
        except ValueError:
            name = path.name
        return {"file": name, "sha256": self._hashes[key]}

    def asset(self, path):
        try:
            name = path.relative_to(self.root).as_posix()
            scope = "dataset_raw_directory"
        except ValueError:
            name, scope = path.name, "externally_configured_asset"
        result = {"file": name, "path_scope": scope}
        if path.is_file():
            result["size_bytes"] = path.stat().st_size
        for key in ("annotation", "images_archive", "classes", "image_info"):
            spec = self.options.get(key)
            if isinstance(spec, dict) and self.path(spec["path"]) == path:
                result["download_url"] = spec.get("url")
        return result

    def annotation(self):
        member = self.options.get("annotation_member")
        if not member:
            path = self.get("annotation")
            self.annotation_origin = self.asset(path)
            return path
        store = self.store("annotation")
        extracted = store.fetch(member)
        self.annotation_origin = {"container": self.store_asset(store), "member": store.members[member]}
        return extracted

    def store_asset(self, store):
        return store.descriptor() if hasattr(store, "descriptor") else self.asset(store.path)

    def store(self, key):
        from .network import RemoteZipStore, StreamTarStore
        if key in self._stores:
            return self._stores[key]
        spec = self.options[key]
        if isinstance(spec, str):
            spec = {"path": spec}
        path = self.path(spec["path"])
        for existing in self._stores.values():
            if existing.path == path:
                self._stores[key] = existing
                return existing
        asset_identity = {"path": str(path.resolve()), "url": spec.get("url"),
                          "inner_member": spec.get("inner_member"), "version": self.options.get("version")}
        if path.exists():
            stat = path.stat()
            asset_identity["local_stat"] = [stat.st_size, stat.st_mtime_ns]
        asset_token = hashlib.sha256(json.dumps(asset_identity, sort_keys=True).encode()).hexdigest()[:24]
        cache = self.root / "cache" / asset_token
        if spec.get("remote_zip") and not path.exists():
            store = RemoteZipStore(spec, path, cache, self)
        elif spec.get("stream_tar") and not path.exists():
            store = StreamTarStore(spec, path, cache, self)
        else:
            store = Store(self.get(key), cache)
        self._stores[key] = store
        return store

    def images(self):
        if self.options.get("images_dir"):
            p = self.path(self.options["images_dir"])
            if not p.is_dir():
                raise SourceError(f"이미지 폴더가 없습니다: {p}")
            return Store(p, self.root / "cache" / "images")
        if self.options.get("images_archive"):
            return self.store("images_archive")
        return None


class Store:
    """Read selected members only. ZIPs are not fully extracted; TARs are scanned in batches."""
    def __init__(self, path: Path, cache: Path, password=None):
        self.path, self.cache = path, cache
        self.password = password.encode() if password else None
        self.resolved = {}
        self.members = {}
        if path.is_dir():
            self.kind = "directory"
            self.names = [p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()]
        elif zipfile.is_zipfile(path):
            self.kind = "zip"
            with zipfile.ZipFile(path) as z:
                self.names = [n for n in z.namelist() if not n.endswith("/") and not n.startswith("__MACOSX/")]
        elif tarfile.is_tarfile(path):
            self.kind = "tar"
            self.names = None
        else:
            raise SourceError(f"ZIP/TAR/폴더 형식이 아닙니다: {path}")

    @staticmethod
    def resolve(names, requested):
        requested = safe_relative(requested)
        exact = [n for n in names if n == requested]
        matches = exact or [n for n in names if n.endswith("/" + requested)]
        if len(matches) != 1:
            raise SourceError(f"원본 경로 매칭 실패/중복: {requested}, matches={len(matches)}")
        return matches[0]

    def destination(self, name):
        # A flat cache avoids Windows MAX_PATH issues and archive path traversal.
        return self.cache / (hashlib.sha256(name.encode()).hexdigest()[:24] + PurePosixPath(name).suffix)

    def prefetch(self, requested):
        requested = list(dict.fromkeys(safe_relative(x) for x in requested))
        if self.kind == "zip":
            with zipfile.ZipFile(self.path) as z:
                for key in requested:
                    name = self.resolve(self.names, key)
                    self.members[key] = name
                    target = self.destination(name)
                    if not target.exists():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        tmp = target.with_suffix(target.suffix + ".part")
                        with z.open(name, pwd=self.password) as src, tmp.open("wb") as dst:
                            shutil.copyfileobj(src, dst)
                        tmp.replace(target)
            return
        if self.kind != "tar":
            return
        missing = [n for n in requested if n not in self.resolved]
        if not missing:
            return
        found = {n: [] for n in missing}
        print(f"  scan TAR once for {len(missing)} selected candidates: {self.path.name}", flush=True)
        with tarfile.open(self.path, "r|*") as t:
            for item in t:
                if not item.isfile():
                    continue
                name = safe_relative(item.name.removeprefix("./"))
                keys = [n for n in missing if name == n or name.endswith("/" + n)]
                if not keys:
                    continue
                target = self.destination(name)
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.exists():
                    with t.extractfile(item) as src, target.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                for key in keys:
                    found[key].append((target, name))
        for key, paths in found.items():
            if len(paths) == 1:
                self.resolved[key], self.members[key] = paths[0]
            elif len(paths) > 1:
                raise SourceError(f"TAR 안에 중복된 상대경로가 있습니다: {key}")

    def fetch(self, requested):
        requested = safe_relative(requested)
        if self.kind == "tar":
            self.prefetch([requested])
            if requested not in self.resolved:
                raise SourceError(f"TAR에 파일이 없습니다: {requested}")
            return self.resolved[requested]
        name = self.resolve(self.names, requested)
        self.members[requested] = name
        if self.kind == "directory":
            return self.path / name
        target = self.destination(name)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(self.path) as z, z.open(name, pwd=self.password) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        return target

    def list(self, suffix):
        if self.names is None:
            with tarfile.open(self.path) as t:
                self.names = [m.name.removeprefix("./") for m in t.getmembers() if m.isfile()]
        return [n for n in self.names if n.lower().endswith(suffix)]


def exif_point(x, y, width, height, orientation, inverse=False):
    if inverse:
        return {1:(x,y), 2:(width-x,y), 3:(width-x,height-y), 4:(x,height-y),
                5:(y,x), 6:(y,height-x), 7:(width-y,height-x), 8:(width-y,x)}[orientation]
    return {1:(x,y), 2:(width-x,y), 3:(width-x,height-y), 4:(x,height-y),
            5:(y,x), 6:(height-y,x), 7:(height-y,width-x), 8:(y,width-x)}[orientation]


def convert_box(values, fmt, width, height, exif_orientation=1):
    v = [float(x) for x in values]
    if len(v) != 4 or not all(math.isfinite(x) for x in v):
        raise SourceError(f"Invalid box: {values}")
    if fmt == "xywh_pixels":
        return v
    if fmt == "xywh_pixels_exif":
        x, y, w, h = v
        orientation = exif_orientation or 1
        points = [exif_point(px, py, width, height, orientation, inverse=True)
                  for px, py in ((x, y), (x+w, y), (x, y+h), (x+w, y+h))]
        x1, y1 = min(p[0] for p in points), min(p[1] for p in points)
        return [x1, y1, max(p[0] for p in points)-x1, max(p[1] for p in points)-y1]
    if fmt in ("cxcywh_normalized", "cxcywh_normalized_exif", "cxcywh_normalized_6dp", "cxcywh_normalized_exif_6dp"):
        oriented = fmt in ("cxcywh_normalized_exif", "cxcywh_normalized_exif_6dp")
        if exif_orientation == 0:
            exif_orientation = 1  # Publisher's unspecified orientation keeps encoded-image axes.
        sw, sh = (height, width) if oriented and exif_orientation in (5,6,7,8) else (width,height)
        cx, cy, bw, bh = v
        edges = [cx-bw/2, cy-bh/2, cx+bw/2, cy+bh/2]
        if fmt.endswith("_6dp"):
            # Six-decimal rounded center and extent give an edge uncertainty
            # of 0.5e-6 + 0.25e-6. Only that boundary uncertainty is clamped.
            edges = [0.0 if -7.5e-7 <= x < 0 else 1.0 if 1 < x <= 1 + 7.5e-7 else x for x in edges]
        x1,y1,x2,y2 = edges[0]*sw,edges[1]*sh,edges[2]*sw,edges[3]*sh
        if oriented:
            pts = [exif_point(x,y,width,height,exif_orientation,inverse=True)
                   for x,y in ((x1,y1),(x2,y1),(x1,y2),(x2,y2))]
            x1,y1,x2,y2 = min(p[0] for p in pts),min(p[1] for p in pts),max(p[0] for p in pts),max(p[1] for p in pts)
        x1 = 0.0 if abs(x1)<1e-9 else x1
        y1 = 0.0 if abs(y1)<1e-9 else y1
        return [x1,y1,x2-x1,y2-y1]
    if fmt in ("xyxy_pixels", "xyxy_normalized", "xyxy_voc_1based_inclusive", "xyxy_matlab_intrinsic"):
        x1, y1, x2, y2 = v
        if fmt == "xyxy_normalized":
            x1, x2, y1, y2 = x1 * width, x2 * width, y1 * height, y2 * height
        if fmt == "xyxy_voc_1based_inclusive":
            return [x1 - 1, y1 - 1, x2 - x1 + 1, y2 - y1 + 1]
        if fmt == "xyxy_matlab_intrinsic":
            # MATLAB imshow/ginput: image outer corner=(0.5,0.5), pixel center=(1,1).
            # Translate spatial points to the common image-outer-corner origin (0,0).
            return [x1 - 0.5, y1 - 0.5, x2 - x1, y2 - y1]
        return [x1, y1, x2 - x1, y2 - y1]
    raise SourceError(f"확인되지 않은 좌표 규칙: {fmt}")


@dataclass
class Object:
    label: str
    category_id: object
    values: list
    fmt: str
    original: object
    source_id: object = None
    locator: str = ""
    flags: dict = field(default_factory=dict)
    category_definition: dict = field(default_factory=dict)


_NATIVE_ID_UNSET = object()


@dataclass
class Candidate:
    source_id: str
    file_name: str
    objects: list[Object]
    original_image: object = None
    expected_size: tuple | None = None
    image_url: str | None = None
    source_url: str | None = None
    author: str | None = None
    license: dict = field(default_factory=dict)
    original_extension: str | None = None
    # Some adapters report malformed records as rejected candidates, never delete individual boxes.
    error: str | None = None
    split_evidence: dict = field(default_factory=dict)
    native_image_id: object = _NATIVE_ID_UNSET
    annotation_availability: str = "public"
    build_eligible: bool = True
    coverage: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.native_image_id is _NATIVE_ID_UNSET:
            self.native_image_id = self.source_id



class Adapter:
    def __init__(self, ctx):
        self.ctx = ctx
        self.annotation_path = None
        self.store = None

    def load(self):
        raise NotImplementedError

    def catalog(self):
        if not hasattr(self, "_catalog"):
            raise SourceError(f"Full source class catalog unavailable: {type(self).__module__}")
        return self._catalog

    def raw_candidates(self, marker=None):
        """Image-only native partition; no public annotations are synthesized."""
        self.store = self.ctx.images()
        if self.store is None:
            raise SourceError(f"Image-only split has no image archive/directory: {self.ctx.options.get('split')}")
        result = []
        names = sorted(set(self.store.list(".jpg") + self.store.list(".jpeg") + self.store.list(".png")))
        for name in names:
            if marker and marker not in "/" + name:
                continue
            sid = PurePosixPath(name).stem
            result.append(Candidate(sid, name, [], {"native_image_member": name},
                annotation_availability="not_public", build_eligible=False,
                split_evidence={"observed_split": self.ctx.options["split"],
                    "basis": "native_image_archive_partition", "membership_verified": True,
                    "member": name}))
        if not result:
            raise SourceError(f"No image members for source split={self.ctx.options.get('split')}, marker={marker}")
        return result

    def prepare_candidate(self, c):
        """Lazy per-image labels/attribution; called only for attempted images."""
        return c

    def prefetch(self, candidates):
        if self.store:
            self.store.prefetch([c.file_name for c in candidates if not c.error])

    def image(self, c):
        if self.store:
            return self.store.fetch(c.file_name)
        if not c.image_url:
            raise SourceError(f"원본 이미지 경로/URL이 없습니다: {c.source_id}")
        ext = c.original_extension or PurePosixPath(c.file_name).suffix
        if not ext:
            raise SourceError(f"원본 확장자가 없습니다: {c.file_name}")
        identity = [self.ctx.options.get("version"), self.ctx.options.get("split"),
                    self.ctx.options.get("subset"), c.native_image_id]
        token = hashlib.sha256(json.dumps(identity, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:24]
        target = self.ctx.root / "cache" / "images" / (token + ext)
        return download(c.image_url, target, offline=self.ctx.offline,
                        timeout=self.ctx.settings.get("timeout_seconds", 45),
                        max_gb=self.ctx.settings.get("max_download_gb", 20), candidate_asset=True)

    def image_provenance(self, c, path):
        value = {"sha256": digest(path), "size_bytes": path.stat().st_size}
        if self.store:
            value.update({"container": self.ctx.store_asset(self.store),
                          "member": self.store.members.get(c.file_name, c.file_name),
                          "storage_type": self.store.kind})
        else:
            value.update({"download_url": c.image_url, "storage_type": "download"})
        return value

    def split_verification(self, dataset, c):
        declared = self.ctx.options.get("split")
        evidence = dict(c.split_evidence)
        origin = self.ctx.annotation_origin or self.ctx.asset(self.annotation_path)
        location = origin.get("member", origin.get("file", ""))
        locations = [location, c.file_name]
        if self.store:
            locations.append(self.store.members.get(c.file_name, ""))
        if isinstance(c.original_image, dict):
            locations.extend(str(c.original_image.get(k, "")) for k in ("annotation_member", "coco_url"))
        # Only recognized source-native partition markers count as path evidence.
        import re
        patterns = {
            "coco": r"(?:instances_|image_info_|/)(train2017|val2017|test2017)(?:[/.]|$)",
            "kitti": r"(?:^|/)(training|testing)/",
            "visdrone": r"VisDrone2019-DET-(train|val|test-dev)(?:/|$)",
            "dfg": r"(?:^|/)(train|val|test)\.json$",
            "gwhd": r"(?:^|/)(competition_train|competition_val|competition_test)\.csv$",
            "deepfruits": r"(?:^|/)(train|test)_RGB\.txt$",
            "open_images": r"(?:^|/)(train|validation|test)-images-with-rotation\.csv$",
        }
        observed = evidence.get("observed_split")
        if not observed and dataset in patterns:
            for value in locations:
                match = re.search(patterns[dataset], value)
                if match:
                    observed = match.group(1)
                    evidence = {"observed_split": observed, "basis": "native_partition_path",
                                "location": value, "membership_verified": False}
                    break
        aliases = {"validation": "val", "training": "train", "testing": "test",
                   "competition_train": "train", "competition_test": "test",
                   "train_RGB": "train", "test_RGB": "test"}
        normalize = lambda x: aliases.get(x, x)
        if observed and normalize(declared) != normalize(observed):
            raise SourceError(f"split 불일치: declared={declared}, source={observed}; {evidence}")
        if dataset in ("taco","fruits") and declared in ("source_unsplit", "unsplit"):
            status = "not_applicable"
        else:
            status = "verified" if evidence.get("membership_verified") else "unverified"
        return {"declared_split": declared, "status": status,
                "partition_consistency": "passed" if observed else "unverified",
                "evidence": evidence or None,
                "note": "Path consistency alone does not independently verify split membership."}

    def provenance(self):
        if not self.annotation_path:
            return None
        value = self.ctx.fingerprint(self.annotation_path)
        value["origin"] = self.ctx.annotation_origin or self.ctx.asset(self.annotation_path)
        if self.ctx.options.get("annotation_member"):
            value["original_archive_member"] = self.ctx.annotation_origin["member"]
            spec = self.ctx.options.get("annotation")
            if isinstance(spec, dict):
                value["original_asset_name"] = Path(spec["path"]).name
        return value


class CocoAdapter(Adapter):
    def load(self):
        self.annotation_path = self.ctx.annotation()
        with self.annotation_path.open(encoding="utf-8-sig") as f:
            d = json.load(f)
        if not isinstance(d, dict) or "images" not in d or (not self.ctx.options.get("raw_only") and not all(k in d for k in ("annotations", "categories"))):
            raise SourceError("COCO images/annotations/categories 구조가 아닙니다.")
        catalog_data = d.get("categories")
        if catalog_data is None and self.ctx.options.get("catalog_annotation"):
            catalog_ctx = Context(self.ctx.root, {**self.ctx.options,
                "annotation": self.ctx.options["catalog_annotation"],
                "annotation_member": self.ctx.options.get("catalog_annotation_member")},
                self.ctx.settings, self.ctx.offline)
            path = catalog_ctx.annotation()
            catalog_data = json.loads(path.read_text(encoding="utf-8-sig"))["categories"]
        if catalog_data is None:
            raise SourceError("COCO-style source requires a full category catalog, including raw-only splits")
        if self.ctx.options.get("catalog_annotation_members"):
            full_categories = {}
            for member in self.ctx.options["catalog_annotation_members"]:
                catalog_ctx = Context(self.ctx.root, {**self.ctx.options, "annotation_member": member},
                                      self.ctx.settings, self.ctx.offline)
                catalog_path = catalog_ctx.annotation()
                source_categories = json.loads(catalog_path.read_text(encoding="utf-8-sig"))["categories"]
                for category in source_categories:
                    key = json.dumps([type(category["id"]).__name__, category["id"]], ensure_ascii=False)
                    if key in full_categories and full_categories[key] != category:
                        raise SourceError(f"Conflicting source category definitions across archive partitions: {key}")
                    full_categories[key] = category
            catalog_data = [full_categories[key] for key in sorted(full_categories)]
        self._catalog = [{"native_category_id": c["id"], "name": c["name"], "category_definition": c}
                         for c in catalog_data]
        categories = {c["id"]: c for c in catalog_data}
        licenses = {v["id"]: v for v in d.get("licenses", [])}
        grouped = {}
        for i, a in enumerate(d.get("annotations", [])):
            grouped.setdefault(a["image_id"], []).append((i, a))
        self.store = self.ctx.images()
        result = []
        for im in d["images"]:
            rows = grouped.get(im["id"], [])
            objects, error = [], None
            for index, a in rows:
                cat = categories.get(a.get("category_id"))
                if cat is None or "bbox" not in a:
                    error = "원본 객체의 category 또는 bbox가 없습니다."
                    continue
                label = cat["name"]
                ignored = flag_value(a.get("ignore")) is True or label.lower() in ("ignored", "ignore", "dontcare")
                objects.append(Object(label, a["category_id"], a["bbox"], "xywh_pixels", a,
                                      a.get("id"), f"annotations[{index}]",
                                      {"ignore": ignored, "iscrowd": a.get("iscrowd"),
                                       "difficult": a.get("difficult")}, cat))
            lic = licenses.get(im.get("license"), {})
            url_field = self.ctx.options.get("image_url_field", "coco_url")
            url = im.get(url_field)
            result.append(Candidate(str(im["id"]), im["file_name"], objects, im,
                                    (im["width"], im["height"]), url,
                                    im.get("flickr_url") or url,
                                    im.get("author") or im.get("creator"), lic, error=error,
                                    native_image_id=im["id"],
                                    annotation_availability="not_public" if self.ctx.options.get("raw_only") else "public",
                                    build_eligible=not self.ctx.options.get("raw_only")))
        return result


def flag_value(value):
    """Missing/unknown is null, never silently false; textual zero is false."""
    if value is True or value == 1 or value == "1":
        return True
    if value is False or value == 0 or value == "0":
        return False
    return None


def annotation_policy(dataset, options, objects):
    meanings = {
        "ignore": "Collector eligibility flag; source-specific excluded region/object. Preserved, not deleted.",
        "iscrowd": "Source COCO-style crowd flag; not equated to Open Images IsGroupOf or difficult.",
        "IsGroupOf": "Open Images group box covering multiple touching, occluding instances; retained as one source box.",
        "difficult": "Source difficulty marker (e.g. VOC XML); preserved without dropping or relabelling the object.",
        "IsOccluded": "Open Images source occlusion marker.",
        "IsTruncated": "Open Images source truncation marker.",
        "IsDepiction": "Open Images depiction rather than a physical instance marker.",
        "IsInside": "Open Images source inside marker.",
        "truncated": "Source truncation value; numeric/string encoding preserved.",
        "occluded": "Source occlusion value; numeric encoding preserved.",
    }
    rules = {
        **{key: "ignore=true for explicit source ignore=1 or category names ignore/ignored/dontcare; crowd and difficult alone do not mark collector ignore." for key in ("coco", "taco", "dfg")},
        "kitti": "ignore=true for DontCare regions.",
        "visdrone": "ignore=true for category 0 (ignored regions), 11 (others), or source score 0.",
        "open_images": "IsGroupOf is retained; it is not converted to iscrowd or ignore.",
        "pet": "Boxes describe heads; class is the associated source breed label. difficult is retained.",
        "wgisd": "Original class is uva (grape clusters); YOLO coordinates refer to encoded image pixels.",
        "fruits": "YOLO coordinates refer to the EXIF-oriented image; inverse EXIF maps boxes to encoded pixels. Original bytes are retained.",
        "rdd": "Use XML xmin/ymin/xmax/ymax directly as the publisher's OpenCV tutorial does; do not infer a 1-based shift from the XML extension. Damage codes are retained.",
    }
    return {
        "target_scope": options.get("annotation_scope", "source_defined_objects"),
        "source_bbox_formats": sorted({obj.fmt for obj in objects}),
        "source_bbox_conventions": {fmt: {
            "xywh_pixels": "Source pixel x,y,width,height; retained without scaling.",
            "xywh_pixels_exif": "Source pixel x,y,width,height on the publisher's EXIF-oriented image; inverse EXIF maps all corners to encoded pixels.",
            "xyxy_pixels": "Source pixel x1,y1,x2,y2; width=x2-x1, height=y2-y1.",
            "xyxy_normalized": "Source x1,y1,x2,y2 normalized to [0,1]; multiply by actual image width/height.",
            "xyxy_voc_1based_inclusive": "Source 1-based inclusive extrema; x=xmin-1, y=ymin-1, width=xmax-xmin+1.",
            "xyxy_matlab_intrinsic": "Source MATLAB intrinsic coordinates; subtract 0.5 from x1/y1, width=x2-x1.",
            "cxcywh_normalized": "Source YOLO center box normalized by encoded image dimensions.",
            "cxcywh_normalized_exif": "Source YOLO box normalized by EXIF-oriented dimensions; inverse EXIF maps to encoded pixels.",
            "cxcywh_normalized_6dp": "Six-decimal source YOLO center/extent; image-edge excess within 7.5e-7 normalized rounding uncertainty is clamped to the boundary, native text retained.",
            "cxcywh_normalized_exif_6dp": "Six-decimal source YOLO center/extent; bound edge rounding uncertainty before inverse EXIF to encoded pixels; native text retained."
        }[fmt] for fmt in sorted({obj.fmt for obj in objects})},
        "output_bbox": {"format": "xywh", "units": "original_image_pixels",
                        "origin": "top_left_outer_corner_0_0", "pixel_center": [0.5, 0.5]},
        "flag_meanings": {key: meanings.get(key, "Source-specific attribute; retain original encoding, no inferred semantics.")
                          for key in sorted({k for obj in objects for k in obj.flags})},
        "source_specific_rule": rules.get(dataset, "See raw flags and original_annotation; no additional evaluation semantics inferred."),
        "collection_handling": {"special_objects": "retain all source records for an accepted image",
                                "only_ignored_image": "retain source image and all annotations; benchmark eligibility determined by scored units",
                                "invalid_bbox": "retain finite positive-extent boxes outside the image as raw annotations and exclude the image from benchmark building; malformed boxes fail collection; only declared six-decimal boundary uncertainty is clamped",
                                "missing_flag": "null in special_annotations; see raw flags and original_annotation"},
        "evaluation_handling": "Source profile evaluator interprets preserved native flags; collection does not drop source annotations.",
        "source_policy_reference": options.get("annotation_policy_url") or options.get("official_url"),
        "manual_annotation_review": "not_reviewed",
    }
