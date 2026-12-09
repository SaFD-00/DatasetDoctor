"""Anonymous HTTP range ZIP access, nested ZIP access, and bounded TAR sampling."""
from __future__ import annotations
import hashlib
from http.client import IncompleteRead
import io
import json
import shutil
import struct
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from .common import SourceError, Store, safe_relative, write_json, digest


class HTTPRangeFile(io.RawIOBase):
    BLOCK = 256 * 1024

    def __init__(self, url, cache, ctx):
        self.url, self.cache, self.ctx = url, cache, ctx
        self.position = 0
        cache.mkdir(parents=True, exist_ok=True)
        meta = cache / "source.json"
        if ctx.offline:
            if not meta.exists():
                raise SourceError("Offline ZIP index not cached / ZIP 캐시 없음")
            self.info = json.loads(meta.read_text(encoding="utf-8"))
        else:
            request = urllib.request.Request(url + ("&" if "?" in url else "?") + "_annotrepair_size=1",
                headers={"User-Agent": "AnnotRepairCollector/2", "Range": "bytes=0-0"})
            with urllib.request.urlopen(request, timeout=ctx.settings.get("timeout_seconds", 60)) as r:
                content_range = r.headers.get("Content-Range", "")
                if r.status != 206 or "/" not in content_range:
                    raise SourceError("Source does not support HTTP ranges: " + url)
                self.info = {"download_url": url, "size_bytes": int(content_range.split("/")[-1]),
                             "etag": r.headers.get("ETag"), "last_modified": r.headers.get("Last-Modified")}
            if meta.exists():
                old = json.loads(meta.read_text(encoding="utf-8"))
                if any(old.get(k) != self.info.get(k) for k in ("download_url", "size_bytes", "etag")):
                    raise SourceError("Source archive changed; use a fresh raw_dir / 원본 변경 감지")
            write_json(meta, self.info)
        if self.info["download_url"] != url:
            raise SourceError("ZIP cache/source URL mismatch")
        self.size = self.info["size_bytes"]

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position

    def seek(self, offset, whence=0):
        value = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        if value < 0:
            raise OSError("Negative seek")
        self.position = value
        return value

    def _range(self, start, end):
        path = self.cache / f"{start}-{end}.bin"
        expected = end - start + 1
        if path.exists() and path.stat().st_size == expected:
            return path.read_bytes()
        if self.ctx.offline:
            raise SourceError(f"Offline HTTP range not cached: {start}-{end}")
        if expected > self.ctx.settings.get("max_download_gb", 20) * 1024**3:
            raise SourceError("Range exceeds configured download limit")
        url = self.url + ("&" if "?" in self.url else "?") + f"_annotrepair_range={start}-{end}"
        error = None
        for attempt in range(3):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "AnnotRepairCollector/2",
                    "Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"})
                with urllib.request.urlopen(req, timeout=self.ctx.settings.get("timeout_seconds", 60)) as r:
                    cr = r.headers.get("Content-Range", "")
                    if r.status != 206 or cr != f"bytes {start}-{end}/{self.size}":
                        raise SourceError(f"Wrong HTTP range: status={r.status}, {cr}")
                    etag = r.headers.get("ETag")
                    if etag and self.info.get("etag") and etag != self.info["etag"]:
                        raise SourceError("Source changed during range download")
                    data = r.read(expected + 1)
                if len(data) != expected:
                    raise OSError(f"Truncated HTTP range: expected={expected}, received={len(data)}, bytes={start}-{end}")
                tmp = path.with_suffix(".part")
                tmp.write_bytes(data)
                tmp.replace(path)
                return data
            except (OSError, SourceError, IncompleteRead) as exc:
                error = exc
                if isinstance(exc, SourceError) or attempt == 2:
                    break
                time.sleep(attempt + 1)
        raise SourceError(f"Range download failed: {error}")

    def read(self, size=-1):
        if size < 0: size = self.size - self.position
        size = min(size, self.size - self.position)
        if size <= 0: return b""
        start = self.position
        if size < self.BLOCK:
            lo = start // self.BLOCK * self.BLOCK
            hi = min(self.size - 1, max(lo + self.BLOCK - 1, start + size - 1))
            data = self._range(lo, hi)[start-lo:start-lo+size]
        else:
            data = self._range(start, start + size - 1)
        self.position += len(data)
        return data


class SliceFile(io.RawIOBase):
    def __init__(self, parent, start, size):
        self.parent, self.start, self.size, self.position = parent, start, size, 0
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position
    def seek(self, offset, whence=0):
        p = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        if p < 0: raise OSError("Negative nested ZIP seek")
        self.position = p
        return p
    def read(self, size=-1):
        if size < 0: size = self.size - self.position
        size = min(size, self.size - self.position)
        if size <= 0: return b""
        self.parent.seek(self.start + self.position)
        data = self.parent.read(size)
        self.position += len(data)
        return data


class RemoteZipStore(Store):
    def __init__(self, spec, path, cache, ctx):
        self.path, self.cache, self.ctx, self.spec = path, cache, ctx, spec
        self.kind, self.resolved, self.members = "http_range_zip", {}, {}
        self.remote = HTTPRangeFile(spec["url"], cache / "ranges", ctx)
        self.view = self.remote
        self.chain = []
        if spec.get("inner_member"):
            with zipfile.ZipFile(self.view) as outer:
                member = outer.getinfo(safe_relative(spec["inner_member"]))
                if member.compress_type != zipfile.ZIP_STORED:
                    raise SourceError("Nested source ZIP is not stored; refusing a whole-archive download")
                self.remote.seek(member.header_offset)
                header = self.remote.read(30)
                flen, elen = struct.unpack_from("<HH", header, 26)
                self.view = SliceFile(self.remote, member.header_offset + 30 + flen + elen, member.file_size)
                self.chain.append(member.filename)
        with zipfile.ZipFile(self.view) as z:
            self.names = [x.filename for x in z.infolist() if not x.is_dir() and not x.filename.startswith("__MACOSX/")]
        self.index_path = cache / "member_index.json"
        write_json(self.index_path, {"kind": "derived_archive_member_index", "container": self.descriptor(), "members": self.names})

    def descriptor(self):
        return {**self.remote.info, "archive_member_chain": self.chain,
                "storage_type": self.kind, "archive_sha256": None,
                "archive_hash_note": "Only selected ranges downloaded; no whole-archive SHA256 claimed."}

    def fetch(self, requested):
        requested = safe_relative(requested)
        name = self.resolve(self.names, requested)
        self.members[requested] = name
        target = self.destination(name)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(self.view) as z:
                data = z.read(name)  # verifies the member CRC
            tmp = target.with_suffix(target.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(target)
        return target


class StreamTarStore(Store):
    """Fetch the coordinator's selected members without changing sample identity."""
    def __init__(self, spec, path, cache, ctx):
        self.path, self.cache, self.ctx, self.spec = path, cache, ctx, spec
        self.kind, self.members, self.resolved = "http_stream_tar", {}, {}
        self.index_path = cache / "stream_selection.json"

    def descriptor(self):
        return {"download_url": self.spec["url"], "storage_type": self.kind,
                "archive_sha256": None, "archive_hash_note": "Streamed prefix only; individual member hashes are recorded."}

    def prefetch(self, requested):
        requested = list(dict.fromkeys(safe_relative(name) for name in requested))
        if self.index_path.exists():
            old = json.loads(self.index_path.read_text(encoding="utf-8"))
            if old["url"] != self.spec["url"]:
                raise SourceError("TAR cache URL changed")
            for row in old["members"]:
                name, member = row["requested"], row["member"]
                path = self.destination(member)
                if path.exists() and digest(path) == row["sha256"]:
                    self.members[name], self.resolved[name] = member, path
        missing = {name for name in requested if name not in self.resolved}
        if not missing:
            return
        if self.ctx.offline:
            raise SourceError(f"Selected source TAR members not cached: {sorted(missing)}")
        req = urllib.request.Request(self.spec["url"], headers={"User-Agent": "AnnotRepairCollector/2"})
        with urllib.request.urlopen(req, timeout=self.ctx.settings.get("timeout_seconds", 60)) as response:
            if response.status != 200:
                raise SourceError("Partial TAR stream refused")
            with tarfile.open(fileobj=response, mode="r|*") as archive:
                for item in archive:
                    if not item.isfile():
                        continue
                    member = safe_relative(item.name.removeprefix("./"))
                    matching = [name for name in missing if member == name or member.endswith("/" + name)]
                    if not matching:
                        continue
                    target = self.destination(member)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    temporary = target.with_suffix(target.suffix + ".part")
                    with archive.extractfile(item) as source, temporary.open("wb") as destination:
                        shutil.copyfileobj(source, destination)
                    temporary.replace(target)
                    for name in matching:
                        self.members[name], self.resolved[name] = member, target
                        missing.remove(name)
                    if not missing:
                        break
        write_json(self.index_path, {"url": self.spec["url"], "selection_order": "coordinator_selected_native_ids",
            "members": [{"requested": name, "member": self.members[name], "sha256": digest(path)}
                        for name, path in sorted(self.resolved.items())]})
        if missing:
            raise SourceError(f"Selected source TAR members absent: {sorted(missing)}")

    def fetch(self, requested):
        self.prefetch([requested])
        return self.resolved[requested]
