"""Byte-only verification of the self-contained benchmark tree.

This module never imports collectors or reads generation metadata as JSON.
"""
from __future__ import annotations

import re
from pathlib import Path, PurePosixPath

from .common import digest, file_sha256, load_json

MANIFEST_FORMAT = "annotrepair-collected-dataset-manifest-v1"
MANIFEST_NAME = "dataset_manifest.json"


class DatasetVerificationError(ValueError):
    def __init__(self, message: str, report: dict):
        super().__init__(message)
        self.report = {**report, "status": "failed", "error": message}


def verify_dataset(dataset: str | Path) -> dict:
    """Verify every tree member, including files outside the selected episodes.

    The explicit procedural fixture format keeps its existing mutable test-data
    contract. Operational benchmarks always require the embedded hash manifest.
    """
    root = Path(dataset).resolve()
    report = {"dataset": str(root), "status": "passed"}
    try:
        config_path = root / "benchmark.json"
        if config_path.is_symlink():
            raise ValueError("Dataset benchmark.json must not be a symlink")
        config = load_json(config_path)
        if config.get("scale", {}).get("id") == "fixture" and not (root / "input").exists():
            return {**report, "mode": "procedural_fixture", "binding": {
                "mode": "procedural_fixture", "source_config_fingerprint": digest(config)}}
        manifest_path = root / MANIFEST_NAME
        if manifest_path.is_symlink():
            raise ValueError("Dataset manifest must not be a symlink")
        manifest = load_json(manifest_path)
        if manifest.get("format") != MANIFEST_FORMAT:
            raise ValueError(f"Dataset manifest format must be {MANIFEST_FORMAT!r}")
        expected = manifest.get("files")
        if not isinstance(expected, dict) or not expected:
            raise ValueError("Dataset manifest files must be a nonempty hash mapping")
        for relative, checksum in expected.items():
            path = PurePosixPath(relative)
            if (not relative or path.is_absolute() or ".." in path.parts or "\\" in relative
                    or str(path) != relative or relative == MANIFEST_NAME):
                raise ValueError(f"Unsafe dataset manifest path: {relative!r}")
            if not isinstance(checksum, str) or not re.fullmatch(r"[0-9a-f]{64}", checksum):
                raise ValueError(f"Invalid sha256 for dataset member {relative!r}")
        if digest(expected) != manifest.get("tree_sha256"):
            raise ValueError("Dataset manifest file list does not match tree_sha256")
        actual = {}
        for path in sorted(root.rglob("*")):
            relative = path.relative_to(root).as_posix()
            if path.is_symlink():
                raise ValueError(f"Dataset symlink is forbidden: {relative}")
            if path.is_dir():
                continue
            if not path.is_file():
                raise ValueError(f"Dataset member is not a regular file: {relative}")
            if relative != MANIFEST_NAME:
                actual[relative] = file_sha256(path)
        missing = sorted(expected.keys() - actual.keys())
        unexpected = sorted(actual.keys() - expected.keys())
        changed = sorted(p for p in expected.keys() & actual.keys() if expected[p] != actual[p])
        report.update(missing=missing, unexpected=unexpected, changed=changed)
        if missing or unexpected or changed:
            raise ValueError(f"Dataset tree verification failed: missing={missing}, unexpected={unexpected}, changed={changed}")
        policy = manifest.get("source_policy_fingerprint")
        if not isinstance(policy, str) or not re.fullmatch(r"[0-9a-f]{64}", policy):
            raise ValueError("Dataset manifest requires source_policy_fingerprint")
        binding = {"manifest_sha256": file_sha256(manifest_path), "tree_sha256": manifest["tree_sha256"],
                   "source_policy_fingerprint": policy,
                   "collection_fingerprint": manifest.get("collection_fingerprint")}
        return {**report, "mode": "collected_benchmark", "verified_files": len(actual), "binding": binding}
    except (ValueError, OSError, KeyError, TypeError) as error:
        raise DatasetVerificationError(f"{type(error).__name__}: {error}", report) from error
