"""Dashboard-only access to explicitly selected dataset references; never used by agents."""
from __future__ import annotations

from pathlib import Path
import re

from .common import contained_path, digest, file_sha256, load_json
from .observability import ReplaySession
from .path_contract import layout
from .schemas import validate_annotations


class ReferenceStore:
    """Read a reference only after binding the dataset input and image to a session."""

    def __init__(self, dataset: str | Path):
        self.root = Path(dataset).resolve()
        if not self.root.is_dir():
            raise ValueError(f"Dashboard dataset is not a directory: {self.root}")

    def _path(self, relative: str) -> Path:
        path = contained_path(self.root, relative)
        current = self.root
        for part in Path(relative).parts:
            current /= part
            if current.is_symlink():
                raise ValueError(f"Symlink is not allowed in dashboard dataset: {current}")
        return path

    def load_reference(self, session: ReplaySession) -> dict:
        public = session.public_input
        if public is None:
            raise ValueError(f"No session.json input for GT binding: {session.descriptor['id']}")
        episode = public.get("episode_id")
        if (not isinstance(episode, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", episode)):
            raise ValueError(f"Invalid episode ID for GT: {episode!r}")
        paths = layout(self.root)
        input_path = self._path(f"{paths['input']}/episodes/{episode}/input.json")
        dataset_input = load_json(input_path)
        if digest(dataset_input) != digest(public):
            raise ValueError(f"GT dataset input does not match recorded input for {episode}: {input_path}")
        image_path = self._path(f"{paths['input']}/{public['image']['file']}")
        expected_image = session.descriptor.get("image_sha256")
        if not expected_image or file_sha256(image_path) != expected_image:
            raise ValueError(f"GT dataset image SHA-256 does not match recorded image for {episode}: {image_path}")
        reference_path = self._path(f"{paths['ground_truth']}/episodes/{episode}/reference.json")
        reference = load_json(reference_path)
        if (not isinstance(reference, dict) or reference.get("episode_id") != episode
                or reference.get("image_id") != public["image"]["id"]):
            raise ValueError(f"GT reference episode/image binding mismatch for {episode}: {reference_path}")
        fingerprint = session.descriptor.get("reference_fingerprint")
        if fingerprint is not None and digest(reference) != fingerprint:
            raise ValueError(f"GT reference fingerprint mismatch for {episode}: {reference_path}")
        state = reference.get("state")
        if not isinstance(state, dict) or set(state) != {"annotations"}:
            raise ValueError(f"GT reference state must contain only annotations for {episode}: {reference_path}")
        validate_annotations(state["annotations"], public)
        scope = reference.get("scope", {})
        if not isinstance(scope, dict):
            raise ValueError(f"GT reference scope must be an object for {episode}: {reference_path}")
        return {"annotations": state["annotations"], "review_status": scope.get("review_status", "unspecified"),
                "complete": scope.get("complete") is True, "run_reference_verified": fingerprint is not None}
