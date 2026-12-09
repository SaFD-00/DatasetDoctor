"""Paths for the current dataset layout and explicit legacy fixtures."""
from pathlib import Path


def safe_path(root: str | Path, relative: str) -> Path:
    root = Path(root)
    if not isinstance(relative, str) or not relative or '\\' in relative:
        raise ValueError(f"Invalid relative path: {relative!r}")
    path = Path(relative)
    if path.is_absolute() or any(part in ('', '..', '.') for part in relative.split('/')) or ':' in path.parts[0]:
        raise ValueError(f"Path must stay inside its root: {relative!r}")
    if root.is_symlink():
        raise ValueError(f"Symlink is not permitted: {root}")
    current = root
    for part in path.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Symlink is not permitted: {current}")
    if not current.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path escapes its root: {relative!r}")
    return current


def layout(dataset: str | Path) -> dict[str, str]:
    root = Path(dataset)
    if (root / 'input' / 'episodes.json').is_file():
        return {'input': 'input', 'ground_truth': 'ground_truth', 'metadata': 'build_metadata'}
    if (root / 'public' / 'episodes.json').is_file() or (root / 'public' / 'episodes').is_dir():
        return {'input': 'public', 'ground_truth': 'evaluator_private', 'metadata': 'builder_private'}
    raise ValueError(f"Unrecognized dataset layout: {root}")
