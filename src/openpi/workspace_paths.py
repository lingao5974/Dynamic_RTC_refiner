"""Keep saved data/cache identities stable when workspace directories move."""

from __future__ import annotations

import functools
import json
import os
from pathlib import Path


@functools.lru_cache(maxsize=1)
def _relocations() -> tuple[tuple[Path, Path], ...]:
    manifest = Path(os.environ.get("OPENPI_PATH_LAYOUT", ".path-layout.json"))
    if not manifest.is_file():
        return ()
    entries = [entry for entry in json.loads(manifest.read_text())["entries"] if not entry.get("removed_empty")]
    return tuple(
        sorted(((Path(entry["new"]), Path(entry["old"])) for entry in entries), key=lambda pair: -len(pair[0].parts))
    )


def logical_path(path: str | Path) -> Path:
    """Resolve aliases, then retain the original name used by immutable contracts.

    Historical names are identity labels, independent of filesystem entries.
    All runtime reads and writes use physical_path; no legacy links are needed.
    File size, mtime, hashes and all other contract checks are unchanged.
    """
    physical = physical_path(path)
    for destination, original in _relocations():
        if physical.is_relative_to(destination):
            return original / physical.relative_to(destination)
    return physical


def physical_path(path: str | Path) -> Path:
    """Read or write at the current location without requiring a legacy symlink."""
    resolved = Path(path).expanduser().resolve()
    aliases = [(original, destination) for destination, original in _relocations()]
    aliases.extend(_previous_locations())
    for original, destination in sorted(aliases, key=lambda pair: -len(pair[0].parts)):
        if resolved.is_relative_to(original):
            return (destination / resolved.relative_to(original)).resolve()
    return resolved


@functools.lru_cache(maxsize=1)
def _previous_locations() -> tuple[tuple[Path, Path], ...]:
    manifest = Path(os.environ.get("OPENPI_PATH_LAYOUT", ".path-layout.json"))
    if not manifest.is_file():
        return ()
    return tuple(
        (Path(previous), Path(entry["new"]))
        for entry in json.loads(manifest.read_text())["entries"]
        if not entry.get("removed_empty")
        for previous in entry.get("previous_destinations", [])
    )


def physical_contract(value):
    """Relocate filesystem fields in saved configuration; leave identities alone."""
    if isinstance(value, Path):
        return physical_path(value)
    if isinstance(value, str) and value.startswith("/"):
        return str(physical_path(value))
    if isinstance(value, list):
        return [physical_contract(item) for item in value]
    if isinstance(value, dict):
        return {key: physical_contract(item) for key, item in value.items()}
    return value


def logical_contract(value):
    """Normalize only absolute paths in a nested JSON training contract."""
    if isinstance(value, Path) or isinstance(value, str) and value.startswith("/"):
        return str(logical_path(value))
    if isinstance(value, list):
        return [logical_contract(item) for item in value]
    if isinstance(value, dict):
        return {key: logical_contract(item) for key, item in value.items()}
    return value
