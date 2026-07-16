from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def locked_path(relative_path: str) -> Path:
    candidate = (ROOT / relative_path).resolve()
    if candidate != ROOT and ROOT not in candidate.parents:
        raise ValueError(f"Locked path escapes project root: {relative_path}")
    return candidate


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        temporary_path.replace(path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    atomic_write_text(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def nested_value(value: Mapping[str, Any], dotted_key: str) -> Any:
    current: Any = value
    for component in dotted_key.split("."):
        if isinstance(current, list):
            current = current[int(component)]
        elif isinstance(current, Mapping):
            current = current[component]
        else:
            raise KeyError(dotted_key)
    return current


def verify_expected_values(
    actual: Mapping[str, Any], expected: Mapping[str, Any], *, label: str
) -> None:
    mismatches: list[str] = []
    for dotted_key, expected_value in expected.items():
        try:
            actual_value = nested_value(actual, dotted_key)
        except (KeyError, IndexError, ValueError, TypeError):
            mismatches.append(f"{dotted_key}: missing (expected {expected_value!r})")
            continue
        if actual_value != expected_value:
            mismatches.append(f"{dotted_key}: got {actual_value!r}, expected {expected_value!r}")
    if mismatches:
        joined = "\n  - ".join(mismatches)
        raise ValueError(f"{label} mismatch:\n  - {joined}")


def payload_files(root: Path, excluded_names: set[str] | None = None) -> Iterator[Path]:
    excluded_names = excluded_names or set()
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        if ".cache" in relative.parts:
            continue
        if path.is_file() and path.name not in excluded_names:
            yield path


def format_sha256_inventory(root: Path, files: Iterator[Path]) -> str:
    lines = [f"{sha256_file(path)}  {path.relative_to(root).as_posix()}" for path in files]
    return "\n".join(lines) + "\n"


def parse_sha256_inventory(path: Path) -> dict[str, str]:
    records: dict[str, str] = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line:
            continue
        digest, separator, relative = line.partition("  ")
        if separator != "  " or len(digest) != 64 or relative in records:
            raise ValueError(f"Invalid SHA-256 inventory at {path}:{line_number}")
        records[relative] = digest
    return records
