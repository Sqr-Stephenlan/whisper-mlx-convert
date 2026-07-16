#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from common import ROOT, atomic_write_json, load_json, locked_path
from convert_fp16 import METADATA_FILES, build_manifest, verify_mlx_artifact


LOCK = load_json(ROOT / "config/source-lock.json")
SENSITIVE_KEYS = {
    "access_token",
    "hardware_uuid",
    "hf_token",
    "serial_number",
    "signed_url",
}


def walk_json(value: Any, path: str = "$") -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            normalized_key = str(key).lower()
            if normalized_key in SENSITIVE_KEYS:
                raise ValueError(f"Sensitive field is forbidden in manifest: {path}.{key}")
            walk_json(child, f"{path}.{key}")
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, child in enumerate(value):
            walk_json(child, f"{path}[{index}]")
    elif isinstance(value, str):
        if str(ROOT) in value or value.startswith("/Users/"):
            raise ValueError(f"Machine-local path is forbidden in manifest: {path}")
        lowered = value.lower()
        if "x-amz-signature=" in lowered or "x-xet-signed-range=" in lowered:
            raise ValueError(f"Signed URL is forbidden in manifest: {path}")


def verify_metadata(artifact_dir: Path) -> None:
    metadata_dir = artifact_dir / "metadata"
    required_names = set(METADATA_FILES.values()) | {"conversion-task.json"}
    actual_names = {path.name for path in metadata_dir.iterdir() if path.is_file()}
    if actual_names != required_names:
        raise ValueError(
            f"Metadata file set is {sorted(actual_names)!r}, expected {sorted(required_names)!r}"
        )
    task_metadata = load_json(metadata_dir / "conversion-task.json")
    for key, expected_value in LOCK["task"].items():
        if task_metadata.get(key) != expected_value:
            raise ValueError(
                f"Metadata task field {key!r} is {task_metadata.get(key)!r}, "
                f"expected {expected_value!r}"
            )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the reproducible conversion manifest")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify that the existing manifest is current without rewriting it",
    )
    return parser.parse_args()


def main() -> int:
    arguments = parse_args()
    artifact_dir = locked_path(LOCK["output"]["local_dir"])
    manifest_path = artifact_dir / "conversion-manifest.json"
    if not artifact_dir.is_dir():
        raise FileNotFoundError(f"Converted artifact is absent: {artifact_dir}")

    verify_metadata(artifact_dir)
    manifest = build_manifest(artifact_dir, verify_mlx_artifact(artifact_dir))
    walk_json(manifest)

    if arguments.check:
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Conversion manifest is absent: {manifest_path}")
        existing = load_json(manifest_path)
        if existing != manifest:
            raise ValueError("Existing conversion manifest is stale or does not match the artifact")
        print(f"Conversion manifest is current: {manifest_path}")
        return 0

    atomic_write_json(manifest_path, manifest)
    written = json.loads(manifest_path.read_text(encoding="utf-8"))
    if written != manifest:
        raise RuntimeError("Atomic manifest readback differs from generated content")
    print(f"Conversion manifest written atomically: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
