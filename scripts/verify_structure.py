#!/usr/bin/env python3
from __future__ import annotations

import os
from datetime import UTC, datetime
from typing import Any

from build_manifest import verify_metadata, walk_json
from common import (
    ROOT,
    atomic_write_json,
    load_json,
    locked_path,
    parse_sha256_inventory,
)
from convert_fp16 import build_manifest, verify_mlx_artifact


LOCK = load_json(ROOT / "config/source-lock.json")
EXPECTED = load_json(ROOT / "config/expected-model.json")


def require_offline_mode() -> None:
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if os.environ.get(name) != "1":
            raise ValueError(f"{name}=1 is required for structure verification")


def verify_structure() -> dict[str, Any]:
    require_offline_mode()
    artifact_dir = locked_path(LOCK["output"]["local_dir"])
    if not artifact_dir.is_dir():
        raise FileNotFoundError(f"Converted artifact is absent: {artifact_dir}")

    expected_top_level = {
        "config.json",
        "conversion-manifest.json",
        "metadata",
        "model.safetensors",
    }
    actual_top_level = {path.name for path in artifact_dir.iterdir()}
    if actual_top_level != expected_top_level:
        raise ValueError(
            f"Artifact entries are {sorted(actual_top_level)!r}, "
            f"expected {sorted(expected_top_level)!r}"
        )

    tensor_info = verify_mlx_artifact(artifact_dir)
    verify_metadata(artifact_dir)

    manifest_path = artifact_dir / "conversion-manifest.json"
    manifest = load_json(manifest_path)
    walk_json(manifest)
    expected_manifest = build_manifest(artifact_dir, tensor_info)
    if manifest != expected_manifest:
        raise ValueError("Manifest fields or SHA-256 values do not match the current artifact")
    if manifest.get("quantization") is not None:
        raise ValueError("Manifest quantization must be null for the FP16 artifact")

    task_metadata = load_json(artifact_dir / "metadata/conversion-task.json")
    if task_metadata.get("language") != "ja" or task_metadata.get("task") != "translate":
        raise ValueError("Metadata must declare language=ja and task=translate")

    generation_metadata = load_json(artifact_dir / "metadata/generation_config.source.json")
    expected_no_timestamps = LOCK["task"]["no_timestamps_token_id"]
    if generation_metadata.get("no_timestamps_token_id") != expected_no_timestamps:
        raise ValueError("Source generation metadata has an unexpected no-timestamps token")

    source_inventory = parse_sha256_inventory(artifact_dir / "metadata/source-files.sha256")
    missing_inventory_entries = sorted(
        set(EXPECTED["required_source_files"]) - set(source_inventory)
    )
    if missing_inventory_entries:
        raise ValueError(
            "Copied source inventory is missing required files: "
            + ", ".join(missing_inventory_entries)
        )

    return {
        "schema_version": 1,
        "artifact": LOCK["output"]["artifact"],
        "result": "pass",
        "offline": True,
        "checks": [
            "artifact_structure",
            "safetensors_nonempty_and_readable",
            "mlx_config_dimensions",
            "fp16_floating_tensors",
            "quantization_absent",
            "manifest_fields_and_sha256",
            "metadata_language_and_task",
            "source_inventory_coverage",
        ],
        "model": tensor_info,
        "files": manifest["files"],
        "source_revision": LOCK["source"]["revision"],
        "converter_revision": LOCK["converter"]["revision"],
    }


def main() -> int:
    result = verify_structure()
    now = datetime.now(UTC)
    report_directory = locked_path(
        "reports/"
        f"{now.date().isoformat()}-"
        f"{LOCK['source']['revision'][:8]}-"
        f"{LOCK['converter']['revision'][:8]}"
    )
    report = {**result, "verified_at_utc": now.isoformat()}
    report_path = report_directory / "structure-verification.json"
    atomic_write_json(report_path, report)

    print("Offline structure verification: PASS")
    for check in result["checks"]:
        print(f"PASS {check}")
    print(f"Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
