#!/usr/bin/env python3
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download
from safetensors import safe_open

from common import (
    ROOT,
    atomic_write_json,
    atomic_write_text,
    format_sha256_inventory,
    load_json,
    locked_path,
    parse_sha256_inventory,
    payload_files,
    sha256_file,
    verify_expected_values,
)


LOCK = load_json(ROOT / "config/source-lock.json")
EXPECTED = load_json(ROOT / "config/expected-model.json")
GENERATED_NAMES = {"source-download.json", "source-files.sha256"}


def source_tensor_summary(weights_path: Path) -> tuple[int, list[str]]:
    parameter_count = 0
    dtypes: set[str] = set()
    with safe_open(weights_path, framework="numpy") as weights:
        for key in weights.keys():
            tensor_slice = weights.get_slice(key)
            parameter_count += math.prod(tensor_slice.get_shape())
            dtypes.add(tensor_slice.get_dtype())
    return parameter_count, sorted(dtypes)


def verify_source_tree(source_dir: Path) -> dict[str, Any]:
    required_files = [source_dir / name for name in EXPECTED["required_source_files"]]
    missing = [
        path.name for path in required_files if not path.is_file() or path.stat().st_size == 0
    ]
    if missing:
        raise ValueError(f"Missing or empty required source files: {', '.join(missing)}")

    source_config = load_json(source_dir / "config.json")
    verify_expected_values(
        source_config,
        EXPECTED["source_config"],
        label="Hugging Face source config",
    )

    generation_config = load_json(source_dir / "generation_config.json")
    expected_token = LOCK["task"]["no_timestamps_token_id"]
    actual_token = generation_config.get("no_timestamps_token_id")
    if actual_token != expected_token:
        raise ValueError(
            "generation_config no_timestamps_token_id mismatch: "
            f"got {actual_token!r}, expected {expected_token!r}"
        )

    parameter_count, dtypes = source_tensor_summary(source_dir / "model.safetensors")
    expected_parameter_count = EXPECTED["source_parameter_count"]
    if parameter_count != expected_parameter_count:
        raise ValueError(
            f"Source parameter count is {parameter_count}, expected {expected_parameter_count}"
        )
    if dtypes != ["BF16"]:
        raise ValueError(f"Source safetensors dtype set is {dtypes!r}, expected ['BF16']")

    return {
        "parameter_count": parameter_count,
        "safetensors_dtypes": dtypes,
        "required_files": len(required_files),
    }


def existing_download_is_valid(source_dir: Path) -> bool:
    receipt_path = source_dir / "source-download.json"
    inventory_path = source_dir / "source-files.sha256"
    if not receipt_path.is_file() or not inventory_path.is_file():
        return False

    try:
        receipt = load_json(receipt_path)
        source_lock = LOCK["source"]
        if receipt.get("source_repo") != source_lock["repo_id"]:
            return False
        if receipt.get("source_revision") != source_lock["revision"]:
            return False

        verify_source_tree(source_dir)
        expected_hashes = parse_sha256_inventory(inventory_path)
        actual_files = list(payload_files(source_dir, GENERATED_NAMES))
        actual_names = {path.relative_to(source_dir).as_posix() for path in actual_files}
        if actual_names != set(expected_hashes):
            return False
        for path in actual_files:
            relative = path.relative_to(source_dir).as_posix()
            if sha256_file(path) != expected_hashes[relative]:
                return False
    except (OSError, ValueError, KeyError):
        return False
    return True


def main() -> int:
    source_lock = LOCK["source"]
    source_dir = locked_path(source_lock["local_dir"])
    source_dir.mkdir(parents=True, exist_ok=True)

    if existing_download_is_valid(source_dir):
        print(f"Pinned source already present and verified: {source_dir}")
        return 0

    print(f"Downloading source repo: {source_lock['repo_id']}")
    print(f"Pinned revision: {source_lock['revision']}")
    print(f"Local destination: {source_dir}")
    snapshot_download(
        repo_id=source_lock["repo_id"],
        revision=source_lock["revision"],
        local_dir=source_dir,
    )

    summary = verify_source_tree(source_dir)
    inventory = format_sha256_inventory(source_dir, payload_files(source_dir, GENERATED_NAMES))
    atomic_write_text(source_dir / "source-files.sha256", inventory)
    atomic_write_json(
        source_dir / "source-download.json",
        {
            "schema_version": 1,
            "source_repo": source_lock["repo_id"],
            "source_revision": source_lock["revision"],
            "parameter_count": summary["parameter_count"],
            "safetensors_dtypes": summary["safetensors_dtypes"],
            "task": LOCK["task"],
            "payload_file_count": len(list(payload_files(source_dir, GENERATED_NAMES))),
        },
    )

    if not existing_download_is_valid(source_dir):
        raise RuntimeError("Source download failed its post-write hash verification")

    print(
        "Source verified: "
        f"{summary['parameter_count']:,} parameters, {summary['safetensors_dtypes']}"
    )
    print(f"SHA-256 inventory: {source_dir / 'source-files.sha256'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
