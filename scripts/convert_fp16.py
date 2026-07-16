#!/usr/bin/env python3
from __future__ import annotations

import importlib.metadata
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from safetensors import safe_open

from common import (
    ROOT,
    atomic_write_json,
    load_json,
    locked_path,
    sha256_file,
    verify_expected_values,
)
from download_source import existing_download_is_valid


LOCK = load_json(ROOT / "config/source-lock.json")
EXPECTED = load_json(ROOT / "config/expected-model.json")
METADATA_FILES = {
    "generation_config.json": "generation_config.source.json",
    "tokenizer_config.json": "tokenizer_config.source.json",
    "special_tokens_map.json": "special_tokens_map.source.json",
    "source-files.sha256": "source-files.sha256",
}


def git_output(repository: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repository), *arguments],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return completed.stdout.strip()


def verify_converter(converter_root: Path, entrypoint: Path) -> None:
    expected_revision = LOCK["converter"]["revision"]
    actual_revision = git_output(converter_root, "rev-parse", "HEAD")
    if actual_revision != expected_revision:
        raise ValueError(f"Converter revision is {actual_revision}, expected {expected_revision}")
    if git_output(converter_root, "status", "--porcelain"):
        raise ValueError(f"Converter worktree is not clean: {converter_root}")
    if not entrypoint.is_file():
        raise ValueError(f"Missing converter entrypoint: {entrypoint}")


def tensor_summary(weights_path: Path) -> dict[str, Any]:
    parameter_count = 0
    dtypes: set[str] = set()
    tensor_count = 0
    non_fp16_tensors: list[dict[str, Any]] = []
    with safe_open(weights_path, framework="numpy") as weights:
        for key in weights.keys():
            tensor_slice = weights.get_slice(key)
            dtype = tensor_slice.get_dtype()
            shape = tensor_slice.get_shape()
            tensor_count += 1
            parameter_count += math.prod(shape)
            dtypes.add(dtype)
            if dtype != "F16":
                non_fp16_tensors.append({"name": key, "dtype": dtype, "shape": shape})
    return {
        "parameter_count": parameter_count,
        "tensor_count": tensor_count,
        "dtypes": sorted(dtypes),
        "non_fp16_tensors": non_fp16_tensors,
    }


def verify_mlx_artifact(artifact_dir: Path) -> dict[str, Any]:
    weights_path = artifact_dir / "model.safetensors"
    config_path = artifact_dir / "config.json"
    if not weights_path.is_file() or weights_path.stat().st_size == 0:
        raise ValueError(f"Missing or empty converted weights: {weights_path}")
    if not config_path.is_file() or config_path.stat().st_size == 0:
        raise ValueError(f"Missing or empty converted config: {config_path}")

    config = load_json(config_path)
    verify_expected_values(config, EXPECTED["mlx_config"], label="MLX config")
    if "quantization" in config:
        raise ValueError("FP16 config must not contain a quantization field")

    summary = tensor_summary(weights_path)
    expected_non_fp16 = [{"name": "alignment_heads", "dtype": "I64", "shape": [320, 2]}]
    if summary["dtypes"] != ["F16", "I64"]:
        raise ValueError(
            f"Converted safetensors contains an unexpected dtype set: {summary['dtypes']!r}"
        )
    if summary["non_fp16_tensors"] != expected_non_fp16:
        raise ValueError(
            "Converted safetensors contains unexpected non-FP16 tensors: "
            f"{summary['non_fp16_tensors']!r}"
        )
    return summary


def install_source_metadata(source_dir: Path, artifact_dir: Path) -> None:
    metadata_dir = artifact_dir / "metadata"
    metadata_dir.mkdir(parents=True, exist_ok=False)
    for source_name, destination_name in METADATA_FILES.items():
        source_path = source_dir / source_name
        if not source_path.is_file():
            raise ValueError(f"Missing source metadata: {source_path}")
        shutil.copy2(source_path, metadata_dir / destination_name)
    atomic_write_json(
        metadata_dir / "conversion-task.json",
        {"schema_version": 1, **LOCK["task"]},
    )


def build_manifest(artifact_dir: Path, tensor_info: dict[str, Any] | None = None) -> dict[str, Any]:
    tensor_info = tensor_info or verify_mlx_artifact(artifact_dir)
    metadata_dir = artifact_dir / "metadata"
    metadata_files = sorted(path for path in metadata_dir.iterdir() if path.is_file())
    runtime = LOCK["runtime"]
    mlx_version = importlib.metadata.version("mlx")
    if mlx_version != runtime["mlx_version"]:
        raise ValueError(f"MLX version is {mlx_version}, expected {runtime['mlx_version']}")
    if platform.machine() != runtime["platform"]:
        raise ValueError(f"Platform is {platform.machine()}, expected {runtime['platform']}")
    actual_python = f"{sys.version_info.major}.{sys.version_info.minor}"
    if actual_python != runtime["python"]:
        raise ValueError(f"Python is {actual_python}, expected {runtime['python']}")

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "artifact": LOCK["output"]["artifact"],
        "source_repo": LOCK["source"]["repo_id"],
        "source_revision": LOCK["source"]["revision"],
        "converter_repo": LOCK["converter"]["repo"],
        "converter_revision": LOCK["converter"]["revision"],
        "mlx_whisper_version": runtime["mlx_whisper_version"],
        "mlx_version": mlx_version,
        "python_version": platform.python_version(),
        "platform": platform.machine(),
        "dtype": LOCK["output"]["dtype"],
        "quantization": LOCK["output"]["quantization"],
        "language": LOCK["task"]["language"],
        "task": LOCK["task"]["task"],
        "files": {
            name: f"sha256:{sha256_file(artifact_dir / name)}"
            for name in ("model.safetensors", "config.json")
        },
        "metadata_files": {
            path.relative_to(artifact_dir).as_posix(): f"sha256:{sha256_file(path)}"
            for path in metadata_files
        },
        "model": tensor_info,
        "conversion": {
            "entrypoint": LOCK["converter"]["entrypoint"],
            "arguments": [
                "--torch-name-or-path",
                "<pinned-local-source>",
                "--mlx-path",
                "<atomic-output-directory>",
                "--dtype",
                "float16",
            ],
        },
    }
    return manifest


def main() -> int:
    source_dir = locked_path(LOCK["source"]["local_dir"])
    converter_root = locked_path(LOCK["converter"]["local_dir"])
    converter = converter_root / LOCK["converter"]["entrypoint"]
    output_dir = locked_path(LOCK["output"]["local_dir"])

    if LOCK["output"]["dtype"] != "float16" or LOCK["output"]["quantization"] is not None:
        raise ValueError("The initial conversion contract permits FP16 without quantization only")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_dir}")
    if not existing_download_is_valid(source_dir):
        raise ValueError("Pinned source is absent or failed its SHA-256 verification; run download")
    verify_converter(converter_root, converter)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    incomplete_dir = Path(tempfile.mkdtemp(prefix=".fp16.incomplete-", dir=output_dir.parent))
    command = [
        sys.executable,
        str(converter),
        "--torch-name-or-path",
        str(source_dir),
        "--mlx-path",
        str(incomplete_dir),
        "--dtype",
        "float16",
    ]
    print(f"Source: {source_dir}")
    print(f"Converter: {converter}")
    print(f"Output: {output_dir}")
    print("Mode: float16 (quantization disabled)")

    try:
        environment = os.environ.copy()
        environment["HF_HUB_OFFLINE"] = "1"
        environment["TRANSFORMERS_OFFLINE"] = "1"
        subprocess.run(command, check=True, cwd=ROOT, env=environment)
        tensor_info = verify_mlx_artifact(incomplete_dir)
        install_source_metadata(source_dir, incomplete_dir)
        atomic_write_json(
            incomplete_dir / "conversion-manifest.json",
            build_manifest(incomplete_dir, tensor_info),
        )
        if output_dir.exists():
            raise FileExistsError(f"Output appeared during conversion: {output_dir}")
        incomplete_dir.rename(output_dir)
    except BaseException:
        print(f"Conversion did not complete; isolated output retained at: {incomplete_dir}")
        raise

    print(f"FP16 artifact completed atomically: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
