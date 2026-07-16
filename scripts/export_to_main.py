#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from build_manifest import verify_metadata, walk_json
from build_runtime_wheel import WHEEL_NAME, inspect_wheel
from common import ROOT, atomic_write_json, load_json, locked_path, sha256_file
from convert_fp16 import build_manifest, verify_mlx_artifact
from verify_structure import verify_structure


LOCK = load_json(ROOT / "config/source-lock.json")
DESTINATION_RELATIVE = Path("models/mlx/translate/fp16")
MAIN_PROJECT_MARKERS = (
    Path("AGENTS.md"),
    Path("dev.sh"),
    Path("infer.py"),
    Path("src/faster_whisper_transwithai_chickenrice"),
    Path("MLX_METAL_GPU_DEVELOPMENT_PLAN.md"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Safely export the verified FP16 artifact to the AI translate project"
    )
    parser.add_argument("main_project_root", type=Path)
    return parser.parse_args()


def command_output(command: list[str], cwd: Path) -> str:
    completed = subprocess.run(
        command,
        check=True,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return completed.stdout.strip()


def validate_main_project(root: Path) -> dict[str, str]:
    if not root.is_dir():
        raise FileNotFoundError(f"Main project root does not exist: {root}")
    if root == ROOT:
        raise ValueError("Main project root must not be the conversion project")
    missing_markers = [
        str(marker) for marker in MAIN_PROJECT_MARKERS if not (root / marker).exists()
    ]
    if missing_markers:
        raise ValueError(
            f"Target is not the expected AI translate project; missing {missing_markers}"
        )

    git_root = Path(command_output(["git", "rev-parse", "--show-toplevel"], root)).resolve()
    if git_root != root:
        raise ValueError(f"Target must be the Git repository root, got {git_root}")
    branch = command_output(["git", "branch", "--show-current"], root)
    remote = command_output(["git", "remote", "get-url", "origin"], root)

    destination_probe = DESTINATION_RELATIVE / "model.safetensors"
    ignored = subprocess.run(
        ["git", "check-ignore", "-q", destination_probe.as_posix()],
        cwd=root,
        check=False,
    )
    if ignored.returncode != 0:
        raise ValueError(f"Main project does not ignore the model destination: {destination_probe}")
    tracked = command_output(["git", "ls-files", DESTINATION_RELATIVE.as_posix()], root)
    if tracked:
        raise ValueError(f"Main project already tracks files in the model destination: {tracked}")
    return {"branch": branch, "origin": remote}


def latest_report(name: str) -> Path:
    candidates = sorted(ROOT.glob(f"reports/*/{name}"), reverse=True)
    if not candidates:
        raise FileNotFoundError(f"Required acceptance report is missing: {name}")
    return candidates[0]


def verify_acceptance_reports(wheel_inspection: dict[str, Any]) -> dict[str, Any]:
    smoke_path = latest_report("smoke-result.json")
    smoke = load_json(smoke_path)
    if smoke.get("result") != "pass":
        raise ValueError("Stage-seven smoke report is not passing")

    comparison_path = latest_report("ct2-comparison.md")
    comparison = comparison_path.read_text(encoding="utf-8")
    if "最终结论：`passed_by_user`" not in comparison:
        raise ValueError("Stage-eight comparison has not been approved by the user")

    runtime_path = latest_report("runtime-wheel-verification.json")
    runtime = load_json(runtime_path)
    clean_environment = runtime.get("clean_environment")
    runtime_wheel = runtime.get("wheel")
    if runtime.get("result") != "pass":
        raise ValueError("Stage-nine runtime wheel report is not passing")
    if (
        not isinstance(clean_environment, dict)
        or clean_environment.get("torch_installed") is not False
    ):
        raise ValueError("Stage-nine clean environment does not prove that Torch is absent")
    if not str(clean_environment.get("python_version", "")).startswith("3.10."):
        raise ValueError("Stage-nine runtime wheel was not verified on Python 3.10")
    if (
        not isinstance(runtime_wheel, dict)
        or runtime_wheel.get("sha256") != wheel_inspection["sha256"]
    ):
        raise ValueError("Stage-nine report does not match the current runtime wheel")

    return {
        "stage_seven": {
            "result": smoke["result"],
            "audio_sha256": smoke["audio"]["sha256"],
        },
        "stage_eight": {"result": "passed_by_user"},
        "stage_nine": {
            "result": runtime["result"],
            "python_version": clean_environment["python_version"],
            "torch_installed": clean_environment["torch_installed"],
            "wheel_sha256": runtime_wheel["sha256"],
        },
    }


def verify_artifact_at(artifact_dir: Path) -> dict[str, Any]:
    expected_entries = {
        "config.json",
        "conversion-manifest.json",
        "metadata",
        "model.safetensors",
    }
    actual_entries = {path.name for path in artifact_dir.iterdir()}
    if actual_entries != expected_entries:
        raise ValueError(
            f"Artifact entries are {sorted(actual_entries)}, expected {sorted(expected_entries)}"
        )
    if any(path.is_symlink() for path in artifact_dir.rglob("*")):
        raise ValueError("Artifact must not contain symlinks")

    tensor_info = verify_mlx_artifact(artifact_dir)
    verify_metadata(artifact_dir)
    manifest = load_json(artifact_dir / "conversion-manifest.json")
    walk_json(manifest)
    if manifest != build_manifest(artifact_dir, tensor_info):
        raise ValueError("Artifact manifest or hashes do not match current files")
    return {"manifest": manifest, "model": tensor_info}


def file_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): sha256_file(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def safe_destination(root: Path) -> Path:
    destination = root / DESTINATION_RELATIVE
    destination.parent.mkdir(parents=True, exist_ok=True)
    resolved_destination = destination.resolve(strict=False)
    if root not in resolved_destination.parents:
        raise ValueError(f"Destination escapes the main project: {resolved_destination}")
    if resolved_destination != destination:
        raise ValueError("Destination contains a symlink or non-canonical component")
    return destination


def main() -> int:
    arguments = parse_args()
    main_root = arguments.main_project_root.expanduser().resolve()
    project = validate_main_project(main_root)
    verify_structure()

    source = locked_path(LOCK["output"]["local_dir"])
    source_verification = verify_artifact_at(source)
    wheel_path = locked_path(f"dist/{WHEEL_NAME}")
    wheel_inspection = inspect_wheel(wheel_path)
    acceptance = verify_acceptance_reports(wheel_inspection)

    destination = safe_destination(main_root)
    if destination.exists():
        if not destination.is_dir():
            raise FileExistsError(f"Destination exists and is not a directory: {destination}")
        if any(destination.iterdir()):
            raise FileExistsError(f"Refusing to overwrite non-empty destination: {destination}")
        destination.rmdir()

    staging = destination.parent / f".fp16.exporting-{os.getpid()}"
    if staging.exists():
        raise FileExistsError(f"Export staging path already exists: {staging}")

    source_hashes = file_hashes(source)
    try:
        shutil.copytree(source, staging)
        verify_artifact_at(staging)
        destination_hashes = file_hashes(staging)
        if destination_hashes != source_hashes:
            raise ValueError("Exported file set or SHA-256 values differ from the source artifact")
        staging.rename(destination)
    except BaseException:
        if staging.exists():
            shutil.rmtree(staging)
        raise

    now = datetime.now(UTC)
    report_directory = locked_path(
        "reports/"
        f"{now.date().isoformat()}-"
        f"{LOCK['source']['revision'][:8]}-"
        f"{LOCK['converter']['revision'][:8]}"
    )
    report = {
        "schema_version": 1,
        "result": "pass",
        "exported_at_utc": now.isoformat(),
        "source_artifact": LOCK["output"]["artifact"],
        "source_revision": LOCK["source"]["revision"],
        "converter_revision": LOCK["converter"]["revision"],
        "destination_project": "AI translate",
        "destination_branch": project["branch"],
        "destination_origin": project["origin"],
        "destination": DESTINATION_RELATIVE.as_posix(),
        "overwrite": False,
        "files": {relative: f"sha256:{digest}" for relative, digest in source_hashes.items()},
        "model": source_verification["model"],
        "manifest_files": source_verification["manifest"]["files"],
        "runtime_wheel": {
            "filename": wheel_inspection["filename"],
            "sha256": wheel_inspection["sha256"],
            "version": wheel_inspection["version"],
            "requires_python": wheel_inspection["requires_python"],
        },
        "acceptance": acceptance,
    }
    report_path = report_directory / "export-report.json"
    atomic_write_json(report_path, report)
    readback = json.loads(report_path.read_text(encoding="utf-8"))
    if readback != report:
        raise RuntimeError("Export report readback differs from generated content")

    print("Model export: PASS")
    print(f"Destination: {DESTINATION_RELATIVE.as_posix()}")
    print(f"Files copied and rehashed: {len(source_hashes)}")
    print(f"Model SHA-256: {source_hashes['model.safetensors']}")
    print(f"Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
