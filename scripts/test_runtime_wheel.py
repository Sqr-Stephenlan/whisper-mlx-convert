#!/usr/bin/env python3
from __future__ import annotations

import json
import os
import shutil
import subprocess
import textwrap
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from build_runtime_wheel import (
    RUNTIME_DISTRIBUTION,
    RUNTIME_PATCH_SHA256,
    RUNTIME_VERSION,
    WHEEL_NAME,
    inspect_wheel,
)
from common import ROOT, atomic_write_json, load_json, locked_path, sha256_file
from verify_structure import verify_structure


LOCK = load_json(ROOT / "config/source-lock.json")
UV = Path(os.environ.get("UV", "/opt/homebrew/bin/uv"))
TEST_ROOT = locked_path("build/runtime-wheel-test")
TEST_VENV = TEST_ROOT / ".venv"
DEFAULT_AUDIO = ROOT / "test-audio/stage7-90s.mp3"
WHEEL_PATH = locked_path(f"dist/{WHEEL_NAME}")
TARGET_PYTHON = os.environ.get("RUNTIME_TEST_PYTHON", LOCK["runtime"]["target_python"])


def run(
    command: list[str],
    *,
    environment: dict[str, str] | None = None,
    capture: bool = False,
    cwd: Path = ROOT,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=True,
        cwd=cwd,
        env=environment,
        stdout=subprocess.PIPE if capture else None,
        stderr=subprocess.PIPE if capture else None,
        text=True,
    )


def main() -> int:
    verify_structure()
    wheel_inspection = inspect_wheel(WHEEL_PATH)
    if not DEFAULT_AUDIO.is_file():
        raise FileNotFoundError(f"Missing stage-seven test audio: {DEFAULT_AUDIO}")
    if not UV.is_file():
        raise FileNotFoundError(f"uv is required at {UV}")

    if TEST_ROOT.exists():
        shutil.rmtree(TEST_ROOT)
    TEST_ROOT.mkdir(parents=True)

    run(
        [str(UV), "venv", "--python", TARGET_PYTHON, "--seed", str(TEST_VENV)],
        cwd=TEST_ROOT,
    )
    test_python = TEST_VENV / "bin/python"
    run(
        [
            str(UV),
            "pip",
            "install",
            "--python",
            str(test_python),
            str(WHEEL_PATH),
        ]
    )
    pip_check = run(
        [str(test_python), "-m", "pip", "check"],
        capture=True,
    )
    package_list = run(
        [str(test_python), "-m", "pip", "list", "--format=json"],
        capture=True,
    )
    python_version = run(
        [
            str(test_python),
            "-c",
            "import platform; print(platform.python_version())",
        ],
        capture=True,
    ).stdout.strip()
    if not python_version.startswith(f"{LOCK['runtime']['target_python']}."):
        raise RuntimeError(
            f"Clean runtime Python is {python_version}, "
            f"expected {LOCK['runtime']['target_python']}.x"
        )

    model_path = locked_path(LOCK["output"]["local_dir"])
    runtime_probe = textwrap.dedent(
        """
        import hashlib
        import importlib.metadata
        import importlib.util
        import json
        import sys
        import time

        import mlx.core as mx
        import mlx_whisper

        audio_path, model_path, distribution, runtime_version, patch_sha256 = sys.argv[1:]
        if importlib.util.find_spec("torch") is not None:
            raise RuntimeError("torch is installed in the clean runtime environment")
        if importlib.metadata.version(distribution) != runtime_version:
            raise RuntimeError("runtime distribution version mismatch")
        if mlx_whisper.__runtime_version__ != runtime_version:
            raise RuntimeError("runtime module provenance version mismatch")
        if mlx_whisper.__runtime_patch_sha256__ != patch_sha256:
            raise RuntimeError("runtime module patch provenance mismatch")
        if mlx_whisper.__upstream_revision__ != "796f5b53cab69a3d48a44233ce21aae889e94a08":
            raise RuntimeError("runtime module upstream revision mismatch")
        if mlx_whisper.__version__ != "0.4.3":
            raise RuntimeError("upstream mlx_whisper version changed")
        device = str(mx.default_device())
        if "gpu" not in device.lower():
            raise RuntimeError(f"MLX default device is not GPU: {device}")

        started = time.perf_counter()
        result = mlx_whisper.transcribe(
            audio_path,
            path_or_hf_repo=model_path,
            language="ja",
            task="translate",
            condition_on_previous_text=False,
            word_timestamps=False,
            verbose=None,
        )
        elapsed = time.perf_counter() - started
        text = str(result.get("text", "")).strip()
        segments = result.get("segments", [])
        if not text or not segments:
            raise RuntimeError("clean runtime inference returned empty output")
        diagnostics = result.get("runtime_diagnostics")
        if not isinstance(diagnostics, dict) or diagnostics.get("schema_version") != 2:
            raise RuntimeError("runtime diagnostics schema mismatch")
        if diagnostics.get("sampling_seed") != 0 or diagnostics.get("sampling_seed_reset") is not True:
            raise RuntimeError("runtime sampling seed evidence mismatch")
        windows = diagnostics.get("windows")
        if not isinstance(windows, list) or not windows:
            raise RuntimeError("runtime diagnostics windows are empty")
        fallback_exhausted = diagnostics.get("fallback_exhausted")
        if not isinstance(fallback_exhausted, bool):
            raise RuntimeError("runtime fallback_exhausted must be a boolean")
        stable_reasons = {"compression_ratio", "logprob", "no_speech_override"}
        attempt_count = 0
        exhausted_window_count = 0
        for window in windows:
            attempts = window.get("attempts")
            if not isinstance(attempts, list) or not attempts:
                raise RuntimeError("runtime diagnostics attempts are empty")
            attempt_count += len(attempts)
            window_exhausted = window.get("fallback_exhausted")
            if not isinstance(window_exhausted, bool):
                raise RuntimeError("runtime window fallback_exhausted must be a boolean")
            required_window_fields = {
                "seek_before", "seek_after", "seek_clip_start", "seek_clip_end",
                "content_frames", "remaining_content_frames", "padding_frames",
                "timestamp_adjustment_count", "timestamp_violation_count",
                "timestamp_token_clamp_count", "timestamp_token_max_position",
            }
            if not required_window_fields <= set(window):
                raise RuntimeError("runtime window evidence is incomplete")
            if window["seek_after"] <= window["seek_before"]:
                raise RuntimeError("runtime seek did not make strict progress")
            if window["content_frames"] + window["padding_frames"] != 3000:
                raise RuntimeError("runtime content/padding frame accounting mismatch")
            accepted = [attempt for attempt in attempts if attempt.get("accepted") is True]
            final_reasons = window.get("final_failure_reasons")
            if not isinstance(final_reasons, list) or not set(final_reasons) <= stable_reasons:
                raise RuntimeError("runtime final failure reasons are invalid")
            if window_exhausted:
                exhausted_window_count += 1
                if accepted or not final_reasons:
                    raise RuntimeError(
                        "exhausted runtime window must have no accepted attempt and a failure reason"
                    )
            elif len(accepted) != 1:
                raise RuntimeError("non-exhausted runtime window must have one accepted attempt")
            for attempt in attempts:
                reasons = attempt.get("failure_reasons")
                if not isinstance(reasons, list) or not set(reasons) <= stable_reasons:
                    raise RuntimeError("runtime diagnostics failure reasons are invalid")
        if fallback_exhausted != (exhausted_window_count > 0):
            raise RuntimeError("runtime fallback_exhausted summary does not match its windows")
        peak_memory = getattr(mx, "get_peak_memory", lambda: None)()
        print(json.dumps({
            "distribution_version": importlib.metadata.version(distribution),
            "upstream_version": mlx_whisper.__version__,
            "runtime_version": mlx_whisper.__runtime_version__,
            "runtime_patch_sha256": mlx_whisper.__runtime_patch_sha256__,
            "upstream_repository": mlx_whisper.__upstream_repository__,
            "upstream_revision": mlx_whisper.__upstream_revision__,
            "torch_installed": importlib.util.find_spec("torch") is not None,
            "device": device,
            "elapsed_seconds": elapsed,
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "text_characters": len(text),
            "segment_count": len(segments),
            "diagnostic_window_count": len(windows),
            "diagnostic_attempt_count": attempt_count,
            "fallback_exhausted": fallback_exhausted,
            "fallback_exhausted_window_count": exhausted_window_count,
            "language": result.get("language"),
            "peak_memory_bytes": int(peak_memory) if peak_memory is not None else None,
        }, ensure_ascii=False))
        """
    )
    environment = os.environ.copy()
    environment["HF_HUB_OFFLINE"] = "1"
    environment["TRANSFORMERS_OFFLINE"] = "1"
    try:
        probe = run(
            [
                str(test_python),
                "-c",
                runtime_probe,
                str(DEFAULT_AUDIO),
                str(model_path),
                RUNTIME_DISTRIBUTION,
                RUNTIME_VERSION,
                RUNTIME_PATCH_SHA256,
            ],
            environment=environment,
            capture=True,
        )
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            "Clean runtime probe failed:\n"
            f"stdout:\n{exc.stdout.strip()}\n"
            f"stderr:\n{exc.stderr.strip()}"
        ) from exc
    runtime_result = json.loads(probe.stdout.strip().splitlines()[-1])
    installed_packages = json.loads(package_list.stdout)
    installed_names = {
        str(package["name"]).lower().replace("_", "-") for package in installed_packages
    }
    if "torch" in installed_names or runtime_result["torch_installed"]:
        raise RuntimeError("PyTorch entered the clean runtime environment")

    now = datetime.now(UTC)
    report_directory = locked_path(
        "reports/"
        f"{now.date().isoformat()}-"
        f"{LOCK['source']['revision'][:8]}-"
        f"{LOCK['converter']['revision'][:8]}"
    )
    report: dict[str, Any] = {
        "schema_version": 1,
        "result": "pass",
        "verified_at_utc": now.isoformat(),
        "wheel": wheel_inspection,
        "clean_environment": {
            "python_version": python_version,
            "pip_check": pip_check.stdout.strip(),
            "installed_packages": installed_packages,
            "torch_installed": False,
        },
        "inference": {
            **runtime_result,
            "offline": True,
            "audio": DEFAULT_AUDIO.relative_to(ROOT).as_posix(),
            "audio_sha256": sha256_file(DEFAULT_AUDIO),
            "model_artifact": LOCK["output"]["artifact"],
        },
    }
    report_path = report_directory / "runtime-wheel-verification.json"
    atomic_write_json(report_path, report)

    print("Clean runtime wheel verification: PASS")
    print(f"pip check: {pip_check.stdout.strip()}")
    print("torch installed: false")
    print(f"device: {runtime_result['device']}")
    print(
        "inference: "
        f"{runtime_result['segment_count']} segments in "
        f"{runtime_result['elapsed_seconds']:.2f}s"
    )
    print(f"Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
