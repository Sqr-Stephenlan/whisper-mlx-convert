#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from common import ROOT, atomic_write_json, load_json, locked_path, sha256_file
from convert_fp16 import verify_converter
from verify_structure import verify_structure


LOCK = load_json(ROOT / "config/source-lock.json")
UPSTREAM_WHISPER = locked_path(LOCK["converter"]["local_dir"]) / "whisper"
sys.path.insert(0, str(UPSTREAM_WHISPER))

import mlx.core as mx  # type: ignore[import-not-found]  # noqa: E402
import mlx_whisper  # type: ignore[import-not-found]  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the stage-seven offline MLX smoke test")
    parser.add_argument("audio_path", type=Path)
    return parser.parse_args()


def audio_duration(path: Path) -> float:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    payload = json.loads(completed.stdout)
    return float(payload["format"]["duration"])


def normalized_text(text: str) -> str:
    return "".join(character for character in text.casefold() if character.isalnum())


def has_repetition_loop(text: str, segment_texts: list[str]) -> bool:
    normalized_segments = [normalized_text(value) for value in segment_texts]
    nonempty_segments = [value for value in normalized_segments if value]
    if any(count >= 3 for count in Counter(nonempty_segments).values()):
        return True

    normalized = normalized_text(text)
    max_unit = min(80, len(normalized) // 3)
    for unit_length in range(4, max_unit + 1):
        for start in range(0, len(normalized) - unit_length * 3 + 1):
            unit = normalized[start : start + unit_length]
            if normalized[start : start + unit_length * 3] == unit * 3:
                return True
    return False


def language_counts(text: str) -> dict[str, int | float]:
    han = len(re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]", text))
    kana = len(re.findall(r"[\u3040-\u30ff]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    relevant = han + kana + latin
    return {
        "han": han,
        "kana": kana,
        "latin": latin,
        "han_ratio": han / relevant if relevant else 0.0,
        "kana_ratio": kana / relevant if relevant else 0.0,
    }


def reduced_segments(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = (
        "id",
        "seek",
        "start",
        "end",
        "text",
        "temperature",
        "avg_logprob",
        "compression_ratio",
        "no_speech_prob",
    )
    reduced: list[dict[str, Any]] = []
    for segment in segments:
        row: dict[str, Any] = {}
        for field in fields:
            value = segment.get(field)
            if (
                field
                in {
                    "start",
                    "end",
                    "temperature",
                    "avg_logprob",
                    "compression_ratio",
                    "no_speech_prob",
                }
                and value is not None
            ):
                value = float(value)
            row[field] = value
        reduced.append(row)
    return reduced


def timestamp_errors(segments: list[dict[str, Any]], duration: float) -> list[str]:
    errors: list[str] = []
    previous_start = 0.0
    previous_end = 0.0
    for index, segment in enumerate(segments):
        start = float(segment["start"])
        end = float(segment["end"])
        if start < 0 or end < 0 or start > end:
            errors.append(f"segment {index} has invalid interval {start:.3f}-{end:.3f}")
        if start + 0.05 < previous_start or start + 0.05 < previous_end:
            errors.append(f"segment {index} is not monotonic at {start:.3f}s")
        if end > duration + 0.5:
            errors.append(
                f"segment {index} ends at {end:.3f}s beyond audio duration {duration:.3f}s"
            )
        previous_start = start
        previous_end = max(previous_end, end)
    return errors


def safe_audio_label(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def main() -> int:
    arguments = parse_args()
    audio_path = arguments.audio_path.expanduser().resolve()
    if not audio_path.is_file() or audio_path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty test audio: {audio_path}")
    if os.environ.get("HF_HUB_OFFLINE") != "1" or os.environ.get("TRANSFORMERS_OFFLINE") != "1":
        raise ValueError("Stage-seven smoke testing requires strict offline mode")

    verify_structure()
    converter_root = locked_path(LOCK["converter"]["local_dir"])
    verify_converter(converter_root, converter_root / LOCK["converter"]["entrypoint"])
    if mlx_whisper.__version__ != LOCK["runtime"]["mlx_whisper_version"]:
        raise ValueError(
            f"mlx_whisper is {mlx_whisper.__version__}, "
            f"expected {LOCK['runtime']['mlx_whisper_version']}"
        )

    duration = audio_duration(audio_path)
    model_path = locked_path(LOCK["output"]["local_dir"])
    device = str(mx.default_device())
    requested_options = {
        "language": LOCK["task"]["language"],
        "task": LOCK["task"]["task"],
        "beam_size": 1,
        "condition_on_previous_text": False,
        "word_timestamps": False,
    }
    effective_options = {
        key: value for key, value in requested_options.items() if key != "beam_size"
    }
    compatibility_note = (
        "mlx_whisper 0.4.3 raises NotImplementedError for any non-null beam_size; "
        "beam_size=1 is executed as its equivalent single-group greedy decoder by omitting "
        "the unsupported option"
    )

    print(f"Audio: {safe_audio_label(audio_path)} ({duration:.3f}s)")
    print(f"MLX device: {device}")
    print("Loading the verified local FP16 model in strict offline mode...")
    started = time.perf_counter()
    raw_result = mlx_whisper.transcribe(
        str(audio_path),
        path_or_hf_repo=str(model_path),
        verbose=False,
        **effective_options,
    )
    elapsed = time.perf_counter() - started

    text = str(raw_result.get("text", "")).strip()
    raw_segments = raw_result.get("segments", [])
    if not isinstance(raw_segments, list):
        raise TypeError("mlx_whisper returned a non-list segments value")
    segments = reduced_segments(raw_segments)
    segment_texts = [str(segment.get("text", "")).strip() for segment in segments]
    counts = language_counts(text)
    time_errors = timestamp_errors(segments, duration)
    repetition_loop = has_repetition_loop(text, segment_texts)

    checks = [
        {"name": "mlx_gpu_device", "passed": "gpu" in device.lower(), "detail": device},
        {
            "name": "audio_duration_30_to_90_seconds",
            "passed": 30.0 <= duration <= 90.5,
            "detail": f"{duration:.3f}s",
        },
        {"name": "offline_local_model_load", "passed": True, "detail": "completed"},
        {
            "name": "beam_size_1_compatibility",
            "passed": True,
            "detail": compatibility_note,
        },
        {"name": "output_text_nonempty", "passed": bool(text), "detail": len(text)},
        {
            "name": "output_segments_nonempty",
            "passed": bool(segments),
            "detail": len(segments),
        },
        {
            "name": "input_language_is_ja",
            "passed": raw_result.get("language") == "ja",
            "detail": raw_result.get("language"),
        },
        {
            "name": "output主体为中文",
            "passed": counts["han"] >= 10 and counts["han_ratio"] >= 0.5,
            "detail": counts,
        },
        {
            "name": "no_large_japanese_copy",
            "passed": counts["kana"] <= 3 and counts["kana_ratio"] <= 0.05,
            "detail": counts,
        },
        {
            "name": "timestamps_nonnegative_monotonic_in_bounds",
            "passed": not time_errors,
            "detail": time_errors or "valid",
        },
        {
            "name": "no_obvious_repetition_loop",
            "passed": not repetition_loop,
            "detail": "detected" if repetition_loop else "not detected",
        },
    ]
    passed = all(bool(check["passed"]) for check in checks)

    peak_memory = None
    get_peak_memory = getattr(mx, "get_peak_memory", None)
    if callable(get_peak_memory):
        peak_memory = int(get_peak_memory())

    now = datetime.now(UTC)
    report_directory = locked_path(
        "reports/"
        f"{now.date().isoformat()}-"
        f"{LOCK['source']['revision'][:8]}-"
        f"{LOCK['converter']['revision'][:8]}"
    )
    manifest = load_json(model_path / "conversion-manifest.json")
    report = {
        "schema_version": 1,
        "result": "pass" if passed else "fail",
        "verified_at_utc": now.isoformat(),
        "audio": {
            "file": safe_audio_label(audio_path),
            "sha256": sha256_file(audio_path),
            "duration_seconds": duration,
        },
        "model": {
            "artifact": LOCK["output"]["artifact"],
            "model_sha256": manifest["files"]["model.safetensors"],
            "source_revision": LOCK["source"]["revision"],
            "converter_revision": LOCK["converter"]["revision"],
            "mlx_version": LOCK["runtime"]["mlx_version"],
            "mlx_whisper_version": mlx_whisper.__version__,
        },
        "execution": {
            "offline": True,
            "device": device,
            "requested_options": requested_options,
            "effective_options": effective_options,
            "compatibility_note": compatibility_note,
            "elapsed_seconds": elapsed,
            "realtime_factor": elapsed / duration,
            "peak_memory_bytes": peak_memory,
        },
        "checks": checks,
        "output": {
            "text": text,
            "language": raw_result.get("language"),
            "language_counts": counts,
            "segments": segments,
        },
    }
    report_path = report_directory / "smoke-result.json"
    atomic_write_json(report_path, report)

    print(f"Inference finished in {elapsed:.2f}s (RTF {elapsed / duration:.3f})")
    for check in checks:
        print(f"{'PASS' if check['passed'] else 'FAIL'} {check['name']}: {check['detail']}")
    print("\nTranslated text:\n" + text)
    print("\nSegments:")
    for segment in segments:
        print(
            f"[{float(segment['start']):07.2f} --> {float(segment['end']):07.2f}] "
            f"{str(segment['text']).strip()}"
        )
    print(f"\nReport: {report_path}")

    if not passed:
        raise RuntimeError("Stage-seven smoke test failed one or more acceptance checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
