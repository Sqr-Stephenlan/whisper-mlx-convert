from __future__ import annotations

import hashlib
import math
from typing import Literal, NamedTuple, Sequence, TypedDict


FailureReason = Literal["compression_ratio", "logprob", "no_speech_override"]
ATTEMPT_TEXT_LIMIT = 160
ATTEMPT_TOKEN_LIMIT = 128
ATTEMPT_TIMESTAMP_TOKEN_LIMIT = 64


class FallbackDecision(NamedTuple):
    needs_fallback: bool
    failure_reasons: tuple[FailureReason, ...]


class AttemptDiagnostics(TypedDict):
    temperature: float
    compression_ratio: float
    avg_logprob: float
    no_speech_prob: float
    failure_reasons: list[FailureReason]
    accepted: bool
    text_sha256: str
    text_length: int
    token_sha256: str
    token_count: int
    timestamp_token_sha256: str
    timestamp_token_count: int
    text_excerpt: str
    text_truncated: bool
    token_ids: list[int]
    tokens_truncated: bool
    timestamp_token_ids: list[int]
    timestamp_tokens_truncated: bool


class FallbackDiagnostics(TypedDict):
    attempts: list[AttemptDiagnostics]
    fallback_exhausted: bool
    final_failure_reasons: list[FailureReason]


class TimestampTokenBoundary(TypedDict):
    timestamp_token_clamp_count: int
    timestamp_token_max_id: int
    timestamp_token_max_position: int


def evaluate_fallback(
    *,
    compression_ratio: float,
    avg_logprob: float,
    no_speech_prob: float,
    compression_ratio_threshold: float | None,
    logprob_threshold: float | None,
    no_speech_threshold: float | None,
) -> FallbackDecision:
    """Apply the pinned mlx-whisper fallback thresholds without MLX dependencies."""
    reasons: list[FailureReason] = []
    if compression_ratio_threshold is not None and compression_ratio > compression_ratio_threshold:
        reasons.append("compression_ratio")
    if logprob_threshold is not None and avg_logprob < logprob_threshold:
        reasons.append("logprob")

    needs_fallback = bool(reasons)
    if needs_fallback and no_speech_threshold is not None and no_speech_prob > no_speech_threshold:
        reasons.append("no_speech_override")
        needs_fallback = False

    return FallbackDecision(
        needs_fallback=needs_fallback,
        failure_reasons=tuple(reasons),
    )


def make_attempt_diagnostics(
    *,
    temperature: float,
    compression_ratio: float,
    avg_logprob: float,
    no_speech_prob: float,
    compression_ratio_threshold: float | None,
    logprob_threshold: float | None,
    no_speech_threshold: float | None,
    text: str = "",
    tokens: Sequence[int] = (),
    timestamp_begin: int | None = None,
    include_details: bool = False,
) -> AttemptDiagnostics:
    decision = evaluate_fallback(
        compression_ratio=compression_ratio,
        avg_logprob=avg_logprob,
        no_speech_prob=no_speech_prob,
        compression_ratio_threshold=compression_ratio_threshold,
        logprob_threshold=logprob_threshold,
        no_speech_threshold=no_speech_threshold,
    )
    token_ids = [int(token) for token in tokens]
    timestamp_token_ids = (
        [token for token in token_ids if token >= timestamp_begin]
        if timestamp_begin is not None
        else []
    )
    diagnostics: AttemptDiagnostics = {
        "temperature": float(temperature),
        "compression_ratio": float(compression_ratio),
        "avg_logprob": float(avg_logprob),
        "no_speech_prob": float(no_speech_prob),
        "failure_reasons": list(decision.failure_reasons),
        "accepted": not decision.needs_fallback,
        "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "text_length": len(text),
        "token_sha256": _token_sha256(token_ids),
        "token_count": len(token_ids),
        "timestamp_token_sha256": _token_sha256(timestamp_token_ids),
        "timestamp_token_count": len(timestamp_token_ids),
        "text_excerpt": "",
        "text_truncated": False,
        "token_ids": [],
        "tokens_truncated": False,
        "timestamp_token_ids": [],
        "timestamp_tokens_truncated": False,
    }
    if include_details:
        diagnostics["text_excerpt"] = text[:ATTEMPT_TEXT_LIMIT]
        diagnostics["text_truncated"] = len(text) > ATTEMPT_TEXT_LIMIT
        diagnostics["token_ids"] = token_ids[:ATTEMPT_TOKEN_LIMIT]
        diagnostics["tokens_truncated"] = len(token_ids) > ATTEMPT_TOKEN_LIMIT
        diagnostics["timestamp_token_ids"] = timestamp_token_ids[:ATTEMPT_TIMESTAMP_TOKEN_LIMIT]
        diagnostics["timestamp_tokens_truncated"] = (
            len(timestamp_token_ids) > ATTEMPT_TIMESTAMP_TOKEN_LIMIT
        )
    return diagnostics


def _token_sha256(tokens: Sequence[int]) -> str:
    payload = ",".join(str(int(token)) for token in tokens).encode("ascii")
    return hashlib.sha256(payload).hexdigest()


def bound_timestamp_tokens(
    tokens: Sequence[int],
    *,
    timestamp_begin: int,
    content_frames: int,
    input_stride: int,
) -> tuple[list[int], TimestampTokenBoundary]:
    """Bound timestamp tokens to the real content represented by a padded window."""
    if content_frames < 0:
        raise ValueError("content_frames must be non-negative")
    if input_stride <= 0:
        raise ValueError("input_stride must be positive")

    max_position = content_frames // input_stride
    max_token_id = timestamp_begin + max_position
    bounded_tokens: list[int] = []
    clamp_count = 0
    for token in tokens:
        token_id = int(token)
        if token_id >= timestamp_begin and token_id > max_token_id:
            token_id = max_token_id
            clamp_count += 1
        bounded_tokens.append(token_id)
    return bounded_tokens, {
        "timestamp_token_clamp_count": clamp_count,
        "timestamp_token_max_id": max_token_id,
        "timestamp_token_max_position": max_position,
    }


def clamp_timestamp_bounds(
    *,
    start: float,
    end: float,
    window_start: float,
    window_end: float,
) -> tuple[float, float, dict[str, float | int]]:
    """Clamp a decoded segment to real, unpadded window bounds with evidence."""
    finite_start = start if math.isfinite(start) else window_start
    finite_end = end if math.isfinite(end) else finite_start
    invalid_nonfinite = int(not math.isfinite(start) or not math.isfinite(end))
    invalid_negative = int(finite_start < 0.0 or finite_end < 0.0)
    invalid_reversed = int(finite_end < finite_start)
    overrun_seconds = max(0.0, finite_end - window_end)
    underrun_seconds = max(0.0, window_start - finite_start)

    clamped_start = min(window_end, max(window_start, finite_start))
    clamped_end = min(window_end, max(clamped_start, finite_end))
    adjusted = int(clamped_start != start or clamped_end != end)
    violation = int(
        bool(
            invalid_nonfinite
            or invalid_negative
            or invalid_reversed
            or overrun_seconds > 0.0
            or underrun_seconds > 0.0
        )
    )
    return (
        clamped_start,
        clamped_end,
        {
            "timestamp_adjustment_count": adjusted,
            "timestamp_violation_count": violation,
            "timestamp_nonfinite_count": invalid_nonfinite,
            "timestamp_negative_count": invalid_negative,
            "timestamp_reversed_count": invalid_reversed,
            "timestamp_overrun_seconds": overrun_seconds,
            "timestamp_underrun_seconds": underrun_seconds,
        },
    )


def finalize_seek(
    *,
    seek_before: int,
    proposed_seek: int,
    clip_end: int,
    content_frames: int,
) -> tuple[int, bool, bool]:
    """Bound seek and force strict progress while real content remains."""
    terminal = max(0, min(int(clip_end), int(content_frames)))
    bounded = max(0, min(int(proposed_seek), terminal))
    clamped = bounded != int(proposed_seek)
    forced = False
    if seek_before < terminal and bounded <= seek_before:
        bounded = min(terminal, seek_before + 1)
        forced = True
    return bounded, forced, clamped


def summarize_attempts(attempts: Sequence[AttemptDiagnostics]) -> FallbackDiagnostics:
    copied_attempts = [
        AttemptDiagnostics(
            temperature=attempt["temperature"],
            compression_ratio=attempt["compression_ratio"],
            avg_logprob=attempt["avg_logprob"],
            no_speech_prob=attempt["no_speech_prob"],
            failure_reasons=list(attempt["failure_reasons"]),
            accepted=attempt["accepted"],
            text_sha256=attempt["text_sha256"],
            text_length=attempt["text_length"],
            token_sha256=attempt["token_sha256"],
            token_count=attempt["token_count"],
            timestamp_token_sha256=attempt["timestamp_token_sha256"],
            timestamp_token_count=attempt["timestamp_token_count"],
            text_excerpt=attempt["text_excerpt"],
            text_truncated=attempt["text_truncated"],
            token_ids=list(attempt["token_ids"]),
            tokens_truncated=attempt["tokens_truncated"],
            timestamp_token_ids=list(attempt["timestamp_token_ids"]),
            timestamp_tokens_truncated=attempt["timestamp_tokens_truncated"],
        )
        for attempt in attempts
    ]
    accepted_indices = [
        index for index, attempt in enumerate(copied_attempts) if attempt["accepted"]
    ]
    if len(accepted_indices) > 1:
        raise ValueError("fallback diagnostics may contain at most one accepted attempt")
    if accepted_indices and accepted_indices[0] != len(copied_attempts) - 1:
        raise ValueError("an accepted fallback attempt must be the final recorded attempt")

    exhausted = bool(copied_attempts) and not copied_attempts[-1]["accepted"]
    final_failure_reasons = list(copied_attempts[-1]["failure_reasons"]) if exhausted else []
    return {
        "attempts": copied_attempts,
        "fallback_exhausted": exhausted,
        "final_failure_reasons": final_failure_reasons,
    }
