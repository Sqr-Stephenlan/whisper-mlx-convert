from __future__ import annotations

import sys
from pathlib import Path

import pytest


POLICY_DIR = (
    Path(__file__).resolve().parents[1] / "packages/mlx-whisper-runtime-local/overlay/mlx_whisper"
)
sys.path.insert(0, str(POLICY_DIR))

import _fallback_policy as fallback_policy  # noqa: E402
from _fallback_policy import (  # noqa: E402
    ATTEMPT_TEXT_LIMIT,
    ATTEMPT_TIMESTAMP_TOKEN_LIMIT,
    ATTEMPT_TOKEN_LIMIT,
    AttemptDiagnostics,
    clamp_timestamp_bounds,
    finalize_seek,
    make_attempt_diagnostics,
    summarize_attempts,
)


B2_SEEK = 2_556
B2_TOTAL_FRAMES = 2_910
B2_CONTENT_FRAMES = 354
B2_PADDING_FRAMES = 2_646
N_FRAMES = 3_000
INPUT_STRIDE = 2
HOP_LENGTH = 160
SAMPLE_RATE = 16_000
TIMESTAMP_BEGIN = 50_364


def make_attempt(
    *,
    temperature: float = 0.0,
    compression_ratio: float = 1.2,
    avg_logprob: float = -0.3,
    no_speech_prob: float = 0.01,
) -> AttemptDiagnostics:
    return make_attempt_diagnostics(
        temperature=temperature,
        compression_ratio=compression_ratio,
        avg_logprob=avg_logprob,
        no_speech_prob=no_speech_prob,
        compression_ratio_threshold=2.4,
        logprob_threshold=-1.0,
        no_speech_threshold=0.6,
    )


def test_t0_first_attempt_is_accepted() -> None:
    attempt = make_attempt()

    assert attempt["accepted"] is True
    assert attempt["failure_reasons"] == []
    assert summarize_attempts([attempt])["fallback_exhausted"] is False


def test_compression_ratio_failure_continues_to_later_temperature() -> None:
    attempts = [
        make_attempt(temperature=0.0, compression_ratio=2.5),
        make_attempt(temperature=0.2),
    ]

    assert attempts[0]["accepted"] is False
    assert attempts[0]["failure_reasons"] == ["compression_ratio"]
    assert attempts[1]["accepted"] is True
    assert summarize_attempts(attempts)["fallback_exhausted"] is False


def test_logprob_failure_is_stable_reason() -> None:
    attempt = make_attempt(avg_logprob=-1.01)

    assert attempt["accepted"] is False
    assert attempt["failure_reasons"] == ["logprob"]


def test_compression_ratio_and_logprob_failures_are_both_reported() -> None:
    attempt = make_attempt(compression_ratio=2.5, avg_logprob=-1.01)

    assert attempt["accepted"] is False
    assert attempt["failure_reasons"] == ["compression_ratio", "logprob"]


def test_no_speech_overrides_fallback_without_marking_exhausted() -> None:
    attempt = make_attempt(
        compression_ratio=2.5,
        avg_logprob=-1.01,
        no_speech_prob=0.61,
    )
    diagnostics = summarize_attempts([attempt])

    assert attempt["accepted"] is True
    assert attempt["failure_reasons"] == [
        "compression_ratio",
        "logprob",
        "no_speech_override",
    ]
    assert diagnostics["fallback_exhausted"] is False
    assert diagnostics["final_failure_reasons"] == []


def test_last_failed_temperature_marks_fallback_exhausted() -> None:
    attempts = [
        make_attempt(temperature=0.0, compression_ratio=2.5),
        make_attempt(temperature=1.0, avg_logprob=-1.01),
    ]
    diagnostics = summarize_attempts(attempts)

    assert diagnostics["fallback_exhausted"] is True
    assert diagnostics["final_failure_reasons"] == ["logprob"]
    assert not any(attempt["accepted"] for attempt in diagnostics["attempts"])


def test_first_accepted_later_temperature_stops_following_attempts() -> None:
    candidates = [
        make_attempt(temperature=0.0, compression_ratio=2.5),
        make_attempt(temperature=0.2),
        make_attempt(temperature=1.0, avg_logprob=-1.01),
    ]
    attempts: list[AttemptDiagnostics] = []
    for attempt in candidates:
        attempts.append(attempt)
        if attempt["accepted"]:
            break

    diagnostics = summarize_attempts(attempts)
    assert [attempt["temperature"] for attempt in attempts] == [0.0, 0.2]
    assert diagnostics["fallback_exhausted"] is False
    assert sum(attempt["accepted"] for attempt in attempts) == 1


def test_attempt_evidence_is_hashed_without_detail_by_default() -> None:
    attempt = make_attempt_diagnostics(
        temperature=0.0,
        compression_ratio=1.2,
        avg_logprob=-0.3,
        no_speech_prob=0.01,
        compression_ratio_threshold=2.4,
        logprob_threshold=-1.0,
        no_speech_threshold=0.6,
        text="受限证据",
        tokens=[1, 50_365, 50_366],
        timestamp_begin=50_365,
    )

    assert attempt["text_length"] == 4
    assert len(attempt["text_sha256"]) == 64
    assert attempt["token_count"] == 3
    assert attempt["timestamp_token_count"] == 2
    assert attempt["text_excerpt"] == ""
    assert attempt["token_ids"] == []
    assert attempt["timestamp_token_ids"] == []


def test_attempt_debug_detail_is_bounded() -> None:
    text = "字" * (ATTEMPT_TEXT_LIMIT + 3)
    tokens = list(range(ATTEMPT_TOKEN_LIMIT + 5))
    timestamp_begin = ATTEMPT_TOKEN_LIMIT - ATTEMPT_TIMESTAMP_TOKEN_LIMIT
    attempt = make_attempt_diagnostics(
        temperature=0.0,
        compression_ratio=1.2,
        avg_logprob=-0.3,
        no_speech_prob=0.01,
        compression_ratio_threshold=2.4,
        logprob_threshold=-1.0,
        no_speech_threshold=0.6,
        text=text,
        tokens=tokens,
        timestamp_begin=timestamp_begin,
        include_details=True,
    )

    assert len(attempt["text_excerpt"]) == ATTEMPT_TEXT_LIMIT
    assert attempt["text_truncated"] is True
    assert len(attempt["token_ids"]) == ATTEMPT_TOKEN_LIMIT
    assert attempt["tokens_truncated"] is True
    assert len(attempt["timestamp_token_ids"]) == ATTEMPT_TIMESTAMP_TOKEN_LIMIT
    assert attempt["timestamp_tokens_truncated"] is True


def test_partial_window_timestamp_is_clamped_to_real_content() -> None:
    start, end, evidence = clamp_timestamp_bounds(
        start=29.5,
        end=35.0,
        window_start=29.0,
        window_end=30.25,
    )

    assert start == 29.5
    assert end == 30.25
    assert evidence["timestamp_adjustment_count"] == 1
    assert evidence["timestamp_violation_count"] == 1
    assert evidence["timestamp_overrun_seconds"] == 4.75


@pytest.mark.parametrize(
    ("decoded_end_token", "pre_repair_overrun_samples"),
    [(50_549, 2_560), (50_544, 960)],
)
def test_b2_partial_window_bounds_timestamp_tokens_before_segment_generation(
    decoded_end_token: int,
    pre_repair_overrun_samples: int,
) -> None:
    assert B2_CONTENT_FRAMES + B2_PADDING_FRAMES == N_FRAMES
    decoded_tokens = [50_439, 46_762, decoded_end_token]
    decoded_end = (
        B2_SEEK * HOP_LENGTH / SAMPLE_RATE
        + (decoded_end_token - TIMESTAMP_BEGIN) * INPUT_STRIDE * HOP_LENGTH / SAMPLE_RATE
    )
    content_end = B2_TOTAL_FRAMES * HOP_LENGTH / SAMPLE_RATE
    assert round((decoded_end - content_end) * SAMPLE_RATE) == pre_repair_overrun_samples

    bounded_tokens, boundary = fallback_policy.bound_timestamp_tokens(
        decoded_tokens,
        timestamp_begin=TIMESTAMP_BEGIN,
        content_frames=B2_CONTENT_FRAMES,
        input_stride=INPUT_STRIDE,
    )

    assert bounded_tokens == [50_439, 46_762, 50_541]
    assert boundary == {
        "timestamp_token_clamp_count": 1,
        "timestamp_token_max_id": 50_541,
        "timestamp_token_max_position": 177,
    }
    bounded_end = (
        B2_SEEK * HOP_LENGTH / SAMPLE_RATE
        + (bounded_tokens[-1] - TIMESTAMP_BEGIN) * INPUT_STRIDE * HOP_LENGTH / SAMPLE_RATE
    )
    start, end, evidence = clamp_timestamp_bounds(
        start=B2_SEEK * HOP_LENGTH / SAMPLE_RATE,
        end=bounded_end,
        window_start=B2_SEEK * HOP_LENGTH / SAMPLE_RATE,
        window_end=content_end,
    )

    assert start < end == pytest.approx(29.1)
    assert evidence["timestamp_adjustment_count"] == 0
    assert evidence["timestamp_violation_count"] == 0
    assert evidence["timestamp_overrun_seconds"] == 0.0
    assert finalize_seek(
        seek_before=B2_SEEK,
        proposed_seek=B2_SEEK + B2_CONTENT_FRAMES,
        clip_end=B2_TOTAL_FRAMES,
        content_frames=B2_TOTAL_FRAMES,
    ) == (B2_TOTAL_FRAMES, False, False)


def test_full_window_timestamp_tokens_are_unchanged() -> None:
    decoded_tokens = [TIMESTAMP_BEGIN, 123, TIMESTAMP_BEGIN + 1_500]

    bounded_tokens, boundary = fallback_policy.bound_timestamp_tokens(
        decoded_tokens,
        timestamp_begin=TIMESTAMP_BEGIN,
        content_frames=N_FRAMES,
        input_stride=INPUT_STRIDE,
    )

    assert bounded_tokens == decoded_tokens
    assert boundary["timestamp_token_clamp_count"] == 0
    assert boundary["timestamp_token_max_position"] == 1_500


def test_timestamp_exactly_at_partial_window_boundary_is_unchanged() -> None:
    boundary_token = TIMESTAMP_BEGIN + B2_CONTENT_FRAMES // INPUT_STRIDE

    bounded_tokens, boundary = fallback_policy.bound_timestamp_tokens(
        [TIMESTAMP_BEGIN, 123, boundary_token],
        timestamp_begin=TIMESTAMP_BEGIN,
        content_frames=B2_CONTENT_FRAMES,
        input_stride=INPUT_STRIDE,
    )

    assert bounded_tokens[-1] == boundary_token
    assert boundary["timestamp_token_clamp_count"] == 0


def test_timestamp_token_boundary_preserves_empty_and_lexical_tokens() -> None:
    assert (
        fallback_policy.bound_timestamp_tokens(
            [],
            timestamp_begin=TIMESTAMP_BEGIN,
            content_frames=B2_CONTENT_FRAMES,
            input_stride=INPUT_STRIDE,
        )[0]
        == []
    )
    bounded_tokens, _boundary = fallback_policy.bound_timestamp_tokens(
        [123, TIMESTAMP_BEGIN + 999, 456],
        timestamp_begin=TIMESTAMP_BEGIN,
        content_frames=B2_CONTENT_FRAMES,
        input_stride=INPUT_STRIDE,
    )
    assert bounded_tokens == [123, 50_541, 456]


@pytest.mark.parametrize(
    ("content_frames", "input_stride"),
    [(-1, INPUT_STRIDE), (B2_CONTENT_FRAMES, 0), (B2_CONTENT_FRAMES, -1)],
)
def test_timestamp_token_boundary_rejects_invalid_frame_contract(
    content_frames: int,
    input_stride: int,
) -> None:
    with pytest.raises(ValueError):
        fallback_policy.bound_timestamp_tokens(
            [TIMESTAMP_BEGIN],
            timestamp_begin=TIMESTAMP_BEGIN,
            content_frames=content_frames,
            input_stride=input_stride,
        )


def test_timestamp_safety_net_preserves_existing_empty_and_reversed_contract() -> None:
    zero_start, zero_end, zero_evidence = clamp_timestamp_bounds(
        start=29.1,
        end=29.1,
        window_start=25.56,
        window_end=29.1,
    )
    reversed_start, reversed_end, reversed_evidence = clamp_timestamp_bounds(
        start=29.0,
        end=28.0,
        window_start=25.56,
        window_end=29.1,
    )

    assert (zero_start, zero_end) == (29.1, 29.1)
    assert zero_evidence["timestamp_violation_count"] == 0
    assert (reversed_start, reversed_end) == (29.0, 29.0)
    assert reversed_evidence["timestamp_reversed_count"] == 1
    assert reversed_evidence["timestamp_violation_count"] == 1


def test_seek_is_forced_forward_and_bounded_by_real_content() -> None:
    assert finalize_seek(
        seek_before=100,
        proposed_seek=100,
        clip_end=150,
        content_frames=200,
    ) == (101, True, False)
    assert finalize_seek(
        seek_before=100,
        proposed_seek=999,
        clip_end=150,
        content_frames=200,
    ) == (150, False, True)
