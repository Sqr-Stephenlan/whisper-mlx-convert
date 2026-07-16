#!/usr/bin/env python3
from __future__ import annotations

import argparse
import difflib
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from common import ROOT, atomic_write_text, load_json, sha256_file


TIMESTAMP_PATTERN = re.compile(
    r"^(?P<start>\d{2}:\d{2}:\d{2},\d{3})\s+-->\s+"
    r"(?P<end>\d{2}:\d{2}:\d{2},\d{3})$"
)
NUMBER_PATTERN = re.compile(r"\d+(?:[.,]\d+)?|[零〇一二两三四五六七八九十百千万亿]+")


@dataclass(frozen=True)
class Segment:
    source_id: str
    start: float
    end: float
    text: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare stage-seven MLX output with CT2 SRT")
    parser.add_argument("audio_path", type=Path)
    parser.add_argument("ct2_srt", type=Path)
    return parser.parse_args()


def parse_timestamp(value: str) -> float:
    hours, minutes, seconds_milliseconds = value.split(":")
    seconds, milliseconds = seconds_milliseconds.split(",")
    return int(hours) * 3600 + int(minutes) * 60 + int(seconds) + int(milliseconds) / 1000


def parse_srt(path: Path) -> list[Segment]:
    content = path.read_text(encoding="utf-8-sig").replace("\r\n", "\n").strip()
    if not content:
        raise ValueError(f"CT2 SRT is empty: {path}")
    segments: list[Segment] = []
    for block_number, block in enumerate(re.split(r"\n{2,}", content), 1):
        lines = block.splitlines()
        if len(lines) < 3:
            raise ValueError(f"Invalid SRT block {block_number}: expected index, time, text")
        match = TIMESTAMP_PATTERN.match(lines[1].strip())
        if match is None:
            raise ValueError(f"Invalid SRT timestamp in block {block_number}: {lines[1]!r}")
        start = parse_timestamp(match.group("start"))
        end = parse_timestamp(match.group("end"))
        text = " ".join(line.strip() for line in lines[2:] if line.strip())
        if start < 0 or end <= start:
            raise ValueError(f"Invalid SRT interval in block {block_number}: {start}-{end}")
        segments.append(Segment(lines[0].strip(), start, end, text))
    return segments


def smoke_report_for_audio(audio_sha256: str) -> tuple[Path, dict[str, Any]]:
    candidates = sorted(ROOT.glob("reports/*/smoke-result.json"), reverse=True)
    for path in candidates:
        report = load_json(path)
        audio = report.get("audio")
        if (
            report.get("result") == "pass"
            and isinstance(audio, dict)
            and audio.get("sha256") == audio_sha256
        ):
            return path, report
    raise FileNotFoundError("No passing stage-seven smoke report matches the supplied audio")


def mlx_segments(report: dict[str, Any]) -> list[Segment]:
    output = report.get("output")
    if not isinstance(output, dict) or not isinstance(output.get("segments"), list):
        raise ValueError("Stage-seven report has no segment list")
    segments: list[Segment] = []
    for index, value in enumerate(output["segments"]):
        if not isinstance(value, dict):
            raise ValueError(f"Invalid MLX segment at index {index}")
        segments.append(
            Segment(
                str(value.get("id", index)),
                float(value["start"]),
                float(value["end"]),
                str(value.get("text", "")).strip(),
            )
        )
    return segments


def normalized_text(text: str) -> str:
    return "".join(character for character in text.casefold() if character.isalnum())


def full_text(segments: list[Segment]) -> str:
    return " ".join(segment.text.strip() for segment in segments if segment.text.strip())


def segment_stats(segments: list[Segment], duration: float) -> dict[str, Any]:
    normalized = [normalized_text(segment.text) for segment in segments]
    counts = Counter(value for value in normalized if value)
    overlaps = 0
    out_of_bounds = 0
    previous_end = 0.0
    for segment in segments:
        if segment.start < previous_end - 0.001:
            overlaps += 1
        if segment.start < 0 or segment.end > duration + 0.5 or segment.end < segment.start:
            out_of_bounds += 1
        previous_end = max(previous_end, segment.end)
    return {
        "segments": len(segments),
        "empty_segments": sum(not value for value in normalized),
        "duplicate_segments": sum(count - 1 for count in counts.values() if count > 1),
        "overlapping_segments": overlaps,
        "out_of_bounds_segments": out_of_bounds,
        "normalized_characters": len(normalized_text(full_text(segments))),
    }


def overlap_seconds(left: Segment, right: Segment) -> float:
    return max(0.0, min(left.end, right.end) - max(left.start, right.start))


def align_by_maximum_overlap(
    ct2: list[Segment], mlx: list[Segment]
) -> tuple[dict[int, list[int]], list[int]]:
    assignments: dict[int, list[int]] = {index: [] for index in range(len(ct2))}
    unmatched_mlx: list[int] = []
    for mlx_index, mlx_segment in enumerate(mlx):
        overlaps = [overlap_seconds(mlx_segment, ct2_segment) for ct2_segment in ct2]
        maximum = max(overlaps, default=0.0)
        if maximum <= 0:
            unmatched_mlx.append(mlx_index)
            continue
        ct2_index = overlaps.index(maximum)
        assignments[ct2_index].append(mlx_index)
    return assignments, unmatched_mlx


def format_seconds(value: float) -> str:
    minutes = int(value // 60)
    seconds = value - minutes * 60
    return f"{minutes:02d}:{seconds:05.2f}"


def interval(segment: Segment) -> str:
    return f"{format_seconds(segment.start)}–{format_seconds(segment.end)}"


def markdown_text(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", "<br>") or "—"


def difference_candidates(
    ct2: list[Segment], mlx: list[Segment], assignments: dict[int, list[int]]
) -> list[dict[str, str]]:
    candidates: list[dict[str, str]] = []
    for ct2_index, mlx_indices in assignments.items():
        if not mlx_indices:
            continue
        ct2_text = normalized_text(ct2[ct2_index].text)
        mlx_text = normalized_text("".join(mlx[index].text for index in mlx_indices))
        matcher = difflib.SequenceMatcher(a=ct2_text, b=mlx_text, autojunk=False)
        for operation, left_start, left_end, right_start, right_end in matcher.get_opcodes():
            if operation == "equal":
                continue
            ct2_value = ct2_text[left_start:left_end] or "∅"
            mlx_value = mlx_text[right_start:right_end] or "∅"
            if max(len(ct2_value), len(mlx_value)) > 16:
                ct2_value = ct2_value[:16] + "…"
                mlx_value = mlx_value[:16] + "…"
            candidates.append(
                {
                    "time": interval(ct2[ct2_index]),
                    "operation": operation,
                    "ct2": ct2_value,
                    "mlx": mlx_value,
                }
            )
    return candidates


def numeric_tokens(text: str) -> list[str]:
    return NUMBER_PATTERN.findall(text)


def comparison_markdown(
    *,
    audio_label: str,
    audio_sha256: str,
    ct2_label: str,
    ct2_sha256: str,
    smoke_label: str,
    duration: float,
    ct2: list[Segment],
    mlx: list[Segment],
) -> tuple[str, dict[str, Any]]:
    assignments, unmatched_mlx = align_by_maximum_overlap(ct2, mlx)
    unmatched_ct2 = [index for index, values in assignments.items() if not values]
    ct2_text = full_text(ct2)
    mlx_text = full_text(mlx)
    ct2_normalized = normalized_text(ct2_text)
    mlx_normalized = normalized_text(mlx_text)
    ct2_stats = segment_stats(ct2, duration)
    mlx_stats = segment_stats(mlx, duration)
    length_ratio = len(mlx_normalized) / len(ct2_normalized) if ct2_normalized else 0.0
    text_similarity = difflib.SequenceMatcher(
        a=ct2_normalized, b=mlx_normalized, autojunk=False
    ).ratio()
    candidates = difference_candidates(ct2, mlx, assignments)
    aligned_mlx = len(mlx) - len(unmatched_mlx)

    lines = [
        "# 阶段八：CT2 与 MLX FP16 对照报告",
        "",
        "## 输入",
        "",
        f"- 音频：`{audio_label}`",
        f"- 音频 SHA-256：`{audio_sha256}`",
        f"- 时长：{duration:.3f} 秒",
        f"- CT2 参考：`{ct2_label}`",
        f"- CT2 SHA-256：`{ct2_sha256}`",
        f"- MLX 来源：`{smoke_label}`",
        "- 对齐方法：每个 MLX 段分配给时间重叠最大的 CT2 段；无重叠段单列",
        "",
        "## 自动统计",
        "",
        "| 指标 | CT2 | MLX |",
        "|---|---:|---:|",
        f"| 分段数 | {ct2_stats['segments']} | {mlx_stats['segments']} |",
        f"| 规范化字符数 | {ct2_stats['normalized_characters']} | {mlx_stats['normalized_characters']} |",
        f"| 空段 | {ct2_stats['empty_segments']} | {mlx_stats['empty_segments']} |",
        f"| 重复段 | {ct2_stats['duplicate_segments']} | {mlx_stats['duplicate_segments']} |",
        f"| 重叠段 | {ct2_stats['overlapping_segments']} | {mlx_stats['overlapping_segments']} |",
        f"| 越界段 | {ct2_stats['out_of_bounds_segments']} | {mlx_stats['out_of_bounds_segments']} |",
        "",
        f"- MLX/CT2 文本长度比例：**{length_ratio:.3f}**",
        f"- 全文字符相似度：**{text_similarity:.3f}**",
        f"- MLX 时间重叠对齐覆盖：**{aligned_mlx}/{len(mlx)}**",
        f"- 未对齐 MLX 段：**{len(unmatched_mlx)}**",
        f"- 未匹配 CT2 段：**{len(unmatched_ct2)}**",
        f"- CT2 数字/日期/单位候选：`{numeric_tokens(ct2_text)}`",
        f"- MLX 数字/日期/单位候选：`{numeric_tokens(mlx_text)}`",
        "",
        "## 规范化全文",
        "",
        "### CT2",
        "",
        ct2_normalized,
        "",
        "### MLX",
        "",
        mlx_normalized,
        "",
        "## 按时间段并排对照",
        "",
        "| 时间 | CT2 | MLX | 段内相似度 |",
        "|---|---|---|---:|",
    ]

    for mlx_index in unmatched_mlx:
        segment = mlx[mlx_index]
        lines.append(f"| {interval(segment)} | — | {markdown_text(segment.text)} | 0.000 |")

    for ct2_index, ct2_segment in enumerate(ct2):
        mlx_indices = assignments[ct2_index]
        assigned_text = " ".join(mlx[index].text for index in mlx_indices)
        similarity = difflib.SequenceMatcher(
            a=normalized_text(ct2_segment.text),
            b=normalized_text(assigned_text),
            autojunk=False,
        ).ratio()
        mlx_display = "<br>".join(
            f"[{interval(mlx[index])}] {markdown_text(mlx[index].text)}" for index in mlx_indices
        )
        lines.append(
            f"| {interval(ct2_segment)} | {markdown_text(ct2_segment.text)} | "
            f"{mlx_display or '—'} | {similarity:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 候选专名与语义差异",
            "",
            "以下内容由字符差分自动提取，需要结合音频人工判定；它不是词法或专名识别器。",
            "",
            "| 时间 | 类型 | CT2 | MLX |",
            "|---|---|---|---|",
        ]
    )
    for candidate in candidates[:40]:
        lines.append(
            f"| {candidate['time']} | {candidate['operation']} | "
            f"{markdown_text(candidate['ct2'])} | {markdown_text(candidate['mlx'])} |"
        )
    if not candidates:
        lines.append("| — | — | 未发现 | 未发现 |")

    lines.extend(
        [
            "",
            "## 自动发现",
            "",
            f"- 未对齐 MLX：{[interval(mlx[index]) + ' ' + mlx[index].text for index in unmatched_mlx] or '无'}",
            f"- 未匹配 CT2：{[interval(ct2[index]) + ' ' + ct2[index].text for index in unmatched_ct2] or '无'}",
            "- 自动统计只能定位差异，不能替代语义和专名的人工判断。",
            "",
            "## 人工复核字段",
            "",
            "- 中文完整性与语义：待用户确认",
            "- 专有名词：待用户确认",
            "- 数字、日期和单位：待用户确认",
            "- 长句连贯性：待用户确认",
            "- 幻觉、重复和漏译：待用户确认",
            "- 标点与断句：待用户确认",
            "- 最终结论：`pending_user_confirmation`",
            "",
        ]
    )

    summary = {
        "length_ratio": length_ratio,
        "text_similarity": text_similarity,
        "ct2_stats": ct2_stats,
        "mlx_stats": mlx_stats,
        "unmatched_mlx": unmatched_mlx,
        "unmatched_ct2": unmatched_ct2,
        "difference_candidates": candidates,
    }
    return "\n".join(lines), summary


def safe_label(path: Path) -> str:
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


def main() -> int:
    arguments = parse_args()
    audio_path = arguments.audio_path.expanduser().resolve()
    ct2_path = arguments.ct2_srt.expanduser().resolve()
    if not audio_path.is_file() or audio_path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty audio: {audio_path}")
    if not ct2_path.is_file() or ct2_path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty CT2 SRT: {ct2_path}")

    audio_sha256 = sha256_file(audio_path)
    smoke_path, smoke_report = smoke_report_for_audio(audio_sha256)
    ct2_segments = parse_srt(ct2_path)
    mlx_output_segments = mlx_segments(smoke_report)
    duration = float(smoke_report["audio"]["duration_seconds"])

    markdown, summary = comparison_markdown(
        audio_label=safe_label(audio_path),
        audio_sha256=audio_sha256,
        ct2_label=safe_label(ct2_path),
        ct2_sha256=sha256_file(ct2_path),
        smoke_label=safe_label(smoke_path),
        duration=duration,
        ct2=ct2_segments,
        mlx=mlx_output_segments,
    )
    report_path = smoke_path.parent / "ct2-comparison.md"
    atomic_write_text(report_path, markdown)

    print(f"CT2 segments: {len(ct2_segments)}")
    print(f"MLX segments: {len(mlx_output_segments)}")
    print(f"MLX/CT2 normalized length ratio: {summary['length_ratio']:.3f}")
    print(f"Full-text similarity: {summary['text_similarity']:.3f}")
    print(f"Unmatched MLX segments: {len(summary['unmatched_mlx'])}")
    print(f"Unmatched CT2 segments: {len(summary['unmatched_ct2'])}")
    print(f"Difference candidates: {len(summary['difference_candidates'])}")
    print(f"Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
