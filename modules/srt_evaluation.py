"""Deterministic, dependency-free evaluation of generated SRT files.

The manifest and report formats are deliberately versioned.  ``media`` is an
opaque source identifier and is never opened by this evaluator.  A manifest
entry's ``group_id`` identifies the complete source recording (or another
indivisible source group).  Consumers creating train/evaluation splits must keep
all entries with the same group ID in the same split.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Sequence
import unicodedata


MANIFEST_SCHEMA_VERSION = 1
REPORT_SCHEMA_VERSION = 1
BOUNDARY_TOLERANCE_MS = 500
REFERENCE_KINDS = frozenset({"display", "verbatim"})

_TIMESTAMP_RE = re.compile(
    r"^(?P<start>\d{2,}:\d{2}:\d{2},\d{3})\s+-->\s+"
    r"(?P<end>\d{2,}:\d{2}:\d{2},\d{3})$"
)
_SRT_TIME_RE = re.compile(
    r"^(?P<hours>\d{2,}):(?P<minutes>\d{2}):"
    r"(?P<seconds>\d{2}),(?P<milliseconds>\d{3})$"
)
_ENTRY_REQUIRED_FIELDS = frozenset(
    {
        "id",
        "group_id",
        "media",
        "generated_srt",
        "reference_srt",
        "language",
        "reference_kind",
    }
)
_ENTRY_OPTIONAL_FIELDS = frozenset(
    {"manual_edit_minutes", "media_duration_seconds"}
)
_MANIFEST_FIELDS = frozenset({"schema_version", "entries", "name", "description"})


class EvaluationError(ValueError):
    """Base class for actionable evaluation input errors."""


class ManifestValidationError(EvaluationError):
    """Raised when an evaluation manifest does not satisfy schema version 1."""


class SrtValidationError(EvaluationError):
    """Raised when an SRT file is unreadable or malformed."""


@dataclass(frozen=True)
class Cue:
    index: int
    start_ms: int
    end_ms: int
    text: str


@dataclass(frozen=True)
class ManifestEntry:
    id: str
    group_id: str
    media: str
    generated_srt: str
    reference_srt: str
    generated_path: Path
    reference_path: Path
    language: str
    reference_kind: str
    manual_edit_minutes: float | None = None
    media_duration_seconds: float | None = None


def _parse_srt_time(value: str, *, source: Path, cue_number: int) -> int:
    match = _SRT_TIME_RE.fullmatch(value)
    if match is None:
        raise SrtValidationError(
            f"{source}: cue {cue_number} has invalid timestamp {value!r}"
        )

    hours = int(match.group("hours"))
    minutes = int(match.group("minutes"))
    seconds = int(match.group("seconds"))
    milliseconds = int(match.group("milliseconds"))
    if minutes >= 60 or seconds >= 60:
        raise SrtValidationError(
            f"{source}: cue {cue_number} has an out-of-range timestamp {value!r}"
        )
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + milliseconds


def parse_srt(content: str, *, source: str | Path = "<SRT>") -> list[Cue]:
    """Parse and validate a SubRip document.

    Cue numbers need not be consecutive, but they must be positive and unique.
    Overlapping cues are valid; cue start times must remain ordered.  An empty
    document is a valid zero-cue subtitle track, which is needed for silence
    evaluation samples.
    """

    source_path = Path(source)
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    normalized = normalized.lstrip("\ufeff").strip()
    if not normalized:
        return []

    blocks = re.split(r"\n[ \t]*\n+", normalized)
    cues: list[Cue] = []
    seen_indices: set[int] = set()
    previous_start_ms = -1

    for block_number, block in enumerate(blocks, start=1):
        lines = block.split("\n")
        if len(lines) < 3:
            raise SrtValidationError(
                f"{source_path}: cue block {block_number} must contain an index, "
                "a timestamp range, and text"
            )

        index_text = lines[0].strip()
        if not re.fullmatch(r"[1-9]\d*", index_text):
            raise SrtValidationError(
                f"{source_path}: cue block {block_number} has invalid index "
                f"{index_text!r}"
            )
        index = int(index_text)
        if index in seen_indices:
            raise SrtValidationError(
                f"{source_path}: cue index {index} appears more than once"
            )

        timestamp_match = _TIMESTAMP_RE.fullmatch(lines[1].strip())
        if timestamp_match is None:
            raise SrtValidationError(
                f"{source_path}: cue {index} has an invalid timestamp range"
            )
        start_ms = _parse_srt_time(
            timestamp_match.group("start"), source=source_path, cue_number=index
        )
        end_ms = _parse_srt_time(
            timestamp_match.group("end"), source=source_path, cue_number=index
        )
        if end_ms <= start_ms:
            raise SrtValidationError(
                f"{source_path}: cue {index} must end after it starts"
            )
        if start_ms < previous_start_ms:
            raise SrtValidationError(
                f"{source_path}: cue {index} starts before the preceding cue"
            )

        text = "\n".join(lines[2:])
        if not text.strip():
            raise SrtValidationError(f"{source_path}: cue {index} has no text")

        cues.append(Cue(index=index, start_ms=start_ms, end_ms=end_ms, text=text))
        seen_indices.add(index)
        previous_start_ms = start_ms

    return cues


def load_srt(path: str | Path) -> list[Cue]:
    source = Path(path)
    try:
        content = source.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as error:
        raise SrtValidationError(f"Cannot read SRT {source}: {error}") from error
    return parse_srt(content, source=source)


def _require_nonempty_string(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ManifestValidationError(f"{location} must be a non-empty string")
    return value


def _optional_number(value: Any, location: str, *, positive: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ManifestValidationError(f"{location} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ManifestValidationError(f"{location} must be finite")
    if positive and result <= 0:
        raise ManifestValidationError(f"{location} must be greater than zero")
    if not positive and result < 0:
        raise ManifestValidationError(f"{location} cannot be negative")
    return result


def _resolve_srt_path(raw_path: str, manifest_directory: Path, location: str) -> Path:
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = manifest_directory / candidate
    candidate = candidate.resolve()
    if not candidate.is_file():
        raise ManifestValidationError(f"{location} does not exist or is not a file: {candidate}")
    return candidate


def load_manifest(path: str | Path) -> list[ManifestEntry]:
    """Load manifest schema version 1 and return deterministically ordered entries."""

    manifest_path = Path(path).resolve()
    try:
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    except OSError as error:
        raise ManifestValidationError(
            f"Cannot read evaluation manifest {manifest_path}: {error}"
        ) from error
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ManifestValidationError(
            f"Evaluation manifest {manifest_path} is not valid UTF-8 JSON: {error}"
        ) from error

    if not isinstance(manifest_data, dict):
        raise ManifestValidationError("Evaluation manifest root must be a JSON object")
    unknown_manifest_fields = set(manifest_data) - _MANIFEST_FIELDS
    if unknown_manifest_fields:
        names = ", ".join(sorted(unknown_manifest_fields))
        raise ManifestValidationError(f"Evaluation manifest has unknown field(s): {names}")
    if manifest_data.get("schema_version") != MANIFEST_SCHEMA_VERSION:
        raise ManifestValidationError(
            f"schema_version must be {MANIFEST_SCHEMA_VERSION}"
        )

    entries_data = manifest_data.get("entries")
    if not isinstance(entries_data, list) or not entries_data:
        raise ManifestValidationError("entries must be a non-empty JSON array")

    entries: list[ManifestEntry] = []
    seen_ids: set[str] = set()
    manifest_directory = manifest_path.parent
    for position, raw_entry in enumerate(entries_data):
        location = f"entries[{position}]"
        if not isinstance(raw_entry, dict):
            raise ManifestValidationError(f"{location} must be a JSON object")

        missing = _ENTRY_REQUIRED_FIELDS - set(raw_entry)
        unknown = set(raw_entry) - _ENTRY_REQUIRED_FIELDS - _ENTRY_OPTIONAL_FIELDS
        if missing:
            names = ", ".join(sorted(missing))
            raise ManifestValidationError(f"{location} is missing field(s): {names}")
        if unknown:
            names = ", ".join(sorted(unknown))
            raise ManifestValidationError(f"{location} has unknown field(s): {names}")

        entry_id = _require_nonempty_string(raw_entry["id"], f"{location}.id")
        if entry_id in seen_ids:
            raise ManifestValidationError(f"Duplicate entry id: {entry_id!r}")
        seen_ids.add(entry_id)

        group_id = _require_nonempty_string(
            raw_entry["group_id"], f"{location}.group_id"
        )
        media = _require_nonempty_string(raw_entry["media"], f"{location}.media")
        generated_srt = _require_nonempty_string(
            raw_entry["generated_srt"], f"{location}.generated_srt"
        )
        reference_srt = _require_nonempty_string(
            raw_entry["reference_srt"], f"{location}.reference_srt"
        )
        language = _require_nonempty_string(
            raw_entry["language"], f"{location}.language"
        )
        reference_kind = _require_nonempty_string(
            raw_entry["reference_kind"], f"{location}.reference_kind"
        )
        if reference_kind not in REFERENCE_KINDS:
            kinds = ", ".join(sorted(REFERENCE_KINDS))
            raise ManifestValidationError(
                f"{location}.reference_kind must be one of: {kinds}"
            )

        has_edit_minutes = "manual_edit_minutes" in raw_entry
        has_media_duration = "media_duration_seconds" in raw_entry
        if has_edit_minutes != has_media_duration:
            raise ManifestValidationError(
                f"{location} must provide manual_edit_minutes and "
                "media_duration_seconds together"
            )
        manual_edit_minutes = None
        media_duration_seconds = None
        if has_edit_minutes:
            manual_edit_minutes = _optional_number(
                raw_entry["manual_edit_minutes"],
                f"{location}.manual_edit_minutes",
                positive=False,
            )
            media_duration_seconds = _optional_number(
                raw_entry["media_duration_seconds"],
                f"{location}.media_duration_seconds",
                positive=True,
            )

        entries.append(
            ManifestEntry(
                id=entry_id,
                group_id=group_id,
                media=media,
                generated_srt=generated_srt,
                reference_srt=reference_srt,
                generated_path=_resolve_srt_path(
                    generated_srt, manifest_directory, f"{location}.generated_srt"
                ),
                reference_path=_resolve_srt_path(
                    reference_srt, manifest_directory, f"{location}.reference_srt"
                ),
                language=language,
                reference_kind=reference_kind,
                manual_edit_minutes=manual_edit_minutes,
                media_duration_seconds=media_duration_seconds,
            )
        )

    return sorted(entries, key=lambda entry: (entry.group_id, entry.id))


def _normalized_subtitle_text(cues: Iterable[Cue]) -> str:
    # Keep case and punctuation: both can represent real manual correction effort.
    combined = " ".join(cue.text for cue in cues)
    return " ".join(unicodedata.normalize("NFKC", combined).split())


def _normalized_asr_text(cues: Iterable[Cue]) -> str:
    return _normalized_subtitle_text(cues).casefold()


def levenshtein_distance(left: Sequence[Any], right: Sequence[Any]) -> int:
    """Return Levenshtein distance using a deterministic bit-parallel algorithm."""

    if len(left) > len(right):
        left, right = right, left
    if not left:
        return len(right)

    character_masks: dict[Any, int] = {}
    for position, value in enumerate(left):
        character_masks[value] = character_masks.get(value, 0) | (1 << position)

    positive = ~0
    negative = 0
    score = len(left)
    last = 1 << (len(left) - 1)
    for value in right:
        equal = character_masks.get(value, 0)
        changed = equal | negative
        horizontal = (((equal & positive) + positive) ^ positive) | equal
        positive_horizontal = negative | ~(horizontal | positive)
        negative_horizontal = positive & horizontal
        if positive_horizontal & last:
            score += 1
        if negative_horizontal & last:
            score -= 1
        positive_horizontal = (positive_horizontal << 1) | 1
        negative_horizontal <<= 1
        positive = negative_horizontal | ~(changed | positive_horizontal)
        negative = positive_horizontal & changed
    return score


def _rounded_ratio(numerator: int | float, denominator: int | float) -> float:
    if denominator == 0:
        return 0.0
    return round(numerator / denominator, 6)


def _merge_intervals(cues: Iterable[Cue]) -> list[tuple[int, int]]:
    intervals: list[list[int]] = []
    for cue in cues:
        if intervals and cue.start_ms <= intervals[-1][1]:
            intervals[-1][1] = max(intervals[-1][1], cue.end_ms)
        else:
            intervals.append([cue.start_ms, cue.end_ms])
    return [(start, end) for start, end in intervals]


def _interval_duration(intervals: Iterable[tuple[int, int]]) -> int:
    return sum(end - start for start, end in intervals)


def _intersection_duration(
    left: list[tuple[int, int]], right: list[tuple[int, int]]
) -> int:
    total = 0
    left_position = 0
    right_position = 0
    while left_position < len(left) and right_position < len(right):
        left_start, left_end = left[left_position]
        right_start, right_end = right[right_position]
        total += max(0, min(left_end, right_end) - max(left_start, right_start))
        if left_end <= right_end:
            left_position += 1
        else:
            right_position += 1
    return total


def _nearest_distance(value: int, sorted_values: list[int]) -> int:
    # Lists are small relative to text, and this linear form is easy to audit.
    return min(abs(value - candidate) for candidate in sorted_values)


def _match_boundaries(
    generated: list[int], reference: list[int], tolerance_ms: int
) -> int:
    generated_position = 0
    reference_position = 0
    matches = 0
    while generated_position < len(generated) and reference_position < len(reference):
        generated_value = generated[generated_position]
        reference_value = reference[reference_position]
        if abs(generated_value - reference_value) <= tolerance_ms:
            matches += 1
            generated_position += 1
            reference_position += 1
        elif generated_value < reference_value:
            generated_position += 1
        else:
            reference_position += 1
    return matches


def _entry_metrics(entry: ManifestEntry) -> tuple[dict[str, Any], dict[str, Any]]:
    generated_cues = load_srt(entry.generated_path)
    reference_cues = load_srt(entry.reference_path)

    generated_text = _normalized_subtitle_text(generated_cues)
    reference_text = _normalized_subtitle_text(reference_cues)
    text_edits = levenshtein_distance(generated_text, reference_text)
    # Exact-empty pairs contribute no denominator to pooled normalized metrics.
    text_denominator = max(len(generated_text), len(reference_text))

    generated_intervals = _merge_intervals(generated_cues)
    reference_intervals = _merge_intervals(reference_cues)
    generated_duration = _interval_duration(generated_intervals)
    reference_duration = _interval_duration(reference_intervals)
    intersection = _intersection_duration(generated_intervals, reference_intervals)
    union = generated_duration + reference_duration - intersection

    generated_boundaries = sorted(
        boundary
        for cue in generated_cues
        for boundary in (cue.start_ms, cue.end_ms)
    )
    reference_boundaries = sorted(
        boundary
        for cue in reference_cues
        for boundary in (cue.start_ms, cue.end_ms)
    )
    if generated_boundaries and reference_boundaries:
        boundary_error_sum: int | None = sum(
            _nearest_distance(boundary, reference_boundaries)
            for boundary in generated_boundaries
        ) + sum(
            _nearest_distance(boundary, generated_boundaries)
            for boundary in reference_boundaries
        )
        boundary_comparisons = len(generated_boundaries) + len(reference_boundaries)
        boundary_matches = _match_boundaries(
            generated_boundaries, reference_boundaries, BOUNDARY_TOLERANCE_MS
        )
        boundary_precision = _rounded_ratio(
            boundary_matches, len(generated_boundaries)
        )
        boundary_recall = _rounded_ratio(
            boundary_matches, len(reference_boundaries)
        )
        boundary_f1 = (
            _rounded_ratio(
                2 * boundary_precision * boundary_recall,
                boundary_precision + boundary_recall,
            )
            if boundary_precision + boundary_recall
            else 0.0
        )
    else:
        boundary_error_sum = None
        boundary_comparisons = 0
        boundary_matches = 0
        exact_empty_pair = not generated_boundaries and not reference_boundaries
        boundary_precision = 1.0 if exact_empty_pair else 0.0
        boundary_recall = 1.0 if exact_empty_pair else 0.0
        boundary_f1 = 1.0 if exact_empty_pair else 0.0

    report: dict[str, Any] = {
        "id": entry.id,
        "group_id": entry.group_id,
        "media": entry.media,
        "language": entry.language,
        "reference_kind": entry.reference_kind,
        "generated_srt": entry.generated_srt,
        "reference_srt": entry.reference_srt,
        "text": {
            "edit_distance": text_edits,
            "generated_characters": len(generated_text),
            "normalized_edit_distance": _rounded_ratio(
                text_edits, text_denominator
            ),
            "reference_characters": len(reference_text),
        },
        "segmentation": {
            "absolute_cue_count_difference": abs(
                len(generated_cues) - len(reference_cues)
            ),
            "boundary_f1_at_500ms": boundary_f1,
            "boundary_precision_at_500ms": boundary_precision,
            "boundary_recall_at_500ms": boundary_recall,
            "generated_cues": len(generated_cues),
            "normalized_cue_count_difference": _rounded_ratio(
                abs(len(generated_cues) - len(reference_cues)),
                max(len(generated_cues), len(reference_cues)),
            ),
            "reference_cues": len(reference_cues),
        },
        "timing": {
            "generated_timeline_ms": generated_duration,
            "mean_symmetric_boundary_error_ms": (
                _rounded_ratio(boundary_error_sum, boundary_comparisons)
                if boundary_error_sum is not None
                else None
            ),
            "reference_timeline_ms": reference_duration,
            "timeline_disagreement_ms": union - intersection,
            "timeline_intersection_over_union": (
                _rounded_ratio(intersection, union) if union else 1.0
            ),
            "timeline_intersection_ms": intersection,
            "timeline_union_ms": union,
        },
    }

    raw: dict[str, Any] = {
        "boundary_comparisons": boundary_comparisons,
        "boundary_error_sum": boundary_error_sum,
        "boundary_matches": boundary_matches,
        "generated_boundaries": len(generated_boundaries),
        "generated_cues": len(generated_cues),
        "generated_timeline_ms": generated_duration,
        "reference_boundaries": len(reference_boundaries),
        "reference_cues": len(reference_cues),
        "reference_kind": entry.reference_kind,
        "reference_timeline_ms": reference_duration,
        "text_denominator": text_denominator,
        "text_edits": text_edits,
        "timeline_intersection_ms": intersection,
        "timeline_union_ms": union,
    }

    if entry.manual_edit_minutes is not None and entry.media_duration_seconds is not None:
        report["correction_effort"] = {
            "manual_edit_minutes": entry.manual_edit_minutes,
            "media_duration_seconds": entry.media_duration_seconds,
            "manual_edit_minutes_per_media_hour": round(
                entry.manual_edit_minutes * 3600 / entry.media_duration_seconds, 6
            ),
        }
        raw["manual_edit_minutes"] = entry.manual_edit_minutes
        raw["media_duration_seconds"] = entry.media_duration_seconds

    if entry.reference_kind == "verbatim":
        generated_asr_text = _normalized_asr_text(generated_cues)
        reference_asr_text = _normalized_asr_text(reference_cues)
        generated_words = generated_asr_text.split()
        reference_words = reference_asr_text.split()
        generated_characters = list(generated_asr_text.replace(" ", ""))
        reference_characters = list(reference_asr_text.replace(" ", ""))
        word_edits = levenshtein_distance(generated_words, reference_words)
        character_edits = levenshtein_distance(
            generated_characters, reference_characters
        )
        report["verbatim_metrics"] = {
            "character_error_rate": _rounded_ratio(
                character_edits, max(len(reference_characters), 1)
            ),
            "character_errors": character_edits,
            "reference_characters": len(reference_characters),
            "reference_words": len(reference_words),
            "word_error_rate": _rounded_ratio(
                word_edits, max(len(reference_words), 1)
            ),
            "word_errors": word_edits,
        }
        raw.update(
            {
                "character_errors": character_edits,
                "reference_characters": len(reference_characters),
                "reference_words": len(reference_words),
                "word_errors": word_edits,
            }
        )

    return report, raw


def _aggregate(raw_entries: list[dict[str, Any]]) -> dict[str, Any]:
    text_edits = sum(entry["text_edits"] for entry in raw_entries)
    text_denominator = sum(entry["text_denominator"] for entry in raw_entries)
    generated_cues = sum(entry["generated_cues"] for entry in raw_entries)
    reference_cues = sum(entry["reference_cues"] for entry in raw_entries)
    cue_count_difference = sum(
        abs(entry["generated_cues"] - entry["reference_cues"])
        for entry in raw_entries
    )
    cue_count_denominator = sum(
        max(entry["generated_cues"], entry["reference_cues"])
        for entry in raw_entries
    )
    boundary_matches = sum(entry["boundary_matches"] for entry in raw_entries)
    generated_boundaries = sum(entry["generated_boundaries"] for entry in raw_entries)
    reference_boundaries = sum(entry["reference_boundaries"] for entry in raw_entries)
    if generated_boundaries == 0 and reference_boundaries == 0:
        boundary_precision = 1.0
        boundary_recall = 1.0
        boundary_f1 = 1.0
    else:
        boundary_precision = _rounded_ratio(boundary_matches, generated_boundaries)
        boundary_recall = _rounded_ratio(boundary_matches, reference_boundaries)
        boundary_f1 = (
            _rounded_ratio(
                2 * boundary_precision * boundary_recall,
                boundary_precision + boundary_recall,
            )
            if boundary_precision + boundary_recall
            else 0.0
        )
    intersection = sum(entry["timeline_intersection_ms"] for entry in raw_entries)
    union = sum(entry["timeline_union_ms"] for entry in raw_entries)
    comparable_boundaries = [
        entry for entry in raw_entries if entry["boundary_error_sum"] is not None
    ]

    summary: dict[str, Any] = {
        "entry_count": len(raw_entries),
        "reference_kinds": {
            kind: sum(entry["reference_kind"] == kind for entry in raw_entries)
            for kind in sorted(REFERENCE_KINDS)
        },
        "text": {
            "edit_distance": text_edits,
            "normalized_edit_distance": _rounded_ratio(
                text_edits, text_denominator
            ),
        },
        "segmentation": {
            "absolute_cue_count_difference": cue_count_difference,
            "boundary_f1_at_500ms": boundary_f1,
            "boundary_precision_at_500ms": boundary_precision,
            "boundary_recall_at_500ms": boundary_recall,
            "generated_cues": generated_cues,
            "normalized_cue_count_difference": _rounded_ratio(
                cue_count_difference, cue_count_denominator
            ),
            "reference_cues": reference_cues,
        },
        "timing": {
            "generated_timeline_ms": sum(
                entry["generated_timeline_ms"] for entry in raw_entries
            ),
            "mean_symmetric_boundary_error_ms": (
                _rounded_ratio(
                    sum(entry["boundary_error_sum"] for entry in comparable_boundaries),
                    sum(entry["boundary_comparisons"] for entry in comparable_boundaries),
                )
                if comparable_boundaries
                else None
            ),
            "reference_timeline_ms": sum(
                entry["reference_timeline_ms"] for entry in raw_entries
            ),
            "timeline_intersection_over_union": (
                _rounded_ratio(intersection, union) if union else 1.0
            ),
            "timeline_intersection_ms": intersection,
            "timeline_union_ms": union,
            "timeline_disagreement_ms": union - intersection,
        },
    }

    effort_entries = [
        entry for entry in raw_entries if "manual_edit_minutes" in entry
    ]
    if effort_entries:
        edit_minutes = sum(entry["manual_edit_minutes"] for entry in effort_entries)
        media_seconds = sum(
            entry["media_duration_seconds"] for entry in effort_entries
        )
        summary["correction_effort"] = {
            "entries_with_effort": len(effort_entries),
            "manual_edit_minutes": round(edit_minutes, 6),
            "manual_edit_minutes_per_media_hour": round(
                edit_minutes * 3600 / media_seconds, 6
            ),
            "media_duration_seconds": round(media_seconds, 6),
        }

    verbatim_entries = [
        entry for entry in raw_entries if entry["reference_kind"] == "verbatim"
    ]
    if verbatim_entries:
        character_errors = sum(entry["character_errors"] for entry in verbatim_entries)
        reference_characters = sum(
            entry["reference_characters"] for entry in verbatim_entries
        )
        word_errors = sum(entry["word_errors"] for entry in verbatim_entries)
        reference_words = sum(entry["reference_words"] for entry in verbatim_entries)
        summary["verbatim_metrics"] = {
            "character_error_rate": _rounded_ratio(
                character_errors, max(reference_characters, 1)
            ),
            "character_errors": character_errors,
            "entry_count": len(verbatim_entries),
            "reference_characters": reference_characters,
            "reference_words": reference_words,
            "word_error_rate": _rounded_ratio(word_errors, max(reference_words, 1)),
            "word_errors": word_errors,
        }

    return summary


def evaluate_manifest(path: str | Path) -> dict[str, Any]:
    """Evaluate all manifest entries and return a stable report dictionary."""

    manifest_entries = load_manifest(path)
    evaluated: list[tuple[ManifestEntry, dict[str, Any], dict[str, Any]]] = []
    for entry in manifest_entries:
        try:
            report, raw = _entry_metrics(entry)
        except SrtValidationError as error:
            raise SrtValidationError(f"Entry {entry.id!r}: {error}") from error
        evaluated.append((entry, report, raw))

    groups: list[dict[str, Any]] = []
    for group_id in sorted({entry.group_id for entry in manifest_entries}):
        group_items = [item for item in evaluated if item[0].group_id == group_id]
        groups.append(
            {
                "group_id": group_id,
                "entry_ids": [item[0].id for item in group_items],
                "summary": _aggregate([item[2] for item in group_items]),
            }
        )

    summary = _aggregate([item[2] for item in evaluated])
    summary["group_count"] = len(groups)
    return {
        "report_schema_version": REPORT_SCHEMA_VERSION,
        "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
        "metric_definitions": {
            "boundary_tolerance_ms": BOUNDARY_TOLERANCE_MS,
            "grouping": (
                "Keep every group_id wholly within one train, validation, or "
                "evaluation split."
            ),
            "mean_symmetric_boundary_error_ms": (
                "Mean nearest-boundary distance in both generated-to-reference "
                "and reference-to-generated directions; unavailable when either "
                "SRT has no cues."
            ),
            "normalized_cue_count_difference": (
                "Absolute cue count difference divided by the larger cue count."
            ),
            "normalized_text_edit_distance": (
                "Levenshtein edits divided by the larger normalized generated or "
                "reference character count."
            ),
            "subtitle_text_normalization": (
                "Unicode NFKC and collapsed whitespace; case and punctuation retained."
            ),
            "timeline_intersection_over_union": (
                "Intersection divided by union after overlapping cue intervals are "
                "merged independently in each SRT."
            ),
            "verbatim_text_normalization": (
                "Subtitle normalization plus Unicode case folding; CER excludes "
                "whitespace."
            ),
        },
        "summary": summary,
        "groups": groups,
        "entries": [item[1] for item in evaluated],
    }


def report_as_json(report: dict[str, Any]) -> str:
    """Serialize a report identically across repeated runs."""

    return json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _format_metric(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def report_as_text(report: dict[str, Any]) -> str:
    """Render the main report measures in a deterministic human-readable form."""

    summary = report["summary"]
    lines = [
        f"SRT accuracy report v{report['report_schema_version']}",
        (
            f"Entries: {summary['entry_count']} across "
            f"{summary['group_count']} source group(s)"
        ),
        "",
        "Overall",
        (
            "  normalized text edit distance: "
            f"{_format_metric(summary['text']['normalized_edit_distance'])}"
        ),
        (
            "  cues (generated/reference): "
            f"{summary['segmentation']['generated_cues']}/"
            f"{summary['segmentation']['reference_cues']}"
        ),
        (
            "  normalized cue count difference: "
            f"{_format_metric(summary['segmentation']['normalized_cue_count_difference'])}"
        ),
        (
            f"  boundary F1 at {BOUNDARY_TOLERANCE_MS} ms: "
            f"{_format_metric(summary['segmentation']['boundary_f1_at_500ms'])}"
        ),
        (
            "  mean symmetric boundary error (ms): "
            f"{_format_metric(summary['timing']['mean_symmetric_boundary_error_ms'])}"
        ),
        (
            "  timeline intersection over union: "
            f"{_format_metric(summary['timing']['timeline_intersection_over_union'])}"
        ),
    ]
    if "verbatim_metrics" in summary:
        lines.extend(
            [
                (
                    "  WER (verbatim only): "
                    f"{_format_metric(summary['verbatim_metrics']['word_error_rate'])}"
                ),
                (
                    "  CER (verbatim only): "
                    f"{_format_metric(summary['verbatim_metrics']['character_error_rate'])}"
                ),
            ]
        )
    if "correction_effort" in summary:
        lines.append(
            "  manual edit minutes per media hour: "
            f"{_format_metric(summary['correction_effort']['manual_edit_minutes_per_media_hour'])}"
        )

    lines.extend(["", "Groups (keep each group_id in exactly one data split)"])
    for group in report["groups"]:
        group_summary = group["summary"]
        lines.append(
            f"  {group['group_id']}: {group_summary['entry_count']} entry/entries "
            f"[{', '.join(group['entry_ids'])}]"
        )

    lines.extend(["", "Entries"])
    for entry in report["entries"]:
        lines.append(
            f"  {entry['id']} [group={entry['group_id']}, "
            f"media={entry['media']}, kind={entry['reference_kind']}, "
            f"language={entry['language']}]"
        )
        lines.append(
            "    text edit / timing IoU / boundary F1: "
            f"{_format_metric(entry['text']['normalized_edit_distance'])} / "
            f"{_format_metric(entry['timing']['timeline_intersection_over_union'])} / "
            f"{_format_metric(entry['segmentation']['boundary_f1_at_500ms'])}"
        )
        if "verbatim_metrics" in entry:
            lines.append(
                "    WER / CER: "
                f"{_format_metric(entry['verbatim_metrics']['word_error_rate'])} / "
                f"{_format_metric(entry['verbatim_metrics']['character_error_rate'])}"
            )
        if "correction_effort" in entry:
            lines.append(
                "    manual edit minutes per media hour: "
                f"{_format_metric(entry['correction_effort']['manual_edit_minutes_per_media_hour'])}"
            )

    return "\n".join(lines) + "\n"
