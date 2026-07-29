import json
from pathlib import Path
import subprocess
import sys

import pytest

from srt_evaluation import (
    ManifestValidationError,
    SrtValidationError,
    evaluate_manifest,
    levenshtein_distance,
    load_manifest,
    parse_srt,
    report_as_json,
    report_as_text,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_srt(path, cues):
    blocks = []
    for index, start, end, text in cues:
        blocks.append(f"{index}\n{start} --> {end}\n{text}")
    path.write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def _write_manifest(path, entries, **extra):
    manifest = {"schema_version": 1, "entries": entries, **extra}
    path.write_text(json.dumps(manifest), encoding="utf-8")


def _entry(entry_id, group_id, generated_srt, reference_srt, **extra):
    return {
        "id": entry_id,
        "group_id": group_id,
        "media": f"opaque-source:{group_id}",
        "generated_srt": generated_srt,
        "reference_srt": reference_srt,
        "language": "en",
        "reference_kind": "verbatim",
        **extra,
    }


def test_levenshtein_distance_handles_strings_and_token_sequences():
    assert levenshtein_distance("kitten", "sitting") == 3
    assert levenshtein_distance(["one", "two"], ["one", "new", "two"]) == 1
    assert levenshtein_distance("", "abc") == 3


def test_evaluate_manifest_reports_expected_metrics_and_effort(tmp_path):
    _write_srt(
        tmp_path / "generated.srt",
        [(1, "00:00:00,000", "00:00:01,000", "cat")],
    )
    _write_srt(
        tmp_path / "reference.srt",
        [(1, "00:00:00,100", "00:00:01,100", "cut")],
    )
    manifest_path = tmp_path / "manifest.json"
    _write_manifest(
        manifest_path,
        [
            _entry(
                "sample",
                "recording-a",
                "generated.srt",
                "reference.srt",
                manual_edit_minutes=5,
                media_duration_seconds=600,
            )
        ],
    )

    report = evaluate_manifest(manifest_path)
    result = report["entries"][0]

    assert report["report_schema_version"] == 1
    assert result["media"] == "opaque-source:recording-a"
    assert "media=opaque-source:recording-a" in report_as_text(report)
    assert result["text"]["edit_distance"] == 1
    assert result["text"]["normalized_edit_distance"] == pytest.approx(1 / 3)
    assert result["verbatim_metrics"]["word_error_rate"] == 1.0
    assert result["verbatim_metrics"]["character_error_rate"] == pytest.approx(1 / 3)
    assert result["timing"]["timeline_intersection_ms"] == 900
    assert result["timing"]["timeline_union_ms"] == 1100
    assert result["timing"]["timeline_intersection_over_union"] == pytest.approx(
        900 / 1100
    )
    assert result["timing"]["mean_symmetric_boundary_error_ms"] == 100
    assert result["segmentation"]["boundary_f1_at_500ms"] == 1.0
    assert result["correction_effort"]["manual_edit_minutes_per_media_hour"] == 30
    assert report["summary"]["correction_effort"][
        "manual_edit_minutes_per_media_hour"
    ] == 30


def test_display_reference_omits_wer_and_cer(tmp_path):
    _write_srt(
        tmp_path / "generated.srt",
        [(1, "00:00:00,000", "00:00:01,000", "Hello there")],
    )
    _write_srt(
        tmp_path / "reference.srt",
        [(1, "00:00:00,000", "00:00:01,000", "Hello!")],
    )
    manifest_path = tmp_path / "manifest.json"
    _write_manifest(
        manifest_path,
        [
            _entry(
                "display",
                "recording",
                "generated.srt",
                "reference.srt",
                reference_kind="display",
            )
        ],
    )

    report = evaluate_manifest(manifest_path)

    assert "verbatim_metrics" not in report["entries"][0]
    assert "verbatim_metrics" not in report["summary"]
    assert "WER" not in report_as_text(report)


def test_exact_empty_pair_is_valid_and_does_not_bias_aggregate_denominators(tmp_path):
    (tmp_path / "empty-generated.srt").write_text("", encoding="utf-8")
    (tmp_path / "empty-reference.srt").write_text("\ufeff\n", encoding="utf-8")
    _write_srt(
        tmp_path / "active-generated.srt",
        [
            (1, "00:00:00,000", "00:00:01,000", "cat"),
            (2, "00:00:01,000", "00:00:02,000", "extra"),
        ],
    )
    _write_srt(
        tmp_path / "active-reference.srt",
        [(1, "00:00:00,000", "00:00:01,000", "cut extra")],
    )
    manifest_path = tmp_path / "manifest.json"
    _write_manifest(
        manifest_path,
        [
            _entry(
                "silence",
                "recording-silence",
                "empty-generated.srt",
                "empty-reference.srt",
            ),
            _entry(
                "active",
                "recording-active",
                "active-generated.srt",
                "active-reference.srt",
            ),
        ],
    )

    report = evaluate_manifest(manifest_path)
    silence = next(entry for entry in report["entries"] if entry["id"] == "silence")
    active = next(entry for entry in report["entries"] if entry["id"] == "active")

    assert parse_srt("") == []
    assert silence["text"]["normalized_edit_distance"] == 0
    assert silence["segmentation"]["normalized_cue_count_difference"] == 0
    assert silence["segmentation"]["boundary_precision_at_500ms"] == 1
    assert silence["segmentation"]["boundary_recall_at_500ms"] == 1
    assert silence["segmentation"]["boundary_f1_at_500ms"] == 1
    assert silence["timing"]["timeline_intersection_over_union"] == 1
    assert silence["timing"]["mean_symmetric_boundary_error_ms"] is None
    assert silence["verbatim_metrics"]["word_error_rate"] == 0
    assert silence["verbatim_metrics"]["character_error_rate"] == 0
    assert report["summary"]["text"]["normalized_edit_distance"] == active[
        "text"
    ]["normalized_edit_distance"]
    assert report["summary"]["segmentation"][
        "normalized_cue_count_difference"
    ] == active["segmentation"]["normalized_cue_count_difference"]


@pytest.mark.parametrize(
    ("generated_text", "reference_text", "expected_wer", "expected_cer"),
    [("ghost", None, 1.0, 5.0), (None, "voice", 1.0, 1.0)],
)
def test_one_sided_empty_reports_timing_failure_and_verbatim_errors(
    tmp_path, generated_text, reference_text, expected_wer, expected_cer
):
    generated_path = tmp_path / "generated.srt"
    reference_path = tmp_path / "reference.srt"
    if generated_text is None:
        generated_path.write_text("", encoding="utf-8")
    else:
        _write_srt(
            generated_path,
            [(1, "00:00:00,000", "00:00:01,000", generated_text)],
        )
    if reference_text is None:
        reference_path.write_text("", encoding="utf-8")
    else:
        _write_srt(
            reference_path,
            [(1, "00:00:00,000", "00:00:01,000", reference_text)],
        )
    manifest_path = tmp_path / "manifest.json"
    _write_manifest(
        manifest_path,
        [_entry("silence-check", "recording", "generated.srt", "reference.srt")],
    )

    result = evaluate_manifest(manifest_path)["entries"][0]

    assert result["timing"]["timeline_intersection_over_union"] == 0
    assert result["timing"]["mean_symmetric_boundary_error_ms"] is None
    assert result["segmentation"]["boundary_precision_at_500ms"] == 0
    assert result["segmentation"]["boundary_recall_at_500ms"] == 0
    assert result["segmentation"]["boundary_f1_at_500ms"] == 0
    assert result["verbatim_metrics"]["word_error_rate"] == expected_wer
    assert result["verbatim_metrics"]["character_error_rate"] == expected_cer


def test_paths_are_relative_to_manifest_and_report_order_is_deterministic(
    tmp_path, monkeypatch
):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    for name in ("a", "z"):
        _write_srt(
            corpus / f"{name}-generated.srt",
            [(1, "00:00:00,000", "00:00:01,000", name)],
        )
        _write_srt(
            corpus / f"{name}-reference.srt",
            [(1, "00:00:00,000", "00:00:01,000", name)],
        )
    manifest_path = corpus / "manifest.json"
    _write_manifest(
        manifest_path,
        [
            _entry("z", "group-z", "z-generated.srt", "z-reference.srt"),
            _entry("a", "group-a", "a-generated.srt", "a-reference.srt"),
        ],
    )
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    first = evaluate_manifest(manifest_path)
    second = evaluate_manifest(manifest_path)

    assert [entry["id"] for entry in first["entries"]] == ["a", "z"]
    assert [group["group_id"] for group in first["groups"]] == [
        "group-a",
        "group-z",
    ]
    assert first["groups"][0]["entry_ids"] == ["a"]
    assert report_as_json(first) == report_as_json(second)
    assert "group_id wholly within one" in first["metric_definitions"]["grouping"]


@pytest.mark.parametrize(
    ("manifest", "message"),
    [
        ({"schema_version": 2, "entries": []}, "schema_version must be 1"),
        ({"schema_version": 1, "entries": []}, "non-empty JSON array"),
        (
            {
                "schema_version": 1,
                "entries": [
                    {
                        "id": "sample",
                        "generated_srt": "generated.srt",
                        "reference_srt": "reference.srt",
                        "language": "en",
                        "reference_kind": "display",
                    }
                ],
            },
            "group_id",
        ),
    ],
)
def test_load_manifest_rejects_malformed_schema(tmp_path, manifest, message):
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ManifestValidationError, match=message):
        load_manifest(manifest_path)


def test_load_manifest_rejects_duplicate_ids(tmp_path):
    _write_srt(
        tmp_path / "generated.srt",
        [(1, "00:00:00,000", "00:00:01,000", "text")],
    )
    _write_srt(
        tmp_path / "reference.srt",
        [(1, "00:00:00,000", "00:00:01,000", "text")],
    )
    duplicate = _entry(
        "same", "recording", "generated.srt", "reference.srt"
    )
    manifest_path = tmp_path / "manifest.json"
    _write_manifest(manifest_path, [duplicate, duplicate])

    with pytest.raises(ManifestValidationError, match="Duplicate entry id"):
        load_manifest(manifest_path)


def test_load_manifest_requires_nonempty_media_identifier(tmp_path):
    manifest_entry = _entry(
        "sample", "recording", "generated.srt", "reference.srt"
    )
    manifest_entry["media"] = ""
    manifest_path = tmp_path / "manifest.json"
    _write_manifest(manifest_path, [manifest_entry])

    with pytest.raises(ManifestValidationError, match="media must be a non-empty string"):
        load_manifest(manifest_path)


@pytest.mark.parametrize(
    "content",
    [
        "1\nnot a timestamp\ntext\n",
        "1\n00:00:02,000 --> 00:00:01,000\ntext\n",
        "1\n00:61:00,000 --> 00:61:01,000\ntext\n",
        "one\n00:00:00,000 --> 00:00:01,000\ntext\n",
        "1\n00:00:00,000 --> 00:00:01,000\n   \n",
    ],
)
def test_parse_srt_rejects_malformed_documents(content):
    with pytest.raises(SrtValidationError):
        parse_srt(content)


def test_cli_emits_json_and_returns_nonzero_for_invalid_input(tmp_path):
    _write_srt(
        tmp_path / "generated.srt",
        [(1, "00:00:00,000", "00:00:01,000", "same")],
    )
    _write_srt(
        tmp_path / "reference.srt",
        [(1, "00:00:00,000", "00:00:01,000", "same")],
    )
    manifest_path = tmp_path / "manifest.json"
    _write_manifest(
        manifest_path,
        [_entry("sample", "recording", "generated.srt", "reference.srt")],
    )

    success = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "evaluate_accuracy.py"),
            str(manifest_path),
            "--format",
            "json",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    failure = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "evaluate_accuracy.py"),
            str(tmp_path / "missing.json"),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert success.returncode == 0
    assert json.loads(success.stdout)["summary"]["entry_count"] == 1
    assert success.stderr == ""
    assert failure.returncode != 0
    assert "accuracy evaluation failed" in failure.stderr
