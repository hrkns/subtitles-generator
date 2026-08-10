import generate_output
import pytest
from transcription import (
    ModelSpec,
    TranscriptionRun,
    TranscriptionSegment,
    TranscriptionWord,
)


def _run(*segments):
    return TranscriptionRun(
        run_id="test-run",
        source_media_id="test-media",
        model_spec=ModelSpec(),
        language="en",
        segments=tuple(segments),
    )


def _segment(index, start_ms, end_ms, text, *, words=()):
    return TranscriptionSegment(
        id=f"segment-{index}",
        start_ms=start_ms,
        end_ms=end_ms,
        text=text,
        words=tuple(words),
    )


def test_create_srt_content_uses_absolute_times_and_merges_consecutive_segments():
    transcription_run = _run(
        _segment(
            0,
            0,
            1000,
            "Hello",
            words=(
                TranscriptionWord(text="Hello", start_ms=0, end_ms=1000),
            ),
        ),
        _segment(
            1,
            1000,
            2000,
            "Hello",
            words=(
                TranscriptionWord(text="Hello", start_ms=1000, end_ms=2000),
            ),
        ),
        _segment(
            2,
            2000,
            3500,
            "World",
            words=(
                TranscriptionWord(text="World", start_ms=2000, end_ms=3500),
            ),
        ),
        _segment(
            3,
            10000,
            11000,
            "Again",
            words=(
                TranscriptionWord(text="Again", start_ms=10000, end_ms=11000),
            ),
        ),
    )

    srt_content = generate_output.create_srt_content(transcription_run)

    subtitles = generate_output.parse_srt(srt_content)

    assert [subtitle.text for subtitle in subtitles] == ["Hello", "World", "Again"]
    assert [subtitle.index for subtitle in subtitles] == ["1", "2", "3"]
    assert subtitles[0].time_to_str(subtitles[0].start) == "00:00:00,000"
    assert subtitles[0].time_to_str(subtitles[0].end) == "00:00:02,000"
    assert subtitles[1].time_to_str(subtitles[1].start) == "00:00:02,000"
    assert subtitles[1].time_to_str(subtitles[1].end) == "00:00:03,500"
    assert subtitles[2].time_to_str(subtitles[2].start) == "00:00:10,000"
    assert subtitles[2].time_to_str(subtitles[2].end) == "00:00:11,000"


def test_merge_srt_content_replaces_overlaps_and_reindexes():
    original_srt = (
        "1\n"
        "00:00:00,000 --> 00:00:02,000\n"
        "Old 1\n\n"
        "2\n"
        "00:00:02,000 --> 00:00:04,000\n"
        "Old 2\n\n"
        "3\n"
        "00:00:05,000 --> 00:00:06,000\n"
        "Keep\n"
    )
    replacement_srt = (
        "1\n"
        "00:00:01,500 --> 00:00:04,500\n"
        "Replacement\n"
    )

    merged_srt = generate_output.merge_srt_content(original_srt, replacement_srt)
    subtitles = generate_output.parse_srt(merged_srt)

    assert [subtitle.index for subtitle in subtitles] == ["1", "2"]
    assert [subtitle.text for subtitle in subtitles] == ["Replacement", "Keep"]
    assert subtitles[0].time_to_str(subtitles[0].start) == "00:00:01,500"
    assert subtitles[0].time_to_str(subtitles[0].end) == "00:00:04,500"


def test_process_directory_writes_srt_output(tmp_path):
    output_path = tmp_path / "output.srt"
    transcription_run = _run(_segment(0, 0, 2000, "Line one"))

    generate_output.process_directory(str(output_path), transcription_run)

    assert output_path.read_text(encoding="utf-8") == (
        "1\n"
        "00:00:00,000 --> 00:00:02,000\n"
        "Line one"
    )


def test_process_directory_merges_into_existing_output(tmp_path):
    output_path = tmp_path / "output.srt"
    output_path.write_text(
        "1\n"
        "00:00:00,000 --> 00:00:01,000\n"
        "Keep\n\n"
        "2\n"
        "00:00:01,000 --> 00:00:02,000\n"
        "Old\n",
        encoding="utf-8",
    )
    transcription_run = _run(_segment(0, 1000, 2000, "Replacement"))

    result = generate_output.process_directory(
        str(output_path), transcription_run, merge_subtitles=True
    )

    subtitles = generate_output.parse_srt(output_path.read_text(encoding="utf-8"))

    assert [subtitle.index for subtitle in subtitles] == ["1", "2"]
    assert [subtitle.text for subtitle in subtitles] == ["Keep", "Replacement"]
    assert result.resolved_path == str(output_path)
    assert result.merged is True
    assert "Replacement" in result.generated_content
    assert "Keep" not in result.generated_content
    assert result.published_content.encode("utf-8") == output_path.read_bytes()
    assert "Keep" in result.published_content


def test_atomic_output_failure_preserves_existing_srt(tmp_path, monkeypatch):
    output_path = tmp_path / "output.srt"
    output_path.write_text("existing output", encoding="utf-8")
    transcription_run = _run(_segment(0, 0, 2000, "Replacement"))

    def fail_replace(_source, _destination):
        raise OSError("replace unavailable")

    monkeypatch.setattr(generate_output.os, "replace", fail_replace)

    with pytest.raises(OSError, match="replace unavailable"):
        generate_output.process_directory(str(output_path), transcription_run)

    assert output_path.read_text(encoding="utf-8") == "existing output"
    assert list(tmp_path.iterdir()) == [output_path]
