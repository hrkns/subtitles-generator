import logging

import pytest

import generate_output
import process_input as process_input_module
from generate_output import Subtitle
from transcription import ModelSpec, TranscriptionRun, TranscriptionSegment


def _run(*segments):
    return TranscriptionRun(
        run_id="test-run",
        source_media_id="test-media",
        model_spec=ModelSpec(),
        segments=tuple(segments),
        language="en",
    )


def test_subtitle_round_trip_preserves_multiline_text():
    block = (
        "7\n"
        "00:00:01,250 --> 00:00:03,500\n"
        "first line\n"
        "second line\n"
    )

    subtitle = Subtitle.from_srt_block(block)

    assert subtitle.index == "7"
    assert subtitle.text == "first line\nsecond line"
    assert Subtitle.time_to_str(subtitle.start) == "00:00:01,250"
    assert Subtitle.time_to_str(subtitle.end) == "00:00:03,500"
    assert subtitle.to_srt_block() == block


def test_subtitle_parse_time_range_rejects_invalid_ranges():
    with pytest.raises(ValueError):
        Subtitle.parse_time_range("not-a-time-range")


def test_create_srt_content_uses_canonical_absolute_milliseconds():
    transcription_run = _run(
        TranscriptionSegment(
            id="segment-0",
            start_ms=1000,
            end_ms=2500,
            text="Canonical timing",
        )
    )

    srt_content = generate_output.create_srt_content(transcription_run)

    subtitles = generate_output.parse_srt(srt_content)

    assert len(subtitles) == 1
    assert subtitles[0].text == "Canonical timing"
    assert Subtitle.time_to_str(subtitles[0].start) == "00:00:01,000"
    assert Subtitle.time_to_str(subtitles[0].end) == "00:00:02,500"


def test_create_srt_content_rejects_noncanonical_provider_data():
    with pytest.raises(TypeError, match="canonical TranscriptionRun"):
        generate_output.create_srt_content({"segments": []})


def test_validate_and_order_checkpoints_warns_when_sorting(caplog):
    with caplog.at_level(logging.WARNING):
        ordered = process_input_module.validate_and_order_checkpoints("00:10,00:05", 20000)

    assert ordered == ["00:05", "00:10"]
    assert "out of order and have been sorted" in caplog.text


def test_parse_segments_warns_for_out_of_order_and_overlapping_ranges(caplog):
    with caplog.at_level(logging.WARNING):
        segments = process_input_module.parse_segments("00:10-00:20,00:15-00:25,00:05-00:08", 30000)

    assert segments == [(10000, 20000), (15000, 25000), (5000, 8000)]
    assert "Segments are out of order" in caplog.text
    assert "are overlapping" in caplog.text
    assert "Overlapping segments detected" in caplog.text


def test_process_directory_logs_and_propagates_content_generation_failures(
    tmp_path, monkeypatch, caplog
):
    transcription_run = _run()

    def fake_create_srt_content(_transcription_run):
        raise RuntimeError("boom")

    monkeypatch.setattr(generate_output, "create_srt_content", fake_create_srt_content)

    output_path = tmp_path / "output.srt"

    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError, match="boom"):
        generate_output.process_directory(str(output_path), transcription_run)

    assert not output_path.exists()
    assert "An error occurred while processing the canonical transcription run: boom" in caplog.text
