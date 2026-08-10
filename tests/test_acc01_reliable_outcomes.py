import logging
import os
import runpy
from types import SimpleNamespace

import pytest

import generate_output
import main
import config
import modules
import process_input as process_input_module
from transcription import ModelSpec, TranscriptionRun, TranscriptionSegment


def _run(*segments):
    return TranscriptionRun(
        run_id="acc01-regression-run",
        source_media_id="acc01-regression-media",
        model_spec=ModelSpec(),
        language="en",
        segments=tuple(segments),
    )


def _segment(segment_id, start_ms, end_ms, text):
    return TranscriptionSegment(
        id=segment_id,
        start_ms=start_ms,
        end_ms=end_ms,
        text=text,
    )


class FakeChronometer:
    def __init__(self, calls):
        self.calls = calls

    def start(self):
        self.calls.append("start")

    def stop(self):
        self.calls.append("stop")

    def print_duration(self):
        self.calls.append("print_duration")


@pytest.mark.parametrize("failure_stage", ["transcription", "output"])
def test_main_returns_non_zero_and_cleans_up_after_pipeline_failure(
    tmp_path, monkeypatch, caplog, failure_stage
):
    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir()
    calls = []
    args = SimpleNamespace(version=False)
    transcription_run = _run()

    monkeypatch.setattr(main, "TMP_DIR", f"{tmp_dir}{os.sep}")
    monkeypatch.setattr(main, "Chronometer", lambda: FakeChronometer(calls))
    monkeypatch.setattr(main, "execution_args", lambda: args)
    def fake_process_input(received_args):
        calls.append(("process_input", received_args))
        if failure_stage == "transcription":
            raise RuntimeError("transcription failed")
        return transcription_run

    def fake_generate_output(received_args, received_run):
        calls.append(("generate_output", received_args, received_run))
        if failure_stage == "output":
            raise RuntimeError("output failed")

    monkeypatch.setattr(main, "process_input", fake_process_input)
    monkeypatch.setattr(main, "generate_output", fake_generate_output)

    with caplog.at_level(logging.ERROR):
        exit_code = main.run()

    assert exit_code == 1
    assert tmp_dir.exists()
    assert list(tmp_dir.iterdir()) == []
    expected_pipeline_calls = [("process_input", args)]
    if failure_stage == "output":
        expected_pipeline_calls.append(("generate_output", args, transcription_run))
    assert calls == ["start", *expected_pipeline_calls, "stop", "print_duration"]
    assert f"An error occurred while running process: {failure_stage} failed" in caplog.text


def test_main_entry_point_exits_non_zero_after_transcription_failure(tmp_path, monkeypatch):
    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir()
    calls = []

    monkeypatch.setattr(config, "TMP_DIR", f"{tmp_dir}{os.sep}")
    monkeypatch.setattr(modules, "Chronometer", lambda: FakeChronometer(calls))
    monkeypatch.setattr(
        modules,
        "execution_args",
        lambda: SimpleNamespace(version=False),
    )
    monkeypatch.setattr(
        process_input_module,
        "process_input",
        lambda _args: (_ for _ in ()).throw(RuntimeError("transcription failed")),
    )

    with pytest.raises(SystemExit) as error:
        runpy.run_module("main", run_name="__main__")

    assert error.value.code == 1
    assert tmp_dir.exists()
    assert list(tmp_dir.iterdir()) == []
    assert calls == ["start", "stop", "print_duration"]


def test_process_directory_propagates_generation_failures(tmp_path, monkeypatch, caplog):
    transcription_run = _run()
    monkeypatch.setattr(
        generate_output,
        "create_srt_content",
        lambda _transcription_run: (_ for _ in ()).throw(
            RuntimeError("invalid canonical transcription")
        ),
    )

    output_path = tmp_path / "output.srt"
    with caplog.at_level(logging.ERROR), pytest.raises(
        RuntimeError, match="invalid canonical transcription"
    ):
        generate_output.process_directory(str(output_path), transcription_run)

    assert not output_path.exists()
    assert "An error occurred while processing the canonical transcription run" in caplog.text


def test_default_srt_generation_matches_acc01_golden_output(tmp_path):
    transcription_run = _run(
        _segment("first-0", 125, 900, " Hello"),
        _segment("first-1", 900, 1500, " Hello"),
        _segment("first-2", 2000, 3250, " world."),
        _segment("second-0", 10000, 11750, " Again, café"),
    )

    output_path = tmp_path / "golden-output.srt"
    generate_output.process_directory(str(output_path), transcription_run)
    generated = output_path.read_text(encoding="utf-8")

    expected_logical_content = (
        "1\n"
        "00:00:00,125 --> 00:00:01,500\n"
        " Hello\n\n"
        "2\n"
        "00:00:02,000 --> 00:00:03,250\n"
        " world.\n\n"
        "3\n"
        "00:00:10,000 --> 00:00:11,750\n"
        " Again, café"
    )
    assert generated == expected_logical_content
    assert output_path.read_bytes() == expected_logical_content.replace(
        "\n", os.linesep
    ).encode("utf-8")


def test_default_srt_generation_writes_empty_file_for_valid_silence(tmp_path):
    output_path = tmp_path / "silent-output.srt"

    generate_output.process_directory(str(output_path), _run())

    assert output_path.exists()
    assert output_path.read_text(encoding="utf-8") == ""
