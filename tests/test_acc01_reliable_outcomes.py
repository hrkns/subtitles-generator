import json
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

    monkeypatch.setattr(main, "TMP_DIR", f"{tmp_dir}{os.sep}")
    monkeypatch.setattr(main, "Chronometer", lambda: FakeChronometer(calls))
    monkeypatch.setattr(main, "execution_args", lambda: args)
    def fake_process_input(received_args):
        calls.append(("process_input", received_args))
        if failure_stage == "transcription":
            raise RuntimeError("transcription failed")

    def fake_generate_output(received_args):
        calls.append(("generate_output", received_args))
        if failure_stage == "output":
            raise RuntimeError("output failed")

    monkeypatch.setattr(main, "process_input", fake_process_input)
    monkeypatch.setattr(main, "generate_output", fake_generate_output)

    with caplog.at_level(logging.ERROR):
        exit_code = main.run()

    assert exit_code == 1
    assert not tmp_dir.exists()
    expected_pipeline_calls = [("process_input", args)]
    if failure_stage == "output":
        expected_pipeline_calls.append(("generate_output", args))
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
    assert not tmp_dir.exists()
    assert calls == ["start", "stop", "print_duration"]


def test_process_directory_propagates_generation_failures(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(generate_output, "TMP_DIR", f"{tmp_path}{os.sep}")
    monkeypatch.setattr(
        generate_output,
        "create_srt_content",
        lambda _json_files: (_ for _ in ()).throw(RuntimeError("invalid transcription JSON")),
    )

    output_path = tmp_path / "output.srt"
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError, match="invalid transcription JSON"):
        generate_output.process_directory(str(output_path))

    assert not output_path.exists()
    assert "An error occurred while processing speech recognition JSON files" in caplog.text


def test_default_srt_generation_matches_acc01_golden_output(tmp_path, monkeypatch):
    monkeypatch.setattr(generate_output, "TMP_DIR", f"{tmp_path}{os.sep}")
    first_file = "speech_recognition_result_segment_000000_000004.json"
    second_file = "speech_recognition_result_segment_000010_000012.json"

    (tmp_path / first_file).write_text(
        json.dumps(
            {
                "segments": [
                    {"start": 0.125, "end": 0.9, "text": " Hello"},
                    {"start": 0.9, "end": 1.5, "text": " Hello"},
                    {"start": 2.0, "end": 3.25, "text": " world."},
                ]
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / second_file).write_text(
        json.dumps({"segments": [{"start": 0.0, "end": 1.75, "text": " Again, café"}]}),
        encoding="utf-8",
    )

    output_path = tmp_path / "golden-output.srt"
    generate_output.process_directory(str(output_path))
    generated = output_path.read_text(encoding="utf-8")

    assert generated == (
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


def test_default_srt_generation_writes_empty_file_for_valid_silence(tmp_path, monkeypatch):
    monkeypatch.setattr(generate_output, "TMP_DIR", f"{tmp_path}{os.sep}")
    (tmp_path / "speech_recognition_result_segment_000000_000002.json").write_text(
        json.dumps({"segments": []}),
        encoding="utf-8",
    )
    output_path = tmp_path / "silent-output.srt"

    generate_output.process_directory(str(output_path))

    assert output_path.exists()
    assert output_path.read_text(encoding="utf-8") == ""
