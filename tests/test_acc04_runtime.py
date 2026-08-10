import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import main
from generate_output import OutputResult
from generation_artifacts import (
    GenerationArtifactError,
    GenerationArtifactStore,
    RetainedRunSummary,
)
from modules import execution_args
from transcription import ModelSpec, TranscriptionRun, TranscriptionSegment


GENERATED_SRT = "1\n00:00:00,000 --> 00:00:01,250\nHola mundo\n"


class _Chronometer:
    def start(self):
        return None

    def stop(self):
        return None

    def print_duration(self):
        return None


def _parse(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["main.py", *arguments])
    return execution_args()


def _generation_args(input_path, *, retain_run=False, output_path=None):
    return SimpleNamespace(
        version=False,
        input=str(input_path),
        checkpoints=None,
        segments=None,
        language=None,
        model=None,
        device=None,
        transcription_profile=None,
        cleaning_mode=None,
        save_cleaning_mode=False,
        output=None if output_path is None else str(output_path),
        merge=False,
        retain_run=retain_run,
        list_retained_runs=False,
        inspect_retained_run=None,
        show_retained_srt=None,
        delete_retained_run=None,
    )


def _transcription_run(args):
    return TranscriptionRun(
        run_id=args.run_id,
        source_media_id=getattr(args, "source_media_id", str(args.input)),
        model_spec=ModelSpec(name="small", device="cpu"),
        language="es",
        preprocessing_settings={
            "cleaning_mode": "basic",
            "strategy_settings": {"high_pass_cutoff_hz": 120},
        },
        segmentation_settings={
            "mode": "full",
            "requested_value": None,
            "ranges_ms": [{"start_ms": 0, "end_ms": 1250}],
        },
        decoding_settings={
            "requested_language": "es",
            "applied_provider_options": {"language": "es"},
            "selected_transcription_profile": {
                "profile_version": 1,
                "model": "small",
                "device": "cpu",
                "language": "es",
                "option_groups": {
                    "decoding": {"initial_prompt": "Montevideo"}
                },
            },
        },
        segments=(
            TranscriptionSegment(
                id="1",
                start_ms=0,
                end_ms=1250,
                text="Hola mundo",
            ),
        ),
    )


def _output_result(args, content=GENERATED_SRT):
    return OutputResult(
        resolved_path=str(args.output or Path(args.input).with_suffix(".srt")),
        generated_content=content,
        published_content=content,
        merged=False,
    )


def test_acc04_parser_defaults_to_no_retention_or_management(monkeypatch):
    args = _parse(monkeypatch)

    assert args.retain_run is False
    assert args.list_retained_runs is False
    assert args.inspect_retained_run is None
    assert args.show_retained_srt is None
    assert args.delete_retained_run is None


def test_acc04_parser_accepts_generation_retention(monkeypatch):
    args = _parse(monkeypatch, "--input", "media.wav", "--retain-run")

    assert args.input == "media.wav"
    assert args.retain_run is True
    assert args.list_retained_runs is False


@pytest.mark.parametrize(
    ("arguments", "attribute", "expected"),
    [
        (("--list-retained-runs",), "list_retained_runs", True),
        (
            ("--inspect-retained-run", "20260810T123456.000000Z-" + "1" * 32),
            "inspect_retained_run",
            "20260810T123456.000000Z-" + "1" * 32,
        ),
        (
            ("--show-retained-srt", "20260810T123456.000000Z-" + "2" * 32),
            "show_retained_srt",
            "20260810T123456.000000Z-" + "2" * 32,
        ),
        (
            ("--delete-retained-run", "20260810T123456.000000Z-" + "3" * 32),
            "delete_retained_run",
            "20260810T123456.000000Z-" + "3" * 32,
        ),
    ],
)
def test_acc04_parser_accepts_each_management_operation(
    monkeypatch, arguments, attribute, expected
):
    args = _parse(monkeypatch, *arguments)

    assert getattr(args, attribute) == expected
    assert args.input is None
    assert args.retain_run is False


def test_acc04_empty_management_run_id_does_not_fall_through_to_generation(
    monkeypatch,
):
    args = _parse(monkeypatch, "--inspect-retained-run", "")

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("invalid management IDs must not start generation")

    monkeypatch.setattr(main, "Chronometer", _Chronometer)
    monkeypatch.setattr(main, "execution_args", lambda: args)
    monkeypatch.setattr(
        main,
        "retained_run_store",
        lambda: SimpleNamespace(
            inspect_run_details=lambda _run_id: (_ for _ in ()).throw(
                GenerationArtifactError("invalid run ID")
            )
        ),
    )
    monkeypatch.setattr(main, "create_run_workspace", fail_if_called)
    monkeypatch.setattr(main, "process_input", fail_if_called)

    assert main.run() == 1


@pytest.mark.parametrize(
    "arguments",
    [
        ("--list-retained-runs", "--inspect-retained-run", "run"),
        ("--list-retained-runs", "--input", "media.wav"),
        ("--list-retained-runs", "--retain-run"),
        ("--list-retained-runs", "--version"),
        ("--show-retained-srt", "run", "--delete-retained-run", "run"),
    ],
)
def test_acc04_parser_rejects_management_exclusivity_violations(
    monkeypatch, arguments
):
    with pytest.raises(SystemExit) as error:
        _parse(monkeypatch, *arguments)

    assert error.value.code == 2


def test_acc04_main_opt_out_does_not_hash_or_open_store_and_cleans_exact_workspace(
    tmp_path, monkeypatch
):
    temporary_root = tmp_path / "temporary root"
    sibling = temporary_root / "another-run"
    sibling.mkdir(parents=True)
    sibling_marker = sibling / "keep.txt"
    sibling_marker.write_text("preserve", encoding="utf-8")
    source = tmp_path / "source.wav"
    source.write_bytes(b"audio")
    args = _generation_args(source, retain_run=False)
    observed_workspace = []

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("retention services must not run when retention is off")

    def fake_process_input(received_args):
        workspace = Path(received_args.workspace_dir)
        assert workspace.parent.resolve() == temporary_root.resolve()
        (workspace / "working.wav").write_bytes(b"temporary")
        observed_workspace.append(workspace)
        return _transcription_run(received_args)

    monkeypatch.setattr(main, "TMP_DIR", str(temporary_root))
    monkeypatch.setattr(main, "Chronometer", _Chronometer)
    monkeypatch.setattr(main, "execution_args", lambda: args)
    monkeypatch.setattr(main, "identify_source_media", fail_if_called)
    monkeypatch.setattr(main, "verify_source_media", fail_if_called)
    monkeypatch.setattr(main, "retained_run_store", fail_if_called)
    monkeypatch.setattr(main, "process_input", fake_process_input)
    monkeypatch.setattr(main, "generate_output", lambda a, _run: _output_result(a))

    assert main.run() == 0

    assert len(observed_workspace) == 1
    assert not observed_workspace[0].exists()
    assert temporary_root.is_dir()
    assert sibling_marker.read_text(encoding="utf-8") == "preserve"
    assert list(temporary_root.iterdir()) == [sibling]


def test_acc04_main_retained_success_writes_reproducible_complete_bundle(
    tmp_path, monkeypatch
):
    temporary_root = tmp_path / "temporary"
    retained_root = tmp_path / "retained runs"
    source = tmp_path / "música fuente.wav"
    source_content = "audio uruguayo".encode("utf-8")
    source.write_bytes(source_content)
    output = tmp_path / "salida.srt"
    args = _generation_args(source, retain_run=True, output_path=output)

    def fake_process_input(received_args):
        Path(received_args.workspace_dir, "working.wav").write_bytes(b"temporary")
        return _transcription_run(received_args)

    def fake_generate_output(received_args, _run):
        output.write_text(GENERATED_SRT, encoding="utf-8")
        return _output_result(received_args)

    monkeypatch.setattr(main, "TMP_DIR", str(temporary_root))
    monkeypatch.setattr(main, "RETAINED_RUNS_DIR", str(retained_root))
    monkeypatch.setattr(main, "Chronometer", _Chronometer)
    monkeypatch.setattr(main, "execution_args", lambda: args)
    monkeypatch.setattr(main, "process_input", fake_process_input)
    monkeypatch.setattr(main, "generate_output", fake_generate_output)

    assert main.run() == 0

    store = GenerationArtifactStore(retained_root)
    summaries = store.list_runs()
    assert len(summaries) == 1
    summary = summaries[0]
    assert summary.state == "complete"
    assert summary.usable is True
    manifest = store.inspect_run(summary.run_id)
    assert manifest["state"] == "complete"
    expected_digest = hashlib.sha256(source_content).hexdigest()
    assert manifest["source"]["media_id"] == f"sha256:{expected_digest}"
    assert manifest["source"]["path"] == str(source.resolve())
    assert set(manifest["artifacts"]) == {
        "settings",
        "versions",
        "raw_transcript",
        "generated_srt",
    }

    bundle = retained_root / summary.run_id
    settings = json.loads((bundle / "settings.json").read_text(encoding="utf-8"))
    transcript = json.loads(
        (bundle / "raw_transcript.json").read_text(encoding="utf-8")
    )
    versions = json.loads((bundle / "versions.json").read_text(encoding="utf-8"))
    assert settings["request"]["retention_requested"] is True
    assert settings["effective"]["model"] == {"name": "small", "device": "cpu"}
    assert settings["effective"]["segmentation"]["ranges_ms"] == [
        {"start_ms": 0, "end_ms": 1250}
    ]
    assert settings["selection"]["transcription_profile"][
        "option_groups"
    ] == {"decoding": {"initial_prompt": "Montevideo"}}
    assert settings["effective"]["decoding"]["applied_provider_options"] == {
        "language": "es"
    }
    assert transcript["run_id"] == summary.run_id
    assert transcript["source_media_id"] == f"sha256:{expected_digest}"
    assert transcript["segments"][0]["text"] == "Hola mundo"
    assert versions["transcription_backend"]["model"] == {
        "name": "small",
        "device": "cpu",
    }
    assert store.read_immutable_draft(summary.run_id) == GENERATED_SRT
    assert source.is_file()
    assert output.read_text(encoding="utf-8") == GENERATED_SRT
    assert not any(path.name == source.name for path in bundle.iterdir())
    assert temporary_root.is_dir()
    assert list(temporary_root.iterdir()) == []


def test_acc04_main_rejects_source_changed_after_transcription(
    tmp_path,
    monkeypatch,
):
    temporary_root = tmp_path / "temporary"
    retained_root = tmp_path / "retained"
    source = tmp_path / "source.wav"
    source.write_bytes(b"original audio")
    args = _generation_args(source, retain_run=True)

    def fake_process_input(received_args):
        transcription_run = _transcription_run(received_args)
        source.write_bytes(b"changed audio")
        return transcription_run

    monkeypatch.setattr(main, "TMP_DIR", str(temporary_root))
    monkeypatch.setattr(main, "RETAINED_RUNS_DIR", str(retained_root))
    monkeypatch.setattr(main, "Chronometer", _Chronometer)
    monkeypatch.setattr(main, "execution_args", lambda: args)
    monkeypatch.setattr(main, "process_input", fake_process_input)
    monkeypatch.setattr(
        main,
        "generate_output",
        lambda *_args: (_ for _ in ()).throw(
            AssertionError("changed source must fail before SRT generation")
        ),
    )

    assert main.run() == 1

    store = GenerationArtifactStore(retained_root)
    summary = store.list_runs()[0]
    assert summary.state == "failed"
    details = store.inspect_run_details(summary.run_id)
    assert details["manifest"]["failure"]["stage"] == "source revalidation"
    assert details["raw_transcript"]["run_id"] == summary.run_id


@pytest.mark.parametrize(
    ("failure", "expected_exit", "expected_state", "expected_stage"),
    [
        (RuntimeError("output failed"), 1, "failed", "SRT generation"),
        (KeyboardInterrupt("cancelled"), 130, "interrupted", "transcription"),
    ],
)
def test_acc04_main_retains_failure_and_interruption_as_unusable_runs(
    tmp_path,
    monkeypatch,
    failure,
    expected_exit,
    expected_state,
    expected_stage,
):
    temporary_root = tmp_path / "temporary"
    retained_root = tmp_path / "retained"
    source = tmp_path / f"{expected_state}.wav"
    source.write_bytes(b"audio")
    args = _generation_args(source, retain_run=True)

    def fake_process_input(received_args):
        if expected_state == "interrupted":
            raise failure
        return _transcription_run(received_args)

    def fake_generate_output(_args, _run):
        raise failure

    monkeypatch.setattr(main, "TMP_DIR", str(temporary_root))
    monkeypatch.setattr(main, "RETAINED_RUNS_DIR", str(retained_root))
    monkeypatch.setattr(main, "Chronometer", _Chronometer)
    monkeypatch.setattr(main, "execution_args", lambda: args)
    monkeypatch.setattr(main, "process_input", fake_process_input)
    monkeypatch.setattr(main, "generate_output", fake_generate_output)

    assert main.run() == expected_exit

    store = GenerationArtifactStore(retained_root)
    summaries = store.list_runs()
    assert len(summaries) == 1
    summary = summaries[0]
    assert summary.state == expected_state
    assert summary.usable is False
    manifest = store.inspect_run(summary.run_id)
    assert manifest["failure"] == {
        "stage": expected_stage,
        "type": failure.__class__.__name__,
        "message": str(failure),
    }
    assert temporary_root.is_dir()
    assert list(temporary_root.iterdir()) == []


@pytest.mark.parametrize(
    ("management_values", "expected_call"),
    [
        ({"list_retained_runs": True}, ("list", None)),
        ({"inspect_retained_run": "run-a"}, ("inspect", "run-a")),
        ({"show_retained_srt": "run-b"}, ("show", "run-b")),
        ({"delete_retained_run": "run-c"}, ("delete", "run-c")),
    ],
)
def test_acc04_main_management_dispatch_bypasses_generation(
    monkeypatch, management_values, expected_call
):
    calls = []

    class FakeStore:
        def list_runs(self):
            calls.append(("list", None))
            return (
                RetainedRunSummary(
                    run_id="run-a",
                    state="complete",
                    created_at="2026-08-10T12:00:00Z",
                    source_path="source.wav",
                    usable=True,
                ),
            )

        def inspect_run_details(self, run_id):
            calls.append(("inspect", run_id))
            return {
                "manifest": {"run_id": run_id, "state": "complete"},
                "settings": {"schema_version": 1},
                "versions": {"schema_version": 1},
                "raw_transcript": None,
            }

        def read_immutable_draft(self, run_id):
            calls.append(("show", run_id))
            return GENERATED_SRT

        def delete_run(self, run_id):
            calls.append(("delete", run_id))

    values = {
        "version": False,
        "retain_run": False,
        "list_retained_runs": False,
        "inspect_retained_run": None,
        "show_retained_srt": None,
        "delete_retained_run": None,
    }
    values.update(management_values)
    args = SimpleNamespace(**values)

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("management must bypass the generation lifecycle")

    monkeypatch.setattr(main, "Chronometer", _Chronometer)
    monkeypatch.setattr(main, "execution_args", lambda: args)
    monkeypatch.setattr(main, "retained_run_store", FakeStore)
    monkeypatch.setattr(main, "create_run_workspace", fail_if_called)
    monkeypatch.setattr(main, "identify_source_media", fail_if_called)
    monkeypatch.setattr(main, "process_input", fail_if_called)
    monkeypatch.setattr(main, "generate_output", fail_if_called)

    assert main.run() == 0
    assert calls == [expected_call]
