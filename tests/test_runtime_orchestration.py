import logging
import os
import runpy
from types import SimpleNamespace

import pytest

import config
import generate_output as generate_output_module
import modules
import process_input as process_input_module
from execution_args import execution_args
from modules import (
    ModelSpec,
    TranscriptionProfile,
    TranscriptionConfigurationError,
    TranscriptionRun,
    TranscriptionSegment,
)


class FakeAudio:
    def __init__(self, duration_ms):
        self.duration_ms = duration_ms

    def __len__(self):
        return self.duration_ms


def make_transcription_run(model_spec=None, language="en", segments=()):
    return TranscriptionRun(
        run_id="test-run",
        source_media_id="test-audio",
        model_spec=model_spec or ModelSpec(),
        language=language,
        preprocessing_settings={},
        segmentation_settings={},
        decoding_settings={},
        segments=segments,
    )


def install_successful_profile_pipeline(tmp_path, monkeypatch, *, detected_language="en"):
    """Install media-boundary fakes and return their recorded effective settings."""

    tmp_dir = tmp_path / "tmp"
    monkeypatch.setattr(process_input_module, "TMP_DIR", f"{tmp_dir}{os.sep}")
    fake_audio = FakeAudio(12000)
    calls = {}

    def fake_prepare_transcription_audio(
        input_path,
        cleaning_mode,
        already_resolved=False,
        strategy_settings=None,
    ):
        calls["prepare_transcription_audio"] = (
            input_path,
            cleaning_mode,
            already_resolved,
        )
        calls["cleaning_strategy_settings"] = strategy_settings
        return (
            os.path.join(
                process_input_module.TMP_DIR,
                process_input_module.WORKING_AUDIO_FILENAME,
            ),
            fake_audio,
        )

    def fake_process_audio_segments(input_audio, segments, language, transcriber):
        calls["process_audio_segments"] = (
            input_audio,
            segments,
            language,
            transcriber,
        )
        return make_transcription_run(
            model_spec=transcriber.model_spec,
            language=detected_language if language is None else language,
        )

    monkeypatch.setattr(
        process_input_module,
        "prepare_transcription_audio",
        fake_prepare_transcription_audio,
    )
    monkeypatch.setattr(
        process_input_module,
        "process_audio_segments",
        fake_process_audio_segments,
    )
    return calls


@pytest.fixture(autouse=True)
def transcriber_constructions(monkeypatch):
    """Keep orchestration tests at the provider boundary, without loading a model."""
    constructions = []

    def fake_transcriber_factory(provider, model_spec):
        transcriber = SimpleNamespace(model_spec=model_spec)
        constructions.append((provider, model_spec, transcriber))
        return transcriber

    monkeypatch.setattr(
        process_input_module,
        "WhisperTimestampedTranscriber",
        fake_transcriber_factory,
    )
    return constructions


def test_execution_args_parses_runtime_flags(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--input",
            "input.mp3",
            "--output",
            "output.srt",
            "--checkpoints",
            "5m",
            "--cleaning-mode",
            "basic",
            "--save-cleaning-mode",
            "--language",
            "es",
            "--model",
            "small",
            "--device",
            "cpu",
            "--merge",
        ],
    )

    args = execution_args()

    assert args.input == "input.mp3"
    assert args.output == "output.srt"
    assert args.checkpoints == "5m"
    assert args.cleaning_mode == "basic"
    assert args.save_cleaning_mode is True
    assert args.language == "es"
    assert args.model == "small"
    assert args.device == "cpu"
    assert args.transcription_profile is None
    assert args.merge is True
    assert args.version is False


def test_execution_args_parses_version_flag(monkeypatch):
    monkeypatch.setattr("sys.argv", ["main.py", "--version"])

    args = execution_args()

    assert args.version is True
    assert args.cleaning_mode is None
    assert args.save_cleaning_mode is False
    assert args.model is None
    assert args.device is None
    assert args.transcription_profile is None
    assert args.input is None


def test_execution_args_parses_complete_transcription_profile_json(monkeypatch):
    profile = TranscriptionProfile(
        model="small",
        device="cpu",
        language="es",
        option_groups={
            "decoding": {
                "initial_prompt": "Aloy",
                "temperatures": [0, 0.2],
            }
        },
    )
    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--input",
            "input.mp3",
            "--transcription-profile-json",
            profile.to_json(),
        ],
    )

    args = execution_args()

    assert args.transcription_profile == profile
    assert args.language is None
    assert args.model is None
    assert args.device is None


def test_execution_args_rejects_malformed_transcription_profile_json(
    monkeypatch,
    capsys,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--input",
            "input.mp3",
            "--transcription-profile-json",
            "{broken",
        ],
    )

    with pytest.raises(SystemExit):
        execution_args()

    assert "Could not parse transcription profile JSON" in capsys.readouterr().err


def test_execution_args_rejects_credential_like_profile_option_keys(
    monkeypatch,
    capsys,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--input",
            "input.mp3",
            "--transcription-profile-json",
            (
                '{"profile_version":1,"model":"tiny","device":"auto",'
                '"language":"en","option_groups":{"provider":'
                '{"API_KEY":"do-not-store"}}}'
            ),
        ],
    )

    with pytest.raises(SystemExit):
        execution_args()

    assert "credential-like key" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("flag", "value"),
    [
        ("--language", "es"),
        ("--model", "small"),
        ("--device", "cpu"),
    ],
)
def test_execution_args_rejects_profile_json_combined_with_scalar_profile_flags(
    monkeypatch,
    capsys,
    flag,
    value,
):
    monkeypatch.setattr(
        "sys.argv",
        [
            "main.py",
            "--input",
            "input.mp3",
            "--transcription-profile-json",
            TranscriptionProfile().to_json(),
            flag,
            value,
        ],
    )

    with pytest.raises(SystemExit):
        execution_args()

    assert (
        "--transcription-profile-json cannot be combined with --language, --model, or --device."
        in capsys.readouterr().err
    )


def test_execution_args_accepts_automatic_language_detection(monkeypatch):
    monkeypatch.setattr("sys.argv", ["main.py", "--input", "input.mp3", "--language", "AUTO"])

    args = execution_args()

    assert args.language == "auto"


def test_execution_args_rejects_empty_language(monkeypatch):
    monkeypatch.setattr("sys.argv", ["main.py", "--input", "input.mp3", "--language", "   "])

    with pytest.raises(SystemExit):
        execution_args()


def test_execution_args_normalizes_builtin_model_name(monkeypatch):
    monkeypatch.setattr("sys.argv", ["main.py", "--input", "input.mp3", "--model", " SMALL.EN "])

    args = execution_args()

    assert args.model == "small.en"


def test_execution_args_normalizes_device_whitespace_and_case(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["main.py", "--input", "input.mp3", "--device", " CPU "],
    )

    args = execution_args()

    assert args.device == "cpu"


def test_execution_args_rejects_empty_model(monkeypatch):
    monkeypatch.setattr("sys.argv", ["main.py", "--input", "input.mp3", "--model", "   "])

    with pytest.raises(SystemExit):
        execution_args()


def test_execution_args_rejects_unknown_device_option(monkeypatch):
    monkeypatch.setattr("sys.argv", ["main.py", "--input", "input.mp3", "--device", "tpu"])

    with pytest.raises(SystemExit):
        execution_args()


def test_execution_args_rejects_invalid_cleaning_mode(monkeypatch):
    monkeypatch.setattr("sys.argv", ["main.py", "--input", "input.mp3", "--cleaning-mode", "invalid"])

    with pytest.raises(SystemExit):
        execution_args()


def test_execution_args_rejects_saving_without_explicit_cleaning_mode(monkeypatch):
    monkeypatch.setattr("sys.argv", ["main.py", "--input", "input.mp3", "--save-cleaning-mode"])

    with pytest.raises(SystemExit):
        execution_args()


def test_process_input_uses_checkpoint_flow_for_audio_input(tmp_path, monkeypatch):
    tmp_dir = tmp_path / "tmp"
    monkeypatch.setattr(process_input_module, "TMP_DIR", f"{tmp_dir}{os.sep}")

    calls = {}
    fake_audio = FakeAudio(65000)
    expected_segments = [(0, 30000), (30000, 65000)]

    def fake_generate_segments(checkpoints, total_duration_ms):
        calls["generate_segments"] = (checkpoints, total_duration_ms)
        return expected_segments

    def fail_parse_segments(*_args, **_kwargs):
        raise AssertionError("parse_segments should not be used when checkpoints are provided")

    expected_canonical_segments = (
        TranscriptionSegment(
            id="0",
            text="Checkpoint text",
            start_ms=100,
            end_ms=900,
        ),
    )

    def fake_process_audio_segments(input_audio, segments_to_process, audio_language, transcriber):
        calls["process_audio_segments"] = (
            input_audio,
            segments_to_process,
            audio_language,
            transcriber,
        )
        return make_transcription_run(
            model_spec=transcriber.model_spec,
            language=audio_language,
            segments=expected_canonical_segments,
        )

    def fake_prepare_transcription_audio(
        input_path,
        cleaning_mode,
        already_resolved=False,
        strategy_settings=None,
    ):
        calls["prepare_transcription_audio"] = (input_path, cleaning_mode, already_resolved)
        calls["cleaning_strategy_settings"] = strategy_settings
        return (os.path.join(process_input_module.TMP_DIR, process_input_module.WORKING_AUDIO_FILENAME), fake_audio)

    monkeypatch.setattr(process_input_module, "prepare_transcription_audio", fake_prepare_transcription_audio)
    monkeypatch.setattr(process_input_module, "generate_segments_from_checkpoints", fake_generate_segments)
    monkeypatch.setattr(process_input_module, "parse_segments", fail_parse_segments)
    monkeypatch.setattr(process_input_module, "process_audio_segments", fake_process_audio_segments)

    args = SimpleNamespace(input="input.mp3", checkpoints="30s", segments=None, language=None, cleaning_mode="basic")

    transcription_run = process_input_module.process_input(args)

    assert tmp_dir.exists()
    assert calls["prepare_transcription_audio"] == ("input.mp3", "basic", True)
    assert calls["generate_segments"] == ("30s", 65000)
    assert calls["process_audio_segments"][:3] == (fake_audio, expected_segments, "en")
    assert calls["process_audio_segments"][3].model_spec == ModelSpec(
        name="tiny",
        device="auto",
    )
    assert transcription_run.run_id == "current-run"
    assert transcription_run.source_media_id == "input.mp3"
    assert transcription_run.model_spec == ModelSpec(name="tiny", device="auto")
    assert transcription_run.language == "en"
    assert transcription_run.preprocessing_settings["cleaning_mode"] == "basic"
    assert dict(transcription_run.preprocessing_settings["strategy_settings"]) == (
        modules.APP_CONFIG_DEFAULTS["basic_strategy_settings"]
    )
    assert transcription_run.to_dict()["segmentation_settings"] == {
        "mode": "checkpoints",
        "requested_value": "30s",
        "ranges_ms": [
            {"start_ms": 0, "end_ms": 30000},
            {"start_ms": 30000, "end_ms": 65000},
        ],
    }
    assert transcription_run.decoding_settings["requested_language"] == "en"
    assert dict(
        transcription_run.decoding_settings["selected_transcription_profile"]
    ) == TranscriptionProfile().to_dict()
    assert transcription_run.segments == expected_canonical_segments


def test_process_input_threads_explicit_run_workspace_and_identity_through_pipeline(
    tmp_path,
    monkeypatch,
):
    shared_root = tmp_path / "temporary"
    workspace = shared_root / "run-child"
    sibling = shared_root / "stale-sibling"
    sibling.mkdir(parents=True)
    fake_audio = FakeAudio(1000)
    calls = {}

    def fake_prepare_transcription_audio(
        input_path,
        cleaning_mode,
        already_resolved=False,
        strategy_settings=None,
        workspace_dir=None,
    ):
        calls["prepare"] = (
            input_path,
            cleaning_mode,
            already_resolved,
            strategy_settings,
            workspace_dir,
        )
        return str(workspace / "working_input_audio.wav"), fake_audio

    def fake_process_audio_segments(
        input_audio,
        segments,
        language,
        transcriber,
        workspace_dir=None,
    ):
        calls["segments"] = (input_audio, segments, language, workspace_dir)
        return make_transcription_run(
            model_spec=transcriber.model_spec,
            language=language,
        )

    monkeypatch.setattr(
        process_input_module,
        "prepare_transcription_audio",
        fake_prepare_transcription_audio,
    )
    monkeypatch.setattr(
        process_input_module,
        "process_audio_segments",
        fake_process_audio_segments,
    )

    transcription_run = process_input_module.process_input(
        SimpleNamespace(
            input="input.mp3",
            checkpoints=None,
            segments=None,
            language=None,
            cleaning_mode="off",
            workspace_dir=str(workspace),
            run_id="retained-run-id",
            source_media_id="sha256:" + "a" * 64,
        )
    )

    assert calls["prepare"] == (
        "input.mp3",
        "off",
        True,
        None,
        str(workspace),
    )
    assert calls["segments"] == (
        fake_audio,
        [(0, 1000)],
        "en",
        str(workspace),
    )
    assert transcription_run.run_id == "retained-run-id"
    assert transcription_run.source_media_id == "sha256:" + "a" * 64
    assert sibling.is_dir()


def test_process_input_uses_video_extraction_and_default_full_range(tmp_path, monkeypatch):
    tmp_dir = tmp_path / "tmp"
    monkeypatch.setattr(process_input_module, "TMP_DIR", f"{tmp_dir}{os.sep}")

    calls = {}
    fake_audio = FakeAudio(42000)

    def fail_generate_segments(*_args, **_kwargs):
        raise AssertionError("generate_segments_from_checkpoints should not be used without checkpoints")

    def fail_parse_segments(*_args, **_kwargs):
        raise AssertionError("parse_segments should not be used without segments")

    def fake_process_audio_segments(input_audio, segments_to_process, audio_language, transcriber):
        calls["process_audio_segments"] = (
            input_audio,
            segments_to_process,
            audio_language,
            transcriber,
        )
        return make_transcription_run(
            model_spec=transcriber.model_spec,
            language=audio_language,
        )

    def fake_prepare_transcription_audio(input_path, cleaning_mode, already_resolved=False):
        calls["prepare_transcription_audio"] = (input_path, cleaning_mode, already_resolved)
        return (os.path.join(process_input_module.TMP_DIR, process_input_module.WORKING_AUDIO_FILENAME), fake_audio)

    monkeypatch.setattr(process_input_module, "prepare_transcription_audio", fake_prepare_transcription_audio)
    monkeypatch.setattr(process_input_module, "generate_segments_from_checkpoints", fail_generate_segments)
    monkeypatch.setattr(process_input_module, "parse_segments", fail_parse_segments)
    monkeypatch.setattr(process_input_module, "process_audio_segments", fake_process_audio_segments)

    args = SimpleNamespace(input="input.mp4", checkpoints=None, segments=None, language="es")

    transcription_run = process_input_module.process_input(args)

    assert calls["prepare_transcription_audio"] == ("input.mp4", "off", True)
    assert calls["process_audio_segments"][:3] == (
        fake_audio,
        [(0, 42000)],
        "es",
    )
    assert calls["process_audio_segments"][3].model_spec == ModelSpec()
    assert transcription_run.source_media_id == "input.mp4"
    assert transcription_run.model_spec == ModelSpec()
    assert transcription_run.language == "es"
    assert transcription_run.preprocessing_settings == {
        "cleaning_mode": "off",
        "strategy_settings": {},
    }
    assert transcription_run.to_dict()["segmentation_settings"] == {
        "mode": "full",
        "requested_value": None,
        "ranges_ms": [{"start_ms": 0, "end_ms": 42000}],
    }
    assert transcription_run.decoding_settings["requested_language"] == "es"


def test_process_input_passes_explicit_auto_as_automatic_detection(tmp_path, monkeypatch, caplog):
    tmp_dir = tmp_path / "tmp"
    monkeypatch.setattr(process_input_module, "TMP_DIR", f"{tmp_dir}{os.sep}")

    calls = {}
    fake_audio = FakeAudio(42000)

    def fake_prepare_transcription_audio(input_path, cleaning_mode, already_resolved=False):
        calls["prepare_transcription_audio"] = (input_path, cleaning_mode, already_resolved)
        return (os.path.join(process_input_module.TMP_DIR, process_input_module.WORKING_AUDIO_FILENAME), fake_audio)

    def fake_process_audio_segments(input_audio, segments_to_process, audio_language, transcriber):
        calls["process_audio_segments"] = (
            input_audio,
            segments_to_process,
            audio_language,
            transcriber,
        )
        return make_transcription_run(
            model_spec=transcriber.model_spec,
            language="es",
        )

    monkeypatch.setattr(process_input_module, "prepare_transcription_audio", fake_prepare_transcription_audio)
    monkeypatch.setattr(process_input_module, "process_audio_segments", fake_process_audio_segments)

    args = SimpleNamespace(input="input.mp3", checkpoints=None, segments=None, language="auto")

    with caplog.at_level(logging.INFO):
        transcription_run = process_input_module.process_input(args)

    assert calls["prepare_transcription_audio"] == ("input.mp3", "off", True)
    assert calls["process_audio_segments"][:3] == (
        fake_audio,
        [(0, 42000)],
        None,
    )
    assert calls["process_audio_segments"][3].model_spec == ModelSpec()
    assert transcription_run.language == "es"
    assert transcription_run.decoding_settings["requested_language"] == "auto"
    assert "Using automatic audio language detection." in caplog.text


def test_process_input_rejects_unsupported_language_before_preprocessing(monkeypatch):
    tokenizer = SimpleNamespace(
        LANGUAGES={"en": "english", "es": "spanish"},
        TO_LANGUAGE_CODE={"english": "en", "spanish": "es"},
    )
    monkeypatch.setattr(process_input_module.whisper, "tokenizer", tokenizer, raising=False)
    monkeypatch.setattr(
        process_input_module,
        "prepare_transcription_audio",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("preprocessing should not start for an unsupported language")
        ),
    )
    monkeypatch.setattr(
        process_input_module.whisper,
        "load_model",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("model loading should not start for an unsupported language")
        ),
    )

    args = SimpleNamespace(input="input.mp3", checkpoints=None, segments=None, language="klingon")

    with pytest.raises(ValueError, match="Unsupported audio language 'klingon'"):
        process_input_module.process_input(args)


def test_resolve_audio_language_accepts_whisper_language_names(monkeypatch):
    tokenizer = SimpleNamespace(
        LANGUAGES={"en": "english", "es": "spanish"},
        TO_LANGUAGE_CODE={"english": "en", "spanish": "es"},
    )
    monkeypatch.setattr(process_input_module.whisper, "tokenizer", tokenizer, raising=False)

    assert process_input_module.resolve_audio_language(" Spanish ") == "es"


def test_process_input_passes_selected_model_and_device_to_transcriber(
    tmp_path,
    monkeypatch,
    transcriber_constructions,
):
    tmp_dir = tmp_path / "tmp"
    monkeypatch.setattr(process_input_module, "TMP_DIR", f"{tmp_dir}{os.sep}")

    fake_audio = FakeAudio(12000)
    calls = {}

    def fake_prepare_transcription_audio(input_path, cleaning_mode, already_resolved=False):
        return (
            os.path.join(
                process_input_module.TMP_DIR,
                process_input_module.WORKING_AUDIO_FILENAME,
            ),
            fake_audio,
        )

    def fake_process_audio_segments(input_audio, segments, language, transcriber):
        calls["process_audio_segments"] = (
            input_audio,
            segments,
            language,
            transcriber,
        )
        return make_transcription_run(
            model_spec=transcriber.model_spec,
            language=language,
        )

    monkeypatch.setattr(
        process_input_module,
        "prepare_transcription_audio",
        fake_prepare_transcription_audio,
    )
    monkeypatch.setattr(
        process_input_module,
        "process_audio_segments",
        fake_process_audio_segments,
    )

    args = SimpleNamespace(
        input="input.mp3",
        checkpoints=None,
        segments=None,
        language="es",
        cleaning_mode="off",
        save_cleaning_mode=False,
        model="small",
        device="cpu",
    )

    transcription_run = process_input_module.process_input(args)

    assert len(transcriber_constructions) == 1
    provider, model_spec, transcriber = transcriber_constructions[0]
    assert provider is process_input_module.whisper
    assert model_spec == ModelSpec(name="small", device="cpu")
    assert calls["process_audio_segments"] == (
        fake_audio,
        [(0, 12000)],
        "es",
        transcriber,
    )
    assert transcription_run.model_spec == ModelSpec(name="small", device="cpu")
    assert transcription_run.decoding_settings["requested_language"] == "es"


@pytest.mark.parametrize(
    "explicit_profile",
    [
        TranscriptionProfile(),
        TranscriptionProfile(
            model="base",
            device="auto",
            language="fr",
            option_groups={"decoding": {"initial_prompt": "Meridian"}},
        ),
    ],
    ids=("compatibility-clears-groups", "complete-profile-preserves-groups"),
)
def test_complete_run_profile_replaces_saved_profile_including_option_groups(
    explicit_profile,
):
    saved_profile = TranscriptionProfile(
        model="small",
        device="cpu",
        language="es",
        option_groups={"decoding": {"initial_prompt": "Aloy"}},
    )
    args = SimpleNamespace(
        transcription_profile=explicit_profile,
        language=None,
        model=None,
        device=None,
    )

    resolved_profile = process_input_module.resolve_run_transcription_profile(
        {"preferred_transcription_profile": saved_profile.to_dict()},
        args,
    )

    assert resolved_profile == explicit_profile
    assert resolved_profile.to_dict() == explicit_profile.to_dict()


def test_complete_run_profile_rejects_programmatic_scalar_overrides():
    args = SimpleNamespace(
        transcription_profile=TranscriptionProfile(),
        language=None,
        model="small",
        device=None,
    )

    with pytest.raises(
        ValueError,
        match="explicit transcription profile cannot be combined",
    ):
        process_input_module.resolve_run_transcription_profile({}, args)


def test_process_input_uses_saved_preferred_profile_when_cli_fields_are_omitted(
    tmp_path,
    monkeypatch,
):
    saved_profile = TranscriptionProfile(
        model="small",
        device="cpu",
        language="es",
        option_groups={"decoding": {"future_setting": True}},
    )
    monkeypatch.setattr(
        process_input_module,
        "load_app_config",
        lambda: {"preferred_transcription_profile": saved_profile.to_dict()},
    )
    calls = install_successful_profile_pipeline(tmp_path, monkeypatch)

    transcription_run = process_input_module.process_input(
        SimpleNamespace(
            input="input.mp3",
            checkpoints=None,
            segments=None,
            language=None,
            model=None,
            device=None,
            cleaning_mode="off",
        )
    )

    assert calls["process_audio_segments"][2] == "es"
    assert calls["process_audio_segments"][3].model_spec == ModelSpec(
        name="small",
        device="cpu",
    )
    assert transcription_run.model_spec == ModelSpec(name="small", device="cpu")
    assert transcription_run.language == "es"
    assert transcription_run.decoding_settings["requested_language"] == "es"
    assert dict(
        transcription_run.decoding_settings["selected_transcription_profile"]
    ) == saved_profile.to_dict()


def test_explicit_cli_fields_override_saved_profile_independently_and_preserve_auto(
    tmp_path,
    monkeypatch,
):
    saved_profile = TranscriptionProfile(
        model="small",
        device="cpu",
        language="es",
    )
    monkeypatch.setattr(
        process_input_module,
        "load_app_config",
        lambda: {"preferred_transcription_profile": saved_profile.to_dict()},
    )
    calls = install_successful_profile_pipeline(
        tmp_path,
        monkeypatch,
        detected_language="fr",
    )

    transcription_run = process_input_module.process_input(
        SimpleNamespace(
            input="input.mp3",
            checkpoints=None,
            segments=None,
            language="auto",
            model="base",
            device=None,
            cleaning_mode="off",
        )
    )

    assert calls["process_audio_segments"][2] is None
    assert calls["process_audio_segments"][3].model_spec == ModelSpec(
        name="base",
        device="cpu",
    )
    assert transcription_run.model_spec == ModelSpec(name="base", device="cpu")
    assert transcription_run.language == "fr"
    assert transcription_run.decoding_settings["requested_language"] == "auto"


def test_missing_saved_profile_retains_compatibility_defaults(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        process_input_module,
        "load_app_config",
        lambda: {},
    )
    calls = install_successful_profile_pipeline(tmp_path, monkeypatch)

    transcription_run = process_input_module.process_input(
        SimpleNamespace(
            input="input.mp3",
            checkpoints=None,
            segments=None,
            language=None,
            model=None,
            device=None,
            cleaning_mode="off",
        )
    )

    assert calls["process_audio_segments"][2] == "en"
    assert calls["process_audio_segments"][3].model_spec == ModelSpec(
        name="tiny",
        device="auto",
    )
    assert transcription_run.model_spec == ModelSpec(name="tiny", device="auto")
    assert transcription_run.decoding_settings["requested_language"] == "en"


def test_invalid_app_config_uses_compatibility_defaults_without_overwriting_file(
    tmp_path,
    monkeypatch,
    caplog,
):
    config_path = tmp_path / ".app-config.json"
    original_config = "{broken"
    config_path.write_text(original_config, encoding="utf-8")
    calls = install_successful_profile_pipeline(tmp_path, monkeypatch)

    with caplog.at_level(logging.WARNING):
        transcription_run = process_input_module.process_input(
            SimpleNamespace(
                input="input.mp3",
                checkpoints=None,
                segments=None,
                language=None,
                model=None,
                device=None,
                cleaning_mode=None,
            )
        )

    assert calls["prepare_transcription_audio"] == ("input.mp3", "off", True)
    assert calls["process_audio_segments"][2] == "en"
    assert calls["process_audio_segments"][3].model_spec == ModelSpec(
        name="tiny",
        device="auto",
    )
    assert transcription_run.model_spec == ModelSpec(name="tiny", device="auto")
    assert "using the compatibility profile" in caplog.text
    assert "was not modified" in caplog.text
    assert config_path.read_text(encoding="utf-8") == original_config


def test_declared_profile_config_error_uses_compatibility_defaults(
    tmp_path,
    monkeypatch,
    caplog,
):
    monkeypatch.setattr(
        process_input_module,
        "load_app_config",
        lambda: (_ for _ in ()).throw(
            process_input_module.TranscriptionProfileError(
                "invalid preferred transcription profile"
            )
        ),
    )
    calls = install_successful_profile_pipeline(tmp_path, monkeypatch)

    with caplog.at_level(logging.WARNING):
        transcription_run = process_input_module.process_input(
            SimpleNamespace(
                input="input.mp3",
                checkpoints=None,
                segments=None,
                language=None,
                model=None,
                device=None,
                cleaning_mode=None,
            )
        )

    assert calls["process_audio_segments"][2] == "en"
    assert transcription_run.model_spec == ModelSpec(name="tiny", device="auto")
    assert "using the compatibility profile" in caplog.text


def test_invalid_app_config_keeps_explicit_complete_run_profile(
    tmp_path,
    monkeypatch,
    caplog,
):
    config_path = tmp_path / ".app-config.json"
    original_config = "{broken"
    config_path.write_text(original_config, encoding="utf-8")
    calls = install_successful_profile_pipeline(tmp_path, monkeypatch)
    explicit_profile = TranscriptionProfile(
        model="base",
        device="cpu",
        language="fr",
        option_groups={"decoding": {"initial_prompt": "Meridian"}},
    )

    with caplog.at_level(logging.WARNING):
        transcription_run = process_input_module.process_input(
            SimpleNamespace(
                input="input.mp3",
                checkpoints=None,
                segments=None,
                transcription_profile=explicit_profile,
                language=None,
                model=None,
                device=None,
                cleaning_mode=None,
            )
        )

    assert calls["process_audio_segments"][2] == "fr"
    assert calls["process_audio_segments"][3].model_spec == ModelSpec(
        name="base",
        device="cpu",
    )
    assert transcription_run.model_spec == ModelSpec(name="base", device="cpu")
    assert "using the explicit run profile" in caplog.text
    assert "was not modified" in caplog.text
    assert config_path.read_text(encoding="utf-8") == original_config


@pytest.mark.parametrize(
    ("cleaning_mode", "settings_key"),
    [
        ("basic", "basic_strategy_settings"),
        ("speechbrain", "speechbrain_strategy_settings"),
    ],
)
def test_invalid_app_config_passes_built_in_settings_to_explicit_cleaning_mode(
    tmp_path,
    monkeypatch,
    cleaning_mode,
    settings_key,
):
    config_path = tmp_path / ".app-config.json"
    original_config = "{broken"
    config_path.write_text(original_config, encoding="utf-8")
    calls = install_successful_profile_pipeline(tmp_path, monkeypatch)

    process_input_module.process_input(
        SimpleNamespace(
            input="input.mp3",
            checkpoints=None,
            segments=None,
            language=None,
            model=None,
            device=None,
            cleaning_mode=cleaning_mode,
        )
    )

    assert calls["prepare_transcription_audio"] == (
        "input.mp3",
        cleaning_mode,
        True,
    )
    assert calls["cleaning_strategy_settings"] == modules.APP_CONFIG_DEFAULTS[
        settings_key
    ]
    assert config_path.read_text(encoding="utf-8") == original_config


@pytest.mark.parametrize("error_type", [RuntimeError, ValueError])
def test_unexpected_app_config_load_error_fails_fast(monkeypatch, error_type):
    monkeypatch.setattr(
        process_input_module,
        "load_app_config",
        lambda: (_ for _ in ()).throw(error_type("unexpected config loader bug")),
    )
    monkeypatch.setattr(
        process_input_module,
        "prepare_transcription_audio",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("media preprocessing must not start")
        ),
    )

    with pytest.raises(error_type, match="unexpected config loader bug"):
        process_input_module.process_input(
            SimpleNamespace(
                input="input.mp3",
                checkpoints=None,
                segments=None,
                language=None,
                model=None,
                device=None,
                cleaning_mode=None,
            )
        )


@pytest.mark.parametrize(
    ("saved_profile", "error_message", "adapter_error"),
    [
        (
            TranscriptionProfile(model="unknown-model"),
            "Unsupported built-in Whisper model 'unknown-model'",
            "Unsupported built-in Whisper model 'unknown-model'.",
        ),
        (
            TranscriptionProfile(device="tpu"),
            "Unsupported Whisper device 'tpu'",
            None,
        ),
        (
            TranscriptionProfile(device="cuda"),
            "Whisper device 'cuda' is unavailable in this runtime",
            "Whisper device 'cuda' is unavailable in this runtime.",
        ),
        (
            TranscriptionProfile(language="klingon"),
            "Unsupported audio language 'klingon'",
            None,
        ),
        (
            TranscriptionProfile(model="tiny.en", language="es"),
            "English-only Whisper model 'tiny.en'",
            None,
        ),
    ],
    ids=(
        "model",
        "invalid-device",
        "unavailable-device",
        "language",
        "english-model-language",
    ),
)
def test_invalid_saved_profile_fails_before_preprocessing_without_fallback(
    monkeypatch,
    saved_profile,
    error_message,
    adapter_error,
):
    monkeypatch.setattr(
        process_input_module,
        "load_app_config",
        lambda: {"preferred_transcription_profile": saved_profile.to_dict()},
    )
    monkeypatch.setattr(
        process_input_module.whisper,
        "tokenizer",
        SimpleNamespace(
            LANGUAGES={"en": "english", "es": "spanish"},
            TO_LANGUAGE_CODE={"english": "en", "spanish": "es"},
        ),
        raising=False,
    )
    if adapter_error:
        monkeypatch.setattr(
            process_input_module,
            "WhisperTimestampedTranscriber",
            lambda _provider, _model_spec: (_ for _ in ()).throw(
                TranscriptionConfigurationError(adapter_error)
            ),
        )
    monkeypatch.setattr(
        process_input_module,
        "prepare_transcription_audio",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("preprocessing must not start for an invalid saved profile")
        ),
    )

    with pytest.raises(ValueError, match=error_message):
        process_input_module.process_input(
            SimpleNamespace(
                input="input.mp3",
                checkpoints=None,
                segments=None,
                language=None,
                model=None,
                device=None,
                cleaning_mode="off",
            )
        )


@pytest.mark.parametrize(
    ("model_name", "device", "error_message"),
    [
        (
            "unknown-model",
            "auto",
            "Unsupported built-in Whisper model 'unknown-model'.",
        ),
        (
            "tiny",
            "cuda",
            "Whisper device 'cuda' is unavailable in this runtime.",
        ),
    ],
    ids=("unknown-model", "unavailable-device"),
)
def test_invalid_model_configuration_fails_before_preprocessing_without_fallback(
    monkeypatch,
    model_name,
    device,
    error_message,
):
    construction_attempts = []

    def rejecting_transcriber_factory(provider, model_spec):
        construction_attempts.append((provider, model_spec))
        raise TranscriptionConfigurationError(error_message)

    monkeypatch.setattr(
        process_input_module,
        "WhisperTimestampedTranscriber",
        rejecting_transcriber_factory,
    )
    monkeypatch.setattr(
        process_input_module,
        "prepare_transcription_audio",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("preprocessing must not start after configuration failure")
        ),
    )
    monkeypatch.setattr(
        process_input_module,
        "process_audio_segments",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("transcription must not start after configuration failure")
        ),
    )

    args = SimpleNamespace(
        input="input.mp3",
        checkpoints=None,
        segments=None,
        language=None,
        cleaning_mode="off",
        model=model_name,
        device=device,
    )

    with pytest.raises(TranscriptionConfigurationError, match=error_message):
        process_input_module.process_input(args)

    assert construction_attempts == [
        (
            process_input_module.whisper,
            ModelSpec(name=model_name, device=device),
        )
    ]


def test_process_input_uses_saved_cleaning_mode_when_no_explicit_selection(tmp_path, monkeypatch):
    tmp_dir = tmp_path / "tmp"
    monkeypatch.setattr(process_input_module, "TMP_DIR", f"{tmp_dir}{os.sep}")

    calls = {}
    fake_audio = FakeAudio(42000)

    monkeypatch.setattr(
        process_input_module,
        "load_app_config",
        lambda: {
            **modules.APP_CONFIG_DEFAULTS,
            "preferred_cleaning_mode": "basic",
        },
    )

    def fake_prepare_transcription_audio(
        input_path,
        cleaning_mode,
        already_resolved=False,
        strategy_settings=None,
    ):
        calls["prepare_transcription_audio"] = (input_path, cleaning_mode, already_resolved)
        return (os.path.join(process_input_module.TMP_DIR, process_input_module.WORKING_AUDIO_FILENAME), fake_audio)

    def fake_process_audio_segments(input_audio, segments_to_process, audio_language, transcriber):
        calls["process_audio_segments"] = (
            input_audio,
            segments_to_process,
            audio_language,
            transcriber,
        )
        return make_transcription_run(
            model_spec=transcriber.model_spec,
            language=audio_language,
        )

    monkeypatch.setattr(process_input_module, "prepare_transcription_audio", fake_prepare_transcription_audio)
    monkeypatch.setattr(process_input_module, "process_audio_segments", fake_process_audio_segments)

    args = SimpleNamespace(
        input="input.mp3",
        checkpoints=None,
        segments=None,
        language=None,
        cleaning_mode=None,
        save_cleaning_mode=False,
    )

    transcription_run = process_input_module.process_input(args)

    assert calls["prepare_transcription_audio"] == ("input.mp3", "basic", True)
    assert calls["process_audio_segments"][:3] == (
        fake_audio,
        [(0, 42000)],
        "en",
    )
    assert calls["process_audio_segments"][3].model_spec == ModelSpec()
    assert transcription_run.preprocessing_settings["cleaning_mode"] == "basic"
    assert dict(transcription_run.preprocessing_settings["strategy_settings"]) == (
        modules.APP_CONFIG_DEFAULTS["basic_strategy_settings"]
    )


def test_process_input_resolves_cleaning_mode_once_and_reuses_it_for_persistence_and_preprocessing(tmp_path, monkeypatch):
    tmp_dir = tmp_path / "tmp"
    monkeypatch.setattr(process_input_module, "TMP_DIR", f"{tmp_dir}{os.sep}")

    calls = {"resolve_run_cleaning_mode": 0, "events": []}
    fake_audio = FakeAudio(42000)

    def fake_resolve_run_cleaning_mode(app_config, explicit_cleaning_mode):
        calls["resolve_run_cleaning_mode"] += 1
        assert app_config["preferred_cleaning_mode"] is None
        assert explicit_cleaning_mode == "basic"
        return "basic"

    def fake_save_cleaning_settings(default_cleaning_mode, preselect_saved_cleaning_mode=True):
        calls["events"].append("save_cleaning_settings")
        calls["save_cleaning_settings"] = (default_cleaning_mode, preselect_saved_cleaning_mode)

    def fake_prepare_transcription_audio(
        input_path,
        cleaning_mode,
        already_resolved=False,
        strategy_settings=None,
    ):
        calls["events"].append("prepare_transcription_audio")
        calls["prepare_transcription_audio"] = (input_path, cleaning_mode, already_resolved)
        return (os.path.join(process_input_module.TMP_DIR, process_input_module.WORKING_AUDIO_FILENAME), fake_audio)

    def fake_process_audio_segments(input_audio, segments_to_process, audio_language, transcriber):
        calls["events"].append("process_audio_segments")
        calls["process_audio_segments"] = (
            input_audio,
            segments_to_process,
            audio_language,
            transcriber,
        )
        return make_transcription_run(
            model_spec=transcriber.model_spec,
            language=audio_language,
        )

    monkeypatch.setattr(
        process_input_module,
        "resolve_run_cleaning_mode",
        fake_resolve_run_cleaning_mode,
    )
    monkeypatch.setattr(
        process_input_module,
        "load_cleaning_settings",
        lambda: {
            "default_cleaning_mode": "off",
            "preselect_saved_cleaning_mode": False,
        },
    )
    monkeypatch.setattr(process_input_module, "save_cleaning_settings", fake_save_cleaning_settings)
    monkeypatch.setattr(process_input_module, "prepare_transcription_audio", fake_prepare_transcription_audio)
    monkeypatch.setattr(process_input_module, "process_audio_segments", fake_process_audio_segments)

    args = SimpleNamespace(
        input="input.mp3",
        checkpoints=None,
        segments=None,
        language=None,
        cleaning_mode="basic",
        save_cleaning_mode=True,
    )

    process_input_module.process_input(args)

    assert calls["resolve_run_cleaning_mode"] == 1
    assert calls["events"] == ["prepare_transcription_audio", "save_cleaning_settings", "process_audio_segments"]
    assert calls["save_cleaning_settings"] == ("basic", False)
    assert calls["prepare_transcription_audio"] == ("input.mp3", "basic", True)
    assert calls["process_audio_segments"][:3] == (
        fake_audio,
        [(0, 42000)],
        "en",
    )
    assert calls["process_audio_segments"][3].model_spec == ModelSpec()


def test_process_input_does_not_persist_cleaning_mode_when_preprocessing_fails(tmp_path, monkeypatch):
    tmp_dir = tmp_path / "tmp"
    monkeypatch.setattr(process_input_module, "TMP_DIR", f"{tmp_dir}{os.sep}")

    calls = {}

    def fake_prepare_transcription_audio(
        input_path,
        cleaning_mode,
        already_resolved=False,
        strategy_settings=None,
    ):
        calls["prepare_transcription_audio"] = (input_path, cleaning_mode, already_resolved)
        raise RuntimeError("SpeechBrain enhancement is unavailable")

    def fail_save_cleaning_settings(*_args, **_kwargs):
        raise AssertionError("cleaning mode should not be persisted after preprocessing fails")

    monkeypatch.setattr(process_input_module, "prepare_transcription_audio", fake_prepare_transcription_audio)
    monkeypatch.setattr(process_input_module, "save_cleaning_settings", fail_save_cleaning_settings)
    monkeypatch.setattr(
        process_input_module.whisper,
        "load_model",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("model should not load after preprocessing fails")),
    )

    args = SimpleNamespace(
        input="input.mp3",
        checkpoints=None,
        segments=None,
        language=None,
        cleaning_mode="speechbrain",
        save_cleaning_mode=True,
    )

    with pytest.raises(RuntimeError, match="SpeechBrain enhancement is unavailable"):
        process_input_module.process_input(args)

    assert calls["prepare_transcription_audio"] == ("input.mp3", "speechbrain", True)


def test_process_input_continues_when_persisting_cleaning_mode_fails(tmp_path, monkeypatch, caplog):
    tmp_dir = tmp_path / "tmp"
    monkeypatch.setattr(process_input_module, "TMP_DIR", f"{tmp_dir}{os.sep}")

    calls = {}
    fake_audio = FakeAudio(42000)

    def fake_prepare_transcription_audio(
        input_path,
        cleaning_mode,
        already_resolved=False,
        strategy_settings=None,
    ):
        calls["prepare_transcription_audio"] = (input_path, cleaning_mode, already_resolved)
        return (os.path.join(process_input_module.TMP_DIR, process_input_module.WORKING_AUDIO_FILENAME), fake_audio)

    def fake_process_audio_segments(input_audio, segments_to_process, audio_language, transcriber):
        calls["process_audio_segments"] = (
            input_audio,
            segments_to_process,
            audio_language,
            transcriber,
        )
        return make_transcription_run(
            model_spec=transcriber.model_spec,
            language=audio_language,
        )

    monkeypatch.setattr(process_input_module, "prepare_transcription_audio", fake_prepare_transcription_audio)
    monkeypatch.setattr(process_input_module, "save_cleaning_settings", lambda *_args, **_kwargs: (_ for _ in ()).throw(OSError("disk full")))
    monkeypatch.setattr(process_input_module, "process_audio_segments", fake_process_audio_segments)

    args = SimpleNamespace(
        input="input.mp3",
        checkpoints=None,
        segments=None,
        language=None,
        cleaning_mode="basic",
        save_cleaning_mode=True,
    )

    with caplog.at_level(logging.ERROR):
        process_input_module.process_input(args)

    assert calls["prepare_transcription_audio"] == ("input.mp3", "basic", True)
    assert calls["process_audio_segments"][:3] == (
        fake_audio,
        [(0, 42000)],
        "en",
    )
    assert calls["process_audio_segments"][3].model_spec == ModelSpec()
    assert "Could not persist cleaning mode 'basic': disk full" in caplog.text
    assert any(
        record.exc_info and record.exc_info[0] is OSError
        for record in caplog.records
        if "Could not persist cleaning mode 'basic'" in record.getMessage()
    )


def test_process_input_uses_explicit_segments(monkeypatch):
    calls = {}
    fake_audio = FakeAudio(99000)
    expected_segments = [(1000, 5000)]

    def fake_prepare_transcription_audio(input_path, cleaning_mode, already_resolved=False):
        calls["prepare_transcription_audio"] = (input_path, cleaning_mode, already_resolved)
        return (os.path.join(process_input_module.TMP_DIR, process_input_module.WORKING_AUDIO_FILENAME), fake_audio)

    monkeypatch.setattr(process_input_module, "prepare_transcription_audio", fake_prepare_transcription_audio)
    monkeypatch.setattr(
        process_input_module,
        "generate_segments_from_checkpoints",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("checkpoint flow should not run")),
    )

    def fake_parse_segments(segments, total_duration_ms):
        calls["parse_segments"] = (segments, total_duration_ms)
        return expected_segments

    def fake_process_audio_segments(input_audio, segments_to_process, audio_language, transcriber):
        calls["process_audio_segments"] = (
            segments_to_process,
            audio_language,
            transcriber,
        )
        return make_transcription_run(
            model_spec=transcriber.model_spec,
            language=audio_language,
        )

    monkeypatch.setattr(process_input_module, "parse_segments", fake_parse_segments)
    monkeypatch.setattr(process_input_module, "process_audio_segments", fake_process_audio_segments)

    args = SimpleNamespace(input="input.mp3", checkpoints=None, segments="00:01-00:05", language=None)

    transcription_run = process_input_module.process_input(args)

    assert calls["prepare_transcription_audio"] == ("input.mp3", "off", True)
    assert calls["parse_segments"] == ("00:01-00:05", 99000)
    assert calls["process_audio_segments"][:2] == (expected_segments, "en")
    assert calls["process_audio_segments"][2].model_spec == ModelSpec()
    assert transcription_run.to_dict()["segmentation_settings"] == {
        "mode": "segments",
        "requested_value": "00:01-00:05",
        "ranges_ms": [{"start_ms": 1000, "end_ms": 5000}],
    }


def test_process_input_rejects_missing_input_path():
    args = SimpleNamespace(input=None, checkpoints=None, segments=None, language=None)

    with pytest.raises(ValueError, match="Input file path is required"):
        process_input_module.process_input(args)


def test_process_input_rejects_checkpoints_and_segments_together():
    args = SimpleNamespace(input="input.mp3", checkpoints="30s", segments="00:01-00:05", language=None)

    with pytest.raises(ValueError, match="Cannot specify both checkpoints and segments"):
        process_input_module.process_input(args)


def test_generate_output_uses_input_directory_when_output_is_missing(monkeypatch):
    calls = {}
    transcription_run = make_transcription_run()

    def fake_validate_output(path):
        calls["validate_output"] = path
        return "resolved-output.srt"

    def fake_process_directory(output_path, received_run, merge_subtitles):
        calls["process_directory"] = (
            output_path,
            received_run,
            merge_subtitles,
        )

    monkeypatch.setattr(generate_output_module, "validate_output", fake_validate_output)
    monkeypatch.setattr(generate_output_module, "process_directory", fake_process_directory)

    args = SimpleNamespace(input=os.path.join("folder", "input.mp3"), output=None, merge=True)

    generate_output_module.generate_output(args, transcription_run)

    assert calls["validate_output"] == "folder"
    assert calls["process_directory"] == (
        "resolved-output.srt",
        transcription_run,
        True,
    )


def test_generate_output_uses_explicit_output_path(monkeypatch):
    calls = {}
    transcription_run = make_transcription_run()

    def fake_validate_output(path):
        calls["validate_output"] = path
        return path

    def fake_process_directory(output_path, received_run, merge_subtitles):
        calls["process_directory"] = (
            output_path,
            received_run,
            merge_subtitles,
        )

    monkeypatch.setattr(generate_output_module, "validate_output", fake_validate_output)
    monkeypatch.setattr(generate_output_module, "process_directory", fake_process_directory)

    args = SimpleNamespace(input="input.mp3", output="custom-output.srt", merge=False)

    generate_output_module.generate_output(args, transcription_run)

    assert calls["validate_output"] == "custom-output.srt"
    assert calls["process_directory"] == (
        "custom-output.srt",
        transcription_run,
        False,
    )


def test_main_runs_pipeline_and_cleans_only_its_run_workspace(tmp_path, monkeypatch):
    tmp_dir = tmp_path / "tmp"
    calls = []

    class FakeChronometer:
        def start(self):
            calls.append("start")

        def stop(self):
            calls.append("stop")

        def print_duration(self):
            calls.append("print_duration")

    monkeypatch.setattr(config, "TMP_DIR", f"{tmp_dir}{os.sep}")
    monkeypatch.setattr(modules, "Chronometer", FakeChronometer)

    args = SimpleNamespace(version=False)
    transcription_run = make_transcription_run()
    monkeypatch.setattr(modules, "execution_args", lambda: args)

    def fake_process_input(received_args):
        calls.append(("process_input", received_args))
        return transcription_run

    def fake_generate_output(received_args, received_run):
        calls.append(("generate_output", received_args, received_run))

    monkeypatch.setattr(process_input_module, "process_input", fake_process_input)
    monkeypatch.setattr(generate_output_module, "generate_output", fake_generate_output)

    tmp_dir.mkdir()
    runpy.run_module("main", run_name="__main__")

    assert tmp_dir.exists()
    assert list(tmp_dir.iterdir()) == []
    assert calls == [
        "start",
        ("process_input", args),
        ("generate_output", args, transcription_run),
        "stop",
        "print_duration",
    ]


def test_main_version_mode_skips_pipeline(tmp_path, monkeypatch, caplog):
    tmp_dir = tmp_path / "tmp"
    calls = []

    class FakeChronometer:
        def start(self):
            calls.append("start")

        def stop(self):
            calls.append("stop")

        def print_duration(self):
            calls.append("print_duration")

    monkeypatch.setattr(config, "TMP_DIR", f"{tmp_dir}{os.sep}")
    monkeypatch.setattr(modules, "Chronometer", FakeChronometer)

    args = SimpleNamespace(version=True)
    monkeypatch.setattr(modules, "execution_args", lambda: args)
    monkeypatch.setattr(
        process_input_module,
        "process_input",
        lambda received_args: (_ for _ in ()).throw(AssertionError("process_input should not run in version mode")),
    )
    monkeypatch.setattr(
        generate_output_module,
        "generate_output",
        lambda received_args, received_run: (_ for _ in ()).throw(
            AssertionError("generate_output should not run in version mode")
        ),
    )

    with caplog.at_level(logging.INFO):
        runpy.run_module("main", run_name="__main__")

    assert calls == ["start", "stop", "print_duration"]
    assert f"Version {config.APP_VERSION}" in caplog.text
