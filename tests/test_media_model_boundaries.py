import logging
import os
import types
from pathlib import Path

import pytest
from pydub.exceptions import CouldntDecodeError

import process_input as process_input_module
from transcription import (
    ModelSpec,
    TranscriptionContractError,
    TranscriptionRun,
    TranscriptionSegment,
    TranscriptionWord,
    WhisperTimestampedTranscriber,
)


class FakeAudioSegmentSlice:
    def __init__(self, exported_paths):
        self.exported_paths = exported_paths

    def export(self, file_path, format="wav"):
        self.exported_paths.append((file_path, format))
        Path(file_path).write_text("temporary audio", encoding="utf-8")


class FakeInputAudio:
    def __init__(self):
        self.segment_requests = []
        self.exported_paths = []

    def __getitem__(self, item):
        self.segment_requests.append((item.start, item.stop))
        return FakeAudioSegmentSlice(self.exported_paths)


class FakeTranscriber:
    def __init__(self, results, model_spec=None):
        self.results = list(results)
        self.model_spec = model_spec or ModelSpec()
        self.calls = []

    def transcribe(self, audio_path, language=None):
        self.calls.append((audio_path, language))
        result = self.results.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


def make_chunk_run(*, model_spec=None, language=None, segments=()):
    return TranscriptionRun(
        run_id="chunk-run",
        source_media_id="chunk.wav",
        model_spec=model_spec or ModelSpec(),
        language=language,
        segments=segments,
    )


class FailingExportAudioSegmentSlice:
    def export(self, file_path, format="wav"):
        Path(file_path).write_text("partial audio", encoding="utf-8")
        raise OSError("export failed")


class FailingExportInputAudio:
    def __getitem__(self, item):
        return FailingExportAudioSegmentSlice()


class FakeExportableAudio:
    def __init__(self):
        self.export_calls = []

    def export(self, file_path, format="wav"):
        self.export_calls.append((file_path, format))
        Path(file_path).write_text("normalized audio", encoding="utf-8")


@pytest.mark.parametrize("file_path", ["input.mp3", "input.wav"])
def test_validate_audio_file_returns_decoded_audio(monkeypatch, file_path):
    sentinel_audio = object()

    monkeypatch.setattr(process_input_module.os.path, "exists", lambda file_path: True)
    monkeypatch.setattr(process_input_module.AudioSegment, "from_file", lambda file_path: sentinel_audio)

    assert process_input_module.validate_audio_file(file_path) is sentinel_audio


def test_validate_audio_file_rejects_missing_files(monkeypatch, caplog):
    monkeypatch.setattr(process_input_module.os.path, "exists", lambda file_path: False)

    with pytest.raises(SystemExit) as exc_info:
        process_input_module.validate_audio_file("missing.mp3")

    assert exc_info.value.code == 1
    assert "does not exist" in caplog.text
    assert "missing.mp3" in caplog.text


def test_validate_audio_file_rejects_undecodable_files(monkeypatch, caplog):
    monkeypatch.setattr(process_input_module.os.path, "exists", lambda file_path: True)

    def fake_from_file(file_path):
        raise Exception("not audio")

    monkeypatch.setattr(process_input_module.AudioSegment, "from_file", fake_from_file)

    with pytest.raises(SystemExit) as exc_info:
        process_input_module.validate_audio_file("input.txt")

    assert exc_info.value.code == 1
    assert "Could not decode audio file" in caplog.text
    assert "not audio" in caplog.text


def test_validate_audio_file_rejects_decode_failures(monkeypatch, caplog):
    monkeypatch.setattr(process_input_module.os.path, "exists", lambda file_path: True)

    def fake_from_mp3(file_path):
        raise CouldntDecodeError("decode failed")

    monkeypatch.setattr(process_input_module.AudioSegment, "from_file", fake_from_mp3)

    with pytest.raises(SystemExit) as exc_info:
        process_input_module.validate_audio_file("broken.mp3")

    assert exc_info.value.code == 1
    assert "Could not decode audio file" in caplog.text
    assert "decode failed" in caplog.text


def test_is_video_file_returns_false_when_file_is_missing(monkeypatch, caplog):
    monkeypatch.setattr(process_input_module.os.path, "exists", lambda file_path: False)

    with caplog.at_level(logging.ERROR):
        assert process_input_module.is_video_file("missing.mp4") is False

    assert "File does not exist: missing.mp4" in caplog.text


def test_is_video_file_detects_video_mime(monkeypatch):
    monkeypatch.setattr(process_input_module.os.path, "exists", lambda file_path: True)

    class FakeMagic:
        def __init__(self, mime=True):
            self.mime = mime

        def from_file(self, file_path):
            return "video/mp4"

    monkeypatch.setattr(process_input_module.magic, "Magic", FakeMagic)

    assert process_input_module.is_video_file("video.mp4") is True


def test_is_video_file_detects_non_video_mime(monkeypatch):
    monkeypatch.setattr(process_input_module.os.path, "exists", lambda file_path: True)

    class FakeMagic:
        def __init__(self, mime=True):
            self.mime = mime

        def from_file(self, file_path):
            return "audio/mpeg"

    monkeypatch.setattr(process_input_module.magic, "Magic", FakeMagic)

    assert process_input_module.is_video_file("audio.mp3") is False


def test_load_moviepy_audio_file_clip_prefers_top_level_export(monkeypatch):
    sentinel_audio_file_clip = object()
    import_calls = []

    def fake_import_module(module_name):
        import_calls.append(module_name)
        if module_name == "moviepy":
            return types.SimpleNamespace(AudioFileClip=sentinel_audio_file_clip)
        raise AssertionError(f"Unexpected import: {module_name}")

    monkeypatch.setattr(process_input_module.importlib, "import_module", fake_import_module)

    assert process_input_module.load_moviepy_audio_file_clip() is sentinel_audio_file_clip
    assert import_calls == ["moviepy"]


@pytest.mark.parametrize("top_level_failure", [ImportError("cannot import name AudioFileClip"), AttributeError("AudioFileClip")])
def test_load_moviepy_audio_file_clip_falls_back_to_moviepy_editor(monkeypatch, top_level_failure):
    sentinel_audio_file_clip = object()
    import_calls = []

    def fake_import_module(module_name):
        import_calls.append(module_name)
        if module_name == "moviepy":
            raise top_level_failure
        if module_name == "moviepy.editor":
            return types.SimpleNamespace(AudioFileClip=sentinel_audio_file_clip)
        raise AssertionError(f"Unexpected import: {module_name}")

    monkeypatch.setattr(process_input_module.importlib, "import_module", fake_import_module)

    assert process_input_module.load_moviepy_audio_file_clip() is sentinel_audio_file_clip
    assert import_calls == ["moviepy", "moviepy.editor"]


def test_load_moviepy_audio_file_clip_reports_missing_moviepy(monkeypatch):
    import_calls = []

    def fake_import_module(module_name):
        import_calls.append(module_name)
        raise ModuleNotFoundError("No module named 'moviepy'", name="moviepy")

    monkeypatch.setattr(process_input_module.importlib, "import_module", fake_import_module)

    with pytest.raises(RuntimeError, match="Video input support requires MoviePy's AudioFileClip") as exc_info:
        process_input_module.load_moviepy_audio_file_clip()

    assert process_input_module.MOVIEPY_INSTALL_HINT in str(exc_info.value)
    assert import_calls == ["moviepy", "moviepy.editor"]


def test_extract_audio_reports_missing_moviepy(monkeypatch, caplog):
    def fake_import_module(module_name):
        raise ModuleNotFoundError("No module named 'moviepy'", name="moviepy")

    monkeypatch.setattr(process_input_module, "AudioFileClip", None)
    monkeypatch.setattr(process_input_module.importlib, "import_module", fake_import_module)

    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError, match="Video input support requires MoviePy"):
        process_input_module.extract_audio("video.mp4", "audio.wav")

    assert "Could not extract audio from 'video.mp4' to 'audio.wav'" in caplog.text
    assert "Video input support requires MoviePy" in caplog.text


def test_extract_audio_writes_audio_file(monkeypatch, caplog):
    calls = {}

    class FakeAudioFileClip:
        def __init__(self, video_path):
            calls["video_path"] = video_path

        def close(self):
            calls["closed"] = True

        def write_audiofile(self, audio_path):
            calls["audio_path"] = audio_path

    monkeypatch.setattr(process_input_module, "AudioFileClip", FakeAudioFileClip)

    with caplog.at_level(logging.INFO):
        process_input_module.extract_audio("video.mp4", "audio.wav")

    assert calls == {"video_path": "video.mp4", "audio_path": "audio.wav", "closed": True}
    assert "Audio extracted and saved to audio.wav" in caplog.text


def test_extract_audio_logs_and_reraises_errors(monkeypatch, caplog):
    class FakeAudioFileClip:
        def __init__(self, video_path):
            raise RuntimeError("boom")

    monkeypatch.setattr(process_input_module, "AudioFileClip", FakeAudioFileClip)

    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError, match="boom"):
        process_input_module.extract_audio("video.mp4", "audio.wav")

    assert "Could not extract audio from 'video.mp4' to 'audio.wav': boom" in caplog.text


def test_prepare_working_audio_normalizes_audio_input_to_wav(tmp_path, monkeypatch):
    monkeypatch.setattr(process_input_module, "TMP_DIR", f"{tmp_path}{os.sep}")

    source_audio = FakeExportableAudio()
    normalized_audio = object()
    validate_calls = []

    monkeypatch.setattr(process_input_module, "is_video_file", lambda input_path: False)

    def fake_validate_audio_file(file_path):
        validate_calls.append(file_path)
        if file_path == "input.wav":
            return source_audio
        if file_path == os.path.join(process_input_module.TMP_DIR, process_input_module.WORKING_AUDIO_FILENAME):
            return normalized_audio
        raise AssertionError(f"Unexpected validation path: {file_path}")

    monkeypatch.setattr(process_input_module, "validate_audio_file", fake_validate_audio_file)

    working_audio_path, working_audio = process_input_module.prepare_working_audio("input.wav")

    assert working_audio_path == os.path.join(process_input_module.TMP_DIR, process_input_module.WORKING_AUDIO_FILENAME)
    assert working_audio is normalized_audio
    assert validate_calls == ["input.wav", working_audio_path]
    assert source_audio.export_calls == [(working_audio_path, process_input_module.WORKING_AUDIO_FORMAT)]


def test_prepare_working_audio_creates_tmp_dir_before_writing_audio(tmp_path, monkeypatch):
    tmp_dir = tmp_path / "missing" / "tmp"
    monkeypatch.setattr(process_input_module, "TMP_DIR", f"{tmp_dir}{os.sep}")

    source_audio = FakeExportableAudio()
    normalized_audio = object()
    monkeypatch.setattr(process_input_module, "is_video_file", lambda input_path: False)
    monkeypatch.setattr(
        process_input_module,
        "load_moviepy_audio_file_clip",
        lambda: (_ for _ in ()).throw(AssertionError("MoviePy should not be loaded for audio inputs")),
    )

    def fake_validate_audio_file(file_path):
        if file_path == "input.wav":
            return source_audio
        if file_path == os.path.join(process_input_module.TMP_DIR, process_input_module.WORKING_AUDIO_FILENAME):
            return normalized_audio
        raise AssertionError(f"Unexpected validation path: {file_path}")

    monkeypatch.setattr(process_input_module, "validate_audio_file", fake_validate_audio_file)

    working_audio_path, working_audio = process_input_module.prepare_working_audio("input.wav")

    assert tmp_dir.is_dir()
    assert working_audio_path == os.path.join(process_input_module.TMP_DIR, process_input_module.WORKING_AUDIO_FILENAME)
    assert working_audio is normalized_audio
    assert source_audio.export_calls == [(working_audio_path, process_input_module.WORKING_AUDIO_FORMAT)]


def test_prepare_working_audio_extracts_video_to_wav(tmp_path, monkeypatch):
    monkeypatch.setattr(process_input_module, "TMP_DIR", f"{tmp_path}{os.sep}")

    calls = {}
    normalized_audio = object()

    monkeypatch.setattr(process_input_module, "is_video_file", lambda input_path: True)

    def fake_extract_audio(video_path, audio_path):
        calls["extract_audio"] = (video_path, audio_path)

    def fake_validate_audio_file(file_path):
        calls["validate_audio_file"] = file_path
        return normalized_audio

    monkeypatch.setattr(process_input_module, "extract_audio", fake_extract_audio)
    monkeypatch.setattr(process_input_module, "validate_audio_file", fake_validate_audio_file)

    working_audio_path, working_audio = process_input_module.prepare_working_audio("input.mp4")

    assert working_audio_path == os.path.join(process_input_module.TMP_DIR, process_input_module.WORKING_AUDIO_FILENAME)
    assert working_audio is normalized_audio
    assert calls == {
        "extract_audio": ("input.mp4", working_audio_path),
        "validate_audio_file": working_audio_path,
    }


def test_resolve_cleaning_mode_defaults_to_off():
    assert process_input_module.resolve_cleaning_mode() == "off"


def test_resolve_cleaning_mode_uses_saved_default_when_no_explicit_value(monkeypatch):
    monkeypatch.setattr(
        process_input_module,
        "load_cleaning_settings",
        lambda: {
            "default_cleaning_mode": "basic",
            "preselect_saved_cleaning_mode": True,
        },
    )

    assert process_input_module.resolve_cleaning_mode() == "basic"


def test_resolve_cleaning_mode_prefers_explicit_value_over_saved_default(monkeypatch):
    monkeypatch.setattr(
        process_input_module,
        "load_cleaning_settings",
        lambda: {
            "default_cleaning_mode": "basic",
            "preselect_saved_cleaning_mode": True,
        },
    )

    assert process_input_module.resolve_cleaning_mode("off") == "off"


def test_resolve_cleaning_mode_ignores_invalid_saved_default(monkeypatch, caplog):
    monkeypatch.setattr(
        process_input_module,
        "load_cleaning_settings",
        lambda: {
            "default_cleaning_mode": "broken",
            "preselect_saved_cleaning_mode": True,
        },
    )

    with caplog.at_level(logging.WARNING):
        assert process_input_module.resolve_cleaning_mode() == "off"

    assert "Ignoring unsupported saved cleaning mode" in caplog.text


def test_resolve_cleaning_mode_rejects_unknown_modes():
    with pytest.raises(ValueError, match="Unsupported cleaning mode 'nope'"):
        process_input_module.resolve_cleaning_mode("nope")


@pytest.mark.parametrize(
    "settings_key",
    ["basic_strategy_settings", "speechbrain_strategy_settings"],
)
@pytest.mark.parametrize(
    "error_type",
    [
        process_input_module.AppConfigError,
        process_input_module.TranscriptionProfileError,
    ],
)
def test_cleaning_strategy_settings_use_built_in_defaults_when_config_is_invalid(
    monkeypatch,
    caplog,
    settings_key,
    error_type,
):
    monkeypatch.setattr(
        process_input_module,
        "load_cleaning_settings",
        lambda: (_ for _ in ()).throw(error_type("invalid app config")),
    )

    with caplog.at_level(logging.WARNING):
        settings = process_input_module.load_cleaning_strategy_settings(
            settings_key
        )

    assert settings == process_input_module.APP_CONFIG_DEFAULTS[settings_key]
    assert settings is not process_input_module.APP_CONFIG_DEFAULTS[settings_key]
    assert "using built-in" in caplog.text
    assert "was not modified" in caplog.text


@pytest.mark.parametrize("error_type", [RuntimeError, ValueError])
def test_cleaning_strategy_settings_do_not_hide_unexpected_loader_errors(
    monkeypatch,
    error_type,
):
    monkeypatch.setattr(
        process_input_module,
        "load_cleaning_settings",
        lambda: (_ for _ in ()).throw(error_type("unexpected loader bug")),
    )

    with pytest.raises(error_type, match="unexpected loader bug"):
        process_input_module.load_cleaning_strategy_settings(
            "basic_strategy_settings"
        )


@pytest.mark.parametrize("preselect_saved_cleaning_mode", [False, True])
def test_persist_default_cleaning_mode_saves_requested_mode_without_changing_preselect_setting(
    monkeypatch,
    preselect_saved_cleaning_mode,
):
    calls = {}

    def fake_save_cleaning_settings(default_cleaning_mode, preselect_saved_cleaning_mode=True):
        calls["save_cleaning_settings"] = (default_cleaning_mode, preselect_saved_cleaning_mode)

    monkeypatch.setattr(
        process_input_module,
        "load_cleaning_settings",
        lambda: {
            "default_cleaning_mode": "off",
            "preselect_saved_cleaning_mode": preselect_saved_cleaning_mode,
        },
    )
    monkeypatch.setattr(process_input_module, "save_cleaning_settings", fake_save_cleaning_settings)

    assert process_input_module.persist_default_cleaning_mode("basic") == "basic"
    assert calls["save_cleaning_settings"] == ("basic", preselect_saved_cleaning_mode)


def test_apply_audio_cleaning_off_returns_original_working_audio():
    working_audio = object()

    cleaned_audio_path, cleaned_audio = process_input_module.apply_audio_cleaning(
        "working.wav",
        None,
        working_audio,
    )

    assert cleaned_audio_path == "working.wav"
    assert cleaned_audio is working_audio


def test_apply_audio_cleaning_basic_exports_cleaned_wav(tmp_path, monkeypatch):
    monkeypatch.setattr(process_input_module, "TMP_DIR", f"{tmp_path}{os.sep}")

    effect_calls = []
    source_audio = object()
    cleaned_audio_after_effects = FakeExportableAudio()
    cleaned_audio = object()
    expected_output_path = os.path.join(
        process_input_module.TMP_DIR,
        process_input_module.PREPROCESSED_AUDIO_FILENAME_TEMPLATE.format("basic"),
    )

    monkeypatch.setattr(
        process_input_module.audio_effects,
        "high_pass_filter",
        lambda audio, cutoff: effect_calls.append(("high_pass_filter", audio, cutoff)) or cleaned_audio_after_effects,
    )
    monkeypatch.setattr(
        process_input_module.audio_effects,
        "low_pass_filter",
        lambda audio, cutoff: effect_calls.append(("low_pass_filter", audio, cutoff)) or cleaned_audio_after_effects,
    )
    monkeypatch.setattr(
        process_input_module.audio_effects,
        "compress_dynamic_range",
        lambda audio: effect_calls.append(("compress_dynamic_range", audio)) or cleaned_audio_after_effects,
    )
    monkeypatch.setattr(
        process_input_module.audio_effects,
        "normalize",
        lambda audio: effect_calls.append(("normalize", audio)) or cleaned_audio_after_effects,
    )

    def fake_validate_audio_file(file_path):
        if file_path == expected_output_path:
            return cleaned_audio
        raise AssertionError(f"Unexpected validation path: {file_path}")

    monkeypatch.setattr(process_input_module, "validate_audio_file", fake_validate_audio_file)

    cleaned_audio_path, validated_audio = process_input_module.apply_audio_cleaning(
        "working.wav",
        "basic",
        source_audio,
    )

    assert cleaned_audio_path == expected_output_path
    assert validated_audio is cleaned_audio
    assert effect_calls == [
        ("high_pass_filter", source_audio, 120),
        ("low_pass_filter", cleaned_audio_after_effects, 7600),
        ("compress_dynamic_range", cleaned_audio_after_effects),
        ("normalize", cleaned_audio_after_effects),
    ]
    assert cleaned_audio_after_effects.export_calls == [
        (expected_output_path, process_input_module.WORKING_AUDIO_FORMAT)
    ]


def test_apply_audio_cleaning_basic_uses_saved_strategy_settings(tmp_path, monkeypatch):
    monkeypatch.setattr(process_input_module, "TMP_DIR", f"{tmp_path}{os.sep}")

    effect_calls = []
    source_audio = object()
    audio_after_high_pass = object()
    audio_after_low_pass = FakeExportableAudio()
    cleaned_audio = object()
    expected_output_path = os.path.join(
        process_input_module.TMP_DIR,
        process_input_module.PREPROCESSED_AUDIO_FILENAME_TEMPLATE.format("basic"),
    )

    monkeypatch.setattr(
        process_input_module,
        "load_cleaning_settings",
        lambda: {
            "basic_strategy_settings": {
                "high_pass_cutoff_hz": 180,
                "low_pass_cutoff_hz": 6400,
                "apply_dynamic_range_compression": False,
                "apply_normalization": False,
            },
        },
    )
    monkeypatch.setattr(
        process_input_module.audio_effects,
        "high_pass_filter",
        lambda audio, cutoff: effect_calls.append(("high_pass_filter", audio, cutoff)) or audio_after_high_pass,
    )
    monkeypatch.setattr(
        process_input_module.audio_effects,
        "low_pass_filter",
        lambda audio, cutoff: effect_calls.append(("low_pass_filter", audio, cutoff)) or audio_after_low_pass,
    )
    monkeypatch.setattr(
        process_input_module.audio_effects,
        "compress_dynamic_range",
        lambda audio: effect_calls.append(("compress_dynamic_range", audio)) or audio,
    )
    monkeypatch.setattr(
        process_input_module.audio_effects,
        "normalize",
        lambda audio: effect_calls.append(("normalize", audio)) or audio,
    )

    def fake_validate_audio_file(file_path):
        if file_path == expected_output_path:
            return cleaned_audio
        raise AssertionError(f"Unexpected validation path: {file_path}")

    monkeypatch.setattr(process_input_module, "validate_audio_file", fake_validate_audio_file)

    cleaned_audio_path, validated_audio = process_input_module.apply_audio_cleaning(
        "working.wav",
        "basic",
        source_audio,
    )

    assert cleaned_audio_path == expected_output_path
    assert validated_audio is cleaned_audio
    assert effect_calls == [
        ("high_pass_filter", source_audio, 180),
        ("low_pass_filter", audio_after_high_pass, 6400),
    ]
    assert audio_after_low_pass.export_calls == [
        (expected_output_path, process_input_module.WORKING_AUDIO_FORMAT)
    ]


def test_load_speechbrain_enhancer_reports_missing_dependency(monkeypatch):
    def fake_import_module(module_name):
        raise ModuleNotFoundError("No module named 'speechbrain'", name="speechbrain")

    monkeypatch.setattr(process_input_module.importlib, "import_module", fake_import_module)

    with pytest.raises(RuntimeError, match="install_speechbrain_dependencies") as exc_info:
        process_input_module.load_speechbrain_enhancer()

    assert "Missing module: speechbrain" in str(exc_info.value)
    assert "No module named 'speechbrain'" in str(exc_info.value)


def test_load_speechbrain_enhancer_reports_missing_subdependency(monkeypatch):
    def fake_import_module(module_name):
        raise ModuleNotFoundError("No module named 'torchaudio'", name="torchaudio")

    monkeypatch.setattr(process_input_module.importlib, "import_module", fake_import_module)

    with pytest.raises(RuntimeError, match="install_speechbrain_dependencies") as exc_info:
        process_input_module.load_speechbrain_enhancer()

    assert "Missing module: torchaudio" in str(exc_info.value)
    assert "No module named 'torchaudio'" in str(exc_info.value)


def test_load_speechbrain_enhancer_reports_import_runtime_errors(monkeypatch):
    def fake_import_module(module_name):
        raise RuntimeError("torchaudio C++ extension mismatch")

    monkeypatch.setattr(process_input_module.importlib, "import_module", fake_import_module)

    with pytest.raises(RuntimeError, match="torchaudio C\\+\\+ extension mismatch") as exc_info:
        process_input_module.load_speechbrain_enhancer()

    assert "install_speechbrain_dependencies" not in str(exc_info.value)


def test_load_speechbrain_enhancer_reports_model_load_failure_with_cache_path(tmp_path, monkeypatch):
    monkeypatch.setattr(process_input_module, "AUDIO_CACHE_DIR", f"{tmp_path}{os.sep}cache{os.sep}")

    class FakeSpectralMaskEnhancement:
        @staticmethod
        def from_hparams(source, savedir):
            raise RuntimeError("download failed")

    monkeypatch.setattr(
        process_input_module.importlib,
        "import_module",
        lambda module_name: types.SimpleNamespace(SpectralMaskEnhancement=FakeSpectralMaskEnhancement),
    )

    expected_savedir = os.path.join(
        process_input_module.AUDIO_CACHE_DIR,
        process_input_module.SPEECHBRAIN_MODEL_CACHE_DIRNAME,
    )

    with pytest.raises(RuntimeError, match="could not load its enhancement model into") as exc_info:
        process_input_module.load_speechbrain_enhancer()

    assert expected_savedir in str(exc_info.value)
    assert "download failed" in str(exc_info.value)
    assert os.path.isdir(expected_savedir)


def test_load_speechbrain_enhancer_reports_cache_directory_failures(tmp_path, monkeypatch):
    monkeypatch.setattr(process_input_module, "AUDIO_CACHE_DIR", f"{tmp_path}{os.sep}cache{os.sep}")

    class FakeSpectralMaskEnhancement:
        @staticmethod
        def from_hparams(source, savedir):
            raise AssertionError("from_hparams should not run when cache directory creation fails")

    monkeypatch.setattr(
        process_input_module.importlib,
        "import_module",
        lambda module_name: types.SimpleNamespace(SpectralMaskEnhancement=FakeSpectralMaskEnhancement),
    )
    monkeypatch.setattr(
        process_input_module.os,
        "makedirs",
        lambda path, exist_ok=True: (_ for _ in ()).throw(PermissionError("read-only filesystem")),
    )

    expected_savedir = os.path.join(
        process_input_module.AUDIO_CACHE_DIR,
        process_input_module.SPEECHBRAIN_MODEL_CACHE_DIRNAME,
    )

    with pytest.raises(RuntimeError, match="could not prepare its model cache directory") as exc_info:
        process_input_module.load_speechbrain_enhancer()

    assert expected_savedir in str(exc_info.value)
    assert "read-only filesystem" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, PermissionError)


def test_load_speechbrain_enhancer_uses_saved_model_source(tmp_path, monkeypatch):
    monkeypatch.setattr(process_input_module, "AUDIO_CACHE_DIR", f"{tmp_path}{os.sep}cache{os.sep}")

    calls = {}
    fake_enhancer = object()

    class FakeSpectralMaskEnhancement:
        @staticmethod
        def from_hparams(source, savedir):
            calls["from_hparams"] = (source, savedir)
            return fake_enhancer

    monkeypatch.setattr(
        process_input_module.importlib,
        "import_module",
        lambda module_name: types.SimpleNamespace(SpectralMaskEnhancement=FakeSpectralMaskEnhancement),
    )
    monkeypatch.setattr(
        process_input_module,
        "load_cleaning_settings",
        lambda: {
            "speechbrain_strategy_settings": {
                "model_source": "custom/speechbrain-model",
            },
        },
    )

    expected_savedir = os.path.join(
        process_input_module.AUDIO_CACHE_DIR,
        process_input_module.SPEECHBRAIN_MODEL_CACHE_DIRNAME,
    )

    assert process_input_module.load_speechbrain_enhancer() is fake_enhancer
    assert calls["from_hparams"] == ("custom/speechbrain-model", expected_savedir)


def test_apply_audio_cleaning_speechbrain_enhances_working_audio(tmp_path, monkeypatch):
    monkeypatch.setattr(process_input_module, "TMP_DIR", f"{tmp_path}{os.sep}")
    monkeypatch.setattr(process_input_module, "AUDIO_CACHE_DIR", f"{tmp_path}{os.sep}cache{os.sep}")

    calls = {}
    cleaned_audio = object()
    expected_output_path = os.path.join(
        process_input_module.TMP_DIR,
        process_input_module.PREPROCESSED_AUDIO_FILENAME_TEMPLATE.format("speechbrain"),
    )
    expected_savedir = os.path.join(
        process_input_module.AUDIO_CACHE_DIR,
        process_input_module.SPEECHBRAIN_MODEL_CACHE_DIRNAME,
    )

    class FakeEnhancer:
        def enhance_file(self, input_path, output_path):
            calls["enhance_file"] = (input_path, output_path)
            Path(output_path).write_text("enhanced audio", encoding="utf-8")

    class FakeSpectralMaskEnhancement:
        @staticmethod
        def from_hparams(source, savedir):
            calls["from_hparams"] = (source, savedir)
            return FakeEnhancer()

    monkeypatch.setattr(
        process_input_module.importlib,
        "import_module",
        lambda module_name: types.SimpleNamespace(SpectralMaskEnhancement=FakeSpectralMaskEnhancement),
    )

    def fake_validate_audio_file(file_path):
        if file_path == expected_output_path:
            return cleaned_audio
        raise AssertionError(f"Unexpected validation path: {file_path}")

    monkeypatch.setattr(process_input_module, "validate_audio_file", fake_validate_audio_file)

    cleaned_audio_path, validated_audio = process_input_module.apply_audio_cleaning(
        "working.wav",
        "speechbrain",
    )

    assert cleaned_audio_path == expected_output_path
    assert validated_audio is cleaned_audio
    assert calls["from_hparams"] == (process_input_module.SPEECHBRAIN_MODEL_SOURCE, expected_savedir)
    assert calls["enhance_file"] == ("working.wav", expected_output_path)
    assert Path(expected_output_path).exists()


def test_apply_speechbrain_audio_cleaning_reports_enhancement_failure(monkeypatch):
    class FakeEnhancer:
        def enhance_file(self, input_path, output_path):
            raise RuntimeError("CUDA device unavailable")

    monkeypatch.setattr(process_input_module, "load_speechbrain_enhancer", lambda: FakeEnhancer())

    with pytest.raises(RuntimeError, match="CUDA device unavailable") as exc_info:
        process_input_module.apply_speechbrain_audio_cleaning("working.wav", "cleaned.wav")

    assert "failed while enhancing the working audio" in str(exc_info.value)
    assert isinstance(exc_info.value.__cause__, RuntimeError)


def test_prepare_transcription_audio_applies_cleaning_after_working_audio_creation(monkeypatch):
    calls = {}
    working_audio = object()
    cleaned_audio = object()
    strategy_settings = {"future": "setting"}

    def fake_prepare_working_audio(input_path):
        calls["prepare_working_audio"] = input_path
        return "working.wav", working_audio

    def fake_apply_audio_cleaning(
        working_audio_path,
        cleaning_mode=None,
        received_audio=None,
        already_resolved=False,
        strategy_settings=None,
    ):
        calls["apply_audio_cleaning"] = (
            working_audio_path,
            cleaning_mode,
            received_audio,
            already_resolved,
            strategy_settings,
        )
        return "cleaned.wav", cleaned_audio

    monkeypatch.setattr(process_input_module, "prepare_working_audio", fake_prepare_working_audio)
    monkeypatch.setattr(process_input_module, "apply_audio_cleaning", fake_apply_audio_cleaning)

    prepared_audio_path, prepared_audio = process_input_module.prepare_transcription_audio(
        "input.wav",
        "basic",
        strategy_settings=strategy_settings,
    )

    assert prepared_audio_path == "cleaned.wav"
    assert prepared_audio is cleaned_audio
    assert calls == {
        "prepare_working_audio": "input.wav",
        "apply_audio_cleaning": (
            "working.wav",
            "basic",
            working_audio,
            False,
            strategy_settings,
        ),
    }


@pytest.mark.parametrize("cleaning_mode", ["basic", "speechbrain"])
def test_apply_audio_cleaning_forwards_provided_strategy_settings(
    tmp_path,
    monkeypatch,
    cleaning_mode,
):
    monkeypatch.setattr(process_input_module, "TMP_DIR", f"{tmp_path}{os.sep}")
    strategy_settings = {"source": "built-in-defaults"}
    working_audio = object()
    cleaned_audio = object()
    calls = {}

    if cleaning_mode == "basic":
        def fake_apply_basic(
            input_audio,
            output_path,
            output_format=process_input_module.WORKING_AUDIO_FORMAT,
            strategy_settings=None,
        ):
            calls["apply"] = (input_audio, output_path, strategy_settings)

        monkeypatch.setattr(
            process_input_module,
            "apply_basic_audio_cleaning",
            fake_apply_basic,
        )
    else:
        def fake_apply_speechbrain(
            input_path,
            output_path,
            strategy_settings=None,
        ):
            calls["apply"] = (input_path, output_path, strategy_settings)

        monkeypatch.setattr(
            process_input_module,
            "apply_speechbrain_audio_cleaning",
            fake_apply_speechbrain,
        )

    monkeypatch.setattr(
        process_input_module,
        "validate_audio_file",
        lambda _path: cleaned_audio,
    )

    cleaned_path, validated_audio = process_input_module.apply_audio_cleaning(
        "working.wav",
        cleaning_mode,
        working_audio,
        already_resolved=True,
        strategy_settings=strategy_settings,
    )

    expected_path = os.path.join(
        process_input_module.TMP_DIR,
        process_input_module.PREPROCESSED_AUDIO_FILENAME_TEMPLATE.format(
            cleaning_mode
        ),
    )
    expected_input = working_audio if cleaning_mode == "basic" else "working.wav"
    assert calls["apply"] == (expected_input, expected_path, strategy_settings)
    assert cleaned_path == expected_path
    assert validated_audio is cleaned_audio


def test_apply_audio_cleaning_uses_already_resolved_mode_without_resolving(monkeypatch):
    working_audio = object()

    def fail_resolve_cleaning_mode(*_args, **_kwargs):
        raise AssertionError("already resolved cleaning mode should not be resolved again")

    monkeypatch.setattr(process_input_module, "resolve_cleaning_mode", fail_resolve_cleaning_mode)

    cleaned_audio_path, cleaned_audio = process_input_module.apply_audio_cleaning(
        "working.wav",
        "off",
        working_audio,
        already_resolved=True,
    )

    assert cleaned_audio_path == "working.wav"
    assert cleaned_audio is working_audio


def test_apply_audio_cleaning_validates_already_resolved_mode():
    with pytest.raises(ValueError, match="Unsupported cleaning mode 'unknown'"):
        process_input_module.apply_audio_cleaning(
            "working.wav",
            "unknown",
            object(),
            already_resolved=True,
        )


def test_process_audio_segments_returns_one_canonical_run_with_absolute_timing(tmp_path, monkeypatch):
    monkeypatch.setattr(process_input_module, "TMP_DIR", f"{tmp_path}{os.sep}")

    model_spec = ModelSpec(name="small", device="cpu")
    first_chunk = make_chunk_run(
        model_spec=model_spec,
        language="en",
        segments=(
            TranscriptionSegment(
                id="provider-first",
                text=" later from first chunk",
                start_ms=2500,
                end_ms=2700,
                words=(
                    TranscriptionWord(
                        text=" later",
                        start_ms=2500,
                        end_ms=2600,
                        confidence=0.9,
                    ),
                ),
            ),
        ),
    )
    second_chunk = make_chunk_run(
        model_spec=model_spec,
        language="en",
        segments=(
            TranscriptionSegment(
                id="provider-second-a",
                text=" earlier from second chunk",
                start_ms=0,
                end_ms=100,
                words=(TranscriptionWord(" earlier", 10, 90),),
            ),
            TranscriptionSegment(
                id="provider-second-b",
                text=" tied start",
                start_ms=500,
                end_ms=800,
            ),
        ),
    )
    transcriber = FakeTranscriber([first_chunk, second_chunk], model_spec=model_spec)
    input_audio = FakeInputAudio()

    result = process_input_module.process_audio_segments(
        input_audio,
        # Intentionally out of order and overlapping. The first processed chunk is
        # 0-3000, then 2000-5000.
        [(2000, 5000), (0, 3000)],
        "en",
        transcriber,
    )

    temp_audio_1 = os.path.join(process_input_module.TMP_DIR, "temp_segment_1.wav")
    temp_audio_2 = os.path.join(process_input_module.TMP_DIR, "temp_segment_2.wav")
    assert isinstance(result, TranscriptionRun)
    assert result.run_id == "segmented-audio"
    assert result.source_media_id == "working-audio"
    assert result.model_spec == model_spec
    assert result.language == "en"
    assert input_audio.segment_requests == [(0, 3000), (2000, 5000)]
    assert input_audio.exported_paths == [(temp_audio_1, "wav"), (temp_audio_2, "wav")]
    assert transcriber.calls == [(temp_audio_1, "en"), (temp_audio_2, "en")]

    # Absolute-time ordering is stable for the two segments starting at 2500 ms,
    # and application IDs replace provider-owned IDs after all chunks are merged.
    assert [
        (segment.id, segment.text, segment.start_ms, segment.end_ms)
        for segment in result.segments
    ] == [
        ("0", " earlier from second chunk", 2000, 2100),
        ("1", " later from first chunk", 2500, 2700),
        ("2", " tied start", 2500, 2800),
    ]
    assert result.segments[0].words == (
        TranscriptionWord(" earlier", 2010, 2090),
    )
    assert result.segments[1].words == (
        TranscriptionWord(" later", 2500, 2600, 0.9),
    )
    assert not Path(temp_audio_1).exists()
    assert not Path(temp_audio_2).exists()


def test_process_audio_segments_reuses_real_whisper_transcriber_across_chunks(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(process_input_module, "TMP_DIR", f"{tmp_path}{os.sep}")

    class FakeWhisperProvider:
        def __init__(self):
            self.model = object()
            self.load_model_calls = []
            self.load_audio_calls = []
            self.transcribe_calls = []
            self.results = [
                {
                    "language": "en",
                    "segments": [
                        {
                            "id": 40,
                            "text": " first",
                            "start": 0.5,
                            "end": 1.25,
                            "words": [
                                {
                                    "word": " first",
                                    "start": 0.6,
                                    "end": 1.1,
                                }
                            ],
                        }
                    ],
                },
                {
                    "language": "en",
                    "segments": [
                        {
                            "id": 3,
                            "text": " second",
                            "start": 0.25,
                            "end": 0.75,
                            "words": [
                                {
                                    "word": " second",
                                    "start": 0.3,
                                    "end": 0.7,
                                }
                            ],
                        }
                    ],
                },
            ]

        def available_models(self):
            return ("tiny",)

        def load_model(self, model_name, **kwargs):
            self.load_model_calls.append((model_name, kwargs))
            return self.model

        def load_audio(self, audio_path):
            self.load_audio_calls.append(audio_path)
            return f"loaded:{audio_path}"

        def transcribe(self, model, audio, language=None):
            self.transcribe_calls.append((model, audio, language))
            return self.results.pop(0)

    provider = FakeWhisperProvider()
    transcriber = WhisperTimestampedTranscriber(provider, ModelSpec())

    result = process_input_module.process_audio_segments(
        FakeInputAudio(),
        # The chunk orchestrator must impose chronological order before invoking
        # the real provider adapter.
        [(2000, 4000), (0, 2000)],
        "en",
        transcriber,
    )

    temp_audio_1 = os.path.join(process_input_module.TMP_DIR, "temp_segment_1.wav")
    temp_audio_2 = os.path.join(process_input_module.TMP_DIR, "temp_segment_2.wav")
    assert provider.load_model_calls == [("tiny", {})]
    assert provider.load_audio_calls == [temp_audio_1, temp_audio_2]
    assert provider.transcribe_calls == [
        (provider.model, f"loaded:{temp_audio_1}", "en"),
        (provider.model, f"loaded:{temp_audio_2}", "en"),
    ]
    assert isinstance(result, TranscriptionRun)
    assert result.model_spec == ModelSpec()
    assert result.language == "en"
    assert result.segments == (
        TranscriptionSegment(
            id="0",
            text=" first",
            start_ms=500,
            end_ms=1250,
            words=(TranscriptionWord(" first", 600, 1100),),
        ),
        TranscriptionSegment(
            id="1",
            text=" second",
            start_ms=2250,
            end_ms=2750,
            words=(TranscriptionWord(" second", 2300, 2700),),
        ),
    )


def test_process_audio_segments_forwards_auto_language_and_keeps_detection(tmp_path, monkeypatch):
    monkeypatch.setattr(process_input_module, "TMP_DIR", f"{tmp_path}{os.sep}")

    transcriber = FakeTranscriber(
        [
            make_chunk_run(language="es"),
            make_chunk_run(language="es"),
        ]
    )

    result = process_input_module.process_audio_segments(
        FakeInputAudio(),
        [(0, 1000), (1000, 2000)],
        None,
        transcriber,
    )

    assert [language for _audio_path, language in transcriber.calls] == [None, None]
    assert result.language == "es"


@pytest.mark.parametrize(
    "transcription_error",
    [
        RuntimeError("provider failed"),
        TranscriptionContractError("provider result could not be normalized"),
    ],
    ids=["provider-transcription", "provider-normalization"],
)
def test_process_audio_segments_adds_segment_context_to_transcriber_errors(
    tmp_path,
    monkeypatch,
    transcription_error,
):
    monkeypatch.setattr(process_input_module, "TMP_DIR", f"{tmp_path}{os.sep}")
    transcriber = FakeTranscriber([transcription_error])

    with pytest.raises(
        RuntimeError,
        match=rf"audio segment #1: {str(transcription_error)}",
    ) as exc_info:
        process_input_module.process_audio_segments(
            FakeInputAudio(),
            [(0, 2000)],
            "en",
            transcriber,
        )

    assert exc_info.value.__cause__ is transcription_error
    assert not (tmp_path / "temp_segment_1.wav").exists()


def test_process_audio_segments_preserves_transcription_error_when_temp_cleanup_fails(
    tmp_path,
    monkeypatch,
    caplog,
):
    monkeypatch.setattr(process_input_module, "TMP_DIR", f"{tmp_path}{os.sep}")
    transcription_error = RuntimeError("transcription failed")
    transcriber = FakeTranscriber([transcription_error])

    def fake_remove(file_path):
        raise PermissionError("file is locked")

    monkeypatch.setattr(process_input_module.os, "remove", fake_remove)

    with caplog.at_level(logging.WARNING), pytest.raises(
        RuntimeError,
        match="audio segment #1: transcription failed",
    ) as exc_info:
        process_input_module.process_audio_segments(
            FakeInputAudio(),
            [(0, 2000)],
            "en",
            transcriber,
        )

    assert exc_info.value.__cause__ is transcription_error
    assert "Could not remove temporary audio segment file" in caplog.text
    assert "file is locked" in caplog.text


def test_process_audio_segments_rejects_noncanonical_transcriber_results(tmp_path, monkeypatch):
    monkeypatch.setattr(process_input_module, "TMP_DIR", f"{tmp_path}{os.sep}")
    transcriber = FakeTranscriber([{"segments": []}])

    with pytest.raises(
        RuntimeError,
        match="invalid result for audio segment #1; expected TranscriptionRun",
    ):
        process_input_module.process_audio_segments(
            FakeInputAudio(),
            [(0, 2000)],
            "en",
            transcriber,
        )

    assert not (tmp_path / "temp_segment_1.wav").exists()


def test_process_audio_segments_cleans_partial_temp_file_when_export_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(process_input_module, "TMP_DIR", f"{tmp_path}{os.sep}")
    transcriber = FakeTranscriber([make_chunk_run(language="en")])

    with pytest.raises(OSError, match="export failed"):
        process_input_module.process_audio_segments(
            FailingExportInputAudio(),
            [(0, 2000)],
            "en",
            transcriber,
        )

    assert transcriber.calls == []
    assert not (tmp_path / "temp_segment_1.wav").exists()
