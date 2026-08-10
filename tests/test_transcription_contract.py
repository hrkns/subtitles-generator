import builtins
from dataclasses import FrozenInstanceError
import json
import sys
from types import SimpleNamespace

import pytest

from transcription import (
    DEFAULT_DEVICE,
    DEFAULT_MODEL_NAME,
    ModelSpec,
    Transcriber,
    TranscriptionConfigurationError,
    TranscriptionContractError,
    TranscriptionError,
    TranscriptionRun,
    TranscriptionSegment,
    TranscriptionWord,
    WhisperTimestampedTranscriber,
    normalize_provider_transcription,
    resolve_whisper_language,
    runtime_device_is_available,
    validate_model_language_compatibility,
)


class FakeWhisperProvider:
    def __init__(self, result=None, available_models=("tiny", "base", "small")):
        self.result = result if result is not None else {"segments": []}
        self.model_names = available_models
        self.available_models_calls = 0
        self.load_model_calls = []
        self.load_audio_calls = []
        self.transcribe_calls = []

    def available_models(self):
        self.available_models_calls += 1
        return self.model_names

    def load_model(self, name, **kwargs):
        self.load_model_calls.append((name, kwargs))
        return {"loaded": name, "kwargs": kwargs}

    def load_audio(self, path):
        self.load_audio_calls.append(path)
        return f"audio:{path}"

    def transcribe(self, model, audio, language=None):
        self.transcribe_calls.append((model, audio, language))
        return self.result


def canonical_run(*, model_spec=None, language=None, segments=(), **settings):
    return TranscriptionRun(
        run_id="test-run",
        source_media_id="test-media",
        model_spec=model_spec or ModelSpec(),
        language=language,
        preprocessing_settings=settings.get("preprocessing_settings", {}),
        segmentation_settings=settings.get("segmentation_settings", {}),
        decoding_settings=settings.get("decoding_settings", {}),
        segments=segments,
    )


def test_model_spec_preserves_tiny_and_auto_defaults():
    spec = ModelSpec()

    assert spec.name == DEFAULT_MODEL_NAME == "tiny"
    assert spec.device == DEFAULT_DEVICE == "auto"
    assert spec.to_dict() == {"name": "tiny", "device": "auto"}


def test_model_spec_validates_and_normalizes_configuration():
    assert ModelSpec(name=" BASE.EN ", device=" CUDA ") == ModelSpec(
        name="base.en", device="cuda"
    )

    with pytest.raises(TranscriptionConfigurationError, match="model name"):
        ModelSpec(name=" ")
    with pytest.raises(TranscriptionConfigurationError, match="Unsupported Whisper device"):
        ModelSpec(device="tpu")


def test_resolve_whisper_language_distinguishes_omitted_and_explicit_auto():
    provider = SimpleNamespace(
        tokenizer=SimpleNamespace(
            LANGUAGES={"en": "english", "es": "spanish"},
            TO_LANGUAGE_CODE={"english": "en", "spanish": "es"},
        )
    )

    assert resolve_whisper_language(provider, None) == "en"
    assert resolve_whisper_language(provider, " AUTO ") is None
    assert resolve_whisper_language(provider, " Spanish ") == "es"
    assert resolve_whisper_language(provider, "ES") == "es"


def test_resolve_whisper_language_rejects_invalid_values_before_provider_use():
    provider = SimpleNamespace(
        tokenizer=SimpleNamespace(
            LANGUAGES={"en": "english"},
            TO_LANGUAGE_CODE={"english": "en"},
        )
    )

    for invalid in ("", "klingon", 42):
        with pytest.raises(
            TranscriptionConfigurationError,
            match="Audio language|Unsupported audio language",
        ):
            resolve_whisper_language(provider, invalid)


def test_resolve_whisper_language_supports_codes_for_compatible_provider_without_registry():
    provider = SimpleNamespace()

    assert resolve_whisper_language(provider, "pt") == "pt"
    assert resolve_whisper_language(provider, "yue") == "yue"
    with pytest.raises(
        TranscriptionConfigurationError,
        match="two- or three-letter language code",
    ):
        resolve_whisper_language(provider, "portuguese")


def test_validate_model_language_compatibility_rejects_only_explicit_non_english_for_en_model():
    validate_model_language_compatibility(ModelSpec(name="tiny.en"), "en")
    validate_model_language_compatibility(ModelSpec(name="tiny.en"), None)
    validate_model_language_compatibility(ModelSpec(name="small"), "es")

    with pytest.raises(
        TranscriptionConfigurationError,
        match="English-only Whisper model 'tiny.en'.*explicit language 'es'",
    ):
        validate_model_language_compatibility(ModelSpec(name="tiny.en"), "es")


def test_transcriber_rejects_english_model_language_conflict_before_loading():
    provider = FakeWhisperProvider(available_models=("tiny.en",))
    transcriber = WhisperTimestampedTranscriber(
        provider,
        ModelSpec(name="tiny.en", device="auto"),
    )

    with pytest.raises(
        TranscriptionConfigurationError,
        match="English-only Whisper model 'tiny.en'",
    ):
        transcriber.transcribe("audio.wav", language="es")

    assert provider.load_model_calls == []
    assert provider.load_audio_calls == []


def test_canonical_contract_is_immutable_and_json_round_trips():
    run = canonical_run(
        model_spec=ModelSpec(name="small", device="cpu"),
        language="es",
        preprocessing_settings={"cleaning": {"mode": "basic"}},
        segmentation_settings={"checkpoints": [30, 60]},
        decoding_settings={"temperature": 0.0},
        segments=(
            TranscriptionSegment(
                id="0",
                text=" Hola mundo",
                start_ms=125,
                end_ms=1575,
                words=(
                    TranscriptionWord(" Hola", 125, 650, 0.95),
                    TranscriptionWord(" mundo", 700, 1575, None),
                ),
                confidence=0.8,
            ),
        ),
    )

    serialized = run.to_json()

    assert json.loads(serialized) == run.to_dict()
    assert TranscriptionRun.from_json(serialized) == run
    assert TranscriptionRun.from_dict(run.to_dict()) == run
    with pytest.raises(FrozenInstanceError):
        run.language = "en"
    with pytest.raises(FrozenInstanceError):
        run.segments[0].start_ms = 0
    with pytest.raises(TypeError):
        run.preprocessing_settings["cleaning"] = "off"
    with pytest.raises(TypeError):
        run.preprocessing_settings["cleaning"]["mode"] = "off"
    assert run.to_dict()["segmentation_settings"] == {"checkpoints": [30, 60]}


def test_canonical_contract_rejects_invalid_data_and_schema_versions():
    with pytest.raises(TranscriptionContractError, match="word.end_ms"):
        TranscriptionWord("bad", 100, 99)
    with pytest.raises(TranscriptionContractError, match="between 0 and 1"):
        TranscriptionWord("bad", 0, 1, 1.1)
    with pytest.raises(TranscriptionContractError, match="IDs must be unique"):
        canonical_run(
            segments=(
                TranscriptionSegment("same", "one", 0, 1),
                TranscriptionSegment("same", "two", 2, 3),
            ),
        )

    value = canonical_run().to_dict()
    value["schema_version"] = 999
    with pytest.raises(TranscriptionContractError, match="schema version"):
        TranscriptionRun.from_dict(value)

    for invalid_version in (True, 1.0):
        value = canonical_run().to_dict()
        value["schema_version"] = invalid_version
        with pytest.raises(
            TranscriptionContractError,
            match=r"schema_version must be an integer",
        ):
            TranscriptionRun.from_dict(value)


def test_offset_copy_updates_segment_and_word_times_and_can_reindex():
    original = canonical_run(
        language="en",
        segments=(
            TranscriptionSegment(
                id="4",
                text=" first",
                start_ms=100,
                end_ms=900,
                words=(TranscriptionWord(" first", 100, 900, 0.9),),
            ),
            TranscriptionSegment(
                id="8",
                text=" second",
                start_ms=1000,
                end_ms=1500,
            ),
        ),
    )

    offset = original.with_offset(10_000, start_index=20)

    assert [(item.id, item.start_ms, item.end_ms) for item in offset.segments] == [
        ("20", 10_100, 10_900),
        ("21", 11_000, 11_500),
    ]
    assert offset.segments[0].words[0].start_ms == 10_100
    assert original.segments[0].start_ms == 100
    with pytest.raises(TranscriptionContractError, match="offset_ms"):
        original.with_offset(-1)


def test_provider_output_is_normalized_to_canonical_milliseconds():
    raw_result = {
        "language": "es",
        "text": "provider-only aggregate text",
        "segments": [
            {
                "id": 7,
                "start": 0.1004,
                "end": 1.2345,
                "text": " Hola",
                "confidence": 0.75,
                "provider_only": "not retained",
                "words": [
                    {
                        "word": " Hola",
                        "start": 0.1004,
                        "end": 1.2345,
                        "confidence": 0.91,
                        "provider_only": True,
                    }
                ],
            }
        ],
    }

    run = normalize_provider_transcription(
        raw_result, model_spec=ModelSpec(), requested_language=None
    )

    assert isinstance(run, TranscriptionRun)
    assert run.language == "es"
    assert run.segments == (
        TranscriptionSegment(
            id="7",
            text=" Hola",
            start_ms=100,
            end_ms=1234,
            words=(TranscriptionWord(" Hola", 100, 1234, 0.91),),
            confidence=0.75,
        ),
    )
    assert "provider_only" not in run.to_json()


def test_normalization_uses_requested_language_when_provider_omits_it():
    run = normalize_provider_transcription(
        {"segments": []},
        model_spec=ModelSpec(),
        requested_language="en",
    )

    assert run.language == "en"
    assert run.segments == ()


@pytest.mark.parametrize(
    ("result", "message"),
    [
        ({}, "missing required field 'segments'"),
        ({"segments": "not-an-array"}, "segments must be an array"),
        (
            {"segments": [{"start": 0, "end": 1}]},
            "missing required field 'text'",
        ),
        (
            {"segments": [{"start": -1, "end": 1, "text": "bad"}]},
            "non-negative number of seconds",
        ),
    ],
)
def test_normalization_rejects_malformed_provider_results(result, message):
    with pytest.raises(TranscriptionContractError, match=message):
        normalize_provider_transcription(
            result, model_spec=ModelSpec(), requested_language=None
        )


def test_transcriber_validates_model_names_dynamically_before_loading():
    provider = FakeWhisperProvider(available_models=("tiny", "large-v3"))

    with pytest.raises(
        TranscriptionConfigurationError,
        match="Unsupported built-in Whisper model 'tyni'.*large-v3, tiny",
    ):
        WhisperTimestampedTranscriber(
            provider, ModelSpec(name="tyni"), device_availability=lambda _device: True
        )

    assert provider.available_models_calls == 1
    assert provider.load_model_calls == []


def test_transcriber_accepts_provider_discovered_model_without_a_hard_coded_registry():
    provider = FakeWhisperProvider(
        available_models=("tiny", "future-provider-model"),
    )
    transcriber = WhisperTimestampedTranscriber(
        provider,
        ModelSpec(name="future-provider-model"),
    )

    result = transcriber.transcribe("input.wav", language="en")

    assert provider.available_models_calls == 1
    assert provider.load_model_calls == [("future-provider-model", {})]
    assert result.model_spec == ModelSpec(name="future-provider-model")


def test_transcriber_rejects_unavailable_explicit_device_without_fallback():
    provider = FakeWhisperProvider()
    checked_devices = []

    with pytest.raises(
        TranscriptionConfigurationError, match="device 'cuda' is unavailable"
    ):
        WhisperTimestampedTranscriber(
            provider,
            ModelSpec(device="cuda"),
            device_availability=lambda device: checked_devices.append(device) or False,
        )

    assert checked_devices == ["cuda"]
    assert provider.load_model_calls == []


def test_runtime_device_availability_delegates_to_torch_capabilities(monkeypatch):
    cuda_checks = []
    mps_checks = []
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: cuda_checks.append("cuda") or True,
        ),
        backends=SimpleNamespace(
            mps=SimpleNamespace(
                is_available=lambda: mps_checks.append("mps") or False,
            ),
        ),
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    assert runtime_device_is_available("cpu") is True
    assert runtime_device_is_available("cuda") is True
    assert runtime_device_is_available("mps") is False
    assert runtime_device_is_available("auto") is False
    assert cuda_checks == ["cuda"]
    assert mps_checks == ["mps"]


@pytest.mark.parametrize(
    "import_failure",
    [ImportError("torch is not installed"), OSError("torch runtime is broken")],
    ids=("unavailable", "broken"),
)
def test_runtime_device_availability_handles_torch_import_failures(
    monkeypatch,
    import_failure,
):
    real_import = builtins.__import__

    def fail_torch_import(name, *args, **kwargs):
        if name == "torch":
            raise import_failure
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fail_torch_import)

    assert runtime_device_is_available("cuda") is False
    assert runtime_device_is_available("mps") is False


def test_auto_device_uses_provider_default_and_loads_one_model_for_all_calls():
    provider = FakeWhisperProvider(
        result={
            "language": "en",
            "segments": [{"start": 0, "end": 1, "text": " test"}],
        }
    )
    availability_calls = []
    transcriber = WhisperTimestampedTranscriber(
        provider,
        device_availability=lambda device: availability_calls.append(device) or False,
    )

    first = transcriber.transcribe("first.wav", language="en")
    second = transcriber.transcribe("second.wav", language=None)

    assert isinstance(transcriber, Transcriber)
    assert transcriber.model_spec == ModelSpec()
    assert transcriber.available_models == ("base", "small", "tiny")
    assert availability_calls == []
    assert provider.load_model_calls == [("tiny", {})]
    assert provider.load_audio_calls == ["first.wav", "second.wav"]
    assert [call[2] for call in provider.transcribe_calls] == ["en", None]
    assert isinstance(first, TranscriptionRun)
    assert isinstance(second, TranscriptionRun)


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_available_explicit_device_is_checked_and_forwarded(device):
    provider = FakeWhisperProvider()
    checked_devices = []
    transcriber = WhisperTimestampedTranscriber(
        provider,
        ModelSpec(name="small", device=device),
        device_availability=lambda value: checked_devices.append(value) or True,
    )

    result = transcriber.transcribe("input.wav", language="fr")

    assert checked_devices == [device]
    assert provider.load_model_calls == [("small", {"device": device})]
    assert result.model_spec == ModelSpec(name="small", device=device)
    assert result.language == "fr"


def test_provider_capability_errors_are_actionable():
    class BrokenProvider(FakeWhisperProvider):
        def available_models(self):
            raise RuntimeError("registry unavailable")

    with pytest.raises(
        TranscriptionConfigurationError,
        match="Could not query built-in Whisper models: registry unavailable",
    ):
        WhisperTimestampedTranscriber(BrokenProvider())

    with pytest.raises(
        TranscriptionConfigurationError, match="missing required callable 'transcribe'"
    ):
        WhisperTimestampedTranscriber(
            type(
                "IncompleteProvider",
                (),
                {
                    "available_models": staticmethod(lambda: ["tiny"]),
                    "load_model": staticmethod(lambda _name: object()),
                    "load_audio": staticmethod(lambda path: path),
                },
            )()
        )


def test_model_load_errors_include_context_and_do_not_fallback_to_tiny():
    provider = FakeWhisperProvider()
    load_attempts = []

    def selectively_fail_load_model(name, **kwargs):
        load_attempts.append((name, kwargs))
        if name == "base":
            raise OSError("weights are corrupt")
        return {"loaded": name, "kwargs": kwargs}

    provider.load_model = selectively_fail_load_model
    transcriber = WhisperTimestampedTranscriber(
        provider,
        ModelSpec(name="base", device="cpu"),
        device_availability=lambda _device: True,
    )

    with pytest.raises(
        TranscriptionError,
        match="model 'base'.*device 'cpu'.*weights are corrupt",
    ) as error_info:
        transcriber.transcribe("input.wav")

    assert isinstance(error_info.value.__cause__, OSError)
    assert load_attempts == [("base", {"device": "cpu"})]
    assert provider.load_audio_calls == []


def test_audio_and_transcription_errors_include_audio_context():
    audio_provider = FakeWhisperProvider()
    audio_provider.load_audio = lambda _path: (_ for _ in ()).throw(
        OSError("cannot decode")
    )
    audio_transcriber = WhisperTimestampedTranscriber(audio_provider)

    with pytest.raises(
        TranscriptionError, match="load audio 'broken.wav'.*cannot decode"
    ):
        audio_transcriber.transcribe("broken.wav")

    transcription_provider = FakeWhisperProvider()
    transcription_provider.transcribe = lambda *_args, **_kwargs: (
        _ for _ in ()
    ).throw(RuntimeError("out of memory"))
    transcription_transcriber = WhisperTimestampedTranscriber(
        transcription_provider
    )

    with pytest.raises(
        TranscriptionError,
        match="transcribe audio 'large.wav'.*model 'tiny'.*out of memory",
    ):
        transcription_transcriber.transcribe("large.wav")


def test_invalid_provider_output_is_wrapped_with_audio_context():
    provider = FakeWhisperProvider(result={"segments": [{"start": 0}]})
    transcriber = WhisperTimestampedTranscriber(provider)

    with pytest.raises(
        TranscriptionError,
        match="invalid transcription data.*bad.wav.*missing required field 'end'",
    ) as error_info:
        transcriber.transcribe("bad.wav")

    assert isinstance(error_info.value.__cause__, TranscriptionContractError)
