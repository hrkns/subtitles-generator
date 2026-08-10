"""Application-owned transcription contract and Whisper provider adapter.

Provider dictionaries are normalized at this boundary.  The rest of the
application can therefore work with immutable, millisecond-based structures
without depending on ``whisper_timestamped`` response details.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
import os
import re
from threading import Lock
from types import MappingProxyType
from typing import Any, ClassVar


TRANSCRIPTION_SCHEMA_VERSION = 1
DEFAULT_MODEL_NAME = "tiny"
DEFAULT_DEVICE = "auto"
DEFAULT_TRANSCRIPTION_LANGUAGE = "en"
AUTO_TRANSCRIPTION_LANGUAGE = "auto"
SUPPORTED_DEVICE_OPTIONS = ("auto", "cpu", "cuda", "mps")
SUPPORTED_DEVICES = frozenset(SUPPORTED_DEVICE_OPTIONS)


class TranscriptionContractError(ValueError):
    """Raised when canonical or provider transcription data is invalid."""


class TranscriptionConfigurationError(ValueError):
    """Raised when a model, device, or provider configuration is invalid."""


class TranscriptionError(RuntimeError):
    """Raised when a configured transcription operation cannot complete."""


def resolve_whisper_language(provider: object, language: object) -> str | None:
    """Resolve a language selection using a Whisper provider's registry.

    ``None`` represents an omitted application option and preserves the
    compatibility default of English.  The explicit string ``"auto"`` returns
    ``None`` for the provider, which enables automatic language detection.
    """

    if language is None:
        return DEFAULT_TRANSCRIPTION_LANGUAGE
    if not isinstance(language, str):
        raise TranscriptionConfigurationError(
            "Audio language must be a Whisper language code/name or 'auto'."
        )

    normalized_language = language.strip().lower()
    if not normalized_language:
        raise TranscriptionConfigurationError(
            "Audio language must be a Whisper language code/name or 'auto'."
        )
    if normalized_language == AUTO_TRANSCRIPTION_LANGUAGE:
        return None

    tokenizer = getattr(provider, "tokenizer", None)
    supported_languages = getattr(tokenizer, "LANGUAGES", None)
    language_aliases = getattr(tokenizer, "TO_LANGUAGE_CODE", None)
    if isinstance(supported_languages, Mapping) and supported_languages:
        if normalized_language in supported_languages:
            return normalized_language
        if isinstance(language_aliases, Mapping):
            language_code = language_aliases.get(normalized_language)
            if language_code in supported_languages:
                return language_code
        raise TranscriptionConfigurationError(
            f"Unsupported audio language '{language}'. "
            "Use a Whisper language code/name or 'auto'."
        )

    # Lightweight compatible providers may not expose the official registry.
    # Conventional ISO-style language codes remain usable in that case.
    if re.fullmatch(r"[a-z]{2,3}", normalized_language):
        return normalized_language
    raise TranscriptionConfigurationError(
        f"Unsupported audio language '{language}'. "
        "Use a two- or three-letter language code or 'auto'."
    )


def validate_model_language_compatibility(
    model: ModelSpec | str,
    language: str | None,
) -> None:
    """Reject an explicit non-English language for an English-only model.

    The language is expected to have already been resolved by
    :func:`resolve_whisper_language`.  Automatic detection remains valid for an
    ``.en`` model because no conflicting language is forced into the provider.
    """

    model_name = model.name if isinstance(model, ModelSpec) else model
    if not isinstance(model_name, str) or not model_name.strip():
        raise TranscriptionConfigurationError(
            "Built-in Whisper model name must be a non-empty string."
        )
    if language is not None and (
        not isinstance(language, str) or not language.strip()
    ):
        raise TranscriptionConfigurationError(
            "Resolved transcription language must be a non-empty string or null."
        )

    normalized_model_name = model_name.strip().lower()
    normalized_language = None if language is None else language.strip().lower()
    if (
        normalized_model_name.endswith(".en")
        and normalized_language is not None
        and normalized_language != "en"
    ):
        raise TranscriptionConfigurationError(
            f"English-only Whisper model '{model_name.strip()}' cannot be used "
            f"with explicit language '{language.strip()}'. Choose language 'en' "
            "or 'auto', or select a multilingual model."
        )


def _require_mapping(value: object, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TranscriptionContractError(f"{context} must be an object.")
    return value


def _reject_unknown_fields(
    value: Mapping[str, Any], allowed_fields: set[str], context: str
) -> None:
    unknown_fields = sorted(set(value) - allowed_fields)
    if unknown_fields:
        raise TranscriptionContractError(
            f"{context} contains unknown field(s): {', '.join(unknown_fields)}."
        )


def _require_int(value: object, field_name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TranscriptionContractError(f"{field_name} must be an integer.")
    if value < minimum:
        raise TranscriptionContractError(
            f"{field_name} must be greater than or equal to {minimum}."
        )
    return value


def _validate_confidence(value: object, field_name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TranscriptionContractError(
            f"{field_name} must be a number between 0 and 1 or null."
        )
    confidence = float(value)
    if not math.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise TranscriptionContractError(
            f"{field_name} must be a finite number between 0 and 1."
        )
    return confidence


def _validate_offset(offset_ms: object) -> int:
    return _require_int(offset_ms, "offset_ms")


def _freeze_json_value(value: object, context: str) -> object:
    """Validate and deeply freeze a JSON-compatible value."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TranscriptionContractError(
                f"{context} must not contain non-finite numbers."
            )
        return value
    if isinstance(value, Mapping):
        frozen: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TranscriptionContractError(
                    f"{context} object keys must be strings."
                )
            frozen[key] = _freeze_json_value(item, f"{context}.{key}")
        return MappingProxyType(frozen)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return tuple(
            _freeze_json_value(item, f"{context}[{position}]")
            for position, item in enumerate(value)
        )
    raise TranscriptionContractError(
        f"{context} contains a value that cannot be serialized as JSON."
    )


def _freeze_settings(value: object, field_name: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise TranscriptionContractError(f"run.{field_name} must be an object.")
    frozen = _freeze_json_value(value, f"run.{field_name}")
    return frozen  # type: ignore[return-value]


def _thaw_json_value(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _thaw_json_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json_value(item) for item in value]
    return value


@dataclass(frozen=True)
class ModelSpec:
    """A built-in model selection owned by the application."""

    name: str = DEFAULT_MODEL_NAME
    device: str = DEFAULT_DEVICE

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise TranscriptionConfigurationError(
                "Built-in Whisper model name must be a non-empty string."
            )
        if not isinstance(self.device, str):
            raise TranscriptionConfigurationError(
                "Whisper device must be one of: auto, cpu, cuda, mps."
            )

        # Built-in Whisper identifiers are case-insensitive at the application
        # boundary, matching CLI parsing and the editable GUI control.
        normalized_name = self.name.strip().lower()
        normalized_device = self.device.strip().lower()
        if normalized_device not in SUPPORTED_DEVICES:
            supported = ", ".join(sorted(SUPPORTED_DEVICES))
            raise TranscriptionConfigurationError(
                f"Unsupported Whisper device '{self.device}'. Supported devices are: {supported}."
            )

        object.__setattr__(self, "name", normalized_name)
        object.__setattr__(self, "device", normalized_device)

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "device": self.device}

    @classmethod
    def from_dict(cls, value: object) -> ModelSpec:
        data = _require_mapping(value, "model")
        _reject_unknown_fields(data, {"name", "device"}, "model")
        try:
            name = data["name"]
            device = data["device"]
        except KeyError as error:
            raise TranscriptionContractError(
                f"model is missing required field '{error.args[0]}'."
            ) from error
        try:
            return cls(name=name, device=device)  # type: ignore[arg-type]
        except TranscriptionConfigurationError as error:
            raise TranscriptionContractError(str(error)) from error


@dataclass(frozen=True)
class TranscriptionWord:
    """A recognized word with canonical millisecond timing."""

    text: str
    start_ms: int
    end_ms: int
    confidence: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise TranscriptionContractError("word.text must be a string.")
        start_ms = _require_int(self.start_ms, "word.start_ms")
        end_ms = _require_int(self.end_ms, "word.end_ms")
        if end_ms < start_ms:
            raise TranscriptionContractError(
                "word.end_ms must be greater than or equal to word.start_ms."
            )
        confidence = _validate_confidence(self.confidence, "word.confidence")
        object.__setattr__(self, "start_ms", start_ms)
        object.__setattr__(self, "end_ms", end_ms)
        object.__setattr__(self, "confidence", confidence)

    def with_offset(self, offset_ms: int) -> TranscriptionWord:
        offset = _validate_offset(offset_ms)
        return TranscriptionWord(
            text=self.text,
            start_ms=self.start_ms + offset,
            end_ms=self.end_ms + offset,
            confidence=self.confidence,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "text": self.text,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, value: object) -> TranscriptionWord:
        data = _require_mapping(value, "word")
        _reject_unknown_fields(
            data, {"text", "start_ms", "end_ms", "confidence"}, "word"
        )
        for field_name in ("text", "start_ms", "end_ms"):
            if field_name not in data:
                raise TranscriptionContractError(
                    f"word is missing required field '{field_name}'."
                )
        return cls(
            text=data["text"],  # type: ignore[arg-type]
            start_ms=data["start_ms"],  # type: ignore[arg-type]
            end_ms=data["end_ms"],  # type: ignore[arg-type]
            confidence=data.get("confidence"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class TranscriptionSegment:
    """A recognized segment containing zero or more timed words."""

    id: str
    text: str
    start_ms: int
    end_ms: int
    words: tuple[TranscriptionWord, ...] = ()
    confidence: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise TranscriptionContractError(
                "segment.id must be a non-empty string."
            )
        segment_id = self.id.strip()
        if not isinstance(self.text, str):
            raise TranscriptionContractError("segment.text must be a string.")
        start_ms = _require_int(self.start_ms, "segment.start_ms")
        end_ms = _require_int(self.end_ms, "segment.end_ms")
        if end_ms < start_ms:
            raise TranscriptionContractError(
                "segment.end_ms must be greater than or equal to segment.start_ms."
            )

        try:
            words = tuple(self.words)
        except TypeError as error:
            raise TranscriptionContractError(
                "segment.words must be a sequence of TranscriptionWord values."
            ) from error
        if any(not isinstance(word, TranscriptionWord) for word in words):
            raise TranscriptionContractError(
                "segment.words must contain only TranscriptionWord values."
            )
        if any(
            current.start_ms < previous.start_ms
            for previous, current in zip(words, words[1:])
        ):
            raise TranscriptionContractError(
                "segment.words must be ordered by start_ms."
            )

        confidence = _validate_confidence(self.confidence, "segment.confidence")
        object.__setattr__(self, "id", segment_id)
        object.__setattr__(self, "start_ms", start_ms)
        object.__setattr__(self, "end_ms", end_ms)
        object.__setattr__(self, "words", words)
        object.__setattr__(self, "confidence", confidence)

    def with_offset(
        self, offset_ms: int, *, id: str | None = None
    ) -> TranscriptionSegment:
        """Return an offset copy, optionally assigning a new segment ID."""

        offset = _validate_offset(offset_ms)
        new_id = self.id if id is None else id
        return TranscriptionSegment(
            id=new_id,
            text=self.text,
            start_ms=self.start_ms + offset,
            end_ms=self.end_ms + offset,
            words=tuple(word.with_offset(offset) for word in self.words),
            confidence=self.confidence,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "text": self.text,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "words": [word.to_dict() for word in self.words],
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, value: object) -> TranscriptionSegment:
        data = _require_mapping(value, "segment")
        _reject_unknown_fields(
            data,
            {"id", "text", "start_ms", "end_ms", "words", "confidence"},
            "segment",
        )
        for field_name in ("id", "text", "start_ms", "end_ms", "words"):
            if field_name not in data:
                raise TranscriptionContractError(
                    f"segment is missing required field '{field_name}'."
                )
        words_value = data["words"]
        if isinstance(words_value, (str, bytes)) or not isinstance(
            words_value, Sequence
        ):
            raise TranscriptionContractError("segment.words must be an array.")
        return cls(
            id=data["id"],  # type: ignore[arg-type]
            text=data["text"],  # type: ignore[arg-type]
            start_ms=data["start_ms"],  # type: ignore[arg-type]
            end_ms=data["end_ms"],  # type: ignore[arg-type]
            words=tuple(TranscriptionWord.from_dict(word) for word in words_value),
            confidence=data.get("confidence"),  # type: ignore[arg-type]
        )


@dataclass(frozen=True)
class TranscriptionRun:
    """Canonical result for one transcription call."""

    run_id: str
    source_media_id: str
    model_spec: ModelSpec
    language: str | None = None
    preprocessing_settings: Mapping[str, object] = field(default_factory=dict)
    segmentation_settings: Mapping[str, object] = field(default_factory=dict)
    decoding_settings: Mapping[str, object] = field(default_factory=dict)
    segments: tuple[TranscriptionSegment, ...] = ()

    schema_version: ClassVar[int] = TRANSCRIPTION_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for field_name in ("run_id", "source_media_id"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise TranscriptionContractError(
                    f"run.{field_name} must be a non-empty string."
                )
            object.__setattr__(self, field_name, value.strip())
        if not isinstance(self.model_spec, ModelSpec):
            raise TranscriptionContractError("run.model_spec must be a ModelSpec.")
        try:
            segments = tuple(self.segments)
        except TypeError as error:
            raise TranscriptionContractError(
                "run.segments must be a sequence of TranscriptionSegment values."
            ) from error
        if any(not isinstance(segment, TranscriptionSegment) for segment in segments):
            raise TranscriptionContractError(
                "run.segments must contain only TranscriptionSegment values."
            )
        segment_ids = [segment.id for segment in segments]
        if len(segment_ids) != len(set(segment_ids)):
            raise TranscriptionContractError("run segment IDs must be unique.")
        if any(
            current.start_ms < previous.start_ms
            for previous, current in zip(segments, segments[1:])
        ):
            raise TranscriptionContractError(
                "run.segments must be ordered by start_ms."
            )
        if self.language is not None:
            if not isinstance(self.language, str) or not self.language.strip():
                raise TranscriptionContractError(
                    "run.language must be a non-empty string or null."
                )
            object.__setattr__(self, "language", self.language.strip())
        for field_name in (
            "preprocessing_settings",
            "segmentation_settings",
            "decoding_settings",
        ):
            object.__setattr__(
                self,
                field_name,
                _freeze_settings(getattr(self, field_name), field_name),
            )
        object.__setattr__(self, "segments", segments)

    def with_offset(
        self, offset_ms: int, *, start_index: int | None = None
    ) -> TranscriptionRun:
        """Return an offset copy, optionally reindexing segments consecutively."""

        offset = _validate_offset(offset_ms)
        if start_index is not None:
            start_index = _require_int(start_index, "start_index")
        segments = tuple(
            segment.with_offset(
                offset,
                id=None if start_index is None else str(start_index + position),
            )
            for position, segment in enumerate(self.segments)
        )
        return TranscriptionRun(
            run_id=self.run_id,
            source_media_id=self.source_media_id,
            model_spec=self.model_spec,
            language=self.language,
            preprocessing_settings=self.preprocessing_settings,
            segmentation_settings=self.segmentation_settings,
            decoding_settings=self.decoding_settings,
            segments=segments,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "run_id": self.run_id,
            "source_media_id": self.source_media_id,
            "model_spec": self.model_spec.to_dict(),
            "language": self.language,
            "preprocessing_settings": _thaw_json_value(
                self.preprocessing_settings
            ),
            "segmentation_settings": _thaw_json_value(
                self.segmentation_settings
            ),
            "decoding_settings": _thaw_json_value(self.decoding_settings),
            "segments": [segment.to_dict() for segment in self.segments],
        }

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(
            self.to_dict(), ensure_ascii=False, indent=indent, sort_keys=True
        )

    @classmethod
    def from_dict(cls, value: object) -> TranscriptionRun:
        data = _require_mapping(value, "transcription run")
        _reject_unknown_fields(
            data,
            {
                "schema_version",
                "run_id",
                "source_media_id",
                "model_spec",
                "language",
                "preprocessing_settings",
                "segmentation_settings",
                "decoding_settings",
                "segments",
            },
            "transcription run",
        )
        for field_name in (
            "schema_version",
            "run_id",
            "source_media_id",
            "model_spec",
            "language",
            "preprocessing_settings",
            "segmentation_settings",
            "decoding_settings",
            "segments",
        ):
            if field_name not in data:
                raise TranscriptionContractError(
                    f"transcription run is missing required field '{field_name}'."
                )
        schema_version = _require_int(
            data["schema_version"],
            "transcription run.schema_version",
            minimum=1,
        )
        if schema_version != TRANSCRIPTION_SCHEMA_VERSION:
            raise TranscriptionContractError(
                "Unsupported transcription schema version "
                f"{schema_version!r}; expected {TRANSCRIPTION_SCHEMA_VERSION}."
            )
        segments_value = data["segments"]
        if isinstance(segments_value, (str, bytes)) or not isinstance(
            segments_value, Sequence
        ):
            raise TranscriptionContractError(
                "transcription run.segments must be an array."
            )
        return cls(
            run_id=data["run_id"],  # type: ignore[arg-type]
            source_media_id=data["source_media_id"],  # type: ignore[arg-type]
            model_spec=ModelSpec.from_dict(data["model_spec"]),
            language=data["language"],  # type: ignore[arg-type]
            preprocessing_settings=data["preprocessing_settings"],  # type: ignore[arg-type]
            segmentation_settings=data["segmentation_settings"],  # type: ignore[arg-type]
            decoding_settings=data["decoding_settings"],  # type: ignore[arg-type]
            segments=tuple(
                TranscriptionSegment.from_dict(segment)
                for segment in segments_value
            ),
        )

    @classmethod
    def from_json(cls, value: str) -> TranscriptionRun:
        if not isinstance(value, str):
            raise TranscriptionContractError(
                "Serialized transcription run must be a JSON string."
            )
        try:
            data = json.loads(value)
        except json.JSONDecodeError as error:
            raise TranscriptionContractError(
                f"Serialized transcription run is not valid JSON: {error.msg}."
            ) from error
        return cls.from_dict(data)


class Transcriber(ABC):
    """Boundary implemented by speech-to-text providers."""

    @property
    @abstractmethod
    def model_spec(self) -> ModelSpec:
        """Return the configured model selection."""

    @abstractmethod
    def transcribe(
        self, audio_path: str | os.PathLike[str], language: str | None = None
    ) -> TranscriptionRun:
        """Transcribe one audio asset into the canonical contract."""


def runtime_device_is_available(device: str) -> bool:
    """Return whether an explicit device is supported by the local runtime."""

    if device == "cpu":
        return True
    if device not in {"cuda", "mps"}:
        return False
    try:
        import torch
    except (ImportError, OSError):
        return False
    if device == "cuda":
        return bool(torch.cuda.is_available())
    mps = getattr(getattr(torch, "backends", None), "mps", None)
    return bool(mps is not None and mps.is_available())


def _seconds_to_ms(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TranscriptionContractError(
            f"{field_name} must be a non-negative number of seconds."
        )
    seconds = float(value)
    if not math.isfinite(seconds) or seconds < 0:
        raise TranscriptionContractError(
            f"{field_name} must be a finite, non-negative number of seconds."
        )
    # Match datetime.timedelta's legacy microsecond quantization, followed by
    # the SRT formatter's truncation to whole milliseconds.
    return round(seconds * 1_000_000) // 1000


def _provider_word(value: object, *, context: str) -> TranscriptionWord:
    data = _require_mapping(value, context)
    if "text" in data:
        text = data["text"]
    elif "word" in data:
        text = data["word"]
    else:
        raise TranscriptionContractError(
            f"{context} is missing required field 'text' (or provider alias 'word')."
        )
    if not isinstance(text, str):
        raise TranscriptionContractError(f"{context}.text must be a string.")
    for field_name in ("start", "end"):
        if field_name not in data:
            raise TranscriptionContractError(
                f"{context} is missing required field '{field_name}'."
            )
    return TranscriptionWord(
        text=text,
        start_ms=_seconds_to_ms(data["start"], f"{context}.start"),
        end_ms=_seconds_to_ms(data["end"], f"{context}.end"),
        confidence=data.get("confidence"),
    )


def normalize_provider_transcription(
    value: object,
    *,
    model_spec: ModelSpec,
    requested_language: str | None,
    run_id: str = "provider-call",
    source_media_id: str = "provider-audio",
) -> TranscriptionRun:
    """Normalize one whisper-timestamped-like result without leaking its dict."""

    data = _require_mapping(value, "Whisper transcription result")
    if "segments" not in data:
        raise TranscriptionContractError(
            "Whisper transcription result is missing required field 'segments'."
        )
    segments_value = data["segments"]
    if isinstance(segments_value, (str, bytes)) or not isinstance(
        segments_value, Sequence
    ):
        raise TranscriptionContractError(
            "Whisper transcription result.segments must be an array."
        )

    segments: list[TranscriptionSegment] = []
    for position, segment_value in enumerate(segments_value):
        context = f"Whisper segment {position}"
        segment_data = _require_mapping(segment_value, context)
        for field_name in ("start", "end", "text"):
            if field_name not in segment_data:
                raise TranscriptionContractError(
                    f"{context} is missing required field '{field_name}'."
                )
        if not isinstance(segment_data["text"], str):
            raise TranscriptionContractError(f"{context}.text must be a string.")

        provider_id = segment_data.get("id", position)
        if isinstance(provider_id, bool) or not isinstance(provider_id, (str, int)):
            raise TranscriptionContractError(
                f"{context}.id must be a string or integer."
            )
        segment_id = str(provider_id)
        words_value = segment_data.get("words", ())
        if words_value is None:
            words_value = ()
        if isinstance(words_value, (str, bytes)) or not isinstance(
            words_value, Sequence
        ):
            raise TranscriptionContractError(f"{context}.words must be an array.")
        words = tuple(
            _provider_word(word, context=f"{context} word {word_position}")
            for word_position, word in enumerate(words_value)
        )
        segments.append(
            TranscriptionSegment(
                id=segment_id,
                text=segment_data["text"],
                start_ms=_seconds_to_ms(
                    segment_data["start"], f"{context}.start"
                ),
                end_ms=_seconds_to_ms(segment_data["end"], f"{context}.end"),
                words=words,
                confidence=segment_data.get("confidence"),
            )
        )

    language = data.get("language", requested_language)
    return TranscriptionRun(
        run_id=run_id,
        source_media_id=source_media_id,
        model_spec=model_spec,
        segments=tuple(segments),
        language=language,  # type: ignore[arg-type]
        preprocessing_settings={},
        segmentation_settings={},
        decoding_settings={},
    )


class WhisperTimestampedTranscriber(Transcriber):
    """Adapter for a ``whisper_timestamped``-compatible provider module."""

    def __init__(
        self,
        provider: object,
        model_spec: ModelSpec | None = None,
        *,
        device_availability: Callable[[str], bool] | None = None,
    ) -> None:
        self._provider = provider
        self._model_spec = model_spec or ModelSpec()
        self._device_availability = (
            device_availability or runtime_device_is_available
        )
        self._model: object | None = None
        self._model_lock = Lock()

        for operation in ("available_models", "load_model", "load_audio", "transcribe"):
            if not callable(getattr(provider, operation, None)):
                raise TranscriptionConfigurationError(
                    "Whisper provider is missing required callable "
                    f"'{operation}'."
                )

        try:
            available_value = provider.available_models()  # type: ignore[attr-defined]
        except Exception as error:
            raise TranscriptionConfigurationError(
                f"Could not query built-in Whisper models: {error}"
            ) from error
        if isinstance(available_value, (str, bytes)):
            raise TranscriptionConfigurationError(
                "Whisper provider available_models() must return a collection of names."
            )
        try:
            available_models = tuple(sorted(set(available_value)))
        except (TypeError, ValueError) as error:
            raise TranscriptionConfigurationError(
                "Whisper provider returned invalid built-in model names."
            ) from error
        if not available_models or any(
            not isinstance(name, str) or not name for name in available_models
        ):
            raise TranscriptionConfigurationError(
                "Whisper provider returned no valid built-in model names."
            )
        self._available_models = available_models

        if self._model_spec.name not in self._available_models:
            available = ", ".join(self._available_models)
            raise TranscriptionConfigurationError(
                f"Unsupported built-in Whisper model '{self._model_spec.name}'. "
                f"Available models are: {available}."
            )

        if self._model_spec.device != DEFAULT_DEVICE:
            try:
                device_available = bool(
                    self._device_availability(self._model_spec.device)
                )
            except Exception as error:
                raise TranscriptionConfigurationError(
                    f"Could not check Whisper device '{self._model_spec.device}': {error}"
                ) from error
            if not device_available:
                raise TranscriptionConfigurationError(
                    f"Whisper device '{self._model_spec.device}' is unavailable in "
                    "this runtime. Choose an available device or 'auto'."
                )

    @property
    def model_spec(self) -> ModelSpec:
        return self._model_spec

    @property
    def available_models(self) -> tuple[str, ...]:
        return self._available_models

    def _get_model(self) -> object:
        if self._model is not None:
            return self._model
        with self._model_lock:
            if self._model is not None:
                return self._model
            load_kwargs: dict[str, str] = {}
            if self._model_spec.device != DEFAULT_DEVICE:
                load_kwargs["device"] = self._model_spec.device
            try:
                model = self._provider.load_model(  # type: ignore[attr-defined]
                    self._model_spec.name, **load_kwargs
                )
            except Exception as error:
                device_detail = (
                    "provider-selected device"
                    if self._model_spec.device == DEFAULT_DEVICE
                    else f"device '{self._model_spec.device}'"
                )
                raise TranscriptionError(
                    f"Could not load built-in Whisper model '{self._model_spec.name}' "
                    f"on {device_detail}: {error}"
                ) from error
            if model is None:
                raise TranscriptionError(
                    f"Whisper provider returned no model for '{self._model_spec.name}'."
                )
            self._model = model
            return model

    def transcribe(
        self, audio_path: str | os.PathLike[str], language: str | None = None
    ) -> TranscriptionRun:
        if language is not None and (
            not isinstance(language, str) or not language.strip()
        ):
            raise TranscriptionConfigurationError(
                "Transcription language must be a non-empty string or null for automatic detection."
            )
        try:
            normalized_path = os.fspath(audio_path)
        except TypeError as error:
            raise TranscriptionConfigurationError(
                "Transcription audio path must be a string or path-like value."
            ) from error
        if not isinstance(normalized_path, str) or not normalized_path:
            raise TranscriptionConfigurationError(
                "Transcription audio path must resolve to a non-empty string."
            )
        if language is not None:
            language = language.strip()
        validate_model_language_compatibility(self._model_spec, language)

        model = self._get_model()
        try:
            audio = self._provider.load_audio(normalized_path)  # type: ignore[attr-defined]
        except Exception as error:
            raise TranscriptionError(
                f"Could not load audio '{normalized_path}' for transcription: {error}"
            ) from error
        try:
            provider_result = self._provider.transcribe(  # type: ignore[attr-defined]
                model, audio, language=language
            )
        except Exception as error:
            raise TranscriptionError(
                f"Could not transcribe audio '{normalized_path}' with built-in "
                f"Whisper model '{self._model_spec.name}': {error}"
            ) from error
        try:
            return normalize_provider_transcription(
                provider_result,
                model_spec=self._model_spec,
                requested_language=language,
                run_id="provider-call",
                source_media_id=normalized_path,
            )
        except TranscriptionContractError as error:
            raise TranscriptionError(
                f"Whisper returned invalid transcription data for "
                f"'{normalized_path}': {error}"
            ) from error
