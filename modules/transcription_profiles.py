"""Versioned, application-owned transcription profile settings.

Profiles deliberately validate only their persisted structure.  Whether a
model, device, or language is supported is a runtime concern and is checked by
the transcription provider before media preprocessing begins.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import json
import math
import re
from types import MappingProxyType
from typing import Any


TRANSCRIPTION_PROFILE_VERSION = 1
COMPATIBILITY_MODEL = "tiny"
COMPATIBILITY_DEVICE = "auto"
COMPATIBILITY_LANGUAGE = "en"
SENSITIVE_OPTION_KEY_NAMES = frozenset(
    {
        "api_key",
        "apikey",
        "access_token",
        "authorization",
        "auth_token",
        "bearer_token",
        "client_secret",
        "credential",
        "credentials",
        "password",
        "private_key",
        "refresh_token",
        "secret",
        "token",
    }
)
SENSITIVE_OPTION_KEY_SUFFIXES = (
    "_api_key",
    "_access_token",
    "_auth_token",
    "_bearer_token",
    "_client_secret",
    "_credential",
    "_credentials",
    "_password",
    "_private_key",
    "_refresh_token",
    "_secret",
    "_token",
)


class TranscriptionProfileError(ValueError):
    """Raised when persisted transcription-profile data is invalid."""


class UnsupportedTranscriptionProfileVersion(TranscriptionProfileError):
    """Raised when a profile cannot be safely interpreted by this version."""


def _normalized_option_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", key.lower()).strip("_")


def _reject_sensitive_option_key(key: str, context: str) -> None:
    normalized_key = _normalized_option_key(key)
    compact_key = normalized_key.replace("_", "")
    sensitive_compact_names = {
        name.replace("_", "") for name in SENSITIVE_OPTION_KEY_NAMES
    }
    sensitive_compact_suffixes = tuple(
        suffix.replace("_", "") for suffix in SENSITIVE_OPTION_KEY_SUFFIXES
    )
    if (
        normalized_key in SENSITIVE_OPTION_KEY_NAMES
        or normalized_key.endswith(SENSITIVE_OPTION_KEY_SUFFIXES)
        or compact_key in sensitive_compact_names
        or compact_key.endswith(sensitive_compact_suffixes)
    ):
        raise TranscriptionProfileError(
            f"{context} contains credential-like key '{key}'. Credentials must "
            "not be stored in profiles or passed through ordinary CLI arguments."
        )


def _freeze_json_value(value: object, context: str) -> object:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise TranscriptionProfileError(
                f"{context} must not contain non-finite numbers."
            )
        return value
    if isinstance(value, Mapping):
        frozen: dict[str, object] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TranscriptionProfileError(
                    f"{context} object keys must be strings."
                )
            _reject_sensitive_option_key(key, context)
            frozen[key] = _freeze_json_value(item, f"{context}.{key}")
        return MappingProxyType(frozen)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(
            _freeze_json_value(item, f"{context}[{index}]")
            for index, item in enumerate(value)
        )
    raise TranscriptionProfileError(
        f"{context} contains a value that cannot be serialized as JSON."
    )


def _thaw_json_value(value: object) -> object:
    if isinstance(value, Mapping):
        return {key: _thaw_json_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json_value(item) for item in value]
    return value


def _require_profile_string(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TranscriptionProfileError(
            f"Transcription profile {field_name} must be a non-empty string."
        )
    # Preserve the configured value exactly.  Dynamic validators are
    # responsible for normalization and provider/runtime availability checks.
    return value


@dataclass(frozen=True)
class TranscriptionProfile:
    """Immutable settings shared by CLI and GUI transcription runs."""

    profile_version: int = TRANSCRIPTION_PROFILE_VERSION
    model: str = COMPATIBILITY_MODEL
    device: str = COMPATIBILITY_DEVICE
    language: str = COMPATIBILITY_LANGUAGE
    option_groups: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            isinstance(self.profile_version, bool)
            or not isinstance(self.profile_version, int)
            or self.profile_version != TRANSCRIPTION_PROFILE_VERSION
        ):
            raise UnsupportedTranscriptionProfileVersion(
                "Unsupported transcription profile version "
                f"'{self.profile_version}'. This application supports version "
                f"{TRANSCRIPTION_PROFILE_VERSION}."
            )

        model = _require_profile_string(self.model, "model")
        device = _require_profile_string(self.device, "device")
        language = _require_profile_string(self.language, "language")
        if not isinstance(self.option_groups, Mapping):
            raise TranscriptionProfileError(
                "Transcription profile option_groups must be an object."
            )
        option_groups = _freeze_json_value(
            self.option_groups, "Transcription profile option_groups"
        )

        object.__setattr__(self, "model", model)
        object.__setattr__(self, "device", device)
        object.__setattr__(self, "language", language)
        object.__setattr__(self, "option_groups", option_groups)

    def to_dict(self) -> dict[str, object]:
        return {
            "profile_version": self.profile_version,
            "model": self.model,
            "device": self.device,
            "language": self.language,
            "option_groups": _thaw_json_value(self.option_groups),
        }

    @classmethod
    def from_dict(cls, value: object) -> TranscriptionProfile:
        if not isinstance(value, Mapping):
            raise TranscriptionProfileError(
                "Transcription profile must be an object."
            )

        expected_fields = {
            "profile_version",
            "model",
            "device",
            "language",
            "option_groups",
        }
        unknown_fields = sorted(set(value) - expected_fields)
        if unknown_fields:
            raise TranscriptionProfileError(
                "Transcription profile contains unknown field(s): "
                f"{', '.join(unknown_fields)}."
            )

        missing_fields = sorted(expected_fields - set(value))
        if missing_fields:
            raise TranscriptionProfileError(
                "Transcription profile is missing required field(s): "
                f"{', '.join(missing_fields)}."
            )

        return cls(
            profile_version=value["profile_version"],  # type: ignore[arg-type]
            model=value["model"],  # type: ignore[arg-type]
            device=value["device"],  # type: ignore[arg-type]
            language=value["language"],  # type: ignore[arg-type]
            option_groups=value["option_groups"],  # type: ignore[arg-type]
        )

    def to_json(self, *, indent: int | None = None) -> str:
        return json.dumps(
            self.to_dict(), ensure_ascii=True, indent=indent, sort_keys=True
        )

    @classmethod
    def from_json(cls, value: str) -> TranscriptionProfile:
        if not isinstance(value, str):
            raise TranscriptionProfileError(
                "Serialized transcription profile must be a JSON string."
            )
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as error:
            raise TranscriptionProfileError(
                f"Could not parse transcription profile JSON: {error.msg}."
            ) from error
        return cls.from_dict(parsed)


def compatibility_transcription_profile() -> TranscriptionProfile:
    """Return the profile matching generation behavior before ACC-03."""

    return TranscriptionProfile()


def resolve_transcription_profile(
    saved_profile: TranscriptionProfile | Mapping[str, Any] | None = None,
    *,
    model: object | None = None,
    device: object | None = None,
    language: object | None = None,
) -> TranscriptionProfile:
    """Resolve explicit one-run values over a saved or compatibility profile."""

    if saved_profile is None:
        base_profile = compatibility_transcription_profile()
    elif isinstance(saved_profile, TranscriptionProfile):
        base_profile = saved_profile
    else:
        base_profile = TranscriptionProfile.from_dict(saved_profile)

    return TranscriptionProfile(
        profile_version=base_profile.profile_version,
        model=base_profile.model if model is None else model,  # type: ignore[arg-type]
        device=base_profile.device if device is None else device,  # type: ignore[arg-type]
        language=base_profile.language if language is None else language,  # type: ignore[arg-type]
        option_groups=base_profile.option_groups,
    )
