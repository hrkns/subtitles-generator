"""Non-Qt transcription readiness checks and their child-process protocol."""

from __future__ import annotations

from collections.abc import Mapping
import importlib
import json
import os
from pathlib import Path
import sys

from transcription import (
    ModelSpec,
    WhisperTimestampedTranscriber,
    resolve_whisper_language,
    validate_model_language_compatibility,
)
from transcription_profiles import (
    TranscriptionProfile,
    resolve_transcription_profile,
)


READINESS_RESULT_PREFIX = "SUBTITLES_TRANSCRIPTION_READINESS="


def inspect_model_cache(provider: object, model_name: str) -> bool | None:
    """Inspect provider metadata and the local cache without fetching assets."""

    model_urls = getattr(provider, "_MODELS", None)
    if not isinstance(model_urls, Mapping):
        return None
    model_url = model_urls.get(model_name)
    if not isinstance(model_url, str) or not model_url:
        return None
    model_filename = model_url.rsplit("/", 1)[-1]
    if not model_filename:
        return None
    cache_home = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return (cache_home / "whisper" / model_filename).is_file()


def validate_transcription_runtime_locally(
    profile: TranscriptionProfile | Mapping[str, object],
    *,
    provider: object | None = None,
) -> str:
    """Validate settings without model loading, media reads, or network access."""

    resolved_profile = resolve_transcription_profile(profile)
    if provider is None:
        provider = importlib.import_module("whisper_timestamped")
    resolved_language = resolve_whisper_language(
        provider,
        resolved_profile.language,
    )
    model_spec = ModelSpec(
        name=resolved_profile.model,
        device=resolved_profile.device,
    )
    validate_model_language_compatibility(model_spec, resolved_language)

    # Construction queries provider metadata and checks an explicit device.
    # The adapter remains lazy: only transcribe() can load model weights.
    WhisperTimestampedTranscriber(provider, model_spec)
    cached = inspect_model_cache(provider, model_spec.name)
    if cached is True:
        return "The selected model file is present in the local Whisper cache."
    if cached is False:
        return (
            "The selected model is not present in the default local Whisper cache; "
            "starting generation may download it."
        )
    return (
        "Local cache status is unavailable from this provider; starting generation "
        "may download uncached assets."
    )


def _emit_result(ready: bool, message: str) -> None:
    result = {"ready": ready, "message": message}
    print(
        READINESS_RESULT_PREFIX + json.dumps(result, ensure_ascii=True),
        flush=True,
    )


def main() -> int:
    """Read one profile from stdin and emit one machine-readable probe result."""

    try:
        profile = TranscriptionProfile.from_json(sys.stdin.read())
        message = validate_transcription_runtime_locally(profile)
    except Exception as error:
        message = str(error) or type(error).__name__
        _emit_result(False, message)
        return 1

    _emit_result(True, message)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
