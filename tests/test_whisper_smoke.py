"""Opt-in smoke coverage for the real, cached Whisper runtime.

The ordinary test suite installs lightweight provider stubs in ``conftest.py``.
This test therefore launches an isolated Python process only when explicitly
enabled.  The child imports the installed provider packages before adding the
repository to ``sys.path``, and network access is replaced with a hard failure.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SMOKE_ENVIRONMENT_VARIABLE = "SUBTITLES_RUN_WHISPER_SMOKE"
RESULT_PREFIX = "WHISPER_SMOKE_RESULT:"
SKIP_PREFIX = "WHISPER_SMOKE_SKIP:"


REAL_WHISPER_SMOKE_SCRIPT = textwrap.dedent(
    r"""
    import hashlib
    from importlib.metadata import version
    import json
    import os
    from pathlib import Path
    import sys
    import urllib.request
    from urllib.parse import urlparse
    import wave

    repository_root = Path(sys.argv[1]).resolve()
    temporary_directory = Path(sys.argv[2]).resolve()

    # This subprocess runs with ``-I``.  Import providers from site-packages
    # before making the application package importable, so pytest's in-process
    # stubs can neither leak in nor mask the real runtime.
    import whisper
    import whisper_timestamped

    for provider_module in (whisper, whisper_timestamped):
        provider_path = Path(provider_module.__file__).resolve()
        try:
            provider_path.relative_to(repository_root)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"Expected installed provider, but imported {provider_module.__name__} "
                f"from repository path {provider_path}."
            )

    assert version("openai-whisper") == "20250625"
    assert version("whisper-timestamped") == "1.15.9"

    model_url = whisper._MODELS["tiny"]
    expected_sha256 = model_url.rstrip("/").split("/")[-2]
    assert len(expected_sha256) == 64
    int(expected_sha256, 16)

    default_cache_root = Path.home() / ".cache"
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", default_cache_root)) / "whisper"
    checkpoint_path = cache_root / Path(urlparse(model_url).path).name
    if not checkpoint_path.is_file():
        print(
            "WHISPER_SMOKE_SKIP:valid cached tiny checkpoint is required at "
            f"{checkpoint_path}; this smoke test never downloads models."
        )
        raise SystemExit(77)

    digest = hashlib.sha256()
    with checkpoint_path.open("rb") as checkpoint_file:
        for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
            digest.update(chunk)
    actual_sha256 = digest.hexdigest()
    if actual_sha256 != expected_sha256:
        print(
            "WHISPER_SMOKE_SKIP:cached tiny checkpoint failed its provider-derived "
            f"SHA-256 check at {checkpoint_path}; expected {expected_sha256}, "
            f"found {actual_sha256}. The smoke test will not download a replacement."
        )
        raise SystemExit(77)

    def reject_network(*_args, **_kwargs):
        raise AssertionError("Whisper smoke test attempted a forbidden model download.")

    urllib.request.urlopen = reject_network

    sys.path.insert(0, str(repository_root / "modules"))
    from transcription import (
        ModelSpec,
        TranscriptionRun,
        WhisperTimestampedTranscriber,
    )

    wav_path = temporary_directory / "one-second-silence.wav"
    with wave.open(str(wav_path), "wb") as silence_file:
        silence_file.setnchannels(1)
        silence_file.setsampwidth(2)
        silence_file.setframerate(16_000)
        silence_file.writeframes(b"\x00\x00" * 16_000)

    transcriber = WhisperTimestampedTranscriber(
        whisper_timestamped,
        ModelSpec(name="tiny", device="cpu"),
    )
    run = transcriber.transcribe(wav_path, language="en")

    assert isinstance(run, TranscriptionRun)
    assert run.run_id == "provider-call"
    assert run.source_media_id == str(wav_path)
    assert run.model_spec == ModelSpec(name="tiny", device="cpu")
    assert run.language == "en"
    assert dict(run.preprocessing_settings) == {}
    assert dict(run.segmentation_settings) == {}
    assert dict(run.decoding_settings) == {}
    assert TranscriptionRun.from_json(run.to_json()) == run
    assert all(segment.start_ms <= segment.end_ms for segment in run.segments)
    assert all(
        word.start_ms <= word.end_ms
        for segment in run.segments
        for word in segment.words
    )

    print(
        "WHISPER_SMOKE_RESULT:"
        + json.dumps(
            {
                "checkpoint": str(checkpoint_path),
                "checkpoint_sha256": actual_sha256,
                "language": run.language,
                "model_spec": run.model_spec.to_dict(),
                "run_id": run.run_id,
                "schema_version": run.schema_version,
                "segment_count": len(run.segments),
                "source_media_id": run.source_media_id,
            },
            sort_keys=True,
        )
    )
    """
)


@pytest.mark.whisper_smoke
def test_cached_tiny_cpu_model_produces_canonical_transcription(tmp_path):
    if os.environ.get(SMOKE_ENVIRONMENT_VARIABLE) != "1":
        pytest.skip(
            f"set {SMOKE_ENVIRONMENT_VARIABLE}=1 to run the cached tiny CPU smoke test"
        )

    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            REAL_WHISPER_SMOKE_SCRIPT,
            str(PROJECT_ROOT),
            str(tmp_path),
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )

    output_lines = completed.stdout.splitlines()
    skip_message = next(
        (line.removeprefix(SKIP_PREFIX) for line in output_lines if line.startswith(SKIP_PREFIX)),
        None,
    )
    if completed.returncode == 77 and skip_message:
        pytest.skip(skip_message)

    assert completed.returncode == 0, (
        "real Whisper smoke subprocess failed\n"
        f"stdout:\n{completed.stdout}\n"
        f"stderr:\n{completed.stderr}"
    )
    result_line = next(
        (line for line in reversed(output_lines) if line.startswith(RESULT_PREFIX)),
        None,
    )
    assert result_line is not None, completed.stdout
    result = json.loads(result_line.removeprefix(RESULT_PREFIX))
    assert result["model_spec"] == {"device": "cpu", "name": "tiny"}
    assert result["run_id"] == "provider-call"
    assert result["source_media_id"].endswith("one-second-silence.wav")
    assert result["language"] == "en"
    assert result["schema_version"] == 1
    assert len(result["checkpoint_sha256"]) == 64
    assert isinstance(result["segment_count"], int)
