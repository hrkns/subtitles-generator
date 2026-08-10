import json

import pytest

from transcription_profiles import (
    TRANSCRIPTION_PROFILE_VERSION,
    TranscriptionProfile,
    TranscriptionProfileError,
    UnsupportedTranscriptionProfileVersion,
    compatibility_transcription_profile,
    resolve_transcription_profile,
)


def test_compatibility_profile_preserves_pre_acc03_behavior():
    profile = compatibility_transcription_profile()

    assert profile == TranscriptionProfile()
    assert profile.to_dict() == {
        "profile_version": TRANSCRIPTION_PROFILE_VERSION,
        "model": "tiny",
        "device": "auto",
        "language": "en",
        "option_groups": {},
    }


def test_profile_roundtrip_is_json_safe_and_deeply_immutable():
    source_option_groups = {
        "decoding": {
            "temperatures": [0, 0.2],
            "condition_on_previous_text": True,
        },
        "future": {"nullable": None},
    }
    profile = TranscriptionProfile(
        model="future-model",
        device="future-device",
        language="zz",
        option_groups=source_option_groups,
    )
    source_option_groups["decoding"]["temperatures"].append(1.0)

    assert profile.to_dict()["option_groups"] == {
        "decoding": {
            "temperatures": [0, 0.2],
            "condition_on_previous_text": True,
        },
        "future": {"nullable": None},
    }
    with pytest.raises(TypeError):
        profile.option_groups["another"] = {}  # type: ignore[index]
    with pytest.raises(TypeError):
        profile.option_groups["decoding"]["new"] = True  # type: ignore[index]
    with pytest.raises(AttributeError):
        profile.option_groups["decoding"]["temperatures"].append(1)  # type: ignore[union-attr]

    serialized = profile.to_json(indent=2)
    assert json.loads(serialized) == profile.to_dict()
    assert TranscriptionProfile.from_json(serialized) == profile
    assert TranscriptionProfile.from_dict(profile.to_dict()) == profile


@pytest.mark.parametrize(
    "option_groups, expected_message",
    [
        ({"bad": float("nan")}, "non-finite"),
        ({"bad": float("inf")}, "non-finite"),
        ({"bad": {1, 2}}, "serialized as JSON"),
        ({1: "bad"}, "keys must be strings"),
        (["not", "an", "object"], "must be an object"),
    ],
)
def test_profile_rejects_non_json_safe_option_groups(option_groups, expected_message):
    with pytest.raises(TranscriptionProfileError, match=expected_message):
        TranscriptionProfile(option_groups=option_groups)


@pytest.mark.parametrize(
    "option_groups",
    [
        {"provider": {"api_key": "do-not-store"}},
        {"provider": {"accessToken": "do-not-store"}},
        {"provider": {"API_KEY": "do-not-store"}},
        {"provider": {"CLIENT_SECRET": "do-not-store"}},
        {"provider": {"service-password": "do-not-store"}},
        {"provider": [{"client_secret": "do-not-store"}]},
    ],
)
def test_profile_rejects_nested_credential_like_option_keys(option_groups):
    with pytest.raises(TranscriptionProfileError, match="credential-like key"):
        TranscriptionProfile(option_groups=option_groups)


@pytest.mark.parametrize("field_name", ["model", "device", "language"])
@pytest.mark.parametrize("value", [None, 1, "", "   "])
def test_profile_requires_non_empty_string_settings(field_name, value):
    kwargs = {field_name: value}

    with pytest.raises(TranscriptionProfileError, match=field_name):
        TranscriptionProfile(**kwargs)


@pytest.mark.parametrize("version", [0, 2, -1, True, "1", None])
def test_profile_rejects_every_non_current_version(version):
    with pytest.raises(
        UnsupportedTranscriptionProfileVersion,
        match="Unsupported transcription profile version",
    ):
        TranscriptionProfile(profile_version=version)


def test_profile_from_dict_is_strict_about_declared_fields():
    valid = compatibility_transcription_profile().to_dict()

    missing = valid.copy()
    missing.pop("language")
    with pytest.raises(TranscriptionProfileError, match="missing required.*language"):
        TranscriptionProfile.from_dict(missing)

    unknown = {**valid, "backend": "not-until-acc05"}
    with pytest.raises(TranscriptionProfileError, match="unknown field.*backend"):
        TranscriptionProfile.from_dict(unknown)

    with pytest.raises(TranscriptionProfileError, match="must be an object"):
        TranscriptionProfile.from_dict([])


def test_profile_json_errors_are_actionable():
    with pytest.raises(TranscriptionProfileError, match="Could not parse.*JSON"):
        TranscriptionProfile.from_json("{broken")

    with pytest.raises(TranscriptionProfileError, match="must be a JSON string"):
        TranscriptionProfile.from_json(None)  # type: ignore[arg-type]


def test_unsupported_but_structurally_valid_values_are_preserved_for_readiness():
    profile = TranscriptionProfile(
        model="provider-model-added-later",
        device="tpu",
        language="klingon",
    )

    assert profile.to_dict() == {
        "profile_version": 1,
        "model": "provider-model-added-later",
        "device": "tpu",
        "language": "klingon",
        "option_groups": {},
    }


def test_resolver_uses_compatibility_profile_when_no_values_are_provided():
    assert resolve_transcription_profile() == compatibility_transcription_profile()


def test_resolver_accepts_saved_mapping_and_applies_each_explicit_override():
    saved = TranscriptionProfile(
        model="small",
        device="cpu",
        language="es",
        option_groups={"decoding": {"prompt": "Aloy"}},
    ).to_dict()

    assert resolve_transcription_profile(saved_profile=saved).to_dict() == saved
    assert resolve_transcription_profile(
        saved_profile=saved,
        model="base",
    ).to_dict() == {
        **saved,
        "model": "base",
    }
    assert resolve_transcription_profile(
        saved_profile=saved,
        device="auto",
    ).to_dict() == {
        **saved,
        "device": "auto",
    }
    assert resolve_transcription_profile(
        saved_profile=saved,
        language="auto",
    ).to_dict() == {
        **saved,
        "language": "auto",
    }


def test_resolver_combines_all_one_run_overrides_without_changing_saved_profile():
    saved = TranscriptionProfile(
        model="small",
        device="cpu",
        language="es",
        option_groups={"future": {"enabled": True}},
    )

    resolved = resolve_transcription_profile(
        saved_profile=saved,
        model="tiny.en",
        device="cuda",
        language="en",
    )

    assert resolved.to_dict() == {
        "profile_version": 1,
        "model": "tiny.en",
        "device": "cuda",
        "language": "en",
        "option_groups": {"future": {"enabled": True}},
    }
    assert saved.model == "small"
    assert saved.device == "cpu"
    assert saved.language == "es"


def test_resolver_rejects_invalid_saved_or_explicit_structure():
    with pytest.raises(TranscriptionProfileError, match="missing required"):
        resolve_transcription_profile(saved_profile={"profile_version": 1})

    with pytest.raises(TranscriptionProfileError, match="model"):
        resolve_transcription_profile(model="")
