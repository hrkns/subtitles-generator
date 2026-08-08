import json

import pytest

import app_config as app_config_module
from transcription_profiles import (
    TranscriptionProfile,
    TranscriptionProfileError,
    UnsupportedTranscriptionProfileVersion,
    compatibility_transcription_profile,
)


def _load(config_path, legacy_path=None):
    return app_config_module.load_app_config(
        config_path=str(config_path),
        legacy_cleaning_settings_path=(
            None if legacy_path is None else str(legacy_path)
        ),
    )


def _current_config(**updates):
    config = json.loads(json.dumps(app_config_module.APP_CONFIG_DEFAULTS))
    config.update(updates)
    return config


def test_load_app_config_returns_versioned_defaults_when_file_is_missing(tmp_path):
    config = _load(tmp_path / "missing.json")

    assert config == app_config_module.APP_CONFIG_DEFAULTS
    assert config["schema_version"] == app_config_module.APP_CONFIG_SCHEMA_VERSION == 1
    assert config["preferred_transcription_profile"] == (
        compatibility_transcription_profile().to_dict()
    )
    assert config is not app_config_module.APP_CONFIG_DEFAULTS
    assert (
        config["preferred_transcription_profile"]
        is not app_config_module.APP_CONFIG_DEFAULTS[
            "preferred_transcription_profile"
        ]
    )


def test_load_app_config_migrates_unversioned_config_in_memory_and_retains_declared_settings(
    tmp_path,
):
    config_path = tmp_path / "app-config.json"
    original = {
        "last_input_path": "/tmp/input",
        "last_output_path": "/tmp/output",
        "preferred_cleaning_mode": "basic",
        "auto_apply_cleaning_mode": True,
        "basic_strategy_settings": {"high_pass_cutoff_hz": 200},
        "speechbrain_strategy_settings": {
            "validate_runtime_before_launch": False
        },
    }
    config_path.write_text(json.dumps(original), encoding="utf-8")

    config = _load(config_path)

    assert config["schema_version"] == 1
    assert config["last_input_path"] == "/tmp/input"
    assert config["last_output_path"] == "/tmp/output"
    assert config["preferred_cleaning_mode"] == "basic"
    assert config["auto_apply_cleaning_mode"] is True
    assert config["basic_strategy_settings"] == {
        "high_pass_cutoff_hz": 200,
        "low_pass_cutoff_hz": 7600,
        "apply_dynamic_range_compression": True,
        "apply_normalization": True,
    }
    assert config["speechbrain_strategy_settings"] == {
        "model_source": "speechbrain/metricgan-plus-voicebank",
        "validate_runtime_before_launch": False,
    }
    assert config["preferred_transcription_profile"] == (
        compatibility_transcription_profile().to_dict()
    )
    # Loading performs a safe in-memory migration; the next save/update writes
    # the current version rather than introducing a read-time side effect.
    assert json.loads(config_path.read_text(encoding="utf-8")) == original


def test_load_app_config_migrates_explicit_version_zero_to_compatibility_profile(
    tmp_path,
):
    config_path = tmp_path / "app-config.json"
    config_path.write_text(
        json.dumps(
            {
                "schema_version": 0,
                "last_input_path": "/legacy",
            }
        ),
        encoding="utf-8",
    )

    config = _load(config_path)

    assert config["schema_version"] == 1
    assert config["last_input_path"] == "/legacy"
    assert config["preferred_transcription_profile"] == (
        compatibility_transcription_profile().to_dict()
    )


def test_current_config_without_profile_receives_compatibility_default(tmp_path):
    config_path = tmp_path / "app-config.json"
    config_path.write_text(
        json.dumps({"schema_version": 1, "last_input_path": "/tmp/input"}),
        encoding="utf-8",
    )

    config = _load(config_path)

    assert config["preferred_transcription_profile"] == (
        compatibility_transcription_profile().to_dict()
    )


def test_load_app_config_migrates_legacy_cleaning_settings(tmp_path):
    legacy_path = tmp_path / "legacy-cleaning.json"
    legacy_path.write_text(
        json.dumps(
            {
                "default_cleaning_mode": "basic",
                "preselect_saved_cleaning_mode": True,
                "basic_strategy_settings": {"high_pass_cutoff_hz": 180},
            }
        ),
        encoding="utf-8",
    )

    config = _load(tmp_path / "missing.json", legacy_path)

    assert config["schema_version"] == 1
    assert config["preferred_cleaning_mode"] == "basic"
    assert config["auto_apply_cleaning_mode"] is True
    assert config["basic_strategy_settings"]["high_pass_cutoff_hz"] == 180
    assert config["preferred_transcription_profile"] == (
        compatibility_transcription_profile().to_dict()
    )


def test_profile_option_groups_and_unsupported_strings_survive_save_load_and_update(
    tmp_path,
):
    config_path = tmp_path / "app-config.json"
    profile = TranscriptionProfile(
        model="provider-model-added-later",
        device="tpu",
        language="klingon",
        option_groups={
            "decoding": {"prompt": "Aloy", "temperatures": [0, 0.2]},
            "future": {"enabled": True},
        },
    ).to_dict()

    saved = app_config_module.save_app_config(
        _current_config(preferred_transcription_profile=profile),
        config_path=str(config_path),
    )
    loaded = _load(config_path)
    updated = app_config_module.update_app_config(
        {"last_output_path": "/tmp/output"},
        config_path=str(config_path),
        legacy_cleaning_settings_path=None,
    )

    assert saved["preferred_transcription_profile"] == profile
    assert loaded["preferred_transcription_profile"] == profile
    assert updated["preferred_transcription_profile"] == profile
    assert json.loads(config_path.read_text(encoding="utf-8"))[
        "preferred_transcription_profile"
    ] == profile


def test_update_replaces_the_versioned_profile_atomically_and_can_clear_option_groups(
    tmp_path,
):
    config_path = tmp_path / "app-config.json"
    existing_profile = TranscriptionProfile(
        model="small",
        device="cpu",
        language="es",
        option_groups={
            "decoding": {"prompt": "Aloy"},
            "future": {"enabled": True},
        },
    ).to_dict()
    replacement_profile = compatibility_transcription_profile().to_dict()
    app_config_module.save_app_config(
        _current_config(preferred_transcription_profile=existing_profile),
        config_path=str(config_path),
    )

    updated = app_config_module.update_app_config(
        {"preferred_transcription_profile": replacement_profile},
        config_path=str(config_path),
        legacy_cleaning_settings_path=None,
    )

    assert updated["preferred_transcription_profile"] == replacement_profile
    assert _load(config_path)["preferred_transcription_profile"] == replacement_profile
    assert json.loads(config_path.read_text(encoding="utf-8"))[
        "preferred_transcription_profile"
    ] == replacement_profile


def test_update_app_config_preserves_existing_nested_values(tmp_path):
    config_path = tmp_path / "app-config.json"
    app_config_module.save_app_config(
        {
            "preferred_cleaning_mode": "basic",
            "basic_strategy_settings": {"high_pass_cutoff_hz": 180},
        },
        config_path=str(config_path),
    )

    updated_config = app_config_module.update_app_config(
        {
            "last_output_path": "/tmp/output",
            "speechbrain_strategy_settings": {
                "validate_runtime_before_launch": False,
            },
        },
        config_path=str(config_path),
        legacy_cleaning_settings_path=None,
    )

    assert updated_config["schema_version"] == 1
    assert updated_config["preferred_cleaning_mode"] == "basic"
    assert updated_config["last_output_path"] == "/tmp/output"
    assert updated_config["basic_strategy_settings"]["high_pass_cutoff_hz"] == 180
    assert updated_config["speechbrain_strategy_settings"] == {
        "model_source": "speechbrain/metricgan-plus-voicebank",
        "validate_runtime_before_launch": False,
    }
    assert updated_config["preferred_transcription_profile"] == (
        compatibility_transcription_profile().to_dict()
    )


@pytest.mark.parametrize("version", [True, "1", None, -1])
def test_load_rejects_invalid_root_schema_versions(tmp_path, version):
    config_path = tmp_path / "app-config.json"
    config_path.write_text(
        json.dumps({"schema_version": version}), encoding="utf-8"
    )

    with pytest.raises(app_config_module.AppConfigError, match="schema_version"):
        _load(config_path)


def test_load_rejects_future_root_schema_version(tmp_path):
    config_path = tmp_path / "app-config.json"
    config_path.write_text(json.dumps({"schema_version": 2}), encoding="utf-8")

    with pytest.raises(
        app_config_module.UnsupportedAppConfigVersion,
        match="newer than supported.*Upgrade",
    ):
        _load(config_path)


@pytest.mark.parametrize("profile_version", [0, 2, "1", True, None])
def test_load_rejects_invalid_or_future_profile_versions(tmp_path, profile_version):
    config_path = tmp_path / "app-config.json"
    profile = compatibility_transcription_profile().to_dict()
    profile["profile_version"] = profile_version
    config_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "preferred_transcription_profile": profile,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(
        UnsupportedTranscriptionProfileVersion,
        match="Unsupported transcription profile version",
    ):
        _load(config_path)


def test_load_rejects_malformed_current_profile_without_fallback(tmp_path):
    config_path = tmp_path / "app-config.json"
    profile = compatibility_transcription_profile().to_dict()
    profile.pop("device")
    config_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "preferred_transcription_profile": profile,
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(TranscriptionProfileError, match="missing required.*device"):
        _load(config_path)


@pytest.mark.parametrize(
    "original_text, expected_message",
    [
        ("{broken", "Could not read .*app config"),
        (json.dumps(["not", "an", "object"]), "expected an object"),
    ],
)
def test_malformed_app_config_is_actionable_and_never_overwritten(
    tmp_path,
    original_text,
    expected_message,
):
    config_path = tmp_path / "app-config.json"
    config_path.write_text(original_text, encoding="utf-8")

    with pytest.raises(app_config_module.AppConfigError, match=expected_message):
        _load(config_path)
    with pytest.raises(app_config_module.AppConfigError, match=expected_message):
        app_config_module.save_app_config(
            app_config_module.APP_CONFIG_DEFAULTS,
            config_path=str(config_path),
        )

    assert config_path.read_text(encoding="utf-8") == original_text


def test_non_utf8_app_config_raises_declared_error_and_is_never_overwritten(
    tmp_path,
):
    config_path = tmp_path / "app-config.json"
    original_bytes = b"\xff\xfe\x00"
    config_path.write_bytes(original_bytes)

    with pytest.raises(app_config_module.AppConfigError, match="Could not read .*app config"):
        _load(config_path)
    with pytest.raises(app_config_module.AppConfigError, match="Could not read .*app config"):
        app_config_module.save_app_config(
            app_config_module.APP_CONFIG_DEFAULTS,
            config_path=str(config_path),
        )

    assert config_path.read_bytes() == original_bytes


@pytest.mark.parametrize(
    "existing_config, expected_error",
    [
        (
            {"schema_version": 2, "future": "keep me"},
            app_config_module.UnsupportedAppConfigVersion,
        ),
        (
            {"schema_version": "invalid", "future": "keep me"},
            app_config_module.AppConfigError,
        ),
        (
            {
                "schema_version": 1,
                "preferred_transcription_profile": {
                    **compatibility_transcription_profile().to_dict(),
                    "profile_version": 2,
                },
                "future": "keep me",
            },
            UnsupportedTranscriptionProfileVersion,
        ),
    ],
)
def test_save_never_overwrites_existing_invalid_or_future_version(
    tmp_path, existing_config, expected_error
):
    config_path = tmp_path / "app-config.json"
    original_text = json.dumps(existing_config, indent=2)
    config_path.write_text(original_text, encoding="utf-8")

    with pytest.raises(expected_error):
        app_config_module.save_app_config(
            app_config_module.APP_CONFIG_DEFAULTS,
            config_path=str(config_path),
        )

    assert config_path.read_text(encoding="utf-8") == original_text


def test_update_never_overwrites_future_version(tmp_path):
    config_path = tmp_path / "app-config.json"
    original_text = json.dumps({"schema_version": 42, "future": "keep me"})
    config_path.write_text(original_text, encoding="utf-8")

    with pytest.raises(app_config_module.UnsupportedAppConfigVersion):
        app_config_module.update_app_config(
            {"last_input_path": "/new"},
            config_path=str(config_path),
            legacy_cleaning_settings_path=None,
        )

    assert config_path.read_text(encoding="utf-8") == original_text


def test_save_rejects_invalid_candidate_before_creating_file(tmp_path):
    config_path = tmp_path / "app-config.json"
    profile = compatibility_transcription_profile().to_dict()
    profile["profile_version"] = 2

    with pytest.raises(UnsupportedTranscriptionProfileVersion):
        app_config_module.save_app_config(
            _current_config(preferred_transcription_profile=profile),
            config_path=str(config_path),
        )

    assert not config_path.exists()
