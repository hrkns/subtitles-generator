import json

import pytest

import app_config as app_config_module
import cleaning_settings as cleaning_settings_module
from transcription_profiles import TranscriptionProfile


def test_load_cleaning_settings_returns_defaults_when_file_is_missing(tmp_path):
    settings = cleaning_settings_module.load_cleaning_settings(str(tmp_path / "missing.json"))

    assert settings == cleaning_settings_module.CLEANING_SETTINGS_DEFAULTS


def test_load_cleaning_settings_surfaces_invalid_app_config(tmp_path):
    settings_path = tmp_path / "broken.json"
    settings_path.write_text("{not-json", encoding="utf-8")

    with pytest.raises(app_config_module.AppConfigError, match="Could not read app config"):
        cleaning_settings_module.load_cleaning_settings(str(settings_path))

    assert settings_path.read_text(encoding="utf-8") == "{not-json"


def test_save_cleaning_settings_writes_expected_fields(tmp_path):
    settings_path = tmp_path / "cleaning-settings.json"

    settings = cleaning_settings_module.save_cleaning_settings(
        "basic",
        preselect_saved_cleaning_mode=True,
        settings_path=str(settings_path),
    )

    assert settings == {
        "default_cleaning_mode": "basic",
        "preselect_saved_cleaning_mode": True,
        "basic_strategy_settings": app_config_module.APP_CONFIG_DEFAULTS["basic_strategy_settings"],
        "speechbrain_strategy_settings": app_config_module.APP_CONFIG_DEFAULTS["speechbrain_strategy_settings"],
    }
    assert json.loads(settings_path.read_text(encoding="utf-8")) == {
        "schema_version": app_config_module.APP_CONFIG_SCHEMA_VERSION,
        "last_input_path": "",
        "last_output_path": "",
        "preferred_cleaning_mode": "basic",
        "auto_apply_cleaning_mode": True,
        "basic_strategy_settings": app_config_module.APP_CONFIG_DEFAULTS["basic_strategy_settings"],
        "speechbrain_strategy_settings": app_config_module.APP_CONFIG_DEFAULTS["speechbrain_strategy_settings"],
        "preferred_transcription_profile": app_config_module.APP_CONFIG_DEFAULTS[
            "preferred_transcription_profile"
        ],
    }


def test_save_cleaning_settings_preserves_every_transcription_profile_field(tmp_path):
    settings_path = tmp_path / "app-config.json"
    profile = TranscriptionProfile(
        model="small",
        device="cpu",
        language="es",
        option_groups={
            "decoding": {"prompt": "Aloy"},
            "future": {"enabled": True},
        },
    ).to_dict()
    app_config_module.save_app_config(
        {
            "preferred_transcription_profile": profile,
            "preferred_cleaning_mode": "off",
        },
        config_path=str(settings_path),
    )

    cleaning_settings_module.save_cleaning_settings(
        "basic",
        preselect_saved_cleaning_mode=True,
        settings_path=str(settings_path),
    )

    persisted = json.loads(settings_path.read_text(encoding="utf-8"))
    assert persisted["schema_version"] == 1
    assert persisted["preferred_cleaning_mode"] == "basic"
    assert persisted["preferred_transcription_profile"] == profile
