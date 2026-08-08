import json
import logging
import os
from copy import deepcopy

from config import APP_CONFIG_FILE, CLEANING_SETTINGS_FILE
from transcription_profiles import (
    TranscriptionProfile,
    compatibility_transcription_profile,
)


APP_CONFIG_SCHEMA_VERSION = 1


class AppConfigError(ValueError):
    """Raised when application configuration cannot be interpreted safely."""


class UnsupportedAppConfigVersion(AppConfigError):
    """Raised when the application configuration uses a newer schema."""


APP_CONFIG_DEFAULTS = {
    "schema_version": APP_CONFIG_SCHEMA_VERSION,
    "last_input_path": "",
    "last_output_path": "",
    "preferred_cleaning_mode": None,
    "auto_apply_cleaning_mode": False,
    "basic_strategy_settings": {
        "high_pass_cutoff_hz": 120,
        "low_pass_cutoff_hz": 7600,
        "apply_dynamic_range_compression": True,
        "apply_normalization": True,
    },
    "speechbrain_strategy_settings": {
        "model_source": "speechbrain/metricgan-plus-voicebank",
        "validate_runtime_before_launch": True,
    },
    "preferred_transcription_profile": compatibility_transcription_profile().to_dict(),
}


def _merge_with_defaults(defaults, persisted):
    merged = {}
    persisted = persisted if isinstance(persisted, dict) else {}

    for key, default_value in defaults.items():
        if isinstance(default_value, dict):
            merged[key] = _merge_with_defaults(default_value, persisted.get(key, {}))
        else:
            merged[key] = deepcopy(persisted.get(key, default_value))

    return merged


def _deep_merge(base, updates):
    merged = deepcopy(base)

    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = deepcopy(value)

    return merged


def _load_json_dict(file_path, description, *, strict=False):
    if not os.path.exists(file_path):
        return None

    try:
        with open(file_path, "r", encoding="utf-8") as file:
            persisted_data = json.load(file)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        message = f"Could not read {description} from {file_path}: {str(e)}"
        if strict:
            raise AppConfigError(message) from e
        logging.warning(message)
        return None

    if not isinstance(persisted_data, dict):
        message = (
            f"Invalid {description} content in {file_path}: expected an object."
        )
        if strict:
            raise AppConfigError(message)
        logging.warning(message)
        return None

    return persisted_data


def _load_legacy_cleaning_settings(file_path):
    legacy_settings = _load_json_dict(file_path, "legacy cleaning settings")
    if legacy_settings is None:
        return None

    return {
        "preferred_cleaning_mode": legacy_settings.get("default_cleaning_mode"),
        "auto_apply_cleaning_mode": legacy_settings.get("preselect_saved_cleaning_mode", False),
        "basic_strategy_settings": legacy_settings.get("basic_strategy_settings", {}),
        "speechbrain_strategy_settings": legacy_settings.get("speechbrain_strategy_settings", {}),
    }


def _validate_app_config_version(persisted_config):
    version = persisted_config.get("schema_version", 0)
    if isinstance(version, bool) or not isinstance(version, int):
        raise AppConfigError(
            "Application config schema_version must be an integer. "
            f"Supported versions are 0 and {APP_CONFIG_SCHEMA_VERSION}."
        )
    if version < 0:
        raise AppConfigError(
            "Application config schema_version must not be negative. "
            f"Supported versions are 0 and {APP_CONFIG_SCHEMA_VERSION}."
        )
    if version > APP_CONFIG_SCHEMA_VERSION:
        raise UnsupportedAppConfigVersion(
            f"Application config schema version {version} is newer than supported "
            f"version {APP_CONFIG_SCHEMA_VERSION}. Upgrade the application before "
            "opening or saving this file."
        )
    return version


def _migrate_app_config(persisted_config):
    """Return a current in-memory config without writing during a read."""

    version = _validate_app_config_version(persisted_config)
    migrated_config = deepcopy(persisted_config)

    if version == 0:
        # ACC-03 is the first versioned app config.  All earlier declared
        # settings remain valid, while transcription used tiny/auto/English.
        migrated_config["schema_version"] = APP_CONFIG_SCHEMA_VERSION
        migrated_config.setdefault(
            "preferred_transcription_profile",
            compatibility_transcription_profile().to_dict(),
        )

    return migrated_config


def _normalize_app_config(persisted_config):
    if not isinstance(persisted_config, dict):
        raise AppConfigError("Application config must be an object.")

    migrated_config = _migrate_app_config(persisted_config)
    profile_value = migrated_config.get(
        "preferred_transcription_profile",
        compatibility_transcription_profile().to_dict(),
    )
    profile = TranscriptionProfile.from_dict(profile_value)

    normalized_config = _merge_with_defaults(APP_CONFIG_DEFAULTS, migrated_config)
    normalized_config["schema_version"] = APP_CONFIG_SCHEMA_VERSION
    # Assign after the default merge so option_groups remains an intentional
    # extension point even though its declared default is an empty object.
    normalized_config["preferred_transcription_profile"] = profile.to_dict()
    return normalized_config


def load_app_config(config_path=APP_CONFIG_FILE, legacy_cleaning_settings_path=CLEANING_SETTINGS_FILE):
    # A present app-config file is authoritative.  Malformed or unreadable
    # content must be surfaced instead of being mistaken for a missing file,
    # otherwise a later preference save could silently destroy it.
    persisted_config = _load_json_dict(config_path, "app config", strict=True)

    if persisted_config is None and legacy_cleaning_settings_path:
        persisted_config = _load_legacy_cleaning_settings(legacy_cleaning_settings_path)

    return _normalize_app_config(persisted_config or {})


def _validate_existing_config_before_overwrite(config_path):
    """Refuse to destroy a config whose declared version is not understood."""

    persisted_config = _load_json_dict(
        config_path,
        "existing app config",
        strict=True,
    )
    if persisted_config is not None:
        _normalize_app_config(persisted_config)


def save_app_config(app_config, config_path=APP_CONFIG_FILE):
    merged_config = _normalize_app_config(app_config or {})
    _validate_existing_config_before_overwrite(config_path)

    config_dir = os.path.dirname(config_path)
    if config_dir:
        os.makedirs(config_dir, exist_ok=True)

    with open(config_path, "w", encoding="utf-8") as file:
        json.dump(merged_config, file, ensure_ascii=True, indent=2)

    return merged_config


def update_app_config(config_updates, config_path=APP_CONFIG_FILE, legacy_cleaning_settings_path=CLEANING_SETTINGS_FILE):
    current_config = load_app_config(
        config_path=config_path,
        legacy_cleaning_settings_path=legacy_cleaning_settings_path,
    )
    updates = config_updates or {}
    merged_config = _deep_merge(current_config, updates)
    # A versioned profile is one coherent value, not a bag of independently
    # mergeable config keys.  Replacing it atomically lets a user intentionally
    # clear option groups (for example by saving the Compatibility profile)
    # instead of resurrecting stale nested options on the next load.
    if "preferred_transcription_profile" in updates:
        merged_config["preferred_transcription_profile"] = deepcopy(
            updates["preferred_transcription_profile"]
        )
    return save_app_config(merged_config, config_path=config_path)
