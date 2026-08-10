from copy import deepcopy
import datetime
import importlib
import logging
import os
import re
import sys
import magic
import whisper_timestamped as whisper
from pydub import AudioSegment, effects as audio_effects
from config import AUDIO_CACHE_DIR, TMP_DIR
from modules import (
    APP_CONFIG_DEFAULTS,
    AUTO_TRANSCRIPTION_LANGUAGE,
    AppConfigError,
    DEFAULT_TRANSCRIPTION_LANGUAGE,
    ModelSpec,
    TranscriptionRun,
    TranscriptionSegment,
    TranscriptionProfileError,
    WhisperTimestampedTranscriber,
    convert_hhmmss_to_ms,
    format_ms_duration,
    load_app_config,
    load_cleaning_settings,
    resolve_transcription_profile,
    resolve_whisper_language,
    save_cleaning_settings,
    validate_model_language_compatibility,
)


MOVIEPY_INSTALL_HINT = (
    "Install MoviePy by running install_dependencies.cmd on Windows or install_dependencies.sh on Linux/macOS, "
    "or run `python -m pip install moviepy`."
)


def is_missing_requested_module(error, module_name):
    missing_name = getattr(error, "name", None)
    return missing_name == module_name or (
        missing_name is not None and module_name.startswith(f"{missing_name}.")
    )


def load_moviepy_audio_file_clip():
    import_attempts = []

    for module_name in ("moviepy", "moviepy.editor"):
        try:
            return importlib.import_module(module_name).AudioFileClip
        except ModuleNotFoundError as e:
            if is_missing_requested_module(e, module_name):
                import_attempts.append(f"{module_name}: {e}")
                continue

            raise RuntimeError(
                "MoviePy is installed but failed while importing one of its dependencies. "
                f"Original error: {e}"
            ) from e
        except AttributeError as e:
            import_attempts.append(f"{module_name}: AudioFileClip is unavailable ({e})")
        except ImportError as e:
            import_attempts.append(f"{module_name}: {e}")

    raise RuntimeError(
        "Video input support requires MoviePy's AudioFileClip, but it could not be imported from "
        f"moviepy or moviepy.editor. {MOVIEPY_INSTALL_HINT} Import attempts: {'; '.join(import_attempts)}"
    )


AudioFileClip = None


def get_moviepy_audio_file_clip():
    global AudioFileClip

    if AudioFileClip is None:
        AudioFileClip = load_moviepy_audio_file_clip()

    return AudioFileClip

def format_missing_module_error(error):
    missing_name = getattr(error, "name", None)
    if missing_name:
        return f"Missing module: {missing_name}. Original error: {error}"

    return f"Original error: {error}"

# Set up logging
logging.basicConfig(level=logging.INFO)

WORKING_AUDIO_FORMAT = "wav"
WORKING_AUDIO_FILENAME = f"working_input_audio.{WORKING_AUDIO_FORMAT}"
SUPPORTED_CLEANING_MODES = ("off", "basic", "speechbrain")
DEFAULT_CLEANING_MODE = "off"
DEFAULT_AUDIO_LANGUAGE = DEFAULT_TRANSCRIPTION_LANGUAGE
AUTO_AUDIO_LANGUAGE = AUTO_TRANSCRIPTION_LANGUAGE
PREPROCESSED_AUDIO_FILENAME_TEMPLATE = f"working_input_audio_{{}}.{WORKING_AUDIO_FORMAT}"
SPEECHBRAIN_MODEL_SOURCE = "speechbrain/metricgan-plus-voicebank"
SPEECHBRAIN_MODEL_CACHE_DIRNAME = "speechbrain_metricgan_plus_voicebank"
SPEECHBRAIN_INSTALL_HINT = (
    "Install them with install_speechbrain_dependencies.cmd on Windows or install_speechbrain_dependencies.sh on Linux/macOS."
)


def resolve_audio_language(language):
    """Resolve a user language selection to the value expected by Whisper.

    A ``None`` argument means the language option was omitted and resolves to
    English for backward compatibility. An explicit ``"auto"`` selection
    returns ``None``, which tells Whisper to detect the language automatically.
    """
    return resolve_whisper_language(whisper, language)

def validate_audio_file(file_path):
    if not os.path.exists(file_path):
        logging.error(f"The provided audio file does not exist: {file_path}")
        sys.exit(1)

    try:
        audio = AudioSegment.from_file(file_path)
        return audio
    except Exception as e:
        logging.error(
            f"Could not decode audio file '{file_path}'. Please ensure it's a valid audio file. Error: {e}",
            exc_info=True,
        )
        sys.exit(1)

def is_video_file(file_path):
    """
    Check if the given file is a video by examining its content.

    :param file_path: str, path to the file.
    :return: bool, True if file is a video, False otherwise.
    """

    # First, check if the file exists.
    if not os.path.exists(file_path):
        logging.error(f"File does not exist: {file_path}")
        return False

    # Use python-magic to determine the file's mime type.
    mime = magic.Magic(mime=True)
    mime_type = mime.from_file(file_path)

    # Check the mime type for 'video'.
    if mime_type.startswith('video'):
        return True
    else:
        return False

def extract_audio(video_path, audio_path):
    """
    Extract the audio from a video file and save it as an audio file.

    :param video_path: str, The path to the video file.
    :param audio_path: str, The path to save the extracted audio file.
    """
    video = None
    try:
        audio_file_clip = get_moviepy_audio_file_clip()
        video = audio_file_clip(video_path)
        video.write_audiofile(audio_path)
        logging.info(f"Audio extracted and saved to {audio_path}")
    except Exception as e:
        logging.exception(f"Could not extract audio from '{video_path}' to '{audio_path}': {e}")
        raise
    finally:
        if video is not None and hasattr(video, "close"):
            video.close()

def normalize_audio_file(input_audio, output_path, output_format=WORKING_AUDIO_FORMAT):
    logging.info(f"Normalizing audio to {output_format.upper()} working file...")
    input_audio.export(output_path, format=output_format)
    logging.info(f"Normalized audio saved to {output_path}")
    return output_path

def resolve_workspace_dir(workspace_dir=None):
    """Return the run workspace, preserving ``TMP_DIR`` for direct callers."""

    return os.fspath(workspace_dir) if workspace_dir is not None else TMP_DIR


def prepare_working_audio(input_path, workspace_dir=None):
    resolved_workspace = resolve_workspace_dir(workspace_dir)
    os.makedirs(resolved_workspace, exist_ok=True)
    working_audio_path = os.path.join(resolved_workspace, WORKING_AUDIO_FILENAME)

    if is_video_file(input_path):
        extract_audio(input_path, working_audio_path)
        return working_audio_path, validate_audio_file(working_audio_path)

    input_audio = validate_audio_file(input_path)
    normalize_audio_file(input_audio, working_audio_path)
    return working_audio_path, validate_audio_file(working_audio_path)

def get_saved_cleaning_mode():
    persisted_settings = load_cleaning_settings()
    saved_mode = persisted_settings.get("default_cleaning_mode")

    if not saved_mode:
        return None

    if saved_mode not in SUPPORTED_CLEANING_MODES:
        logging.warning(
            f"Ignoring unsupported saved cleaning mode '{saved_mode}'. Falling back to built-in default '{DEFAULT_CLEANING_MODE}'."
        )
        return None

    logging.info(f"Using saved default cleaning mode '{saved_mode}'.")
    return saved_mode

def resolve_cleaning_mode(cleaning_mode=None):
    resolved_mode = cleaning_mode

    if resolved_mode is None:
        resolved_mode = get_saved_cleaning_mode() or DEFAULT_CLEANING_MODE

    return validate_cleaning_mode(resolved_mode)


def resolve_run_cleaning_mode(app_config, cleaning_mode=None):
    """Resolve a run's mode from the same config snapshot as its strategy."""

    if cleaning_mode is not None:
        return validate_cleaning_mode(cleaning_mode)

    saved_mode = app_config.get("preferred_cleaning_mode")
    if saved_mode in SUPPORTED_CLEANING_MODES:
        logging.info(f"Using saved default cleaning mode '{saved_mode}'.")
        return saved_mode
    if saved_mode:
        logging.warning(
            f"Ignoring unsupported saved cleaning mode '{saved_mode}'. "
            f"Falling back to built-in default '{DEFAULT_CLEANING_MODE}'."
        )
    return DEFAULT_CLEANING_MODE

def validate_cleaning_mode(cleaning_mode):
    if cleaning_mode not in SUPPORTED_CLEANING_MODES:
        supported_modes = ", ".join(SUPPORTED_CLEANING_MODES)
        raise ValueError(f"Unsupported cleaning mode '{cleaning_mode}'. Supported values are: {supported_modes}.")

    return cleaning_mode

def persist_default_cleaning_mode(cleaning_mode, already_resolved=False):
    resolved_mode = cleaning_mode if already_resolved else resolve_cleaning_mode(cleaning_mode)
    current_settings = load_cleaning_settings()
    preselect_saved_cleaning_mode = current_settings.get("preselect_saved_cleaning_mode", False)
    save_cleaning_settings(
        resolved_mode,
        preselect_saved_cleaning_mode=preselect_saved_cleaning_mode,
    )
    logging.info(f"Saved default cleaning mode '{resolved_mode}'.")
    return resolved_mode

def load_cleaning_strategy_settings(settings_key):
    """Load one cleaning strategy or safely use its declared defaults."""

    default_settings = APP_CONFIG_DEFAULTS[settings_key]
    try:
        persisted_settings = load_cleaning_settings()
    except (AppConfigError, TranscriptionProfileError) as error:
        logging.warning(
            "Could not load application configuration while resolving cleaning "
            f"settings; using built-in {settings_key} defaults for this run. "
            f"The existing configuration file was not modified. Error: {error}"
        )
        return deepcopy(default_settings)

    return deepcopy(persisted_settings.get(settings_key, default_settings))

def apply_basic_audio_cleaning(input_audio, output_path, output_format=WORKING_AUDIO_FORMAT, strategy_settings=None):
    if strategy_settings is None:
        strategy_settings = load_cleaning_strategy_settings(
            "basic_strategy_settings"
        )

    logging.info("Applying basic audio cleaning...")
    cleaned_audio = input_audio

    high_pass_cutoff_hz = strategy_settings.get("high_pass_cutoff_hz")
    if high_pass_cutoff_hz is not None:
        cleaned_audio = audio_effects.high_pass_filter(cleaned_audio, high_pass_cutoff_hz)

    low_pass_cutoff_hz = strategy_settings.get("low_pass_cutoff_hz")
    if low_pass_cutoff_hz is not None:
        cleaned_audio = audio_effects.low_pass_filter(cleaned_audio, low_pass_cutoff_hz)

    if strategy_settings.get("apply_dynamic_range_compression", True):
        cleaned_audio = audio_effects.compress_dynamic_range(cleaned_audio)

    if strategy_settings.get("apply_normalization", True):
        cleaned_audio = audio_effects.normalize(cleaned_audio)

    cleaned_audio.export(output_path, format=output_format)
    logging.info(f"Basic cleaned audio saved to {output_path}")
    return output_path

def load_speechbrain_enhancer(strategy_settings=None):
    try:
        enhancement_module = importlib.import_module("speechbrain.inference.enhancement")
        spectral_mask_enhancement = enhancement_module.SpectralMaskEnhancement
    except ModuleNotFoundError as e:
        raise RuntimeError(
            "SpeechBrain cleaning mode requires the optional speechbrain enhancement dependencies to be installed. "
            + SPEECHBRAIN_INSTALL_HINT
            + " "
            + format_missing_module_error(e)
        ) from e
    except Exception as e:
        raise RuntimeError(
            "SpeechBrain cleaning mode failed while importing speechbrain.inference.enhancement. "
            f"Original error: {e}"
        ) from e

    if strategy_settings is None:
        strategy_settings = load_cleaning_strategy_settings(
            "speechbrain_strategy_settings"
        )

    model_source = strategy_settings.get("model_source") or SPEECHBRAIN_MODEL_SOURCE
    savedir = os.path.join(AUDIO_CACHE_DIR, SPEECHBRAIN_MODEL_CACHE_DIRNAME)

    try:
        os.makedirs(savedir, exist_ok=True)
    except Exception as e:
        raise RuntimeError(
            f"SpeechBrain cleaning mode could not prepare its model cache directory at {savedir}. "
            f"Ensure the cache directory is writable. Original error: {e}"
        ) from e

    try:
        return spectral_mask_enhancement.from_hparams(
            source=model_source,
            savedir=savedir,
        )
    except Exception as e:
        raise RuntimeError(
            f"SpeechBrain cleaning mode could not load its enhancement model into {savedir}. "
            "Ensure the optional dependencies are installed, network access is available for the first download, "
            f"and the cache directory is writable. Original error: {e}"
        ) from e

def apply_speechbrain_audio_cleaning(input_path, output_path, strategy_settings=None):
    logging.info("Applying SpeechBrain audio cleaning...")
    if strategy_settings is None:
        enhancer = load_speechbrain_enhancer()
    else:
        enhancer = load_speechbrain_enhancer(strategy_settings=strategy_settings)

    try:
        enhancer.enhance_file(input_path, output_path)
    except Exception as e:
        raise RuntimeError(f"SpeechBrain cleaning mode failed while enhancing the working audio. Original error: {e}") from e

    if not os.path.exists(output_path):
        raise RuntimeError("SpeechBrain cleaning mode did not produce an enhanced audio file.")

    logging.info(f"SpeechBrain cleaned audio saved to {output_path}")
    return output_path

def apply_audio_cleaning(
    working_audio_path,
    cleaning_mode=None,
    working_audio=None,
    already_resolved=False,
    strategy_settings=None,
    workspace_dir=None,
):
    resolved_mode = validate_cleaning_mode(cleaning_mode) if already_resolved else resolve_cleaning_mode(cleaning_mode)

    if resolved_mode == DEFAULT_CLEANING_MODE:
        logging.info("Audio cleaning mode set to off. Using normalized working audio.")
        if working_audio is None:
            working_audio = validate_audio_file(working_audio_path)
        return working_audio_path, working_audio

    cleaned_audio_path = os.path.join(
        resolve_workspace_dir(workspace_dir),
        PREPROCESSED_AUDIO_FILENAME_TEMPLATE.format(resolved_mode),
    )

    if resolved_mode == "basic":
        source_audio = working_audio
        if source_audio is None:
            source_audio = validate_audio_file(working_audio_path)
        if strategy_settings is None:
            apply_basic_audio_cleaning(source_audio, cleaned_audio_path)
        else:
            apply_basic_audio_cleaning(
                source_audio,
                cleaned_audio_path,
                strategy_settings=strategy_settings,
            )
    elif resolved_mode == "speechbrain":
        if strategy_settings is None:
            apply_speechbrain_audio_cleaning(working_audio_path, cleaned_audio_path)
        else:
            apply_speechbrain_audio_cleaning(
                working_audio_path,
                cleaned_audio_path,
                strategy_settings=strategy_settings,
            )

    return cleaned_audio_path, validate_audio_file(cleaned_audio_path)

def prepare_transcription_audio(
    input_path,
    cleaning_mode=None,
    already_resolved=False,
    strategy_settings=None,
    workspace_dir=None,
):
    if workspace_dir is None:
        working_audio_path, working_audio = prepare_working_audio(input_path)
    else:
        working_audio_path, working_audio = prepare_working_audio(
            input_path,
            workspace_dir=workspace_dir,
        )

    cleaning_kwargs = {
        "already_resolved": already_resolved,
    }
    if workspace_dir is not None:
        cleaning_kwargs["workspace_dir"] = workspace_dir
    if strategy_settings is None:
        return apply_audio_cleaning(
            working_audio_path,
            cleaning_mode,
            working_audio,
            **cleaning_kwargs,
        )
    return apply_audio_cleaning(
        working_audio_path,
        cleaning_mode,
        working_audio,
        strategy_settings=strategy_settings,
        **cleaning_kwargs,
    )

def parse_segments(segments_str, total_duration_ms):
    segments = []

    if is_pattern(segments_str):
        segments = generate_segments_from_checkpoints(segments_str, total_duration_ms)
    else:
        segment_parts = segments_str.split(',')

        logging.info("Parsing segments...")
        for i, segment in enumerate(segment_parts, start=1):
            logging.info(f"{i}: {segment.strip()}")

        for index, segment in enumerate(segment_parts):
            segment = segment.strip()
            if index == 0 and segment.startswith(':'):
                # If the first segment starts with ':', it implies a start at 0.
                start_ms = 0
                end_str = segment.lstrip(':')  # Remove the ':' to get the end time.
                end_ms = convert_hhmmss_to_ms(end_str) if end_str else total_duration_ms  # If no end time, use the audio duration.
            else:
                start, sep, end = segment.partition('-')
                if not sep or not end:
                    # If the separator '-' is not found or the end is not defined, this segment is malformed (excluding the last segment).
                    if index == len(segment_parts) - 1 and not sep:
                        # For the last segment, if there is no '-', consider the whole part as the start.
                        start_ms = convert_hhmmss_to_ms(start)
                        end_ms = total_duration_ms  # The end of the last segment is the audio duration.
                    else:
                        raise ValueError(f"Segment {index + 1} is malformed, segments (except the first and last) must have both start and end defined.")
                else:
                    start_ms = convert_hhmmss_to_ms(start)
                    end_ms = convert_hhmmss_to_ms(end) if end else total_duration_ms  # If no end time, it's the audio duration.

            if end_ms < start_ms:
                raise ValueError(f"Segment {index + 1} ({segments_str[index + 1]}) is invalid as the end time is minor than the start time")

            segments.append((start_ms, end_ms))

        # After all segments are collected, check for order and overlap.

        previous_end = 0
        for index, (start, end) in enumerate(segments):
            if start < previous_end:
                # Segments are not in order if the current start is before the previous end.
                logging.warning(f"Segments are out of order. Segment {index + 1} ({segments_str[index]}) starts before the previous segment ends.")

            previous_end = end  # Update the end time marker for the next iteration.

        # Check for overlapping segments by comparing all pairs of segments.
        overlap_segments = []
        for i in range(len(segments)):
            for j in range(i+1, len(segments)):
                # Overlapping occurs if the start of one segment is between the start and end of another segment.
                if segments[j][0] < segments[i][1] and segments[i][0] < segments[j][1]:
                    overlap_segments.append((segments[i], segments[j]))
                    logging.warning(f"Segments {i+1} and {j+1} are overlapping.")

        # Optionally, you can handle or display overlapping segments.
        if overlap_segments:
            logging.warning(f"Overlapping segments detected: {overlap_segments}")

    return filter_zero_length_segments(segments)

def filter_zero_length_segments(segments):
    return [(start, end) for start, end in segments if start < end]

def process_audio_segments(
    input_audio,
    segments_to_process,
    audio_language,
    transcriber,
    workspace_dir=None,
):
    """Transcribe application-created chunks into one canonical, absolute-time run."""
    canonical_segments = []
    detected_languages = []

    for segment_number, segment_to_process in enumerate(
        sorted(segments_to_process, key=lambda segment: (segment[0], segment[1])),
        start=1,
    ):
        # Convert the checkpoint to milliseconds
        segment_start = segment_to_process[0]
        segment_end = segment_to_process[1]
        logging.info(f"Processing segment {segment_number} starting at {format_ms_duration(segment_start, use_separator=True)} and ending at {format_ms_duration(segment_end, use_separator=True)}")

        # Create the audio segment
        audio_segment = input_audio[segment_start:segment_end]

        # Save the audio segment to a temporary file
        # TODO: if a single segment is provided, don't create a temporary file, instead use the original input audio file directly, for optimization.
        logging.info("Creating tmp audio segment...")
        output_format = WORKING_AUDIO_FORMAT
        temp_audio_file = os.path.join(
            resolve_workspace_dir(workspace_dir),
            f"temp_segment_{segment_number}.{output_format}",
        )

        try:
            audio_segment.export(temp_audio_file, format=output_format)
            logging.info("Created temporary audio segment.")

            # Transcribe and normalize the audio segment through the provider boundary.
            logging.info("Transforming speech segment to text...")
            try:
                chunk_run = transcriber.transcribe(temp_audio_file, language=audio_language)
            except Exception as e:
                raise RuntimeError(f"An error occurred while transcribing the audio segment #{segment_number}: {str(e)}") from e
            if not isinstance(chunk_run, TranscriptionRun):
                raise RuntimeError(
                    f"Transcriber returned an invalid result for audio segment #{segment_number}; "
                    "expected TranscriptionRun."
                )
            offset_run = chunk_run.with_offset(
                segment_start,
                start_index=len(canonical_segments),
            )
            canonical_segments.extend(offset_run.segments)
            if chunk_run.language:
                detected_languages.append(chunk_run.language)
            logging.info("Transformed speech segment to canonical timed text.")
        finally:
            if os.path.exists(temp_audio_file):
                try:
                    os.remove(temp_audio_file)
                except Exception:
                    logging.warning(f"Could not remove temporary audio segment file {temp_audio_file}.", exc_info=True)

        logging.info(f"Completed processing for segment {segment_number}")

    # Overlapping user-selected chunks can interleave. Keep a stable absolute-time
    # order and assign application-owned IDs after every provider result is combined.
    ordered_segments = sorted(canonical_segments, key=lambda segment: segment.start_ms)
    reindexed_segments = tuple(
        TranscriptionSegment(
            id=str(index),
            text=segment.text,
            start_ms=segment.start_ms,
            end_ms=segment.end_ms,
            words=segment.words,
            confidence=segment.confidence,
        )
        for index, segment in enumerate(ordered_segments)
    )
    unique_languages = tuple(dict.fromkeys(detected_languages))
    resolved_language = (
        audio_language
        if audio_language is not None
        else unique_languages[0] if len(unique_languages) == 1 else None
    )
    return TranscriptionRun(
        run_id="segmented-audio",
        source_media_id="working-audio",
        model_spec=transcriber.model_spec,
        language=resolved_language,
        segments=reindexed_segments,
    )

def generate_time_checkpoints(pattern, total_milliseconds):
    """
    Generate time checkpoints based on a specified interval pattern and total time.

    Args:
        pattern (str): A string pattern like '5h', '3s', or '5m'.
        total_milliseconds (int): Total time in milliseconds.

    Returns:
        list: A list of time checkpoints in 'hh:mm:ss' format.
    """

    # Determine the interval in seconds
    number = int(re.search(r'\d+', pattern).group())
    unit = pattern[-1]

    if unit == 'h':
        interval_seconds = number * 3600
    elif unit == 'm':
        interval_seconds = number * 60
    elif unit == 's':
        interval_seconds = number
    else:
        raise ValueError("Invalid time unit in pattern. Only 'h', 'm', and 's' are supported.")

    # Calculate the total time in seconds
    total_seconds = total_milliseconds // 1000

    # Generate checkpoints
    checkpoints = []
    current_seconds = interval_seconds
    while current_seconds <= total_seconds:
        # Convert current time to 'hh:mm:ss' format
        formatted_time = str(datetime.timedelta(seconds=current_seconds))
        checkpoints.append((current_seconds * 1000, formatted_time))

        # Move to the next checkpoint
        current_seconds += interval_seconds

    if len(checkpoints) == 0:
        checkpoints.append((total_milliseconds, str(datetime.timedelta(milliseconds=total_milliseconds))))

    return checkpoints

def is_pattern(str):
    return re.search(r'^[1-9]\d*[hms]$', str)

def validate_and_order_checkpoints(checkpoints_str, total_audio_duration_ms):
    # Convert the total audio duration from milliseconds to a hh:mm:ss format.
    hours, remainder = divmod(total_audio_duration_ms // 1000, 3600)
    minutes, seconds = divmod(remainder, 60)
    max_time_str = f"{hours:02}:{minutes:02}:{seconds:02}"

    checkpoints = []
    if is_pattern(checkpoints_str):
        checkpoints = generate_time_checkpoints(checkpoints_str, total_audio_duration_ms)
    else:
        # Validate the format of the checkpoints and convert to a list of strings.
        checkpoint_strings = checkpoints_str.split(',')
        valid_time_format = re.compile(r'^(\d+:)?(\d+:)?\d+$')  # Pattern to match times in hh:mm:ss format where hh: and mm: are optional.

        # Print the received checkpoints in list format, indexed from 1.
        logging.info("Received checkpoints:")
        for i, checkpoint in enumerate(checkpoint_strings, start=1):
            logging.info(f"{i}: {checkpoint.strip()}")

        for checkpoint_str in checkpoint_strings:
            checkpoint_str = checkpoint_str.strip()

            if not valid_time_format.match(checkpoint_str):
                raise ValueError(f"Invalid time format for checkpoint '{checkpoint_str}'. Expected format is hh:mm:ss, where 'ss' is mandatory and others are optional.")

            # Convert the checkpoint to a comparable format, ensuring it's within the audio duration bounds.
            checkpoint_ms = convert_hhmmss_to_ms(checkpoint_str)
            if checkpoint_ms < 0 or checkpoint_ms > total_audio_duration_ms:
                raise ValueError(f"Checkpoint '{checkpoint_str}' is out of bounds. Valid checkpoints range from 00:00:00 to {max_time_str}.")

            checkpoints.append((checkpoint_ms, checkpoint_str))  # Store as tuple for sorting.

    # Sort the checkpoints by time and check if they were initially out of order.
    sorted_checkpoints = sorted(checkpoints, key=lambda x: x[0])
    if sorted_checkpoints != checkpoints:
        logging.warning("Checkpoints were out of order and have been sorted.")

    # Extract the sorted, valid checkpoint strings for return.
    ordered_checkpoint_strings = [cp[1] for cp in sorted_checkpoints]
    return ordered_checkpoint_strings

def generate_segments_from_checkpoints(checkpoints, total_duration_ms):
    segments_to_process = []

    if is_pattern(checkpoints):
        checkpoints = [checkpoint_ms for checkpoint_ms, _checkpoint_label in generate_time_checkpoints(checkpoints, total_duration_ms)]
    else:
        checkpoints = validate_and_order_checkpoints(checkpoints, total_duration_ms)
        # Convert checkpoint times to a list of milliseconds
        checkpoints = [convert_hhmmss_to_ms(cp) for cp in checkpoints]
    
    # Add the start of the first segment (0 ms)
    segments_to_process.append((0, checkpoints[0]))

    # Build segments from the checkpoints
    for start, end in zip(checkpoints, checkpoints[1:]):
        segments_to_process.append((start, end))

    # Add the end of the last segment based on the total audio duration
    segments_to_process.append((checkpoints[-1], total_duration_ms))

    return filter_zero_length_segments(segments_to_process)


def resolve_run_transcription_profile(app_config, args):
    """Resolve one complete run profile without unintended saved inheritance."""

    explicit_profile = getattr(args, "transcription_profile", None)
    explicit_model = getattr(args, "model", None)
    explicit_device = getattr(args, "device", None)
    explicit_language = getattr(args, "language", None)

    if explicit_profile is not None:
        if any(
            value is not None
            for value in (explicit_model, explicit_device, explicit_language)
        ):
            raise ValueError(
                "An explicit transcription profile cannot be combined with "
                "model, device, or language overrides."
            )
        return resolve_transcription_profile(saved_profile=explicit_profile)

    return resolve_transcription_profile(
        saved_profile=app_config.get("preferred_transcription_profile"),
        model=explicit_model,
        device=explicit_device,
        language=explicit_language,
    )


def process_input(args):
    # extract command line args and set defaults
    checkpoints = args.checkpoints
    segments = args.segments
    input_path = args.input

    if not input_path:
        raise ValueError("Input file path is required.")

    # checkpoints and segments are mutually exclusive
    if checkpoints and segments:
        raise ValueError("Cannot specify both checkpoints and segments simultaneously.")

    try:
        app_config = load_app_config()
    except (AppConfigError, TranscriptionProfileError) as error:
        app_config = deepcopy(APP_CONFIG_DEFAULTS)
        if getattr(args, "transcription_profile", None) is None:
            fallback_description = (
                "the compatibility profile and built-in configuration defaults"
            )
        else:
            fallback_description = (
                "the explicit run profile and built-in defaults for other "
                "configuration-backed settings"
            )
        logging.warning(
            "Could not load application configuration; using "
            f"{fallback_description} for this run. The existing "
            f"configuration file was not modified. Error: {error}"
        )
    effective_profile = resolve_run_transcription_profile(app_config, args)
    audio_language = resolve_audio_language(effective_profile.language)
    if audio_language is None:
        logging.info("Using automatic audio language detection.")
    else:
        logging.info(f"Using transcription language '{audio_language}'.")

    model_spec = ModelSpec(
        name=effective_profile.model,
        device=effective_profile.device,
    )
    validate_model_language_compatibility(model_spec, audio_language)
    transcriber = WhisperTimestampedTranscriber(whisper, model_spec)
    logging.info(
        f"Using built-in Whisper model '{model_spec.name}' on device '{model_spec.device}'."
    )

    explicit_cleaning_mode = getattr(args, "cleaning_mode", None)
    cleaning_mode = resolve_run_cleaning_mode(
        app_config,
        explicit_cleaning_mode,
    )

    workspace_dir = getattr(args, "workspace_dir", None)
    resolved_workspace = resolve_workspace_dir(workspace_dir)
    os.makedirs(resolved_workspace, exist_ok=True)

    # Resolve the exact strategy once and pass it through preprocessing. This
    # both avoids re-reading a malformed config and ensures retained settings
    # describe the values that were actually applied.
    cleaning_strategy_settings = None
    if cleaning_mode == "basic":
        cleaning_strategy_settings = deepcopy(
            app_config.get(
                "basic_strategy_settings",
                APP_CONFIG_DEFAULTS["basic_strategy_settings"],
            )
        )
    elif cleaning_mode == "speechbrain":
        cleaning_strategy_settings = deepcopy(
            app_config.get(
                "speechbrain_strategy_settings",
                APP_CONFIG_DEFAULTS["speechbrain_strategy_settings"],
            )
        )

    preparation_kwargs = {"already_resolved": True}
    if workspace_dir is not None:
        preparation_kwargs["workspace_dir"] = workspace_dir

    if cleaning_strategy_settings is None:
        transcription_audio_path, input_audio = prepare_transcription_audio(
            input_path,
            cleaning_mode,
            **preparation_kwargs,
        )
    else:
        transcription_audio_path, input_audio = prepare_transcription_audio(
            input_path,
            cleaning_mode,
            strategy_settings=cleaning_strategy_settings,
            **preparation_kwargs,
        )
    logging.info(f"Prepared transcription audio at {transcription_audio_path} using cleaning mode '{cleaning_mode}'.")

    if getattr(args, "save_cleaning_mode", False) and explicit_cleaning_mode is not None:
        try:
            persist_default_cleaning_mode(cleaning_mode, already_resolved=True)
        except Exception as e:
            logging.exception(f"Could not persist cleaning mode '{cleaning_mode}': {str(e)}")

    # Get the total duration of the audio in milliseconds
    total_duration_ms = len(input_audio)

    # Generate the segments to process based on the checkpoints or segments provided
    segments_to_process = []
    if checkpoints:
        segments_to_process = generate_segments_from_checkpoints(checkpoints, total_duration_ms)
    elif segments:
        segments_to_process = parse_segments(segments, total_duration_ms)
    else:
        # If no segments/checkpoints, process entire audio
        segments_to_process = [(0, total_duration_ms)]
    segments_to_process = sorted(
        segments_to_process,
        key=lambda segment_range: (segment_range[0], segment_range[1]),
    )

    segment_kwargs = {}
    if workspace_dir is not None:
        segment_kwargs["workspace_dir"] = workspace_dir
    segmented_run = process_audio_segments(
        input_audio,
        segments_to_process,
        audio_language,
        transcriber,
        **segment_kwargs,
    )
    segmentation_mode = "checkpoints" if checkpoints else "segments" if segments else "full"
    recorded_strategy_settings = deepcopy(cleaning_strategy_settings or {})
    return TranscriptionRun(
        run_id=getattr(args, "run_id", "current-run"),
        source_media_id=getattr(args, "source_media_id", input_path),
        model_spec=model_spec,
        language=segmented_run.language,
        preprocessing_settings={
            "cleaning_mode": cleaning_mode,
            "strategy_settings": recorded_strategy_settings,
        },
        segmentation_settings={
            "mode": segmentation_mode,
            "requested_value": checkpoints or segments,
            "ranges_ms": [
                {"start_ms": start_ms, "end_ms": end_ms}
                for start_ms, end_ms in segments_to_process
            ],
        },
        decoding_settings={
            "requested_language": "auto" if audio_language is None else audio_language,
            "applied_provider_options": {"language": audio_language},
            "selected_transcription_profile": effective_profile.to_dict(),
        },
        segments=segmented_run.segments,
    )
