import argparse

from transcription import SUPPORTED_DEVICE_OPTIONS
from transcription_profiles import TranscriptionProfile, TranscriptionProfileError


def language_argument(value):
  normalized_value = value.strip().lower()
  if not normalized_value:
    raise argparse.ArgumentTypeError("Language must be a Whisper language code/name or 'auto'.")
  return normalized_value


def model_argument(value):
  normalized_value = value.strip().lower()
  if not normalized_value:
    raise argparse.ArgumentTypeError("Model must be a built-in Whisper model name.")
  return normalized_value


def device_argument(value):
  normalized_value = value.strip().lower()
  if not normalized_value:
    raise argparse.ArgumentTypeError("Device must be auto, cpu, cuda, or mps.")
  return normalized_value


def transcription_profile_argument(value):
  try:
    return TranscriptionProfile.from_json(value)
  except TranscriptionProfileError as error:
    raise argparse.ArgumentTypeError(str(error)) from error


def execution_args():
  parser = argparse.ArgumentParser(description="Tool for automatic generation of subtitles provided an audio/video input.")
  parser.add_argument('-v', '--version', action='store_true', help="Prints the version of the tool and exits.")
  parser.add_argument('-i', '--input', type=str, help="Input file path (supported audio file or video file).")
  parser.add_argument('-c', '--checkpoints', type=str, help="Checkpoints, either in comma-separated format hh:mm:ss (hours and minutes optional) or using pattern (ie 5s, 10m, 1h).")
  parser.add_argument('-s', '--segments', type=str, help="Segments to process in start-end format (00:50-13:57) or using pattern (ie 5s, 10m, 1h).")
  parser.add_argument(
    '-l',
    '--language',
    type=language_argument,
    metavar='LANGUAGE',
    help="Language of the audio as a Whisper code/name, or 'auto' to detect it automatically. Overrides the saved profile for this run (compatibility default: en).",
  )
  parser.add_argument(
    '--model',
    type=model_argument,
    metavar='MODEL',
    help="Built-in Whisper model name to use for this run. Overrides the saved profile (compatibility default: tiny).",
  )
  parser.add_argument(
    '--device',
    type=device_argument,
    choices=SUPPORTED_DEVICE_OPTIONS,
    help="Inference device for this run: auto, cpu, cuda, or mps. Overrides the saved profile (compatibility default: auto).",
  )
  parser.add_argument(
    '--transcription-profile-json',
    dest='transcription_profile',
    type=transcription_profile_argument,
    metavar='PROFILE_JSON',
    help="Complete versioned transcription profile for this run. Replaces the saved profile and cannot be combined with --language, --model, or --device.",
  )
  parser.add_argument('--cleaning-mode', type=str, choices=['off', 'basic', 'speechbrain'], help="Optional audio cleaning mode to apply before transcription.")
  parser.add_argument('--save-cleaning-mode', action='store_true', help="Persist the provided --cleaning-mode value as the new default for future runs.")
  parser.add_argument('-o', '--output', type=str, help="Output SRT file path (if no name is given and only a path, then a default name will be used). If not provided at all, then the output location will be the same one as the input.")
  parser.add_argument('-m', '--merge', action='store_true', help='If defined, it includes the new generated subtitles into the existing SRT file defined in the output parameter (if provided).')
  parser.add_argument(
    '--retain-run',
    action='store_true',
    help="Retain this run's reproducible transcript, generated SRT, settings, and manifest. Source media is referenced and hashed but is not copied.",
  )
  management_group = parser.add_mutually_exclusive_group()
  management_group.add_argument(
    '--list-retained-runs',
    action='store_true',
    help='List retained run summaries and exit.',
  )
  management_group.add_argument(
    '--inspect-retained-run',
    metavar='RUN_ID',
    help='Validate and print one retained run manifest, then exit.',
  )
  management_group.add_argument(
    '--show-retained-srt',
    metavar='RUN_ID',
    help='Validate and print the immutable generated SRT for one retained run, then exit.',
  )
  management_group.add_argument(
    '--delete-retained-run',
    metavar='RUN_ID',
    help='Permanently delete exactly one retained run bundle, then exit.',
  )
  args = parser.parse_args()
  if args.transcription_profile is not None and any(
    value is not None for value in (args.language, args.model, args.device)
  ):
    parser.error(
      "--transcription-profile-json cannot be combined with --language, --model, or --device."
    )
  if args.save_cleaning_mode and not args.cleaning_mode:
    parser.error("--save-cleaning-mode requires --cleaning-mode.")
  management_requested = bool(args.list_retained_runs) or any(
    value is not None
    for value in (
      args.inspect_retained_run,
      args.show_retained_srt,
      args.delete_retained_run,
    )
  )
  generation_requested = any(
    value not in (None, False)
    for value in (
      args.input,
      args.checkpoints,
      args.segments,
      args.language,
      args.model,
      args.device,
      args.transcription_profile,
      args.cleaning_mode,
      args.save_cleaning_mode,
      args.output,
      args.merge,
      args.retain_run,
    )
  )
  if management_requested and (generation_requested or args.version):
    parser.error(
      "Retained-run management options cannot be combined with generation options or --version."
    )
  return args
