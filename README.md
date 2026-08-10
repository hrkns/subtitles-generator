# Subtitles Generator

Subtitles Generator is a versatile tool designed to generate subtitles (SRT files) from audio files or video files. It leverages advanced processing to interpret audio content and create time-stamped subtitles suitable for various applications. This tool is built on the **[`whisper_timestamped`](https://github.com/linto-ai/whisper-timestamped)** package and now includes a user-friendly graphical user interface (GUI) for easier operation.

## Features

- Support for guaranteed input in MP3 and WAV audio files, plus MP4 and AVI video files.
- Optional audio preprocessing modes in both the CLI and GUI: `off`, `basic`, and `speechbrain`.
- Customizable checkpoints for subtitle segments.
- Ability to specify specific audio segments for processing.
- Language specification for the audio content.
- Versioned transcription profiles with language, built-in Whisper model, and device controls in both the CLI and GUI.
- Opt-in, checksummed retained-run bundles with CLI and GUI inspection, immutable-draft viewing, and deletion.
- Control over the output file path and naming.
- Graphical User Interface (GUI) for simplified operation.

## Requirements

- Python 3.13.1 or higher

## Installation

- This application relies on **[`whisper_timestamped`](https://github.com/linto-ai/whisper-timestamped)** for transcription and still depends on its external system prerequisites where applicable. The validated transcription pair is pinned to `whisper-timestamped==1.15.9` and `openai-whisper==20250625`. Refer to the upstream installation instructions if you need help with system-level setup such as FFmpeg.

- Clone this repository or download the source code. Install the default runtime dependencies by running either `install_dependencies.cmd` or `install_dependencies.sh`.
  - This base install now covers the core transcription stack plus the default `off` and `basic` cleaning modes.

- To enable the optional `speechbrain` cleaning mode, install the heavier enhancement stack by running either `install_speechbrain_dependencies.cmd` or `install_speechbrain_dependencies.sh`.
  - This optional install adds the SpeechBrain inference backend used by `--cleaning-mode speechbrain`.
  - The optional stack is pinned in `requirements-speechbrain.txt` to `speechbrain==1.1.0`, `torch==2.11.0`, and `torchaudio==2.11.0` so repeated installs do not drift across incompatible Torch/Torchaudio wheel combinations.
  - If you need a CUDA-specific Torch build, install a matching `torch`/`torchaudio` pair from the official PyTorch install matrix and keep both packages on the same version.
  - The application detects when this optional backend is missing and reports that `speechbrain` is unavailable instead of falling back silently or failing ambiguously.
  - Downloaded model assets are cached under `audio_cache/` and are not required when using `off` or `basic`.

- For local development and test execution, install the additional dependencies by running `install_dev_dependencies.cmd` or `install_dev_dependencies.sh`.

## Usage

The application can be used in two ways: through the command line or via the graphical user interface (GUI).

### Using the GUI

For a more user-friendly experience, especially for those not comfortable with command-line operations, the Subtitles Generator includes a GUI. To open the GUI, run:

```
python gui.py
```

In the GUI, you can set the input and output paths, select a transcription profile, and override its language, built-in model, device, or cleaning mode for one run. Click `Generate Subtitles` to validate the selected transcription settings without blocking the window and then start subtitle creation.

The GUI now includes:

- a cleaning-mode selector with `off`, `basic`, and `speechbrain`
- `Preferred` and `Compatibility` transcription-profile choices
- editable language and built-in model controls plus `auto`, `cpu`, `cuda`, and `mps` device choices
- qualitative model-resource and cache guidance before generation
- a non-blocking readiness check that validates the installed provider, model name, language, and device without loading or downloading model weights
- a checkbox to save the visible language/model/device values as the preferred profile after validation
- an auto-apply checkbox that controls whether the preferred cleaning mode is preselected on startup
- a checkbox to save the selected mode as the default for future runs
- a status message that explains the selected mode and warns when `speechbrain` is unavailable
- a pre-launch validation step for `speechbrain` that checks the real enhancer can be prepared before the generation subprocess starts
- an explicit generation status that distinguishes running, successful, and failed subprocesses
- an unchecked per-run retention option; source media is hashed and referenced but is not copied
- retained-run controls to refresh, inspect, view the verified immutable generated draft, and delete a selected bundle after confirmation

![Alt text](assets/img/gui.png)

The screenshot illustrates the core generation controls; current builds place the additional retained-run controls in the same scrollable window.

### Using the Command Line

The application can also be initiated with specific parameters detailed below:

#### Mandatory Arguments:

- `-i` or `--input`: The path to the input audio file in a supported audio format or supported video format. This argument is required for generation; retained-run management commands do not require it.
  - The input is normalized into an internal WAV working file before segmentation and transcription.
  - You can leave cleaning disabled with `off`, use the default lightweight `basic` mode after the base install, or enable the optional heavier `speechbrain` mode after running the separate SpeechBrain installer.
  - Guaranteed supported input extensions are listed in the [Supported Input Formats](#supported-input-formats) section.

#### Optional Arguments:

- `-o` or `--output`: The path where the SRT file will be saved. If only a directory path is provided, the application will save the output with a default name. If not provided at all, then the output location will be the same one as the input.

- `-c` or `--checkpoints`: Specific times (checkpoints) for subtitle segmentation, provided in a comma-separated list in the format `hh:mm:ss` or a single value in format `{number}{s|m|h}` (for example, `5h` for expressing checkpoints every five hours). Hours and minutes are optional in the `hh:mm:ss` format. Checkpoints usage increase the accuracy of the final result. This is something related to how [`whisper_timestamped`](https://github.com/linto-ai/whisper-timestamped) package works and we hope to solve it in the future so this input is no longer required.

- `-s` or `--segments`: Specific segments of the audio file to process, provided in the format start-end (e.g., 00:50-13:57) or a single value in format `{number}{s|m|h}` (for example, `5h` for expressing segments of five hours each). Segments are used for re-generate subtitles for the specified intervals and these results can either be put in a new SRT file or merged into an existing one with the merge flag (`-m` or `--merge`).

- `-m` or `--merge`: Merge the output of the process into an existing SRT file either indicated with the output input flag or implicitly inferred from the input path.

- `-l` or `--language`: The language of the audio content. Use a Whisper language code or name, or use `auto` to ask Whisper to detect the language. Supported languages and how the Whisper AI models perform for each one can be found [here](https://github.com/openai/whisper#available-models-and-languages). An explicit value overrides the saved preferred profile for that run.

- `--model`: A built-in model name reported by the installed Whisper provider, such as `tiny`, `base`, `small`, `medium`, or a supported English/turbo variant. Names are validated dynamically before media preprocessing. An explicit value overrides the saved preferred profile; paths and Hugging Face identifiers are intentionally rejected at this stage.

- `--device`: The inference device: `auto`, `cpu`, `cuda`, or `mps`. An explicit value overrides the saved preferred profile. Explicit `cuda` or `mps` requests are capability-checked before preprocessing and fail without falling back when unavailable.

- `--transcription-profile-json`: A complete versioned transcription profile serialized as JSON for the current run. It replaces the saved preferred profile, including `option_groups`, and cannot be combined with `--language`, `--model`, or `--device`. The GUI uses this boundary so readiness and generation receive exactly the same profile. Credential-like option keys are rejected recursively; do not place secrets inside prompt text or other ordinary profile values.

- `--cleaning-mode`: Optional preprocessing mode to apply once to the normalized working audio before segmentation and transcription. Supported values are `off`, `basic`, and `speechbrain`.
  - `off` keeps the normalized working WAV unchanged.
  - `basic` uses the built-in lightweight cleanup chain and does not require extra model downloads.
  - `speechbrain` requires the optional SpeechBrain enhancement dependencies from `install_speechbrain_dependencies.cmd` or `install_speechbrain_dependencies.sh` and a first-run model download.
  - If a saved preferred cleaning mode exists, an explicit `--cleaning-mode` still overrides it for that run.

- `--save-cleaning-mode`: Persist the provided `--cleaning-mode` value as the new default for future runs. This flag requires `--cleaning-mode`.
  - The saved preference is reused on later runs only when `--cleaning-mode` is omitted.

- `--retain-run`: Opt into a durable, reproducible bundle for this generation. Retention is off by default. The source file is streamed to calculate SHA-256 identity and its path is recorded, but its media bytes are not copied into the bundle.

- `--list-retained-runs`: Print retained-run summaries as JSON and exit.

- `--inspect-retained-run RUN_ID`: Validate artifact hashes and schemas, then print the manifest, settings, versions, and canonical raw transcript as JSON before exiting.

- `--show-retained-srt RUN_ID`: Validate and print the immutable generated SRT for a complete run, then exit.

- `--delete-retained-run RUN_ID`: Permanently delete exactly the named retained bundle and exit. Run IDs are validated and deletion is confined to the retained-data root.

The four retained-run management options are mutually exclusive and cannot be combined with generation options or `--version`.

### Examples:

1. Basic usage with mandatory parameters:

```
python main.py -i /path/to/audio.mp3
```

2. Indicating output explicitly:

```
python main.py -i /path/to/audio.mp3 -o /path/to/output.srt
```

3. Including checkpoints in `hh:mm:ss` format:

```
python main.py -i /path/to/audio.mp3 -c 00:30,05:00,10:00
```

4. Including checkpoints in periodic format (every five minutes):

```
python main.py -i /path/to/audio.mp3 -c 5m
```

5. Specifying segments:

```
python main.py -i /path/to/audio.mp3 -s 00:50-13:57
```

6. Specifying segments with periodic format (segments of five minutes each):

```
python main.py -i /path/to/audio.mp3 -s 5m
```

7. Setting the language:

```
python main.py -i /path/to/audio.mp3 -l en
```

To opt into automatic language detection instead:

```
python main.py -i /path/to/audio.mp3 --language auto
```

8. Selecting a larger built-in model on CPU:

```
python main.py -i /path/to/audio.mp3 --model small --device cpu
```

9. Using the lightweight cleaning pipeline:

```
python main.py -i /path/to/audio.mp3 --cleaning-mode basic
```

10. Using the SpeechBrain cleaning pipeline:

```
python main.py -i /path/to/audio.mp3 --cleaning-mode speechbrain
```

11. Saving a preferred cleaning mode for future runs:

```
python main.py -i /path/to/audio.mp3 --cleaning-mode basic --save-cleaning-mode
```

12. Temporarily overriding a saved preferred cleaning mode for one run:

```
python main.py -i /path/to/audio.mp3 --cleaning-mode off
```

13. Retaining a reproducible run:

```
python main.py -i /path/to/audio.mp3 -o /path/to/output.srt --retain-run
```

14. Listing and inspecting retained runs:

```
python main.py --list-retained-runs
python main.py --inspect-retained-run 20260810T120000.000000Z-0123456789abcdef0123456789abcdef
```

15. Viewing a verified immutable draft:

```
python main.py --show-retained-srt 20260810T120000.000000Z-0123456789abcdef0123456789abcdef
```

16. Permanently deleting a retained bundle:

```
python main.py --delete-retained-run 20260810T120000.000000Z-0123456789abcdef0123456789abcdef
```

## Transcription Profiles and Readiness

Application configuration now uses schema version 1. Existing unversioned `.app-config.json` files are migrated in memory without changing their declared path or cleaning settings, and receive a preferred transcription profile equivalent to the compatibility profile. Malformed files and unsupported future schema/profile versions are reported and are not overwritten by preference saves. The CLI and GUI can continue the current run with compatibility defaults while leaving the invalid file untouched; explicit `basic` or `speechbrain` cleaning uses its built-in strategy defaults without re-reading that file.

```json
{
  "profile_version": 1,
  "model": "tiny",
  "device": "auto",
  "language": "en",
  "option_groups": {}
}
```

Effective transcription settings are resolved in this order:

1. a complete `--transcription-profile-json` supplied for the run; the GUI always uses this form
2. otherwise, explicit scalar CLI flags, resolved field by field over the saved preferred profile
3. the saved preferred transcription profile
4. the built-in compatibility profile (`tiny`, `auto`, English, and empty `option_groups`)

Unsaved GUI edits affect only the current generation. Selecting `Compatibility` materializes the complete compatibility profile and clears inherited `option_groups` for that run; selecting `Preferred` reloads and materializes the complete saved profile. The save-profile checkbox persists all visible transcription fields only after readiness validation succeeds.

GUI readiness runs on a worker thread, with the Whisper provider probe isolated in a non-Qt child process for runtime compatibility. It never calls model loading or transcription. The probe checks dynamic built-in model availability, language validity, and explicit device support, then reports whether the provider's expected model file is already cached. If weights are not cached, the explicit `Generate Subtitles` action may allow Whisper to download them when generation actually begins; merely opening the GUI, changing a selector, or running readiness does not download a model. Cancellation and window close terminate an active readiness probe before generation can launch.

## Reproducible Retained Runs

Every generation now uses a unique child beneath `./tmp/`, and cleanup removes only that exact run directory. Stale or concurrent sibling workspaces are not reused or deleted. This isolation applies even when durable retention is disabled.

Retention is explicitly opt-in through `--retain-run` or the unchecked GUI checkbox. Complete bundles are stored beneath `./retained_runs/<run-id>/`, outside temporary storage, and can be copied as portable local exports. The retained path is ignored by Git. No files are uploaded, credential-like profile option keys are rejected, and source media is never copied by default. Users must still avoid embedding secrets in free-form prompts, filenames, or paths.

A version 1 bundle contains:

- `manifest.json`: run ID, lifecycle state, UTC timestamps, source path and streamed SHA-256 identity, artifact paths, sizes, hashes, and failure details
- `raw_transcript.json`: the canonical schema-versioned transcript with millisecond timing and provenance
- `generated.srt`: the immutable draft generated only from that transcript
- `settings.json`: request/output behavior, the complete selected profile, and the model/device/language, cleaning strategy, segmentation ranges, and provider arguments actually applied. Later-compatible profile option groups are preserved as selected metadata and are not mislabeled as applied until a later roadmap item wires them into decoding.
- `versions.json`: application, Python/platform, backend/model, contract/profile, dependency, and formatter versions
- `published.srt`: present only when an existing output was actually merged; `generated.srt` remains the unmerged draft

Files are committed with same-directory atomic replacement. The manifest begins in `partial` and becomes `complete` only after every required artifact is durably written; the complete manifest is the final commit point. The opted-in source is streamed again after transcription and must still match its recorded path, size, modification time, and digest before SRT generation can complete. Requested runs that fail or are interrupted remain inspectable as `failed` or `interrupted`, but cannot be opened as valid drafts or treated as usable benchmark/training data. A hard process termination may leave `partial`, which is likewise non-usable.

Immutability is enforced by the application: a session cannot overwrite an artifact already recorded in its manifest, and all reads validate stored SHA-256 digests. Filesystem administrators can still modify local files, in which case inspection reports an integrity failure. Deletion is irreversible and removes the whole selected bundle, so verify the exact run ID before using the CLI command or confirm the GUI prompt.

## Testing

The repository now includes a `pytest`-based regression suite for stable helper and output-related behavior, with terminal coverage reporting enabled by default.

The current regression net covers the supported MP3, WAV, and video input paths, profile migration and precedence, CLI/GUI setting equivalence, non-blocking readiness and cancellation, the `off`, `basic`, and `speechbrain` cleaning flows, saved preference reuse, and explicit one-run overrides.

The same test suite is also configured to run in GitHub Actions on push and pull request through [.github/workflows/tests.yml](.github/workflows/tests.yml).

Install the development dependencies if you have not already done so: `install_dev_dependencies.cmd` or `install_dev_dependencies.sh`.

Run the current automated tests with:

```
python -m pytest
```

If you want terminal coverage plus an HTML coverage report as well, run:

```
python -m pytest --cov=. --cov-report=term-missing:skip-covered --cov-report=html
```

To make this workflow an actual branch gate, configure the GitHub repository branch protection rules to require the `Pytest` check before merge.

The current suite focuses on deterministic helper logic and output-path/time handling without requiring Whisper, MoviePy, `python-magic`, or real media assets.

An opt-in smoke test can exercise a real, already-cached `tiny` model on CPU. It verifies the provider-derived checkpoint checksum and blocks network access, so it skips rather than downloading a missing or invalid model. On PowerShell:

```
$env:SUBTITLES_RUN_WHISPER_SMOKE="1"
python -m pytest tests/test_whisper_smoke.py -m whisper_smoke
```

On Linux or macOS:

```
SUBTITLES_RUN_WHISPER_SMOKE=1 python -m pytest tests/test_whisper_smoke.py -m whisper_smoke
```

## Canonical Transcription Contract

Provider responses are normalized immediately into application-owned run, segment, and word structures with integer millisecond timings and optional confidence values. One Whisper model instance is loaded per generation run and reused across every application-created audio segment. SRT generation consumes only this canonical contract, keeping provider-specific dictionaries out of formatting and output code.

## Accuracy Evaluation

Use the deterministic evaluator to compare generated subtitles with reviewed references without copying media or transcripts into this repository:

```
python evaluate_accuracy.py /path/to/manifest.json --format json --output /path/to/report.json
```

The version 1 manifest is JSON. Generated and reference SRT paths are resolved relative to the manifest; absolute paths are also supported. The `media` value is retained as source provenance but is not opened by the evaluator. It is copied verbatim into reports, so use a non-sensitive opaque identifier when reports may be shared. Set `group_id` to the complete source recording and keep that group intact in any future train, validation, or evaluation split.

```json
{
  "schema_version": 1,
  "name": "private-review-corpus",
  "entries": [
    {
      "id": "recording-001-full",
      "group_id": "recording-001",
      "media": "opaque-source:recording-001",
      "generated_srt": "generated/recording-001.srt",
      "reference_srt": "references/recording-001.srt",
      "language": "en",
      "reference_kind": "verbatim",
      "manual_edit_minutes": 8.5,
      "media_duration_seconds": 1800
    }
  ]
}
```

Use `reference_kind: "verbatim"` only when the reviewed SRT is a faithful transcript; use `"display"` for editorial or display-oriented subtitles. Text edit distance and subtitle timing/segmentation metrics apply to both kinds, while WER and CER are reported only for `verbatim`. The two correction-effort fields are optional, but must be provided together when used.

The JSON report is stable for unchanged inputs and manifest contents. Invalid manifests, malformed SRT files, or unwritable report paths produce a non-zero command exit. Private corpora can remain anywhere outside the repository; no evaluation media or transcript is included by default.

## Supported Input Formats

The project currently documents and guarantees support for these input file types:

- Audio: `.mp3`, `.wav`
- Video: `.mp4`, `.avi`

The GUI file picker currently exposes exactly those four extensions.

The backend is slightly more permissive than the GUI filter, but only on a best-effort basis:

- Audio input in the CLI is decoded through Pydub (`AudioSegment.from_file`). Additional audio formats may work if the local decoder stack available to Pydub, typically FFmpeg or Libav, can open the file and its codec.
- Video input is identified through `python-magic` using the file MIME type (`video/*`) and then processed through MoviePy for audio extraction. Additional video formats may work if their container and codec are supported by the local MoviePy and FFmpeg setup.

Those additional formats are not currently part of the documented support contract, because behavior depends on which codecs and media backends are installed on the machine running the tool.

All accepted input is normalized into an internal WAV working file before segmentation and transcription.

## Audio Cleaning Status

Automatic audio cleaning is now wired into the CLI preprocessing stage that runs between working-audio normalization and transcription.

The current CLI-supported modes are:

- `off`: use the normalized working WAV without additional cleaning
- `basic`: apply a lightweight Pydub-based cleanup chain
- `speechbrain`: apply SpeechBrain enhancement when its optional dependencies are available
  - This is the heavier optional backend and it requires the optional SpeechBrain install step.
  - If its dependency stack or model assets are unavailable, the application fails explicitly for that run and does not silently fall back.

The CLI can also persist a chosen cleaning mode as the new default for future runs.
If `--cleaning-mode` is omitted, the CLI resolves the effective mode in this order:

- explicit per-run `--cleaning-mode`
- saved default cleaning mode from `./.app-config.json`
- built-in default `off`

An explicit cleaning mode always wins for the current run, even when a saved preference already exists. The saved preference is only reused when no per-run mode is provided.

The GUI now exposes the same cleaning-mode selection and save-default control as the CLI.
When `speechbrain` is selected, the GUI validates both dependency availability and model readiness before execution starts, so first-run model download failures are surfaced before the subprocess begins.
GUI-specific state is now stored in a dedicated local app config file at `./.app-config.json`, which keeps the last used paths, preferred cleaning mode, auto-apply preference, and strategy-specific settings together in one place.

The current implementation target for this branch is documented in [Audio Cleaning Behavior Contract](docs/audio-cleaning-behavior-contract.md). It defines the planned cleaning modes (`off`, `basic`, and `speechbrain`), the precedence between per-run choice and saved defaults, and the rule that unavailable cleaning backends must fail explicitly instead of silently falling back.


## Contributing

Contributions, issues, and feature requests are welcome!

## License

[MIT](LICENSE)
