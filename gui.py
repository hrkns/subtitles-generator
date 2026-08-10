import sys
import os
import subprocess
import importlib
import json
import logging
import time
from pathlib import Path
from threading import Lock
from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import QApplication, QWidget, QVBoxLayout, QPushButton, QTextEdit, QLabel, QFileDialog, QMessageBox, QComboBox, QCheckBox, QScrollArea
from PyQt5.QtCore import pyqtSignal, QObject, QThread
from config import RETAINED_RUNS_DIR
from modules import (
    GenerationArtifactStore,
    READINESS_RESULT_PREFIX,
    SUPPORTED_DEVICE_OPTIONS,
    TranscriptionProfile,
    compatibility_transcription_profile,
    load_app_config,
    resolve_transcription_profile,
    update_app_config,
)


SUPPORTED_CLEANING_MODES = ("off", "basic", "speechbrain")
DEFAULT_CLEANING_MODE = "off"
SCRIPT_WORKER_SHUTDOWN_TIMEOUT_MS = 1000
SPEECHBRAIN_VALIDATION_SHUTDOWN_TIMEOUT_MS = 1000
TRANSCRIPTION_VALIDATION_SHUTDOWN_TIMEOUT_MS = 1000
CLEANING_PERFORMANCE_WARNING = (
    "Audio cleanup performance is still unstable and may vary depending on the platform where it is executed."
)
SPEECHBRAIN_ENHANCEMENT_MODULE = "speechbrain.inference.enhancement"
DEFAULT_AUDIO_LANGUAGE = "en"
PREFERRED_PROFILE_LABEL = "Preferred"
COMPATIBILITY_PROFILE_LABEL = "Compatibility (tiny / auto device / English)"
COMMON_BUILT_IN_MODELS = (
    "tiny",
    "tiny.en",
    "base",
    "base.en",
    "small",
    "small.en",
    "medium",
    "medium.en",
    "large-v1",
    "large-v2",
    "large-v3",
    "large",
    "large-v3-turbo",
    "turbo",
)
DEFAULT_OUTPUT_WARNING = (
    "Warning: No output file selected. A default file named "
    "<selected-language>_<timestamp>.srt will be generated in the same folder "
    "as the input file, based on the selected transcription language."
)


def retained_run_store():
    """Return the local retained-run store without loading transcription code."""

    return GenerationArtifactStore(RETAINED_RUNS_DIR)


def build_default_output_path(input_path, language_code=DEFAULT_AUDIO_LANGUAGE, timestamp_ms=None):
    if timestamp_ms is None:
        timestamp_ms = int(time.time() * 1000)

    output_filename = f"{language_code}_{timestamp_ms}.srt"
    return os.path.join(os.path.dirname(input_path), output_filename)


def output_language_label(language):
    """Return a filesystem-safe label for the selected language mode."""

    normalized = "".join(
        character if character.isalnum() or character in {"-", "_"} else "_"
        for character in str(language).strip().lower()
    ).strip("_")
    return normalized or DEFAULT_AUDIO_LANGUAGE


def model_resource_guidance(model_name):
    normalized_model = str(model_name).strip().lower()
    family = normalized_model.removesuffix(".en")
    if family.startswith(("tiny", "base")):
        resources = "lower memory use and faster inference, with a lower potential accuracy ceiling"
    elif family.startswith("small"):
        resources = "moderate memory and compute use, balancing speed and potential accuracy"
    elif family.startswith(("medium", "large", "turbo")):
        resources = "higher memory and compute use; generation can be substantially slower on CPU"
    else:
        resources = "resource needs reported by the installed Whisper provider"

    english_only = " This .en model is English-only." if normalized_model.endswith(".en") else ""
    return (
        f"Resource guidance: {model_name or 'the selected model'} has {resources}.{english_only} "
        "Selecting or validating a model does not download it. Starting generation may download "
        "uncached model assets."
    )


def validate_transcription_runtime_ready(profile, *, process_started=None):
    """Run readiness in a non-Qt child process and return its guidance."""

    resolved_profile = resolve_transcription_profile(profile)
    probe_script = Path(__file__).resolve().parent / "modules" / "transcription_readiness.py"
    process = subprocess.Popen(
        [sys.executable, str(probe_script)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if process_started is not None:
        process_started(process)
    stdout, stderr = process.communicate(input=resolved_profile.to_json())

    result = None
    for line in reversed(stdout.splitlines()):
        if not line.startswith(READINESS_RESULT_PREFIX):
            continue
        try:
            candidate = json.loads(line[len(READINESS_RESULT_PREFIX):])
        except json.JSONDecodeError as error:
            raise RuntimeError(
                "Transcription readiness returned malformed result data."
            ) from error
        if (
            not isinstance(candidate, dict)
            or not isinstance(candidate.get("ready"), bool)
            or not isinstance(candidate.get("message"), str)
        ):
            raise RuntimeError(
                "Transcription readiness returned an invalid result structure."
            )
        result = candidate
        break

    if result is None:
        detail = stderr.strip() or stdout.strip() or f"exit code {process.returncode}"
        raise RuntimeError(f"Transcription readiness probe failed: {detail}")
    if not result["ready"]:
        raise RuntimeError(result["message"])
    return result["message"]


def is_missing_requested_module(error, requested_module):
    missing_name = getattr(error, "name", None)
    if missing_name is not None:
        return missing_name == requested_module or requested_module.startswith(f"{missing_name}.")

    message = str(error)
    module_parts = requested_module.split(".")
    requested_module_names = [".".join(module_parts[:index]) for index in range(1, len(module_parts) + 1)]
    return any(
        f"No module named '{module_name}'" in message or f'No module named "{module_name}"' in message
        for module_name in requested_module_names
    )


def is_speechbrain_dependency_available():
    try:
        importlib.import_module(SPEECHBRAIN_ENHANCEMENT_MODULE)
        return True
    except ModuleNotFoundError as e:
        if is_missing_requested_module(e, SPEECHBRAIN_ENHANCEMENT_MODULE):
            return False

        logging.warning(
            f"SpeechBrain dependencies are installed but a subdependency failed during import; runtime validation will report details. Error: {e}"
        )
        return True
    except Exception as e:
        logging.warning(
            f"SpeechBrain dependencies are installed but failed during import; runtime validation will report details. Error: {e}"
        )
        return True


def validate_speechbrain_runtime_ready():
    try:
        process_input_module = importlib.import_module("process_input")
        process_input_module.load_speechbrain_enhancer()
    except Exception as e:
        raise RuntimeError(
            f"SpeechBrain enhancement is unavailable: {str(e)}"
        ) from e


class SpeechBrainRuntimeValidationWorker(QObject):
    finished = pyqtSignal(bool, str)

    def __init__(self):
        super().__init__()
        self.cancelled = False

    def cancel(self):
        self.cancelled = True

    def run(self):
        if self.cancelled:
            self.finished.emit(False, "SpeechBrain readiness check was cancelled.")
            return
        try:
            validate_speechbrain_runtime_ready()
        except Exception as e:
            self.finished.emit(False, str(e))
            return

        if self.cancelled:
            self.finished.emit(False, "SpeechBrain readiness check was cancelled.")
            return
        self.finished.emit(True, "")


class TranscriptionRuntimeValidationWorker(QObject):
    finished = pyqtSignal(int, bool, str)

    def __init__(self, request_token, profile):
        super().__init__()
        self.request_token = request_token
        self.profile = resolve_transcription_profile(profile)
        self.cancelled = False
        self.probeProcess = None
        self.probeProcessLock = Lock()

    def cancel(self):
        with self.probeProcessLock:
            self.cancelled = True
            process = self.probeProcess
        try:
            if process is not None and process.poll() is None:
                process.terminate()
        except OSError:
            logging.debug(
                "Transcription readiness probe exited while cancellation was requested.",
                exc_info=True,
            )

    def register_probe_process(self, process):
        with self.probeProcessLock:
            self.probeProcess = process
            cancelled = self.cancelled
        try:
            if cancelled and process.poll() is None:
                process.terminate()
        except OSError:
            logging.debug(
                "Transcription readiness probe exited during startup cancellation.",
                exc_info=True,
            )

    def emit_cancelled(self):
        self.finished.emit(
            self.request_token,
            False,
            "Transcription readiness check was cancelled.",
        )

    def run(self):
        if self.cancelled:
            self.emit_cancelled()
            return
        try:
            message = validate_transcription_runtime_ready(
                self.profile,
                process_started=self.register_probe_process,
            )
        except Exception as e:
            if self.cancelled:
                self.emit_cancelled()
                return
            self.finished.emit(self.request_token, False, str(e))
            return
        finally:
            with self.probeProcessLock:
                self.probeProcess = None

        if self.cancelled:
            self.emit_cancelled()
            return
        self.finished.emit(self.request_token, True, message)


class Worker(QObject):
    output = pyqtSignal(str)
    finished = pyqtSignal()

    def __init__(self, command):
        super().__init__()
        self.command = command
        self.process = None
        self.return_code = None
        self.failure_message = None
        self.cancelled = False

    def run(self):
        self.return_code = None
        self.failure_message = None
        if self.cancelled:
            self.finished.emit()
            return
        try:
            # Run the command in a subprocess and emit its output
            self.process = subprocess.Popen(self.command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
            # Cancellation can arrive while Popen is starting, before the
            # process handle is assigned.  Honor that request immediately once
            # the handle becomes available.
            try:
                if self.cancelled and self.process.poll() is None:
                    self.process.terminate()
            except OSError:
                logging.debug(
                    "Subtitle generation process exited during startup cancellation.",
                    exc_info=True,
                )

            for stdout_line in iter(self.process.stdout.readline, ""):
                self.output.emit(stdout_line)

            self.process.stdout.close()
            self.return_code = self.process.wait()
            if self.return_code and not self.cancelled:
                raise subprocess.CalledProcessError(self.return_code, self.command)
        except Exception as e:
            if not self.cancelled:
                logging.exception("Script execution failed.")
                self.failure_message = f"Script execution failed: {str(e)}"
                self.output.emit(self.failure_message)
        finally:
            self.finished.emit()

    def is_running(self):
        return self.process is not None and self.process.poll() is None

    def stop(self):
        process = self.process
        # Record cancellation when Popen has not assigned the process yet so
        # run() can terminate it immediately after startup.
        if process is None:
            self.cancelled = True
            return

        try:
            # The child may have exited while its queued finished signal is
            # still waiting for the GUI thread. Preserve that real outcome.
            if process.poll() is not None:
                return

            self.cancelled = True
            process.terminate()
        except OSError:
            logging.debug(
                "Subtitle generation process exited while cancellation was requested.",
                exc_info=True,
            )

    def kill(self):
        process = self.process
        if process is None:
            self.cancelled = True
            return

        try:
            if process.poll() is not None:
                return

            self.cancelled = True
            process.kill()
        except OSError:
            logging.debug(
                "Subtitle generation process exited before forced shutdown.",
                exc_info=True,
            )

class SubtitlesGeneratorGUI(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Subtitles Generator")
        self.resize(600, 720)
        self.setWindowIcon(QIcon('./assets/img/icon.png'))

        layout = QVBoxLayout()

        # Setup UI components
        self.label = QLabel("Select an audio/video file to generate subtitles.")
        layout.addWidget(self.label)

        self.btnSelectFile = QPushButton("Select File")
        self.btnSelectFile.clicked.connect(self.select_file)
        layout.addWidget(self.btnSelectFile)

        self.selectedFileLabel = QLabel("Selected File: None")
        layout.addWidget(self.selectedFileLabel)

        self.outputPathLabel = QLabel("Output File: Not Set")
        layout.addWidget(self.outputPathLabel)

        self.outputSelectionWarningLabel = QLabel(DEFAULT_OUTPUT_WARNING)
        if hasattr(self.outputSelectionWarningLabel, "setWordWrap"):
            self.outputSelectionWarningLabel.setWordWrap(True)
        layout.addWidget(self.outputSelectionWarningLabel)

        self.btnSelectOutput = QPushButton("Select Output File")
        self.btnSelectOutput.clicked.connect(self.select_output_file)
        layout.addWidget(self.btnSelectOutput)

        self.transcriptionProfileTitleLabel = QLabel("Transcription Profile")
        layout.addWidget(self.transcriptionProfileTitleLabel)

        self.transcriptionProfileComboBox = QComboBox()
        self.transcriptionProfileComboBox.addItems(
            [PREFERRED_PROFILE_LABEL, COMPATIBILITY_PROFILE_LABEL]
        )
        layout.addWidget(self.transcriptionProfileComboBox)

        self.languageTitleLabel = QLabel("Language (Whisper code/name, or auto)")
        layout.addWidget(self.languageTitleLabel)

        self.languageComboBox = QComboBox()
        self.languageComboBox.setEditable(True)
        self.languageComboBox.addItems([DEFAULT_AUDIO_LANGUAGE, "auto"])
        layout.addWidget(self.languageComboBox)

        self.modelTitleLabel = QLabel("Built-in Whisper Model")
        layout.addWidget(self.modelTitleLabel)

        self.modelComboBox = QComboBox()
        self.modelComboBox.setEditable(True)
        self.modelComboBox.addItems(list(COMMON_BUILT_IN_MODELS))
        self.modelComboBox.currentTextChanged.connect(self.update_model_resource_guidance)
        layout.addWidget(self.modelComboBox)

        self.deviceTitleLabel = QLabel("Inference Device")
        layout.addWidget(self.deviceTitleLabel)

        self.deviceComboBox = QComboBox()
        self.deviceComboBox.setEditable(True)
        self.deviceComboBox.addItems(list(SUPPORTED_DEVICE_OPTIONS))
        layout.addWidget(self.deviceComboBox)

        self.modelResourceGuidanceLabel = QLabel("")
        if hasattr(self.modelResourceGuidanceLabel, "setWordWrap"):
            self.modelResourceGuidanceLabel.setWordWrap(True)
        layout.addWidget(self.modelResourceGuidanceLabel)

        self.transcriptionReadinessStatusLabel = QLabel(
            "Transcription readiness: Settings have not been checked for this run."
        )
        if hasattr(self.transcriptionReadinessStatusLabel, "setWordWrap"):
            self.transcriptionReadinessStatusLabel.setWordWrap(True)
        layout.addWidget(self.transcriptionReadinessStatusLabel)
        self.languageComboBox.currentTextChanged.connect(
            self.mark_transcription_settings_unchecked
        )
        self.modelComboBox.currentTextChanged.connect(
            self.mark_transcription_settings_unchecked
        )
        self.deviceComboBox.currentTextChanged.connect(
            self.mark_transcription_settings_unchecked
        )

        self.saveTranscriptionProfileCheckBox = QCheckBox(
            "Save these transcription settings as the preferred profile after validation"
        )
        layout.addWidget(self.saveTranscriptionProfileCheckBox)

        self.cleaningModeTitleLabel = QLabel("Cleaning Mode")
        layout.addWidget(self.cleaningModeTitleLabel)

        self.cleaningModeComboBox = QComboBox()
        self.cleaningModeComboBox.addItems(list(SUPPORTED_CLEANING_MODES))
        self.cleaningModeComboBox.currentTextChanged.connect(self.update_cleaning_mode_status)
        layout.addWidget(self.cleaningModeComboBox)

        self.cleaningModeStatusLabel = QLabel("")
        if hasattr(self.cleaningModeStatusLabel, "setWordWrap"):
            self.cleaningModeStatusLabel.setWordWrap(True)
        layout.addWidget(self.cleaningModeStatusLabel)

        self.autoApplyCleaningModeCheckBox = QCheckBox("Auto-apply preferred cleaning mode on startup")
        layout.addWidget(self.autoApplyCleaningModeCheckBox)

        self.saveCleaningModeCheckBox = QCheckBox("Save selected cleaning mode as default for future runs")
        layout.addWidget(self.saveCleaningModeCheckBox)

        self.retainRunCheckBox = QCheckBox(
            "Retain this run's reproducible artifacts (source media is not copied)"
        )
        layout.addWidget(self.retainRunCheckBox)

        self.retainedRunsTitleLabel = QLabel("Retained Runs")
        layout.addWidget(self.retainedRunsTitleLabel)

        self.retainedRunsComboBox = QComboBox()
        layout.addWidget(self.retainedRunsComboBox)

        self.btnRefreshRetainedRuns = QPushButton("Refresh Retained Runs")
        self.btnRefreshRetainedRuns.clicked.connect(self.refresh_retained_runs)
        layout.addWidget(self.btnRefreshRetainedRuns)

        self.btnInspectRetainedRun = QPushButton("Inspect Selected Run")
        self.btnInspectRetainedRun.clicked.connect(self.inspect_selected_retained_run)
        layout.addWidget(self.btnInspectRetainedRun)

        self.btnViewRetainedDraft = QPushButton("View Immutable Draft")
        self.btnViewRetainedDraft.clicked.connect(self.view_selected_retained_draft)
        layout.addWidget(self.btnViewRetainedDraft)

        self.btnDeleteRetainedRun = QPushButton("Delete Selected Run")
        self.btnDeleteRetainedRun.clicked.connect(self.delete_selected_retained_run)
        layout.addWidget(self.btnDeleteRetainedRun)

        self.logTextEdit = QTextEdit()
        layout.addWidget(self.logTextEdit)

        self.generationStatusLabel = QLabel("Generation status: Ready")
        if hasattr(self.generationStatusLabel, "setWordWrap"):
            self.generationStatusLabel.setWordWrap(True)
        layout.addWidget(self.generationStatusLabel)

        self.btnRunScript = QPushButton('Generate Subtitles')
        self.btnRunScript.clicked.connect(self.run_script)
        layout.addWidget(self.btnRunScript)

        self.btnCancelScript = QPushButton('Cancel')
        self.btnCancelScript.clicked.connect(self.cancel_script)
        self.btnCancelScript.hide()  # Initially hidden
        layout.addWidget(self.btnCancelScript)

        self.contentWidget = QWidget()
        self.contentWidget.setLayout(layout)
        self.scrollArea = QScrollArea()
        self.scrollArea.setWidgetResizable(True)
        self.scrollArea.setWidget(self.contentWidget)
        windowLayout = QVBoxLayout()
        windowLayout.addWidget(self.scrollArea)
        self.setLayout(windowLayout)

        self.outputPath = ""
        self.outputPathIsDefault = False
        self.selectedFile = ""
        self.lastGenerationSucceeded = None
        self.lastGenerationError = None

        self.launchRequestCounter = 0
        self.activeLaunchRequestToken = None
        self.pendingTranscriptionProfile = None
        self.launchStage = None
        self.transcriptionValidationWorker = None
        self.transcriptionValidationThread = None

        self.appConfigLoadError = None
        try:
            self.appConfig = load_app_config()
        except Exception as e:
            self.appConfig = {}
            self.appConfigLoadError = (
                "Could not load application configuration; using the compatibility "
                f"profile for this session. {str(e)}"
            )
            logging.warning(self.appConfigLoadError)
            self.logTextEdit.append(self.appConfigLoadError)
        try:
            self.preferredTranscriptionProfile = resolve_transcription_profile(
                self.appConfig.get("preferred_transcription_profile")
            )
        except Exception as e:
            self.preferredTranscriptionProfile = compatibility_transcription_profile()
            self.appConfigLoadError = (
                "Could not load the preferred transcription profile; using the "
                f"compatibility profile for this session. {str(e)}"
            )
            logging.warning(self.appConfigLoadError)
            self.logTextEdit.append(self.appConfigLoadError)
        self.lastInputPath = self.appConfig.get("last_input_path", "")
        self.lastOutputPath = self.appConfig.get("last_output_path", "")
        self.speechbrainDependencyAvailable = is_speechbrain_dependency_available()
        self.speechbrainValidationWorker = None
        self.speechbrainValidationThread = None
        self.isClosing = False
        self.autoApplyCleaningModeCheckBox.setChecked(self.appConfig.get("auto_apply_cleaning_mode", False))
        self.cleaningModeComboBox.setCurrentText(self.resolve_initial_cleaning_mode())
        self.saveCleaningModeCheckBox.setChecked(False)
        self.saveTranscriptionProfileCheckBox.setChecked(False)
        self.retainRunCheckBox.setChecked(False)
        self.transcriptionProfileComboBox.currentTextChanged.connect(
            self.apply_selected_transcription_profile
        )
        self.apply_selected_transcription_profile(PREFERRED_PROFILE_LABEL)
        if self.appConfigLoadError:
            self.transcriptionReadinessStatusLabel.setText(self.appConfigLoadError)
        self.update_cleaning_mode_status(self.cleaningModeComboBox.currentText())

    def resolve_initial_cleaning_mode(self):
        saved_mode = self.appConfig.get("preferred_cleaning_mode")
        should_preselect_saved_mode = self.appConfig.get("auto_apply_cleaning_mode", False)

        if should_preselect_saved_mode and saved_mode in SUPPORTED_CLEANING_MODES:
            return saved_mode

        return DEFAULT_CLEANING_MODE

    def selected_base_transcription_profile(self):
        if self.transcriptionProfileComboBox.currentText() == COMPATIBILITY_PROFILE_LABEL:
            return compatibility_transcription_profile()
        return self.preferredTranscriptionProfile

    def apply_selected_transcription_profile(self, selected_profile_label):
        if selected_profile_label == COMPATIBILITY_PROFILE_LABEL:
            profile = compatibility_transcription_profile()
        else:
            profile = self.preferredTranscriptionProfile

        self.languageComboBox.setCurrentText(profile.language)
        self.modelComboBox.setCurrentText(profile.model)
        self.deviceComboBox.setCurrentText(profile.device)
        self.transcriptionReadinessStatusLabel.setText(
            "Transcription readiness: Settings have not been checked for this run."
        )
        self.update_model_resource_guidance(profile.model)

    def selected_transcription_profile(self):
        return resolve_transcription_profile(
            self.selected_base_transcription_profile(),
            model=self.modelComboBox.currentText(),
            device=self.deviceComboBox.currentText(),
            language=self.languageComboBox.currentText(),
        )

    def update_model_resource_guidance(self, selected_model):
        self.modelResourceGuidanceLabel.setText(
            model_resource_guidance(selected_model)
        )

    def mark_transcription_settings_unchecked(self, _selected_value):
        if getattr(self, "launchStage", None) not in {
            "transcription-readiness",
            "speechbrain-readiness",
            "generation",
        }:
            self.transcriptionReadinessStatusLabel.setText(
                "Transcription readiness: Settings have not been checked for this run."
            )

    def update_app_config_safely(self, app_config_updates, error_prefix=None, show_in_log=False):
        try:
            self.appConfig = update_app_config(app_config_updates)
            return True
        except Exception as e:
            error_message = error_prefix or "Could not persist application configuration."
            full_error_message = f"{error_message} {str(e)}"
            logging.warning(full_error_message)
            if show_in_log:
                self.logTextEdit.append(full_error_message)
            return False

    def update_cleaning_mode_status(self, selected_mode):
        if selected_mode == "speechbrain":
            if self.speechbrainDependencyAvailable:
                self.cleaningModeStatusLabel.setText(
                    "SpeechBrain enhancement dependencies are available. Model readiness will be validated before launch, and the first run may download model assets.\n"
                    + CLEANING_PERFORMANCE_WARNING
                )
            else:
                self.cleaningModeStatusLabel.setText(
                    "SpeechBrain enhancement is unavailable. Install the optional SpeechBrain dependencies before using this mode.\n"
                    + CLEANING_PERFORMANCE_WARNING
                )
        elif selected_mode == "basic":
            self.cleaningModeStatusLabel.setText(
                "Basic cleaning uses the lightweight built-in preprocessing chain.\n"
                + CLEANING_PERFORMANCE_WARNING
            )
        else:
            self.cleaningModeStatusLabel.setText(
                "Off uses the normalized working WAV without additional cleaning."
            )

    def build_command(self, profile=None):
        effective_profile = resolve_transcription_profile(
            profile if profile is not None else self.selected_transcription_profile()
        )
        command = [
            sys.executable,
            "main.py",
            "--input",
            self.selectedFile,
            "--output",
            self.outputPath,
            "--checkpoints",
            "30s",
            "--cleaning-mode",
            self.cleaningModeComboBox.currentText(),
            "--transcription-profile-json",
            effective_profile.to_json(),
        ]

        if self.retainRunCheckBox.isChecked():
            command.append("--retain-run")

        return command

    def selected_retained_run_id(self):
        return self.retainedRunsComboBox.currentText().strip()

    def refresh_retained_runs(self):
        """Refresh the local retained-run list without initializing a model."""

        try:
            summaries = retained_run_store().list_runs()
        except Exception as error:
            self.logTextEdit.append(
                f"Could not list retained runs: {str(error)}"
            )
            return False

        self.retainedRunsComboBox.clear()
        self.retainedRunsComboBox.addItems(
            [summary.run_id for summary in summaries]
        )
        if not summaries:
            self.logTextEdit.append("No retained runs were found.")
        else:
            self.logTextEdit.append(
                f"Found {len(summaries)} retained run(s). Select one to inspect, view, or delete."
            )
            for summary in summaries:
                detail = (
                    f"{summary.run_id}: {summary.state}; source={summary.source_path or 'unknown'}"
                )
                if summary.error:
                    detail += f"; error={summary.error}"
                self.logTextEdit.append(detail)
        return True

    def inspect_selected_retained_run(self):
        run_id = self.selected_retained_run_id()
        if not run_id:
            self.logTextEdit.append("Select a retained run to inspect.")
            return False
        try:
            details = retained_run_store().inspect_run_details(run_id)
        except Exception as error:
            self.logTextEdit.append(
                f"Could not inspect retained run '{run_id}': {str(error)}"
            )
            return False
        self.logTextEdit.append(
            json.dumps(details, ensure_ascii=False, indent=2, sort_keys=True)
        )
        return True

    def view_selected_retained_draft(self):
        run_id = self.selected_retained_run_id()
        if not run_id:
            self.logTextEdit.append("Select a retained run to view its draft.")
            return False
        try:
            draft = retained_run_store().read_immutable_draft(run_id)
        except Exception as error:
            self.logTextEdit.append(
                f"Could not view retained draft for '{run_id}': {str(error)}"
            )
            return False
        self.logTextEdit.append(f"Immutable generated draft for {run_id}:")
        self.logTextEdit.append(draft)
        return True

    def delete_selected_retained_run(self):
        run_id = self.selected_retained_run_id()
        if not run_id:
            self.logTextEdit.append("Select a retained run to delete.")
            return False
        reply = QMessageBox.question(
            self,
            "Delete Retained Run",
            f"Permanently delete retained run {run_id}? This cannot be undone.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if reply != QMessageBox.Yes:
            return False
        try:
            retained_run_store().delete_run(run_id)
        except Exception as error:
            self.logTextEdit.append(
                f"Could not delete retained run '{run_id}': {str(error)}"
            )
            return False
        self.logTextEdit.append(f"Deleted retained run {run_id}.")
        self.refresh_retained_runs()
        return True

    def persist_runtime_preferences(self):
        return self.update_app_config_safely(
            {
                "last_input_path": self.lastInputPath,
                "last_output_path": self.lastOutputPath,
                "auto_apply_cleaning_mode": self.autoApplyCleaningModeCheckBox.isChecked(),
            }
        )

    def persist_preferred_cleaning_mode(self):
        return self.update_app_config_safely(
            {
                "preferred_cleaning_mode": self.cleaningModeComboBox.currentText(),
                "auto_apply_cleaning_mode": self.autoApplyCleaningModeCheckBox.isChecked(),
            },
            error_prefix="Could not save preferred cleaning settings.",
            show_in_log=True,
        )

    def persist_preferred_transcription_profile(self, profile):
        resolved_profile = resolve_transcription_profile(profile)
        persisted = self.update_app_config_safely(
            {"preferred_transcription_profile": resolved_profile.to_dict()},
            error_prefix="Could not save preferred transcription profile.",
            show_in_log=True,
        )
        if persisted:
            self.preferredTranscriptionProfile = resolved_profile
        return persisted

    def validate_selected_cleaning_mode(self):
        selected_mode = self.cleaningModeComboBox.currentText()

        if selected_mode != "speechbrain":
            return True

        if not self.speechbrainDependencyAvailable:
            self.logTextEdit.append(
                "SpeechBrain enhancement is unavailable. Install the optional SpeechBrain dependencies before running with this mode."
            )
            return False

        return True

    def should_validate_speechbrain_runtime_before_launch(self):
        if self.cleaningModeComboBox.currentText() != "speechbrain":
            return False

        return self.appConfig.get("speechbrain_strategy_settings", {}).get("validate_runtime_before_launch", True)

    def set_execution_controls_disabled(self, disabled):
        for control in (
            self.btnRunScript,
            self.btnSelectFile,
            self.btnSelectOutput,
            self.cleaningModeComboBox,
            self.autoApplyCleaningModeCheckBox,
            self.saveCleaningModeCheckBox,
            self.transcriptionProfileComboBox,
            self.languageComboBox,
            self.modelComboBox,
            self.deviceComboBox,
            self.saveTranscriptionProfileCheckBox,
            self.retainRunCheckBox,
            self.retainedRunsComboBox,
            self.btnRefreshRetainedRuns,
            self.btnInspectRetainedRun,
            self.btnViewRetainedDraft,
            self.btnDeleteRetainedRun,
        ):
            if hasattr(control, "setDisabled"):
                control.setDisabled(disabled)

    def start_qthread_worker(self, worker, finished_signal):
        thread = QThread(self)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        finished_signal.connect(lambda *_args: thread.quit())
        if hasattr(worker, "deleteLater"):
            finished_signal.connect(lambda *_args: worker.deleteLater())
        if hasattr(thread, "deleteLater"):
            thread.finished.connect(thread.deleteLater)
        thread.start()
        return thread

    def start_transcription_runtime_validation(self, request_token, profile):
        self.launchStage = "transcription-readiness"
        self.logTextEdit.append("Checking transcription settings and runtime readiness...")
        self.transcriptionReadinessStatusLabel.setText(
            "Transcription readiness: Checking model, language, and device without loading a model..."
        )
        self.generationStatusLabel.setText("Generation status: Checking readiness")
        self.set_execution_controls_disabled(True)
        self.btnCancelScript.show()

        self.transcriptionValidationWorker = TranscriptionRuntimeValidationWorker(
            request_token,
            profile,
        )
        self.transcriptionValidationWorker.finished.connect(
            self.transcription_runtime_validation_finished
        )
        self.transcriptionValidationThread = self.start_qthread_worker(
            self.transcriptionValidationWorker,
            self.transcriptionValidationWorker.finished,
        )

    def transcription_runtime_validation_finished(
        self,
        request_token,
        is_ready,
        message,
    ):
        if (
            self.isClosing
            or request_token != self.activeLaunchRequestToken
            or self.launchStage != "transcription-readiness"
        ):
            return

        self.transcriptionValidationWorker = None
        self.transcriptionValidationThread = None

        if not is_ready:
            failure_message = f"Transcription settings are not ready: {message}"
            self.logTextEdit.append(failure_message)
            self.transcriptionReadinessStatusLabel.setText(failure_message)
            self.generationStatusLabel.setText("Generation status: Readiness failed")
            self.activeLaunchRequestToken = None
            self.pendingTranscriptionProfile = None
            self.launchStage = None
            self.set_execution_controls_disabled(False)
            self.btnCancelScript.hide()
            return

        self.logTextEdit.append(f"Transcription settings are ready. {message}")
        self.transcriptionReadinessStatusLabel.setText(
            f"Transcription readiness: Ready. {message}"
        )

        if self.should_validate_speechbrain_runtime_before_launch():
            self.start_speechbrain_runtime_validation(request_token)
            return

        self.start_script_execution(request_token)

    def start_speechbrain_runtime_validation(self, request_token=None):
        if request_token is None:
            request_token = self.activeLaunchRequestToken
        self.launchStage = "speechbrain-readiness"
        self.logTextEdit.append("Validating SpeechBrain enhancement availability...")
        self.cleaningModeStatusLabel.setText(
            "Validating SpeechBrain enhancement runtime readiness. The first run may download model assets.\n"
            + CLEANING_PERFORMANCE_WARNING
        )
        self.set_execution_controls_disabled(True)
        self.btnCancelScript.show()

        self.speechbrainValidationWorker = SpeechBrainRuntimeValidationWorker()
        self.speechbrainValidationWorker.finished.connect(
            lambda is_ready, message, token=request_token:
                self.speechbrain_runtime_validation_finished(is_ready, message, token)
        )
        self.speechbrainValidationThread = self.start_qthread_worker(
            self.speechbrainValidationWorker,
            self.speechbrainValidationWorker.finished,
        )

    def speechbrain_runtime_validation_finished(
        self,
        is_ready,
        message,
        request_token=None,
    ):
        if request_token is None:
            request_token = self.activeLaunchRequestToken
        if self.isClosing:
            self.speechbrainValidationWorker = None
            self.speechbrainValidationThread = None
            return
        if (
            request_token != self.activeLaunchRequestToken
            or self.launchStage != "speechbrain-readiness"
        ):
            return


        self.speechbrainValidationWorker = None
        self.speechbrainValidationThread = None

        if not is_ready:
            self.logTextEdit.append(message)
            self.cleaningModeStatusLabel.setText(f"{message}\n" + CLEANING_PERFORMANCE_WARNING)
            self.generationStatusLabel.setText("Generation status: Readiness failed")
            self.activeLaunchRequestToken = None
            self.pendingTranscriptionProfile = None
            self.launchStage = None
            self.set_execution_controls_disabled(False)
            self.btnCancelScript.hide()
            return

        self.logTextEdit.append("SpeechBrain enhancement is ready.")
        self.cleaningModeStatusLabel.setText(
            "SpeechBrain enhancement runtime is ready.\n"
            + CLEANING_PERFORMANCE_WARNING
        )
        self.start_script_execution(request_token)

    def select_file(self):
        # File selection dialog
        file_name, _ = QFileDialog.getOpenFileName(self, "Select File", self.lastInputPath, "Audio/Video Files (*.mp3 *.wav *.mp4 *.avi)")
        if file_name:
            self.selectedFile = file_name
            self.selectedFileLabel.setText(f"Selected File: {file_name}")
            self.lastInputPath = os.path.dirname(file_name)
            self.persist_runtime_preferences()

    def select_output_file(self):
        # Output file selection dialog
        options = QFileDialog.Options()
        options |= QFileDialog.DontUseNativeDialog
        file_name, _ = QFileDialog.getSaveFileName(self, "Select Output File", self.lastOutputPath, "Subtitle Files (*.srt)", options=options)
        if file_name:
            if not file_name.endswith('.srt'):
                file_name += '.srt'
            self.outputPath = file_name
            self.outputPathIsDefault = False
            self.outputPathLabel.setText(f"Output File: {file_name}")
            self.outputSelectionWarningLabel.setText("")
            self.lastOutputPath = os.path.dirname(file_name)
            self.persist_runtime_preferences()

    def stop_speechbrain_runtime_validation(self):
        if self.speechbrainValidationThread is None:
            return

        if self.speechbrainValidationWorker is not None and hasattr(
            self.speechbrainValidationWorker, "cancel"
        ):
            self.speechbrainValidationWorker.cancel()
        if hasattr(self.speechbrainValidationThread, "requestInterruption"):
            self.speechbrainValidationThread.requestInterruption()
        self.speechbrainValidationThread.quit()
        stopped = self.speechbrainValidationThread.wait(SPEECHBRAIN_VALIDATION_SHUTDOWN_TIMEOUT_MS)
        if stopped is False:
            logging.warning(
                "SpeechBrain runtime validation did not stop within "
                f"{SPEECHBRAIN_VALIDATION_SHUTDOWN_TIMEOUT_MS}ms; terminating validation thread."
            )
            if hasattr(self.speechbrainValidationThread, "terminate"):
                self.speechbrainValidationThread.terminate()
                self.speechbrainValidationThread.wait(SPEECHBRAIN_VALIDATION_SHUTDOWN_TIMEOUT_MS)

        self.speechbrainValidationWorker = None
        self.speechbrainValidationThread = None

    def stop_transcription_runtime_validation(self):
        if self.transcriptionValidationThread is None:
            return

        if self.transcriptionValidationWorker is not None and hasattr(
            self.transcriptionValidationWorker, "cancel"
        ):
            self.transcriptionValidationWorker.cancel()
        if hasattr(self.transcriptionValidationThread, "requestInterruption"):
            self.transcriptionValidationThread.requestInterruption()
        self.transcriptionValidationThread.quit()
        stopped = self.transcriptionValidationThread.wait(
            TRANSCRIPTION_VALIDATION_SHUTDOWN_TIMEOUT_MS
        )
        if stopped is False:
            logging.warning(
                "Transcription runtime validation did not stop within "
                f"{TRANSCRIPTION_VALIDATION_SHUTDOWN_TIMEOUT_MS}ms; terminating validation thread."
            )
            if hasattr(self.transcriptionValidationThread, "terminate"):
                self.transcriptionValidationThread.terminate()
                self.transcriptionValidationThread.wait(
                    TRANSCRIPTION_VALIDATION_SHUTDOWN_TIMEOUT_MS
                )

        self.transcriptionValidationWorker = None
        self.transcriptionValidationThread = None

    def closeEvent(self, event):
        generation_is_active = (
            hasattr(self, "worker")
            and (
                self.worker.is_running()
                or getattr(self, "launchStage", None) == "generation"
            )
        )
        if generation_is_active:
            reply = QMessageBox.question(self, 'Message',
                                        "Are you sure to quit? The running process will be stopped.",
                                        QMessageBox.Yes | QMessageBox.No, QMessageBox.No)

            if reply == QMessageBox.Yes:
                self.worker.stop()
                self.thread.quit()
                stopped = self.thread.wait(SCRIPT_WORKER_SHUTDOWN_TIMEOUT_MS)
                if stopped is False:
                    logging.warning(
                        "Subtitle generation worker did not stop within "
                        f"{SCRIPT_WORKER_SHUTDOWN_TIMEOUT_MS}ms; forcing worker shutdown."
                    )
                    if hasattr(self.worker, "kill"):
                        self.worker.kill()
                        stopped = self.thread.wait(SCRIPT_WORKER_SHUTDOWN_TIMEOUT_MS)
                    if stopped is False and hasattr(self.thread, "terminate"):
                        self.thread.terminate()
                        self.thread.wait(SCRIPT_WORKER_SHUTDOWN_TIMEOUT_MS)
            else:
                event.ignore()
                return

        self.isClosing = True
        self.activeLaunchRequestToken = None
        self.launchStage = None
        self.stop_transcription_runtime_validation()
        self.stop_speechbrain_runtime_validation()
        self.persist_runtime_preferences()
        super().closeEvent(event)

    def start_script_execution(self, request_token=None):
        if request_token is not None and request_token != self.activeLaunchRequestToken:
            return
        profile = self.pendingTranscriptionProfile or self.selected_transcription_profile()
        self.persist_runtime_preferences()

        if self.saveCleaningModeCheckBox.isChecked():
            self.persist_preferred_cleaning_mode()
        if self.saveTranscriptionProfileCheckBox.isChecked():
            self.persist_preferred_transcription_profile(profile)

        self.logTextEdit.append("Running script...")
        self.lastGenerationSucceeded = None
        self.lastGenerationError = None
        self.generationStatusLabel.setText("Generation status: Running")
        self.launchStage = "generation"

        # Disable the run button and show the cancel button
        self.set_execution_controls_disabled(True)
        self.btnCancelScript.show()

        # Prepare and start the script execution thread
        command = self.build_command(profile)
        self.worker = Worker(command)
        self.worker.output.connect(self.logTextEdit.append)
        self.worker.finished.connect(self.script_finished)
        self.thread = self.start_qthread_worker(self.worker, self.worker.finished)

    def run_script(self):
        # Check for file selection
        if not self.selectedFile:
            self.logTextEdit.append("No input file selected.")
            return

        # Clear the log text edit and initialize it back
        self.logTextEdit.clear()

        try:
            selected_profile = self.selected_transcription_profile()
        except Exception as e:
            self.logTextEdit.append(f"Invalid transcription profile: {str(e)}")
            return

        if not self.outputPath or self.outputPathIsDefault:
            self.outputPath = build_default_output_path(
                self.selectedFile,
                language_code=output_language_label(selected_profile.language),
            )
            self.outputPathIsDefault = True
            self.outputPathLabel.setText(f"Output File: {self.outputPath} (default)")
            self.outputSelectionWarningLabel.setText(
                "Warning: No output file was selected. The default output file will be generated at: "
                f"{self.outputPath}"
            )
            self.logTextEdit.append(
                "No output file selected. Subtitles will be generated at the default location: "
                f"{self.outputPath}"
            )

        if not self.validate_selected_cleaning_mode():
            return

        self.launchRequestCounter += 1
        self.activeLaunchRequestToken = self.launchRequestCounter
        self.pendingTranscriptionProfile = selected_profile
        self.start_transcription_runtime_validation(
            self.activeLaunchRequestToken,
            selected_profile,
        )

    def cancel_script(self):
        if self.launchStage == "transcription-readiness":
            self.activeLaunchRequestToken = None
            self.launchStage = None
            self.pendingTranscriptionProfile = None
            self.stop_transcription_runtime_validation()
            self.logTextEdit.append("Transcription readiness check cancelled.")
            self.transcriptionReadinessStatusLabel.setText(
                "Transcription readiness: Cancelled."
            )
            self.generationStatusLabel.setText("Generation status: Cancelled before launch")
            self.set_execution_controls_disabled(False)
            self.btnCancelScript.hide()
            return

        if self.launchStage == "speechbrain-readiness":
            self.activeLaunchRequestToken = None
            self.launchStage = None
            self.pendingTranscriptionProfile = None
            self.stop_speechbrain_runtime_validation()
            self.logTextEdit.append("SpeechBrain readiness check cancelled.")
            self.generationStatusLabel.setText("Generation status: Cancelled before launch")
            self.set_execution_controls_disabled(False)
            self.btnCancelScript.hide()
            return

        if hasattr(self, "worker"):
            self.worker.stop()

    def script_finished(self):
        failure_message = getattr(self.worker, "failure_message", None)
        if getattr(self.worker, "cancelled", False):
            self.lastGenerationSucceeded = False
            self.lastGenerationError = None
            self.generationStatusLabel.setText("Generation status: Cancelled")
        elif failure_message:
            self.lastGenerationSucceeded = False
            self.lastGenerationError = failure_message
            self.generationStatusLabel.setText(f"Generation status: Failed. {failure_message}")
        else:
            self.lastGenerationSucceeded = True
            self.lastGenerationError = None
            self.generationStatusLabel.setText("Generation status: Completed successfully")

        # Re-enable the run button and hide the cancel button
        self.activeLaunchRequestToken = None
        self.pendingTranscriptionProfile = None
        self.launchStage = None
        self.retainRunCheckBox.setChecked(False)
        self.set_execution_controls_disabled(False)
        self.btnCancelScript.hide()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    demo = SubtitlesGeneratorGUI()
    demo.show()
    sys.exit(app.exec_())
