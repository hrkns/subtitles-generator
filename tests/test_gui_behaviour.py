import logging
from types import SimpleNamespace

import pytest

import gui
import transcription_readiness


BASIC_CLEANING_STATUS = (
    "Basic cleaning uses the lightweight built-in preprocessing chain.\n"
    "Audio cleanup performance is still unstable and may vary depending on the platform where it is executed."
)

SPEECHBRAIN_UNAVAILABLE_STATUS = (
    "SpeechBrain enhancement is unavailable. Install the optional SpeechBrain dependencies before using this mode.\n"
    "Audio cleanup performance is still unstable and may vary depending on the platform where it is executed."
)

SPEECHBRAIN_AVAILABLE_STATUS = (
    "SpeechBrain enhancement dependencies are available. Model readiness will be validated before launch, and the first run may download model assets.\n"
    "Audio cleanup performance is still unstable and may vary depending on the platform where it is executed."
)

COMPATIBILITY_PROFILE = {
    "profile_version": 1,
    "model": "tiny",
    "device": "auto",
    "language": "en",
    "option_groups": {},
}
READINESS_CACHE_UNKNOWN = (
    "Local cache status is unavailable from this provider; starting generation "
    "may download uncached assets."
)


class DummyEvent:
    def __init__(self):
        self.ignored = False

    def ignore(self):
        self.ignored = True


class FakeStdout:
    def __init__(self, lines):
        self._lines = list(lines) + [""]
        self.closed = False

    def readline(self):
        return self._lines.pop(0)

    def close(self):
        self.closed = True


class FakeProcess:
    def __init__(self, lines=None, return_code=0):
        self.stdout = FakeStdout(lines or [])
        self.return_code = return_code
        self.terminated = False
        self.killed = False

    def wait(self):
        return self.return_code

    def poll(self):
        return None if not self.terminated else self.return_code

    def terminate(self):
        self.terminated = True

    def kill(self):
        self.killed = True
        self.terminated = True


class FakeSignal:
    def __init__(self):
        self.callbacks = []

    def connect(self, callback):
        self.callbacks.append(callback)

    def emit(self, *args, **kwargs):
        for callback in list(self.callbacks):
            callback(*args, **kwargs)


class FakeQThread:
    def __init__(self, *_args, wait_results=None, **_kwargs):
        self.started = FakeSignal()
        self.finished = FakeSignal()
        self.started_called = False
        self.quit_called = False
        self.waited = False
        self.wait_timeouts = []
        self.wait_results = list(wait_results) if wait_results is not None else [True]
        self.request_interruption_called = False
        self.terminate_called = False
        self.deleted = False

    def start(self):
        self.started_called = True

    def requestInterruption(self):
        self.request_interruption_called = True

    def quit(self):
        self.quit_called = True
        self.finished.emit()

    def wait(self, timeout=None):
        self.waited = True
        self.wait_timeouts.append(timeout)
        if self.wait_results:
            return self.wait_results.pop(0)
        return True

    def terminate(self):
        self.terminate_called = True

    def deleteLater(self):
        self.deleted = True


class FakeWorkerForGui:
    def __init__(self, command):
        self.command = command
        self.output = FakeSignal()
        self.finished = FakeSignal()
        self.stopped = False
        self.killed = False
        self.thread = None
        self.deleted = False

    def moveToThread(self, thread):
        self.thread = thread

    def run(self):
        return None

    def deleteLater(self):
        self.deleted = True

    def stop(self):
        self.stopped = True

    def kill(self):
        self.killed = True

    def is_running(self):
        return False


class FakeRetainedRunStore:
    def __init__(
        self,
        summaries=(),
        *,
        manifests=None,
        drafts=None,
        failures=None,
    ):
        self.summaries = list(summaries)
        self.manifests = dict(manifests or {})
        self.drafts = dict(drafts or {})
        self.failures = dict(failures or {})
        self.calls = []

    def _record_or_raise(self, operation, run_id=None):
        self.calls.append((operation, run_id))
        error = self.failures.get(operation)
        if error is not None:
            raise error

    def list_runs(self):
        self._record_or_raise("list_runs")
        return tuple(self.summaries)

    def inspect_run_details(self, run_id):
        self._record_or_raise("inspect_run", run_id)
        return self.manifests[run_id]

    def read_immutable_draft(self, run_id):
        self._record_or_raise("read_immutable_draft", run_id)
        return self.drafts[run_id]

    def delete_run(self, run_id):
        self._record_or_raise("delete_run", run_id)
        self.summaries = [
            summary for summary in self.summaries if summary.run_id != run_id
        ]


def build_app_config(**overrides):
    app_config = {
        "last_input_path": "",
        "last_output_path": "",
        "preferred_cleaning_mode": None,
        "auto_apply_cleaning_mode": False,
        "preferred_transcription_profile": COMPATIBILITY_PROFILE.copy(),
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
    }
    app_config.update(overrides)
    return app_config


def create_widget(monkeypatch, app_config=None):
    fake_app_config = build_app_config(**(app_config or {}))
    updates = []

    def fake_update_app_config(app_config_updates):
        fake_app_config.update(app_config_updates)
        updates.append(app_config_updates)
        return fake_app_config.copy()

    monkeypatch.setattr(gui, "load_app_config", lambda: fake_app_config.copy())
    monkeypatch.setattr(gui, "update_app_config", fake_update_app_config)
    monkeypatch.setattr(gui, "is_speechbrain_dependency_available", lambda: False)
    monkeypatch.setattr(
        gui,
        "validate_transcription_runtime_ready",
        lambda _profile, **_kwargs: READINESS_CACHE_UNKNOWN,
    )

    return gui.SubtitlesGeneratorGUI(), updates


def finish_transcription_readiness(widget):
    thread = widget.transcriptionValidationThread
    assert thread is not None
    thread.started.emit()


def test_worker_run_emits_output_and_finished(monkeypatch):
    fake_process = FakeProcess(lines=["line one\n", "line two\n"], return_code=0)
    monkeypatch.setattr(gui.subprocess, "Popen", lambda *args, **kwargs: fake_process)

    worker = gui.Worker(["python", "main.py"])
    output_lines = []
    finished = []
    worker.output.connect(output_lines.append)
    worker.finished.connect(lambda: finished.append(True))

    worker.run()

    assert output_lines == ["line one\n", "line two\n"]
    assert finished == [True]
    assert fake_process.stdout.closed is True
    assert worker.return_code == 0
    assert worker.failure_message is None


def test_worker_run_reports_non_zero_exit_and_finishes(monkeypatch):
    fake_process = FakeProcess(return_code=1)
    monkeypatch.setattr(gui.subprocess, "Popen", lambda *args, **kwargs: fake_process)

    worker = gui.Worker(["python", "main.py"])
    output_lines = []
    finished = []
    worker.output.connect(output_lines.append)
    worker.finished.connect(lambda: finished.append(True))

    worker.run()

    assert len(output_lines) == 1
    assert "Script execution failed:" in output_lines[0]
    assert "returned non-zero exit status 1" in output_lines[0]
    assert finished == [True]
    assert worker.return_code == 1
    assert worker.failure_message == output_lines[0]


def test_worker_run_reports_startup_errors_and_finishes(monkeypatch):
    monkeypatch.setattr(
        gui.subprocess,
        "Popen",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("python executable missing")),
    )

    worker = gui.Worker(["python", "main.py"])
    output_lines = []
    finished = []
    worker.output.connect(output_lines.append)
    worker.finished.connect(lambda: finished.append(True))

    worker.run()

    assert output_lines == ["Script execution failed: python executable missing"]
    assert finished == [True]
    assert worker.return_code is None
    assert worker.failure_message == output_lines[0]


def test_worker_stop_terminates_running_process():
    worker = gui.Worker(["python", "main.py"])
    fake_process = FakeProcess()
    worker.process = fake_process

    worker.stop()

    assert fake_process.terminated is True
    assert worker.cancelled is True


@pytest.mark.parametrize(
    ("return_code", "failure_message", "expected_status"),
    [
        (0, None, "Generation status: Completed successfully"),
        (
            1,
            "Script execution failed: output failed",
            "Generation status: Failed. Script execution failed: output failed",
        ),
    ],
    ids=("success", "failure"),
)
@pytest.mark.parametrize("cancel_method", ["stop", "kill"])
def test_worker_cancellation_preserves_process_outcome_when_finish_callback_is_pending(
    monkeypatch,
    return_code,
    failure_message,
    expected_status,
    cancel_method,
):
    widget, _updates = create_widget(monkeypatch)
    worker = gui.Worker(["python", "main.py"])
    fake_process = FakeProcess(return_code=return_code)
    fake_process.terminated = True
    worker.process = fake_process
    worker.return_code = return_code
    worker.failure_message = failure_message
    widget.worker = worker

    getattr(worker, cancel_method)()
    widget.script_finished()

    assert worker.cancelled is False
    assert widget.generationStatusLabel.text == expected_status


def test_worker_stop_before_run_prevents_subprocess_launch(monkeypatch):
    worker = gui.Worker(["python", "main.py"])
    launches = []
    finished = []
    monkeypatch.setattr(
        gui.subprocess,
        "Popen",
        lambda *_args, **_kwargs: launches.append(True),
    )
    worker.finished.connect(lambda: finished.append(True))

    worker.stop()
    worker.run()

    assert launches == []
    assert finished == [True]
    assert worker.cancelled is True


def test_worker_honors_cancel_requested_while_subprocess_is_starting(monkeypatch):
    worker = gui.Worker(["python", "main.py"])
    fake_process = FakeProcess(return_code=1)

    def start_process(*_args, **_kwargs):
        worker.stop()
        return fake_process

    monkeypatch.setattr(gui.subprocess, "Popen", start_process)

    worker.run()

    assert worker.cancelled is True
    assert fake_process.terminated is True
    assert worker.failure_message is None


def test_worker_kill_kills_running_process():
    worker = gui.Worker(["python", "main.py"])
    fake_process = FakeProcess()
    worker.process = fake_process

    worker.kill()

    assert fake_process.killed is True
    assert worker.cancelled is True


def test_select_file_updates_selected_input_and_config(monkeypatch):
    widget, updates = create_widget(monkeypatch, {"last_input_path": "/old"})
    monkeypatch.setattr(gui.QFileDialog, "getOpenFileName", lambda *args, **kwargs: ("/tmp/input.mp3", ""))

    widget.select_file()

    assert widget.selectedFile == "/tmp/input.mp3"
    assert widget.selectedFileLabel.text == "Selected File: /tmp/input.mp3"
    assert widget.lastInputPath == "/tmp"
    assert updates[-1] == {
        "last_input_path": "/tmp",
        "last_output_path": "",
        "auto_apply_cleaning_mode": False,
    }


def test_select_file_uses_platform_dirname_for_last_input_path(monkeypatch):
    widget, updates = create_widget(monkeypatch)
    selected_path = r"C:\media\input.mp3"
    dirname_calls = []

    def fake_dirname(file_name):
        dirname_calls.append(file_name)
        return r"C:\media"

    monkeypatch.setattr(gui.os.path, "dirname", fake_dirname)
    monkeypatch.setattr(gui.QFileDialog, "getOpenFileName", lambda *args, **kwargs: (selected_path, ""))

    widget.select_file()

    assert dirname_calls == [selected_path]
    assert widget.lastInputPath == r"C:\media"
    assert updates[-1]["last_input_path"] == r"C:\media"


def test_select_output_file_appends_extension_and_updates_config(monkeypatch):
    widget, updates = create_widget(monkeypatch, {"last_output_path": "/old"})
    monkeypatch.setattr(gui.QFileDialog, "getSaveFileName", lambda *args, **kwargs: ("/tmp/output", ""))

    widget.select_output_file()

    assert widget.outputPath == "/tmp/output.srt"
    assert widget.outputPathLabel.text == "Output File: /tmp/output.srt"
    assert widget.outputSelectionWarningLabel.text == ""
    assert widget.lastOutputPath == "/tmp"
    assert updates[-1] == {
        "last_input_path": "",
        "last_output_path": "/tmp",
        "auto_apply_cleaning_mode": False,
    }


def test_select_output_file_uses_platform_dirname_for_last_output_path(monkeypatch):
    widget, updates = create_widget(monkeypatch)
    selected_path = r"C:\media\output"
    dirname_calls = []

    def fake_dirname(file_name):
        dirname_calls.append(file_name)
        return r"C:\media"

    monkeypatch.setattr(gui.os.path, "dirname", fake_dirname)
    monkeypatch.setattr(gui.QFileDialog, "getSaveFileName", lambda *args, **kwargs: (selected_path, ""))

    widget.select_output_file()

    assert dirname_calls == [r"C:\media\output.srt"]
    assert widget.lastOutputPath == r"C:\media"
    assert updates[-1]["last_output_path"] == r"C:\media"


def test_widget_preselects_saved_cleaning_mode_when_enabled(monkeypatch):
    widget, _updates = create_widget(
        monkeypatch,
        {
            "preferred_cleaning_mode": "basic",
            "auto_apply_cleaning_mode": True,
        },
    )

    assert widget.cleaningModeComboBox.currentText() == "basic"
    assert widget.autoApplyCleaningModeCheckBox.isChecked() is True
    assert widget.saveCleaningModeCheckBox.isChecked() is False
    assert widget.cleaningModeStatusLabel.text == BASIC_CLEANING_STATUS


def test_widget_defaults_cleaning_mode_to_off_when_saved_value_is_not_preselected(monkeypatch):
    widget, _updates = create_widget(
        monkeypatch,
        {
            "preferred_cleaning_mode": "basic",
            "auto_apply_cleaning_mode": False,
        },
    )

    assert widget.cleaningModeComboBox.currentText() == "off"
    assert widget.autoApplyCleaningModeCheckBox.isChecked() is False
    assert widget.cleaningModeStatusLabel.text == "Off uses the normalized working WAV without additional cleaning."


def test_widget_loads_saved_preferred_transcription_profile(monkeypatch):
    widget, _updates = create_widget(
        monkeypatch,
        {
            "preferred_transcription_profile": {
                "profile_version": 1,
                "model": "small",
                "device": "cpu",
                "language": "es",
                "option_groups": {"decoding": {"future": True}},
            },
        },
    )

    assert widget.transcriptionProfileComboBox.currentText() == gui.PREFERRED_PROFILE_LABEL
    assert widget.modelComboBox.currentText() == "small"
    assert widget.deviceComboBox.currentText() == "cpu"
    assert widget.languageComboBox.currentText() == "es"
    assert widget.saveTranscriptionProfileCheckBox.isChecked() is False


def test_compatibility_profile_restores_tiny_auto_device_and_english(monkeypatch):
    widget, _updates = create_widget(
        monkeypatch,
        {
            "preferred_transcription_profile": {
                **COMPATIBILITY_PROFILE,
                "model": "small",
                "device": "cpu",
                "language": "es",
            },
        },
    )

    widget.transcriptionProfileComboBox.setCurrentText(gui.COMPATIBILITY_PROFILE_LABEL)

    assert widget.modelComboBox.currentText() == "tiny"
    assert widget.deviceComboBox.currentText() == "auto"
    assert widget.languageComboBox.currentText() == "en"


def test_build_command_uses_current_controls_as_one_run_overrides(monkeypatch):
    widget, _updates = create_widget(monkeypatch)
    widget.selectedFile = "/tmp/input.mp3"
    widget.outputPath = "/tmp/output.srt"
    widget.modelComboBox.setCurrentText("small")
    widget.deviceComboBox.setCurrentText("cpu")
    widget.languageComboBox.setCurrentText("es")

    command = widget.build_command()
    run_profile = gui.TranscriptionProfile.from_json(
        command[command.index("--transcription-profile-json") + 1]
    )

    assert run_profile.to_dict() == {
        **COMPATIBILITY_PROFILE,
        "model": "small",
        "device": "cpu",
        "language": "es",
    }
    assert "--language" not in command
    assert "--model" not in command
    assert "--device" not in command
    assert widget.preferredTranscriptionProfile.to_dict() == COMPATIBILITY_PROFILE


def test_retained_artifacts_are_an_explicit_non_persisted_run_option(monkeypatch):
    widget, updates = create_widget(
        monkeypatch,
        {"retain_run": True},
    )
    widget.selectedFile = "/tmp/input.mp3"
    widget.outputPath = "/tmp/output.srt"

    assert widget.retainRunCheckBox.isChecked() is False
    assert "--retain-run" not in widget.build_command()

    widget.retainRunCheckBox.setChecked(True)
    retained_command = widget.build_command()

    assert retained_command[-1] == "--retain-run"
    assert retained_command.count("--retain-run") == 1

    assert widget.persist_runtime_preferences() is True
    assert updates == [
        {
            "last_input_path": "",
            "last_output_path": "",
            "auto_apply_cleaning_mode": False,
        }
    ]
    assert all(
        "retain" not in setting_name
        for update in updates
        for setting_name in update
    )


def test_retained_run_controls_list_inspect_and_view_unicode_draft(monkeypatch):
    summaries = (
        SimpleNamespace(
            run_id="20260810T120000000000Z-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            state="complete",
            source_path="C:/Música/entrevista.wav",
            error=None,
        ),
        SimpleNamespace(
            run_id="20260810T110000000000Z-bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
            state="failed",
            source_path=None,
            error="decoder stopped",
        ),
    )
    selected_id = summaries[0].run_id
    details = {
        "manifest": {
            "schema_version": 1,
            "run_id": selected_id,
            "state": "complete",
            "source": {"path": "C:/Música/entrevista.wav"},
        },
        "settings": {
            "schema_version": 1,
            "effective": {"model": {"name": "small", "device": "cpu"}},
        },
        "versions": {"schema_version": 1, "application": {"version": "0.1.1"}},
        "raw_transcript": {"segments": [{"text": "¡Qué precisión!"}]},
    }
    draft = "1\n00:00:00,000 --> 00:00:01,000\n¡Qué precisión! 日本語\n"
    store = FakeRetainedRunStore(
        summaries,
        manifests={selected_id: details},
        drafts={selected_id: draft},
    )
    monkeypatch.setattr(gui, "retained_run_store", lambda: store)
    widget, _updates = create_widget(monkeypatch)

    assert widget.refresh_retained_runs() is True
    assert [
        widget.retainedRunsComboBox.itemText(index)
        for index in range(widget.retainedRunsComboBox.count())
    ] == [summary.run_id for summary in summaries]
    assert (
        f"{selected_id}: complete; source=C:/Música/entrevista.wav"
        in widget.logTextEdit.lines
    )
    assert (
        f"{summaries[1].run_id}: failed; source=unknown; error=decoder stopped"
        in widget.logTextEdit.lines
    )

    widget.retainedRunsComboBox.setCurrentText(selected_id)
    assert widget.inspect_selected_retained_run() is True
    assert '"state": "complete"' in widget.logTextEdit.lines[-1]
    assert '"name": "small"' in widget.logTextEdit.lines[-1]
    assert '"version": "0.1.1"' in widget.logTextEdit.lines[-1]
    assert "C:/Música/entrevista.wav" in widget.logTextEdit.lines[-1]
    assert "\\u00fa" not in widget.logTextEdit.lines[-1]

    assert widget.view_selected_retained_draft() is True
    assert widget.logTextEdit.lines[-2:] == [
        f"Immutable generated draft for {selected_id}:",
        draft,
    ]
    assert store.calls == [
        ("list_runs", None),
        ("inspect_run", selected_id),
        ("read_immutable_draft", selected_id),
    ]


def test_retained_run_delete_requires_confirmation_and_refreshes(monkeypatch):
    run_id = "20260810T120000000000Z-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    store = FakeRetainedRunStore(
        (
            SimpleNamespace(
                run_id=run_id,
                state="complete",
                source_path="/tmp/input.wav",
                error=None,
            ),
        )
    )
    monkeypatch.setattr(gui, "retained_run_store", lambda: store)
    widget, _updates = create_widget(monkeypatch)
    assert widget.refresh_retained_runs() is True

    questions = []

    def reject_delete(*args):
        questions.append(args)
        return gui.QMessageBox.No

    monkeypatch.setattr(gui.QMessageBox, "question", reject_delete)

    assert widget.delete_selected_retained_run() is False
    assert not any(operation == "delete_run" for operation, _run_id in store.calls)

    def approve_delete(*args):
        questions.append(args)
        return gui.QMessageBox.Yes

    monkeypatch.setattr(gui.QMessageBox, "question", approve_delete)

    assert widget.delete_selected_retained_run() is True
    assert ("delete_run", run_id) in store.calls
    assert widget.retainedRunsComboBox.count() == 0
    assert f"Deleted retained run {run_id}." in widget.logTextEdit.lines
    assert widget.logTextEdit.lines[-1] == "No retained runs were found."
    assert len(questions) == 2
    assert questions[0][1:3] == (
        "Delete Retained Run",
        f"Permanently delete retained run {run_id}? This cannot be undone.",
    )


@pytest.mark.parametrize(
    ("handler_name", "failed_operation", "expected_message"),
    [
        (
            "refresh_retained_runs",
            "list_runs",
            "Could not list retained runs: store unavailable",
        ),
        (
            "inspect_selected_retained_run",
            "inspect_run",
            "Could not inspect retained run",
        ),
        (
            "view_selected_retained_draft",
            "read_immutable_draft",
            "Could not view retained draft",
        ),
        (
            "delete_selected_retained_run",
            "delete_run",
            "Could not delete retained run",
        ),
    ],
)
def test_retained_run_management_reports_store_errors(
    monkeypatch,
    handler_name,
    failed_operation,
    expected_message,
):
    run_id = "20260810T120000000000Z-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    store = FakeRetainedRunStore(
        failures={failed_operation: RuntimeError("store unavailable")}
    )
    monkeypatch.setattr(gui, "retained_run_store", lambda: store)
    monkeypatch.setattr(
        gui.QMessageBox,
        "question",
        lambda *_args: gui.QMessageBox.Yes,
    )
    widget, _updates = create_widget(monkeypatch)
    widget.retainedRunsComboBox.addItem(run_id)

    assert getattr(widget, handler_name)() is False
    assert expected_message in widget.logTextEdit.lines[-1]
    assert "store unavailable" in widget.logTextEdit.lines[-1]


def test_compatibility_gui_command_round_trips_without_saved_option_groups(
    monkeypatch,
):
    from execution_args import execution_args
    from process_input import resolve_run_transcription_profile

    saved_profile = {
        **COMPATIBILITY_PROFILE,
        "model": "small",
        "device": "cpu",
        "language": "es",
        "option_groups": {"decoding": {"initial_prompt": "Aloy"}},
    }
    widget, updates = create_widget(
        monkeypatch,
        {"preferred_transcription_profile": saved_profile},
    )
    widget.selectedFile = "/tmp/input.mp3"
    widget.outputPath = "/tmp/output.srt"
    widget.transcriptionProfileComboBox.setCurrentText(
        gui.COMPATIBILITY_PROFILE_LABEL
    )

    command = widget.build_command()
    monkeypatch.setattr(gui.sys, "argv", command[1:])

    parsed_args = execution_args()
    resolved_profile = resolve_run_transcription_profile(
        {"preferred_transcription_profile": saved_profile},
        parsed_args,
    )

    assert resolved_profile.to_dict() == COMPATIBILITY_PROFILE
    assert parsed_args.transcription_profile.to_dict() == COMPATIBILITY_PROFILE
    assert "--language" not in command
    assert "--model" not in command
    assert "--device" not in command
    assert widget.preferredTranscriptionProfile.to_dict() == saved_profile
    assert not any("preferred_transcription_profile" in update for update in updates)


def test_preferred_gui_command_materializes_all_option_groups(monkeypatch):
    from execution_args import execution_args

    saved_profile = {
        **COMPATIBILITY_PROFILE,
        "model": "small",
        "device": "cpu",
        "language": "es",
        "option_groups": {
            "decoding": {
                "initial_prompt": "Aloy",
                "temperatures": [0, 0.2],
            }
        },
    }
    widget, _updates = create_widget(
        monkeypatch,
        {"preferred_transcription_profile": saved_profile},
    )
    widget.selectedFile = "/tmp/input.mp3"
    widget.outputPath = "/tmp/output.srt"

    command = widget.build_command()
    monkeypatch.setattr(gui.sys, "argv", command[1:])

    parsed_args = execution_args()

    assert parsed_args.transcription_profile.to_dict() == saved_profile


def test_model_resource_guidance_does_not_claim_selection_downloads_assets(monkeypatch):
    widget, _updates = create_widget(monkeypatch)

    widget.modelComboBox.setCurrentText("medium")

    assert "higher memory and compute" in widget.modelResourceGuidanceLabel.text
    assert "Selecting or validating a model does not download it" in (
        widget.modelResourceGuidanceLabel.text
    )


def test_validate_transcription_readiness_never_loads_or_transcribes(monkeypatch, tmp_path):
    calls = {"available_models": 0, "load_model": 0, "transcribe": 0}

    class Provider:
        _MODELS = {"small": "https://models.invalid/small.pt"}

        @staticmethod
        def available_models():
            calls["available_models"] += 1
            return ["tiny", "small"]

        @staticmethod
        def load_model(*_args, **_kwargs):
            calls["load_model"] += 1
            raise AssertionError("readiness must not load a model")

        @staticmethod
        def load_audio(*_args, **_kwargs):
            raise AssertionError("readiness must not read media")

        @staticmethod
        def transcribe(*_args, **_kwargs):
            calls["transcribe"] += 1
            raise AssertionError("readiness must not transcribe")

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    message = transcription_readiness.validate_transcription_runtime_locally(
        gui.TranscriptionProfile(model=" SMALL ", device=" CPU ", language=" ES "),
        provider=Provider,
    )

    assert calls == {"available_models": 1, "load_model": 0, "transcribe": 0}
    assert "not present" in message
    assert "may download it" in message


def test_validate_transcription_readiness_reports_local_cache_without_loading(monkeypatch, tmp_path):
    cache_dir = tmp_path / "whisper"
    cache_dir.mkdir()
    (cache_dir / "tiny.pt").write_bytes(b"already cached")

    class Provider:
        _MODELS = {"tiny": "https://models.invalid/tiny.pt"}
        available_models = staticmethod(lambda: ["tiny"])
        load_model = staticmethod(
            lambda *_args, **_kwargs: (_ for _ in ()).throw(
                AssertionError("readiness must not load a model")
            )
        )
        load_audio = staticmethod(lambda *_args, **_kwargs: None)
        transcribe = staticmethod(lambda *_args, **_kwargs: None)

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    message = transcription_readiness.validate_transcription_runtime_locally(
        gui.TranscriptionProfile(),
        provider=Provider,
    )

    assert message == "The selected model file is present in the local Whisper cache."


def test_gui_readiness_uses_non_qt_child_process_protocol(monkeypatch):
    result_line = gui.READINESS_RESULT_PREFIX + (
        '{"ready": true, "message": "cached and ready"}'
    )

    class ProbeProcess:
        def __init__(self):
            self.returncode = 0
            self.profile_json = None

        def communicate(self, input=None):
            self.profile_json = input
            return result_line, ""

    probe_process = ProbeProcess()
    launches = []
    monkeypatch.setattr(
        gui.subprocess,
        "Popen",
        lambda command, **kwargs: launches.append((command, kwargs)) or probe_process,
    )

    message = gui.validate_transcription_runtime_ready(gui.TranscriptionProfile())

    assert message == "cached and ready"
    assert launches[0][0][0] == gui.sys.executable
    assert launches[0][0][1].endswith("transcription_readiness.py")
    assert gui.TranscriptionProfile.from_json(probe_process.profile_json) == (
        gui.TranscriptionProfile()
    )


def test_readiness_worker_honors_cancellation_before_runtime_probe(monkeypatch):
    calls = []
    worker = gui.TranscriptionRuntimeValidationWorker(7, gui.TranscriptionProfile())
    results = []
    worker.finished.connect(lambda *args: results.append(args))
    monkeypatch.setattr(
        gui,
        "validate_transcription_runtime_ready",
        lambda profile: calls.append(profile),
    )

    worker.cancel()
    worker.run()

    assert calls == []
    assert results == [(7, False, "Transcription readiness check was cancelled.")]


def test_readiness_worker_terminates_child_when_cancel_arrives_during_startup(
    monkeypatch,
):
    worker = gui.TranscriptionRuntimeValidationWorker(8, gui.TranscriptionProfile())
    results = []

    class ProbeProcess:
        def __init__(self):
            self.terminated = False

        def poll(self):
            return None

        def terminate(self):
            self.terminated = True

    process = ProbeProcess()

    def fake_validate(_profile, *, process_started):
        process_started(process)
        worker.cancel()
        raise RuntimeError("probe terminated")

    monkeypatch.setattr(gui, "validate_transcription_runtime_ready", fake_validate)
    worker.finished.connect(lambda *args: results.append(args))

    worker.run()

    assert process.terminated is True
    assert results == [(8, False, "Transcription readiness check was cancelled.")]


def test_invalid_persisted_device_remains_visible_and_fails_before_launch(monkeypatch):
    widget, _updates = create_widget(
        monkeypatch,
        {
            "preferred_transcription_profile": {
                **COMPATIBILITY_PROFILE,
                "device": "tpu",
            }
        },
    )
    widget.selectedFile = "/tmp/input.mp3"
    widget.outputPath = "/tmp/output.srt"
    monkeypatch.setattr(gui, "QThread", FakeQThread)
    monkeypatch.setattr(
        gui,
        "validate_transcription_runtime_ready",
        lambda profile, **_kwargs: (
            transcription_readiness.validate_transcription_runtime_locally(
                profile,
                provider=object(),
            )
        ),
    )

    widget.run_script()
    finish_transcription_readiness(widget)

    assert widget.deviceComboBox.currentText() == "tpu"
    assert "Unsupported Whisper device 'tpu'" in widget.logTextEdit.lines[-1]
    assert not hasattr(widget, "worker")
    assert widget.btnRunScript.disabled is False


def test_readiness_failure_does_not_start_generation(monkeypatch):
    widget, _updates = create_widget(monkeypatch)
    widget.selectedFile = "/tmp/input.mp3"
    widget.outputPath = "/tmp/output.srt"
    monkeypatch.setattr(gui, "QThread", FakeQThread)
    monkeypatch.setattr(
        gui,
        "validate_transcription_runtime_ready",
        lambda _profile, **_kwargs: (_ for _ in ()).throw(
            RuntimeError("Whisper device 'cuda' is unavailable in this runtime.")
        ),
    )

    widget.run_script()
    finish_transcription_readiness(widget)

    assert widget.logTextEdit.lines[-1] == (
        "Transcription settings are not ready: Whisper device 'cuda' is unavailable in this runtime."
    )
    assert widget.generationStatusLabel.text == "Generation status: Readiness failed"
    assert not hasattr(widget, "worker")


def test_successful_readiness_saves_full_preferred_profile_when_requested(monkeypatch):
    widget, updates = create_widget(
        monkeypatch,
        {
            "preferred_transcription_profile": {
                **COMPATIBILITY_PROFILE,
                "option_groups": {"decoding": {"future_setting": True}},
            }
        },
    )
    widget.selectedFile = "/tmp/input.mp3"
    widget.outputPath = "/tmp/output.srt"
    widget.modelComboBox.setCurrentText("small")
    widget.deviceComboBox.setCurrentText("cpu")
    widget.languageComboBox.setCurrentText("es")
    widget.saveTranscriptionProfileCheckBox.setChecked(True)
    monkeypatch.setattr(gui, "QThread", FakeQThread)

    widget.run_script()
    assert not any("preferred_transcription_profile" in update for update in updates)
    finish_transcription_readiness(widget)

    saved_updates = [
        update["preferred_transcription_profile"]
        for update in updates
        if "preferred_transcription_profile" in update
    ]
    assert saved_updates == [
        {
            "profile_version": 1,
            "model": "small",
            "device": "cpu",
            "language": "es",
            "option_groups": {"decoding": {"future_setting": True}},
        }
    ]


def test_unchecked_one_run_overrides_do_not_replace_preferred_profile(monkeypatch):
    widget, updates = create_widget(monkeypatch)
    widget.selectedFile = "/tmp/input.mp3"
    widget.outputPath = "/tmp/output.srt"
    widget.modelComboBox.setCurrentText("small")
    widget.deviceComboBox.setCurrentText("cpu")
    widget.languageComboBox.setCurrentText("es")
    monkeypatch.setattr(gui, "QThread", FakeQThread)

    widget.run_script()
    finish_transcription_readiness(widget)

    assert not any("preferred_transcription_profile" in update for update in updates)
    command = widget.worker.command
    run_profile = gui.TranscriptionProfile.from_json(
        command[command.index("--transcription-profile-json") + 1]
    )
    assert run_profile.to_dict() == {
        **COMPATIBILITY_PROFILE,
        "model": "small",
        "device": "cpu",
        "language": "es",
    }


def test_default_output_path_reflects_one_run_language(monkeypatch):
    widget, _updates = create_widget(monkeypatch)
    widget.selectedFile = "/tmp/media/input.mp3"
    widget.languageComboBox.setCurrentText("Spanish")
    monkeypatch.setattr(gui.time, "time", lambda: 1784131892.852)
    monkeypatch.setattr(gui, "QThread", FakeQThread)

    widget.run_script()

    assert widget.outputPath == gui.os.path.join(
        "/tmp/media", "spanish_1784131892852.srt"
    )


def test_app_config_load_error_keeps_compatibility_controls_usable(monkeypatch):
    monkeypatch.setattr(
        gui,
        "load_app_config",
        lambda: (_ for _ in ()).throw(RuntimeError("unsupported app config version 99")),
    )
    monkeypatch.setattr(gui, "is_speechbrain_dependency_available", lambda: False)

    widget = gui.SubtitlesGeneratorGUI()

    assert widget.modelComboBox.currentText() == "tiny"
    assert widget.deviceComboBox.currentText() == "auto"
    assert widget.languageComboBox.currentText() == "en"
    assert "unsupported app config version 99" in widget.logTextEdit.lines[-1]
    assert "using the compatibility profile" in widget.transcriptionReadinessStatusLabel.text


def test_build_command_uses_preselected_saved_cleaning_mode(monkeypatch):
    widget, _updates = create_widget(
        monkeypatch,
        {
            "preferred_cleaning_mode": "basic",
            "auto_apply_cleaning_mode": True,
        },
    )
    widget.selectedFile = "/tmp/input.mp3"
    widget.outputPath = "/tmp/output.srt"

    assert widget.build_command() == [
        gui.sys.executable,
        "main.py",
        "--input",
        "/tmp/input.mp3",
        "--output",
        "/tmp/output.srt",
        "--checkpoints",
        "30s",
        "--cleaning-mode",
        "basic",
        "--transcription-profile-json",
        gui.compatibility_transcription_profile().to_json(),
    ]


def test_speechbrain_dependency_available_returns_false_for_missing_module(monkeypatch):
    monkeypatch.setattr(
        gui.importlib,
        "import_module",
        lambda module_name: (_ for _ in ()).throw(ModuleNotFoundError("No module named 'speechbrain'", name="speechbrain")),
    )

    assert gui.is_speechbrain_dependency_available() is False


def test_speechbrain_dependency_available_defers_missing_subdependencies_to_validation(monkeypatch, caplog):
    monkeypatch.setattr(
        gui.importlib,
        "import_module",
        lambda module_name: (_ for _ in ()).throw(ModuleNotFoundError("No module named 'torchaudio'", name="torchaudio")),
    )

    with caplog.at_level(logging.WARNING):
        assert gui.is_speechbrain_dependency_available() is True

    assert "subdependency failed during import" in caplog.text
    assert "runtime validation will report details" in caplog.text
    assert "torchaudio" in caplog.text


def test_speechbrain_dependency_available_defers_runtime_import_errors_to_validation(monkeypatch, caplog):
    monkeypatch.setattr(
        gui.importlib,
        "import_module",
        lambda module_name: (_ for _ in ()).throw(RuntimeError("torchaudio C++ extension mismatch")),
    )

    with caplog.at_level(logging.WARNING):
        assert gui.is_speechbrain_dependency_available() is True

    assert "runtime validation will report details" in caplog.text
    assert "torchaudio C++ extension mismatch" in caplog.text


def test_cleaning_mode_status_reports_unavailable_speechbrain(monkeypatch):
    widget, _updates = create_widget(monkeypatch)

    widget.cleaningModeComboBox.setCurrentText("speechbrain")

    assert widget.cleaningModeStatusLabel.text == SPEECHBRAIN_UNAVAILABLE_STATUS


def test_cleaning_mode_status_reports_runtime_validation_for_available_speechbrain(monkeypatch):
    widget, _updates = create_widget(monkeypatch)
    widget.speechbrainDependencyAvailable = True
    widget.cleaningModeComboBox.setCurrentText("speechbrain")

    assert widget.cleaningModeStatusLabel.text == SPEECHBRAIN_AVAILABLE_STATUS


def test_run_script_requires_input(monkeypatch):
    widget, _updates = create_widget(monkeypatch)

    assert widget.outputSelectionWarningLabel.text == gui.DEFAULT_OUTPUT_WARNING

    widget.run_script()

    assert widget.logTextEdit.lines == ["No input file selected."]
    assert widget.btnRunScript.disabled is False


def test_build_default_output_path_uses_input_directory_language_and_timestamp():
    assert gui.build_default_output_path(
        "/tmp/media/input.mp3",
        language_code="en",
        timestamp_ms=1784131892852,
    ) == gui.os.path.join("/tmp/media", "en_1784131892852.srt")


def test_default_output_warning_describes_selected_language_filename():
    assert "<selected-language>_<timestamp>.srt" in gui.DEFAULT_OUTPUT_WARNING
    assert "based on the selected transcription language" in gui.DEFAULT_OUTPUT_WARNING
    assert "en_<timestamp>.srt" not in gui.DEFAULT_OUTPUT_WARNING


def test_run_script_uses_and_announces_default_output_when_none_is_selected(monkeypatch):
    widget, _updates = create_widget(monkeypatch)
    widget.selectedFile = "/tmp/media/input.mp3"
    monkeypatch.setattr(gui.time, "time", lambda: 1784131892.852)

    created = {}

    def fake_worker_factory(command):
        worker = FakeWorkerForGui(command)
        created["worker"] = worker
        return worker

    monkeypatch.setattr(gui, "Worker", fake_worker_factory)
    monkeypatch.setattr(gui, "QThread", FakeQThread)

    widget.run_script()
    assert "worker" not in created
    finish_transcription_readiness(widget)

    expected_output = gui.os.path.join("/tmp/media", "en_1784131892852.srt")
    assert widget.outputPath == expected_output
    assert widget.outputPathIsDefault is True
    assert widget.outputPathLabel.text == f"Output File: {expected_output} (default)"
    assert widget.outputSelectionWarningLabel.text == (
        "Warning: No output file was selected. The default output file will be generated at: "
        f"{expected_output}"
    )
    assert widget.logTextEdit.lines == [
        f"No output file selected. Subtitles will be generated at the default location: {expected_output}",
        "Checking transcription settings and runtime readiness...",
        f"Transcription settings are ready. {READINESS_CACHE_UNKNOWN}",
        "Running script...",
    ]
    assert created["worker"].command[created["worker"].command.index("--output") + 1] == expected_output


def test_run_script_starts_worker_and_disables_controls(monkeypatch):
    widget, updates = create_widget(monkeypatch)
    widget.selectedFile = "/tmp/input.mp3"
    widget.outputPath = "/tmp/output.srt"
    widget.cleaningModeComboBox.setCurrentText("basic")
    widget.saveCleaningModeCheckBox.setChecked(True)
    widget.autoApplyCleaningModeCheckBox.setChecked(True)

    created = {}

    def fake_worker_factory(command):
        worker = FakeWorkerForGui(command)
        created["worker"] = worker
        return worker

    def fake_thread_factory(*_args, **_kwargs):
        thread = FakeQThread()
        created["thread"] = thread
        return thread

    monkeypatch.setattr(gui, "Worker", fake_worker_factory)
    monkeypatch.setattr(gui, "QThread", fake_thread_factory)

    widget.run_script()
    assert "worker" not in created
    finish_transcription_readiness(widget)

    assert widget.logTextEdit.lines == [
        "Checking transcription settings and runtime readiness...",
        f"Transcription settings are ready. {READINESS_CACHE_UNKNOWN}",
        "Running script...",
    ]
    assert widget.lastGenerationSucceeded is None
    assert widget.lastGenerationError is None
    assert widget.generationStatusLabel.text == "Generation status: Running"
    assert widget.btnRunScript.disabled is True
    assert widget.btnSelectFile.disabled is True
    assert widget.btnSelectOutput.disabled is True
    assert widget.retainRunCheckBox.disabled is True
    assert widget.retainedRunsComboBox.disabled is True
    assert widget.btnRefreshRetainedRuns.disabled is True
    assert widget.btnInspectRetainedRun.disabled is True
    assert widget.btnViewRetainedDraft.disabled is True
    assert widget.btnDeleteRetainedRun.disabled is True
    assert widget.btnCancelScript.visible is True
    assert updates[-2] == {
        "last_input_path": "",
        "last_output_path": "",
        "auto_apply_cleaning_mode": True,
    }
    assert updates[-1] == {
        "preferred_cleaning_mode": "basic",
        "auto_apply_cleaning_mode": True,
    }
    assert created["worker"].command == [
        gui.sys.executable,
        "main.py",
        "--input",
        "/tmp/input.mp3",
        "--output",
        "/tmp/output.srt",
        "--checkpoints",
        "30s",
        "--cleaning-mode",
        "basic",
        "--transcription-profile-json",
        gui.compatibility_transcription_profile().to_json(),
    ]
    assert created["worker"].thread is created["thread"]
    assert created["thread"].started_called is True
    assert created["thread"].started.callbacks == [created["worker"].run]


def test_run_script_blocks_unavailable_speechbrain_before_execution(monkeypatch):
    widget, _updates = create_widget(monkeypatch)
    widget.selectedFile = "/tmp/input.mp3"
    widget.outputPath = "/tmp/output.srt"
    widget.cleaningModeComboBox.setCurrentText("speechbrain")

    widget.run_script()

    assert widget.logTextEdit.lines == [
        "SpeechBrain enhancement is unavailable. Install the optional SpeechBrain dependencies before running with this mode."
    ]
    assert not hasattr(widget, "worker")
    assert widget.btnRunScript.disabled is False


def test_run_script_blocks_speechbrain_when_runtime_validation_fails(monkeypatch):
    widget, _updates = create_widget(monkeypatch)
    widget.speechbrainDependencyAvailable = True
    created = {}

    def fake_thread_factory(*_args, **_kwargs):
        thread = FakeQThread()
        created["validation_thread"] = thread
        return thread

    monkeypatch.setattr(
        gui,
        "validate_speechbrain_runtime_ready",
        lambda: (_ for _ in ()).throw(RuntimeError("SpeechBrain enhancement is unavailable: model download failed")),
    )
    monkeypatch.setattr(gui, "QThread", fake_thread_factory)

    widget.selectedFile = "/tmp/input.mp3"
    widget.outputPath = "/tmp/output.srt"
    widget.cleaningModeComboBox.setCurrentText("speechbrain")

    widget.run_script()

    transcription_thread = created["validation_thread"]
    transcription_thread.started.emit()

    assert widget.logTextEdit.lines == [
        "Checking transcription settings and runtime readiness...",
        f"Transcription settings are ready. {READINESS_CACHE_UNKNOWN}",
        "Validating SpeechBrain enhancement availability...",
    ]
    assert widget.speechbrainValidationWorker.thread is created["validation_thread"]
    assert created["validation_thread"].started.callbacks == [widget.speechbrainValidationWorker.run]
    assert created["validation_thread"].started_called is True
    assert widget.btnRunScript.disabled is True

    created["validation_thread"].started.emit()

    assert widget.logTextEdit.lines == [
        "Checking transcription settings and runtime readiness...",
        f"Transcription settings are ready. {READINESS_CACHE_UNKNOWN}",
        "Validating SpeechBrain enhancement availability...",
        "SpeechBrain enhancement is unavailable: model download failed",
    ]
    assert not hasattr(widget, "worker")
    assert widget.btnRunScript.disabled is False


def test_run_script_validates_speechbrain_then_starts_worker(monkeypatch):
    widget, _updates = create_widget(monkeypatch)
    widget.speechbrainDependencyAvailable = True

    created = {"threads": [], "validation_calls": 0}

    def fake_worker_factory(command):
        worker = FakeWorkerForGui(command)
        created["worker"] = worker
        return worker

    def fake_thread_factory(*_args, **_kwargs):
        thread = FakeQThread()
        created["threads"].append(thread)
        return thread

    def fake_validate_speechbrain_runtime_ready():
        created["validation_calls"] += 1

    monkeypatch.setattr(gui, "validate_speechbrain_runtime_ready", fake_validate_speechbrain_runtime_ready)
    monkeypatch.setattr(gui, "Worker", fake_worker_factory)
    monkeypatch.setattr(gui, "QThread", fake_thread_factory)

    widget.selectedFile = "/tmp/input.mp3"
    widget.outputPath = "/tmp/output.srt"
    widget.cleaningModeComboBox.setCurrentText("speechbrain")

    widget.run_script()

    assert widget.logTextEdit.lines == [
        "Checking transcription settings and runtime readiness..."
    ]
    assert created["validation_calls"] == 0
    assert created["threads"][0].started_called is True
    assert "worker" not in created

    created["threads"][0].started.emit()

    assert widget.logTextEdit.lines == [
        "Checking transcription settings and runtime readiness...",
        f"Transcription settings are ready. {READINESS_CACHE_UNKNOWN}",
        "Validating SpeechBrain enhancement availability...",
    ]
    assert created["validation_calls"] == 0
    assert created["threads"][1].started_called is True

    created["threads"][1].started.emit()

    assert widget.logTextEdit.lines == [
        "Checking transcription settings and runtime readiness...",
        f"Transcription settings are ready. {READINESS_CACHE_UNKNOWN}",
        "Validating SpeechBrain enhancement availability...",
        "SpeechBrain enhancement is ready.",
        "Running script...",
    ]
    assert created["worker"].command == [
        gui.sys.executable,
        "main.py",
        "--input",
        "/tmp/input.mp3",
        "--output",
        "/tmp/output.srt",
        "--checkpoints",
        "30s",
        "--cleaning-mode",
        "speechbrain",
        "--transcription-profile-json",
        gui.compatibility_transcription_profile().to_json(),
    ]
    assert created["validation_calls"] == 1
    assert created["worker"].thread is created["threads"][2]
    assert created["threads"][2].started_called is True


def test_cancel_script_requests_worker_stop_and_waits_for_finished_signal_to_restore_controls(monkeypatch):
    widget, _updates = create_widget(monkeypatch)
    widget.worker = FakeWorkerForGui([])
    widget.btnRunScript.setDisabled(True)
    widget.btnSelectFile.setDisabled(True)
    widget.btnSelectOutput.setDisabled(True)
    widget.btnCancelScript.show()

    widget.cancel_script()

    assert widget.worker.stopped is True
    assert widget.btnRunScript.disabled is True
    assert widget.btnSelectFile.disabled is True
    assert widget.btnSelectOutput.disabled is True
    assert widget.btnCancelScript.visible is True

    widget.script_finished()

    assert widget.btnRunScript.disabled is False
    assert widget.btnSelectFile.disabled is False
    assert widget.btnSelectOutput.disabled is False
    assert widget.btnCancelScript.visible is False


def test_cancel_script_stops_transcription_readiness_and_ignores_stale_success(monkeypatch):
    widget, _updates = create_widget(monkeypatch)
    widget.selectedFile = "/tmp/input.mp3"
    widget.outputPath = "/tmp/output.srt"
    validation_thread = FakeQThread()
    monkeypatch.setattr(gui, "QThread", lambda *_args, **_kwargs: validation_thread)

    widget.run_script()
    request_token = widget.activeLaunchRequestToken
    validation_worker = widget.transcriptionValidationWorker
    widget.cancel_script()

    assert validation_worker.cancelled is True
    assert validation_thread.request_interruption_called is True
    assert validation_thread.quit_called is True
    assert validation_thread.wait_timeouts == [
        gui.TRANSCRIPTION_VALIDATION_SHUTDOWN_TIMEOUT_MS
    ]
    assert widget.transcriptionValidationThread is None
    assert widget.transcriptionValidationWorker is None
    assert widget.btnRunScript.disabled is False
    assert widget.btnCancelScript.visible is False
    assert widget.generationStatusLabel.text == (
        "Generation status: Cancelled before launch"
    )

    widget.transcription_runtime_validation_finished(
        request_token,
        True,
        "stale success",
    )

    assert not hasattr(widget, "worker")


def test_stale_readiness_callback_does_not_clear_a_new_request(monkeypatch):
    widget, _updates = create_widget(monkeypatch)
    current_worker = FakeWorkerForGui([])
    current_thread = FakeQThread()
    widget.activeLaunchRequestToken = 2
    widget.launchStage = "transcription-readiness"
    widget.transcriptionValidationWorker = current_worker
    widget.transcriptionValidationThread = current_thread

    widget.transcription_runtime_validation_finished(1, True, "old result")

    assert widget.transcriptionValidationWorker is current_worker
    assert widget.transcriptionValidationThread is current_thread
    assert widget.activeLaunchRequestToken == 2


def test_cancel_script_stops_speechbrain_readiness_without_starting_generation(monkeypatch):
    widget, _updates = create_widget(monkeypatch)
    widget.speechbrainDependencyAvailable = True
    widget.selectedFile = "/tmp/input.mp3"
    widget.outputPath = "/tmp/output.srt"
    widget.cleaningModeComboBox.setCurrentText("speechbrain")
    threads = []

    def fake_thread_factory(*_args, **_kwargs):
        thread = FakeQThread()
        threads.append(thread)
        return thread

    monkeypatch.setattr(gui, "QThread", fake_thread_factory)

    widget.run_script()
    threads[0].started.emit()
    speechbrain_worker = widget.speechbrainValidationWorker
    widget.cancel_script()

    assert speechbrain_worker.cancelled is True
    assert threads[1].request_interruption_called is True
    assert threads[1].wait_timeouts == [
        gui.SPEECHBRAIN_VALIDATION_SHUTDOWN_TIMEOUT_MS
    ]
    assert widget.speechbrainValidationThread is None
    assert widget.btnRunScript.disabled is False
    assert not hasattr(widget, "worker")


def test_script_finished_exposes_success_state(monkeypatch):
    widget, _updates = create_widget(monkeypatch)
    widget.worker = FakeWorkerForGui([])
    widget.retainRunCheckBox.setChecked(True)

    widget.script_finished()

    assert widget.lastGenerationSucceeded is True
    assert widget.lastGenerationError is None
    assert widget.generationStatusLabel.text == "Generation status: Completed successfully"
    assert widget.retainRunCheckBox.isChecked() is False


def test_script_finished_exposes_failure_state(monkeypatch):
    widget, _updates = create_widget(monkeypatch)
    widget.worker = FakeWorkerForGui([])
    widget.worker.failure_message = "Script execution failed: output failed"

    widget.script_finished()

    assert widget.lastGenerationSucceeded is False
    assert widget.lastGenerationError == "Script execution failed: output failed"
    assert widget.generationStatusLabel.text == (
        "Generation status: Failed. Script execution failed: output failed"
    )


def test_script_finished_exposes_cancelled_state(monkeypatch):
    widget, _updates = create_widget(monkeypatch)
    widget.worker = FakeWorkerForGui([])
    widget.worker.cancelled = True

    widget.script_finished()

    assert widget.lastGenerationSucceeded is False
    assert widget.lastGenerationError is None
    assert widget.generationStatusLabel.text == "Generation status: Cancelled"


def test_close_event_ignores_when_user_declines_running_process(monkeypatch):
    widget, updates = create_widget(monkeypatch)
    worker = FakeWorkerForGui([])
    worker.is_running = lambda: True
    thread = FakeQThread()
    widget.worker = worker
    widget.thread = thread
    event = DummyEvent()

    monkeypatch.setattr(gui.QMessageBox, "question", lambda *args, **kwargs: gui.QMessageBox.No)

    widget.closeEvent(event)

    assert event.ignored is True
    assert worker.stopped is False
    assert thread.waited is False
    assert updates == []


def test_close_event_stops_running_process_and_persists_preferences(monkeypatch):
    widget, updates = create_widget(monkeypatch)
    worker = FakeWorkerForGui([])
    worker.is_running = lambda: True
    thread = FakeQThread()
    widget.worker = worker
    widget.thread = thread
    widget.autoApplyCleaningModeCheckBox.setChecked(True)
    event = DummyEvent()

    monkeypatch.setattr(gui.QMessageBox, "question", lambda *args, **kwargs: gui.QMessageBox.Yes)

    widget.closeEvent(event)

    assert event.ignored is False
    assert worker.stopped is True
    assert worker.killed is False
    assert thread.quit_called is True
    assert thread.waited is True
    assert thread.wait_timeouts == [gui.SCRIPT_WORKER_SHUTDOWN_TIMEOUT_MS]
    assert updates[-1] == {
        "last_input_path": "",
        "last_output_path": "",
        "auto_apply_cleaning_mode": True,
    }


def test_close_event_cancels_generation_during_process_startup(monkeypatch):
    widget, _updates = create_widget(monkeypatch)
    worker = FakeWorkerForGui([])
    thread = FakeQThread()
    widget.worker = worker
    widget.thread = thread
    widget.launchStage = "generation"
    event = DummyEvent()
    monkeypatch.setattr(
        gui.QMessageBox,
        "question",
        lambda *args, **kwargs: gui.QMessageBox.Yes,
    )

    widget.closeEvent(event)

    assert worker.stopped is True
    assert thread.quit_called is True
    assert thread.waited is True


def test_close_event_kills_worker_when_graceful_shutdown_times_out(monkeypatch, caplog):
    widget, _updates = create_widget(monkeypatch)
    worker = FakeWorkerForGui([])
    worker.is_running = lambda: True
    thread = FakeQThread(wait_results=[False, True])
    widget.worker = worker
    widget.thread = thread
    event = DummyEvent()

    monkeypatch.setattr(gui.QMessageBox, "question", lambda *args, **kwargs: gui.QMessageBox.Yes)

    with caplog.at_level(logging.WARNING):
        widget.closeEvent(event)

    assert event.ignored is False
    assert worker.stopped is True
    assert worker.killed is True
    assert thread.terminate_called is False
    assert thread.wait_timeouts == [
        gui.SCRIPT_WORKER_SHUTDOWN_TIMEOUT_MS,
        gui.SCRIPT_WORKER_SHUTDOWN_TIMEOUT_MS,
    ]
    assert "forcing worker shutdown" in caplog.text


def test_close_event_terminates_thread_when_worker_kill_does_not_finish_shutdown(monkeypatch, caplog):
    widget, _updates = create_widget(monkeypatch)
    worker = FakeWorkerForGui([])
    worker.is_running = lambda: True
    thread = FakeQThread(wait_results=[False, False, True])
    widget.worker = worker
    widget.thread = thread
    event = DummyEvent()

    monkeypatch.setattr(gui.QMessageBox, "question", lambda *args, **kwargs: gui.QMessageBox.Yes)

    with caplog.at_level(logging.WARNING):
        widget.closeEvent(event)

    assert worker.stopped is True
    assert worker.killed is True
    assert thread.terminate_called is True
    assert thread.wait_timeouts == [
        gui.SCRIPT_WORKER_SHUTDOWN_TIMEOUT_MS,
        gui.SCRIPT_WORKER_SHUTDOWN_TIMEOUT_MS,
        gui.SCRIPT_WORKER_SHUTDOWN_TIMEOUT_MS,
    ]
    assert "forcing worker shutdown" in caplog.text


def test_close_event_stops_running_transcription_readiness(monkeypatch):
    widget, updates = create_widget(monkeypatch)
    widget.selectedFile = "/tmp/input.mp3"
    widget.outputPath = "/tmp/output.srt"
    validation_thread = FakeQThread()
    monkeypatch.setattr(gui, "QThread", lambda *_args, **_kwargs: validation_thread)
    widget.run_script()
    validation_worker = widget.transcriptionValidationWorker
    event = DummyEvent()

    widget.closeEvent(event)

    assert event.ignored is False
    assert widget.isClosing is True
    assert validation_worker.cancelled is True
    assert validation_thread.request_interruption_called is True
    assert validation_thread.quit_called is True
    assert validation_thread.wait_timeouts == [
        gui.TRANSCRIPTION_VALIDATION_SHUTDOWN_TIMEOUT_MS
    ]
    assert widget.transcriptionValidationThread is None
    assert widget.transcriptionValidationWorker is None
    assert updates[-1] == {
        "last_input_path": "",
        "last_output_path": "",
        "auto_apply_cleaning_mode": False,
    }


def test_close_event_terminates_stalled_transcription_readiness(monkeypatch, caplog):
    widget, _updates = create_widget(monkeypatch)
    widget.selectedFile = "/tmp/input.mp3"
    widget.outputPath = "/tmp/output.srt"
    validation_thread = FakeQThread(wait_results=[False, True])
    monkeypatch.setattr(gui, "QThread", lambda *_args, **_kwargs: validation_thread)
    widget.run_script()
    event = DummyEvent()

    with caplog.at_level(logging.WARNING):
        widget.closeEvent(event)

    assert validation_thread.request_interruption_called is True
    assert validation_thread.terminate_called is True
    assert validation_thread.wait_timeouts == [
        gui.TRANSCRIPTION_VALIDATION_SHUTDOWN_TIMEOUT_MS,
        gui.TRANSCRIPTION_VALIDATION_SHUTDOWN_TIMEOUT_MS,
    ]
    assert "terminating validation thread" in caplog.text


def test_close_event_waits_for_running_speechbrain_validation_thread(monkeypatch):
    widget, updates = create_widget(monkeypatch)
    validation_thread = FakeQThread()
    validation_worker = FakeWorkerForGui([])
    widget.speechbrainValidationThread = validation_thread
    widget.speechbrainValidationWorker = validation_worker
    event = DummyEvent()

    widget.closeEvent(event)

    assert event.ignored is False
    assert widget.isClosing is True
    assert validation_thread.request_interruption_called is True
    assert validation_thread.quit_called is True
    assert validation_thread.waited is True
    assert validation_thread.wait_timeouts == [gui.SPEECHBRAIN_VALIDATION_SHUTDOWN_TIMEOUT_MS]
    assert validation_thread.terminate_called is False
    assert widget.speechbrainValidationThread is None
    assert widget.speechbrainValidationWorker is None
    assert updates[-1] == {
        "last_input_path": "",
        "last_output_path": "",
        "auto_apply_cleaning_mode": False,
    }


def test_close_event_terminates_stalled_speechbrain_validation_thread(monkeypatch, caplog):
    widget, _updates = create_widget(monkeypatch)
    validation_thread = FakeQThread(wait_results=[False, True])
    widget.speechbrainValidationThread = validation_thread
    widget.speechbrainValidationWorker = FakeWorkerForGui([])
    event = DummyEvent()

    with caplog.at_level(logging.WARNING):
        widget.closeEvent(event)

    assert validation_thread.request_interruption_called is True
    assert validation_thread.quit_called is True
    assert validation_thread.terminate_called is True
    assert validation_thread.wait_timeouts == [
        gui.SPEECHBRAIN_VALIDATION_SHUTDOWN_TIMEOUT_MS,
        gui.SPEECHBRAIN_VALIDATION_SHUTDOWN_TIMEOUT_MS,
    ]
    assert "terminating validation thread" in caplog.text
    assert widget.speechbrainValidationThread is None
    assert widget.speechbrainValidationWorker is None


def test_speechbrain_validation_success_is_ignored_while_closing(monkeypatch):
    widget, _updates = create_widget(monkeypatch)
    started = []
    widget.isClosing = True
    widget.speechbrainValidationThread = FakeQThread()
    widget.speechbrainValidationWorker = FakeWorkerForGui([])
    monkeypatch.setattr(widget, "start_script_execution", lambda: started.append(True))

    widget.speechbrain_runtime_validation_finished(True, "")

    assert started == []
    assert widget.speechbrainValidationThread is None
    assert widget.speechbrainValidationWorker is None
