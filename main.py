import json
import logging
import platform
import sys
from dataclasses import asdict
from importlib import metadata

from config import APP_VERSION, RETAINED_RUNS_DIR, TMP_DIR
from generate_output import generate_output
from modules import (
    Chronometer,
    GenerationArtifactStore,
    create_run_workspace,
    execution_args,
    identify_source_media,
    verify_source_media,
)


logging.basicConfig(level=logging.INFO)


def process_input(args):
    """Load the media/transcription pipeline only for an actual generation."""

    from process_input import process_input as process_media_input

    return process_media_input(args)


def retained_run_store():
    """Return the configured retained-run store without initializing a model."""

    return GenerationArtifactStore(RETAINED_RUNS_DIR)


def _print_json(value):
    print(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True))


def dispatch_retained_run_management(args):
    """Handle one retained-run command, or return ``None`` for generation."""

    list_requested = getattr(args, "list_retained_runs", False)
    inspect_run_id = getattr(args, "inspect_retained_run", None)
    show_srt_run_id = getattr(args, "show_retained_srt", None)
    delete_run_id = getattr(args, "delete_retained_run", None)
    if not (
        list_requested
        or inspect_run_id is not None
        or show_srt_run_id is not None
        or delete_run_id is not None
    ):
        return None

    store = retained_run_store()
    if list_requested:
        _print_json([asdict(summary) for summary in store.list_runs()])
    elif inspect_run_id is not None:
        _print_json(store.inspect_run_details(inspect_run_id))
    elif show_srt_run_id is not None:
        draft = store.read_immutable_draft(show_srt_run_id)
        print(draft, end="" if draft.endswith("\n") or not draft else "\n")
    else:
        store.delete_run(delete_run_id)
        _print_json({"deleted_run_id": delete_run_id})
    return 0


def _installed_version(distribution_name):
    try:
        return metadata.version(distribution_name)
    except metadata.PackageNotFoundError:
        return None


def generation_versions(transcription_run):
    """Capture local application/runtime versions without contacting a network."""

    transcript = transcription_run.to_dict()
    profile = transcript.get("decoding_settings", {}).get(
        "selected_transcription_profile", {}
    )
    return {
        "application": {
            "name": "subtitles-generator",
            "version": APP_VERSION,
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "transcription_contract_schema_version": transcript.get("schema_version"),
        "transcription_profile_version": profile.get("profile_version"),
        "transcription_backend": {
            "name": "whisper-timestamped",
            "model": transcript["model_spec"],
        },
        "formatter": {
            "name": "legacy-compatible-srt",
            "version": 1,
        },
        "dependencies": {
            "openai-whisper": _installed_version("openai-whisper"),
            "torch": _installed_version("torch"),
            "whisper-timestamped": _installed_version("whisper-timestamped"),
        },
    }


def generation_settings(args, transcription_run, output_result):
    """Build the complete effective settings needed to reproduce one run."""

    transcript = transcription_run.to_dict()
    decoding = transcript["decoding_settings"]
    return {
        "request": {
            "input_path": getattr(args, "input", None),
            "output_path": getattr(args, "output", None),
            "checkpoints": getattr(args, "checkpoints", None),
            "segments": getattr(args, "segments", None),
            "merge_requested": bool(getattr(args, "merge", False)),
            "retention_requested": True,
        },
        "output": {
            "resolved_path": output_result.resolved_path,
            "merged_existing_output": output_result.merged,
            "generated_draft_artifact": "generated.srt",
            "published_artifact": (
                "published.srt" if output_result.merged else "generated.srt"
            ),
        },
        "selection": {
            "transcription_profile": decoding[
                "selected_transcription_profile"
            ],
        },
        "effective": {
            "model": transcript["model_spec"],
            "language": transcript["language"],
            "preprocessing": transcript["preprocessing_settings"],
            "segmentation": transcript["segmentation_settings"],
            "decoding": {
                "requested_language": decoding["requested_language"],
                "applied_provider_options": decoding[
                    "applied_provider_options"
                ],
            },
        },
    }


def _finish_failed_session(session, error, *, stage, interrupted=False):
    if session is None or session.state != "partial":
        return
    try:
        if interrupted:
            session.mark_interrupted(error, stage=stage)
        else:
            session.mark_failed(error, stage=stage)
    except Exception:
        logging.exception(
            "Could not finalize retained run '%s' after %s.",
            session.run_id,
            stage,
        )


def run():
    """Run subtitle generation or retained-run management."""

    chrono = Chronometer()
    chrono.start()
    exit_code = 0
    workspace = None
    retained_session = None
    source_identity = None
    stage = "argument parsing"

    try:
        args = execution_args()

        management_result = dispatch_retained_run_management(args)
        if management_result is not None:
            return management_result

        if getattr(args, "version", False):
            logging.info(f"Version {APP_VERSION}")
            return 0

        stage = "workspace creation"
        workspace = create_run_workspace(TMP_DIR)
        args.run_id = workspace.run_id
        args.workspace_dir = str(workspace.path)

        if getattr(args, "retain_run", False):
            stage = "source identification"
            source_identity = identify_source_media(args.input)
            args.source_media_id = source_identity.media_id
            retained_session = retained_run_store().start_run(
                source_identity,
                run_id=workspace.run_id,
            )

        stage = "transcription"
        transcription_run = process_input(args)
        if retained_session is not None:
            stage = "canonical transcript persistence"
            retained_session.write_raw_transcript(transcription_run)
            stage = "source revalidation"
            verify_source_media(source_identity)

        stage = "SRT generation"
        output_result = generate_output(args, transcription_run)

        if retained_session is not None:
            stage = "artifact finalization"
            retained_session.write_settings(
                generation_settings(args, transcription_run, output_result)
            )
            retained_session.write_versions(generation_versions(transcription_run))
            retained_session.write_generated_srt(output_result.generated_content)
            if output_result.merged:
                retained_session.write_published_srt(output_result.published_content)
            retained_session.complete()
            logging.info(
                "Retained reproducible run '%s' at %s.",
                retained_session.run_id,
                retained_session.path,
            )
    except KeyboardInterrupt as error:
        _finish_failed_session(
            retained_session,
            error,
            stage=stage,
            interrupted=True,
        )
        logging.warning("Subtitle generation was interrupted during %s.", stage)
        exit_code = 130
    except SystemExit as error:
        if retained_session is None:
            raise
        _finish_failed_session(retained_session, error, stage=stage)
        exit_code = error.code if isinstance(error.code, int) and error.code else 1
        logging.error("Subtitle generation exited during %s.", stage)
    except Exception as error:
        _finish_failed_session(retained_session, error, stage=stage)
        logging.error(
            f"An error occurred while running process: {str(error)}",
            exc_info=True,
        )
        exit_code = 1
    finally:
        if workspace is not None:
            try:
                workspace.cleanup()
            except Exception:
                logging.exception(
                    "Could not clean exact run workspace '%s'.",
                    workspace.path,
                )
                if exit_code == 0:
                    exit_code = 1

        logging.info("Cleanup complete.")
        chrono.stop()
        chrono.print_duration()

    return exit_code


if __name__ == "__main__":
    exit_code = run()
    if exit_code:
        raise SystemExit(exit_code)


# TODO: clean input audio file
# TODO: implement unit tests
# TODO: record demo video and put it in README.md (youtube link?)
# TODO: translate generated srt to other languages
