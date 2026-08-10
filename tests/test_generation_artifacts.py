import hashlib
import json
import hashlib
import os
from datetime import datetime, timezone
from pathlib import Path
import uuid

import pytest

import generation_artifacts as artifacts
from generation_artifacts import (
    ArtifactIntegrityError,
    GenerationArtifactError,
    GenerationArtifactStore,
    RunNotFoundError,
    SourceMediaChangedError,
    create_run_id,
    create_run_workspace,
    identify_source_media,
    verify_source_media,
    validate_run_id,
)
from transcription import ModelSpec, TranscriptionRun, TranscriptionSegment


FIXED_TIME = datetime(2026, 8, 10, 12, 34, 56, 123456, tzinfo=timezone.utc)


def _run_id(value=1, *, second=56):
    return create_run_id(
        now=FIXED_TIME.replace(second=second), uuid_value=uuid.UUID(int=value)
    )


def _source(tmp_path, name="mídia source.wav", content=b"audio bytes"):
    path = tmp_path / name
    path.write_bytes(content)
    return path, identify_source_media(path, chunk_size=3)


def _store(tmp_path):
    return GenerationArtifactStore(
        tmp_path / "retained runs",
        clock=lambda: FIXED_TIME,
    )


def _canonical_run(session, source, *, run_id=None, source_media_id=None):
    return TranscriptionRun(
        run_id=run_id or session.run_id,
        source_media_id=source_media_id or source.media_id,
        model_spec=ModelSpec(name="tiny", device="cpu"),
        language="pt",
        preprocessing_settings={"cleaning_mode": "off"},
        segmentation_settings={
            "mode": "full",
            "requested_value": None,
            "ranges_ms": [{"start_ms": 0, "end_ms": 1000}],
        },
        decoding_settings={"requested_language": "pt"},
        segments=(
            TranscriptionSegment(
                id="0",
                text="Olá",
                start_ms=0,
                end_ms=1000,
            ),
        ),
    )


def _write_required_artifacts(
    session,
    source,
    *,
    generated="1\n00:00:00,000 --> 00:00:01,000\nOlá\n",
):
    session.write_settings(
        {
            "profile": {
                "model": "tiny",
                "device": "cpu",
                "language": "pt",
                "option_groups": {},
            },
            "segmentation": {
                "ranges_ms": [{"start_ms": 0, "end_ms": 1000}]
            },
        }
    )
    session.write_versions(
        {
            "application": "0.1.1",
            "python": "3.13",
            "formatter": "legacy-v1",
        }
    )
    session.write_raw_transcript(_canonical_run(session, source))
    session.write_generated_srt(generated)


def _complete_run(tmp_path, *, run_id=None, published=False):
    _path, source = _source(
        tmp_path,
        name=f"source-{run_id or 'default'}.wav",
        content=(run_id or "default").encode("utf-8"),
    )
    store = _store(tmp_path)
    session = store.start_run(source, run_id=run_id or _run_id())
    _write_required_artifacts(session, source)
    if published:
        session.write_published_srt("published merged output")
    session.complete()
    return store, session, source


def test_run_ids_are_sortable_timestamp_uuid_values_and_strictly_validated():
    first = _run_id(1, second=1)
    second = _run_id(2, second=2)

    assert first < second
    assert validate_run_id(first) == first
    assert first == "20260810T123401.123456Z-00000000000000000000000000000001"

    for invalid in (
        "",
        "../run",
        "20260810T123456Z-00000000000000000000000000000001",
        "20261340T999999.123456Z-00000000000000000000000000000001",
        "20260810T123456.123456Z-0000000000000000000000000000000G",
    ):
        with pytest.raises(GenerationArtifactError):
            validate_run_id(invalid)


def test_workspace_cleanup_removes_only_the_exact_run_child(tmp_path):
    root = tmp_path / "shared temp"
    first = create_run_workspace(root, run_id=_run_id(1))
    second = create_run_workspace(root, run_id=_run_id(2))
    stale_file = root / "stale-run-marker.txt"
    stale_file.write_text("leave me", encoding="utf-8")
    (first.path / "working.wav").write_bytes(b"first")
    (second.path / "working.wav").write_bytes(b"second")

    first.cleanup()

    assert root.is_dir()
    assert not first.path.exists()
    assert (second.path / "working.wav").read_bytes() == b"second"
    assert stale_file.read_text(encoding="utf-8") == "leave me"


def test_workspace_context_cleans_after_failure_without_removing_sibling(tmp_path):
    root = tmp_path / "tmp"
    sibling = create_run_workspace(root, run_id=_run_id(2))
    workspace_path = None

    with pytest.raises(RuntimeError, match="generation failed"):
        with create_run_workspace(root, run_id=_run_id(1)) as workspace:
            workspace_path = workspace.path
            raise RuntimeError("generation failed")

    assert workspace_path is not None and not workspace_path.exists()
    assert sibling.path.exists()


def test_source_identity_streams_sha256_and_records_unicode_path_without_copy(tmp_path):
    content = "áudio🙂".encode("utf-8") * 10
    source_path, identity = _source(tmp_path, content=content)

    assert identity.algorithm == "sha256"
    assert identity.digest == hashlib.sha256(content).hexdigest()
    assert identity.media_id == f"sha256:{identity.digest}"
    assert identity.path == str(source_path.resolve())
    assert identity.size_bytes == len(content)
    assert identity.mtime_ns == source_path.stat().st_mtime_ns
    assert tuple(tmp_path.iterdir()) == (source_path,)


def test_source_identity_rejects_media_changed_while_hashing(tmp_path, monkeypatch):
    source_path = tmp_path / "changing.wav"
    source_path.write_bytes(b"before")
    real_hash = artifacts._sha256_file

    def hash_then_change(path, *, chunk_size=1024 * 1024):
        digest = real_hash(path, chunk_size=chunk_size)
        path.write_bytes(b"different size")
        return digest

    monkeypatch.setattr(artifacts, "_sha256_file", hash_then_change)

    with pytest.raises(SourceMediaChangedError, match="changed"):
        identify_source_media(source_path)


def test_source_identity_verification_rehashes_an_unchanged_source(tmp_path):
    source_path, identity = _source(tmp_path, content=b"stable source")

    assert verify_source_media(identity) is None
    assert source_path.read_bytes() == b"stable source"


def test_source_identity_verification_rejects_same_size_digest_change(tmp_path):
    source_path, identity = _source(tmp_path, content=b"first-value")
    original_stat = source_path.stat()
    source_path.write_bytes(b"other-value")
    os.utime(
        source_path,
        ns=(original_stat.st_atime_ns, identity.mtime_ns),
    )

    with pytest.raises(SourceMediaChangedError, match="no longer matches"):
        verify_source_media(identity)


@pytest.mark.parametrize("mutation", ["metadata", "missing"])
def test_source_identity_verification_rejects_metadata_or_path_change(
    tmp_path, mutation
):
    source_path, identity = _source(tmp_path, content=b"stable source")
    if mutation == "metadata":
        stat = source_path.stat()
        os.utime(
            source_path,
            ns=(stat.st_atime_ns, identity.mtime_ns + 1_000_000_000),
        )
    else:
        source_path.unlink()

    with pytest.raises(SourceMediaChangedError):
        verify_source_media(identity)


def test_retained_run_lifecycle_is_complete_inspectable_and_relocatable(tmp_path):
    store, session, source = _complete_run(tmp_path, published=True)

    assert session.state == "complete"
    assert set(path.name for path in session.path.iterdir()) == {
        "manifest.json",
        "settings.json",
        "versions.json",
        "raw_transcript.json",
        "generated.srt",
        "published.srt",
    }
    manifest = store.inspect_run(session.run_id)
    assert manifest["schema_version"] == 1
    assert manifest["state"] == "complete"
    assert manifest["source"] == source.to_dict()
    assert manifest["failure"] is None
    assert set(manifest["artifacts"]) == {
        "settings",
        "versions",
        "raw_transcript",
        "generated_srt",
        "published_srt",
    }
    assert store.read_immutable_draft(session.run_id).endswith("Olá\n")
    assert not list(session.path.glob("*.tmp"))
    assert not list(session.path.glob(".*.tmp"))

    moved_root = tmp_path / "moved bundles"
    session.path.parent.rename(moved_root)
    moved_store = GenerationArtifactStore(moved_root)
    assert moved_store.inspect_run(session.run_id)["state"] == "complete"
    assert moved_store.read_immutable_draft(session.run_id).endswith("Olá\n")


def test_separate_json_artifacts_are_versioned_utf8_objects(tmp_path):
    store, session, _source_identity = _complete_run(tmp_path)

    settings = json.loads((session.path / "settings.json").read_text(encoding="utf-8"))
    versions = json.loads((session.path / "versions.json").read_text(encoding="utf-8"))
    transcript = json.loads(
        (session.path / "raw_transcript.json").read_text(encoding="utf-8")
    )

    assert settings["schema_version"] == 1
    assert settings["profile"]["language"] == "pt"
    assert versions["schema_version"] == 1
    assert transcript["run_id"] == session.run_id
    assert store.inspect_run(session.run_id)["state"] == "complete"


def test_raw_transcript_must_be_canonical_and_bound_to_bundle_identity(tmp_path):
    _path, source = _source(tmp_path)
    session = _store(tmp_path).start_run(source, run_id=_run_id())

    with pytest.raises(GenerationArtifactError, match="not canonical"):
        session.write_raw_transcript(
            {"schema_version": 1, "run_id": session.run_id, "segments": []}
        )
    with pytest.raises(GenerationArtifactError, match="run_id does not match"):
        session.write_raw_transcript(
            _canonical_run(session, source, run_id="another-run")
        )
    with pytest.raises(
        GenerationArtifactError, match="source_media_id does not match"
    ):
        session.write_raw_transcript(
            _canonical_run(session, source, source_media_id="sha256:" + "f" * 64)
        )

    assert not (session.path / "raw_transcript.json").exists()
    assert "raw_transcript" not in json.loads(
        (session.path / "manifest.json").read_text(encoding="utf-8")
    )["artifacts"]


def test_inspection_revalidates_transcript_identity_after_matching_rehash(tmp_path):
    store, session, _source_identity = _complete_run(tmp_path)
    transcript_path = session.path / "raw_transcript.json"
    transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
    transcript["run_id"] = "another-run"
    content = (
        json.dumps(
            transcript,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    ).encode("utf-8")
    transcript_path.write_bytes(content)
    manifest_path = session.path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts"]["raw_transcript"] = {
        "path": "raw_transcript.json",
        "sha256": hashlib.sha256(content).hexdigest(),
        "size_bytes": len(content),
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ArtifactIntegrityError, match="run_id does not match"):
        store.inspect_run(session.run_id)


def test_inspect_run_details_returns_verified_reproduction_inputs(tmp_path):
    store, session, source = _complete_run(tmp_path)

    details = store.inspect_run_details(session.run_id)

    assert details["manifest"]["state"] == "complete"
    assert details["settings"]["schema_version"] == 1
    assert details["settings"]["profile"]["model"] == "tiny"
    assert details["versions"]["schema_version"] == 1
    assert details["raw_transcript"] == _canonical_run(
        session, source
    ).to_dict()


def test_inspect_run_details_rejects_invalid_versioned_json_schema(tmp_path):
    store, session, _source_identity = _complete_run(tmp_path)
    settings_path = session.path / "settings.json"
    settings = json.loads(settings_path.read_text(encoding="utf-8"))
    settings["schema_version"] = 2
    content = json.dumps(settings).encode("utf-8")
    settings_path.write_bytes(content)
    manifest_path = session.path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts"]["settings"] = {
        "path": "settings.json",
        "sha256": hashlib.sha256(content).hexdigest(),
        "size_bytes": len(content),
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ArtifactIntegrityError, match="schema version 2"):
        store.inspect_run_details(session.run_id)


def test_inspect_run_details_rejects_nonstandard_json_numbers(tmp_path):
    store, session, _source_identity = _complete_run(tmp_path)
    versions_path = session.path / "versions.json"
    content = b'{"schema_version": 1, "runtime": NaN}'
    versions_path.write_bytes(content)
    manifest_path = session.path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["artifacts"]["versions"] = {
        "path": "versions.json",
        "sha256": hashlib.sha256(content).hexdigest(),
        "size_bytes": len(content),
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ArtifactIntegrityError, match="non-standard numeric"):
        store.inspect_run_details(session.run_id)


@pytest.mark.parametrize("writer_name", ["write_settings", "write_versions"])
def test_settings_and_versions_reject_unsupported_declared_schema(
    tmp_path, writer_name
):
    _path, source = _source(tmp_path)
    session = _store(tmp_path).start_run(source, run_id=_run_id())

    with pytest.raises(GenerationArtifactError, match="schema version 2"):
        getattr(session, writer_name)({"schema_version": 2})

    assert session.state == "partial"
    assert not (session.path / artifacts.ARTIFACT_FILENAMES[writer_name[6:]]).exists()


def test_complete_manifest_is_committed_only_after_required_artifacts(tmp_path, monkeypatch):
    source_path, source = _source(tmp_path)
    store = _store(tmp_path)
    session = store.start_run(source, run_id=_run_id())
    _write_required_artifacts(session, source)
    real_atomic_write = artifacts._atomic_write_bytes
    observed_complete = []

    def assert_files_before_complete(path, content, *, replace):
        if path.name == "manifest.json" and json.loads(content)["state"] == "complete":
            observed_complete.append(True)
            for filename in (
                "settings.json",
                "versions.json",
                "raw_transcript.json",
                "generated.srt",
            ):
                assert (path.parent / filename).is_file()
        return real_atomic_write(path, content, replace=replace)

    monkeypatch.setattr(artifacts, "_atomic_write_bytes", assert_files_before_complete)

    session.complete()

    assert observed_complete == [True]
    assert source_path.exists()


def test_completion_requires_every_durable_artifact_and_remains_partial(tmp_path):
    _path, source = _source(tmp_path)
    store = _store(tmp_path)
    session = store.start_run(source, run_id=_run_id())
    session.write_settings({"value": 1})

    with pytest.raises(GenerationArtifactError, match="missing artifact"):
        session.complete()

    assert session.state == "partial"
    assert store.inspect_run(session.run_id)["state"] == "partial"
    assert store.list_runs()[0].usable is False


@pytest.mark.parametrize(
    ("method_name", "error", "expected_state"),
    [
        ("mark_failed", RuntimeError("decoder failed"), "failed"),
        ("mark_interrupted", KeyboardInterrupt("cancelled"), "interrupted"),
    ],
)
def test_unsuccessful_runs_are_inspectable_but_never_usable(
    tmp_path, method_name, error, expected_state
):
    _path, source = _source(tmp_path)
    store = _store(tmp_path)
    session = store.start_run(source, run_id=_run_id())
    session.write_settings({"resolved": True})

    getattr(session, method_name)(error, stage="transcription")

    manifest = store.inspect_run(session.run_id)
    assert manifest["state"] == expected_state
    assert manifest["failure"] == {
        "stage": "transcription",
        "type": error.__class__.__name__,
        "message": str(error),
    }
    summary = store.list_runs()[0]
    assert summary.state == expected_state
    assert summary.usable is False
    with pytest.raises(GenerationArtifactError, match="not complete"):
        store.read_immutable_draft(session.run_id)


def test_atomic_manifest_failure_leaves_previous_partial_manifest_visible(
    tmp_path, monkeypatch
):
    _path, source = _source(tmp_path)
    store = _store(tmp_path)
    session = store.start_run(source, run_id=_run_id())
    _write_required_artifacts(session, source)
    original_manifest = (session.path / "manifest.json").read_bytes()
    real_replace = artifacts.os.replace

    def fail_manifest_replace(source_path, destination_path):
        if Path(destination_path).name == "manifest.json":
            raise OSError("simulated interruption")
        return real_replace(source_path, destination_path)

    monkeypatch.setattr(artifacts.os, "replace", fail_manifest_replace)

    with pytest.raises(OSError, match="simulated interruption"):
        session.complete()

    assert session.state == "partial"
    assert (session.path / "manifest.json").read_bytes() == original_manifest
    assert json.loads(original_manifest)["state"] == "partial"
    assert not list(session.path.glob(".*.tmp"))


def test_immutable_artifacts_cannot_be_written_twice_or_after_finalization(tmp_path):
    _path, source = _source(tmp_path)
    store = _store(tmp_path)
    session = store.start_run(source, run_id=_run_id())
    session.write_generated_srt("draft")

    with pytest.raises(GenerationArtifactError, match="already been written"):
        session.write_generated_srt("replacement")

    session.mark_failed(RuntimeError("stop"))
    with pytest.raises(GenerationArtifactError, match="already failed"):
        session.write_versions({"application": "new"})
    assert (session.path / "generated.srt").read_text(encoding="utf-8") == "draft"


@pytest.mark.parametrize("artifact_name", ["generated.srt", "settings.json"])
def test_digest_or_size_tampering_invalidates_a_complete_run(tmp_path, artifact_name):
    store, session, _source_identity = _complete_run(tmp_path)
    path = session.path / artifact_name
    path.write_bytes(path.read_bytes() + b"tampered")

    with pytest.raises(ArtifactIntegrityError, match="does not match"):
        store.inspect_run(session.run_id)
    summary = store.list_runs()[0]
    assert summary.state == "invalid"
    assert summary.usable is False


def test_manifest_is_strict_about_schema_state_and_fixed_artifact_paths(tmp_path):
    store, session, _source_identity = _complete_run(tmp_path)
    manifest_path = session.path / "manifest.json"
    original = json.loads(manifest_path.read_text(encoding="utf-8"))

    mutations = [
        lambda value: value.update(schema_version=2),
        lambda value: value.update(state="successful"),
        lambda value: value.update(extra=True),
        lambda value: value["artifacts"]["generated_srt"].update(path="../escape.srt"),
    ]
    for mutate in mutations:
        value = json.loads(json.dumps(original))
        mutate(value)
        manifest_path.write_text(json.dumps(value), encoding="utf-8")
        with pytest.raises(ArtifactIntegrityError):
            store.inspect_run(session.run_id)

    manifest_path.write_text(json.dumps(original), encoding="utf-8")
    assert store.inspect_run(session.run_id)["state"] == "complete"


def test_listing_keeps_valid_runs_visible_when_a_sibling_manifest_is_corrupt(tmp_path):
    store, complete_session, _source_identity = _complete_run(
        tmp_path, run_id=_run_id(1, second=1)
    )
    _path, source = _source(tmp_path, name="other.wav", content=b"other")
    corrupt_session = store.start_run(source, run_id=_run_id(2, second=2))
    (corrupt_session.path / "manifest.json").write_text("{broken", encoding="utf-8")

    summaries = store.list_runs()

    assert [summary.run_id for summary in summaries] == [
        corrupt_session.run_id,
        complete_session.run_id,
    ]
    assert summaries[0].state == "invalid"
    assert summaries[0].error
    assert summaries[1].state == "complete"
    assert summaries[1].usable is True


def test_delete_removes_one_complete_bundle_and_preserves_root_and_sibling(tmp_path):
    store, first, _source_identity = _complete_run(
        tmp_path, run_id=_run_id(1, second=1)
    )
    _path, source = _source(tmp_path, name="second.wav", content=b"second")
    second = store.start_run(source, run_id=_run_id(2, second=2))
    second.mark_failed(RuntimeError("expected"))

    store.delete_run(first.run_id)

    assert store.root.is_dir()
    assert not first.path.exists()
    assert second.path.exists()
    with pytest.raises(RunNotFoundError):
        store.inspect_run(first.run_id)


@pytest.mark.parametrize("unsafe_id", ["..", "../outside", "C:\\", "manifest.json"])
def test_inspection_and_deletion_reject_path_traversal(tmp_path, unsafe_id):
    store = _store(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    marker = outside / "keep.txt"
    marker.write_text("safe", encoding="utf-8")

    with pytest.raises(GenerationArtifactError):
        store.inspect_run(unsafe_id)
    with pytest.raises(GenerationArtifactError):
        store.delete_run(unsafe_id)

    assert marker.read_text(encoding="utf-8") == "safe"


def test_run_directory_symlink_is_never_followed_for_read_or_delete(tmp_path):
    store = _store(tmp_path)
    outside = tmp_path / "outside bundle"
    outside.mkdir()
    marker = outside / "keep.txt"
    marker.write_text("safe", encoding="utf-8")
    linked_run = store.root / _run_id()
    try:
        linked_run.symlink_to(outside, target_is_directory=True)
    except OSError as error:
        pytest.skip(f"directory symlinks are unavailable: {error}")

    with pytest.raises(GenerationArtifactError, match="symlink or junction"):
        store.inspect_run(linked_run.name)
    with pytest.raises(GenerationArtifactError, match="symlink or junction"):
        store.delete_run(linked_run.name)

    assert marker.read_text(encoding="utf-8") == "safe"


def test_active_session_rejects_replaced_run_directory(tmp_path):
    _path, source = _source(tmp_path)
    session = _store(tmp_path).start_run(source, run_id=_run_id())
    original_directory = session.path.with_name(f"{session.run_id}-original")
    session.path.rename(original_directory)
    session.path.mkdir()

    with pytest.raises(GenerationArtifactError, match="directory was replaced"):
        session.write_settings({"profile": {"model": "tiny"}})

    assert not (session.path / "settings.json").exists()
    assert (original_directory / "manifest.json").exists()


def test_active_session_never_writes_through_replacement_symlink(tmp_path):
    _path, source = _source(tmp_path)
    session = _store(tmp_path).start_run(source, run_id=_run_id())
    original_directory = session.path.with_name(f"{session.run_id}-original")
    outside = tmp_path / "outside active bundle"
    outside.mkdir()
    session.path.rename(original_directory)
    try:
        session.path.symlink_to(outside, target_is_directory=True)
    except OSError as error:
        original_directory.rename(session.path)
        pytest.skip(f"directory symlinks are unavailable: {error}")

    with pytest.raises(GenerationArtifactError, match="symlink or junction"):
        session.write_settings({"profile": {"model": "tiny"}})

    assert tuple(outside.iterdir()) == ()
    assert (original_directory / "manifest.json").exists()


def test_artifact_symlink_is_rejected_even_when_manifest_digest_would_match(tmp_path):
    store, session, _source_identity = _complete_run(tmp_path)
    generated = session.path / "generated.srt"
    outside = tmp_path / "outside.srt"
    outside.write_bytes(generated.read_bytes())
    generated.unlink()
    try:
        generated.symlink_to(outside)
    except OSError as error:
        pytest.skip(f"file symlinks are unavailable: {error}")

    with pytest.raises(ArtifactIntegrityError, match="symlink or junction"):
        store.inspect_run(session.run_id)


def test_configured_retention_roots_are_independent(tmp_path):
    source_path, source = _source(tmp_path)
    first_store = GenerationArtifactStore(tmp_path / "first root")
    second_store = GenerationArtifactStore(tmp_path / "second root")
    session = first_store.start_run(source, run_id=_run_id())
    session.mark_failed(RuntimeError("only first"))

    assert [summary.run_id for summary in first_store.list_runs()] == [session.run_id]
    assert second_store.list_runs() == ()
    assert source_path.exists()
