"""Durable, inspectable generation-run artifacts for ACC-04.

The module deliberately owns filesystem safety and persistence, but not CLI or
GUI policy.  A caller creates a unique :class:`RunWorkspace` for temporary
media, optionally identifies the source media and starts a retained run, then
writes each immutable artifact through :class:`RetainedRunSession`.  A run is
usable only after :meth:`RetainedRunSession.complete` atomically publishes the
final ``complete`` manifest.

Retained bundles have a fixed, relocatable layout::

    <configured root>/<timestamp-and-UUID run id>/
        manifest.json
        settings.json
        versions.json
        raw_transcript.json
        generated.srt
        published.srt          # optional, for example when --merge is used

Every file is written to a same-directory temporary file and committed with
``os.replace``.  Source media is streamed only to calculate its identity; it
is never copied into either the workspace or retained bundle by this module.
Deletion and reads accept only generated run IDs and fixed artifact filenames,
and refuse symlink/junction traversal outside the configured root.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any
import uuid

from transcription import TranscriptionContractError, TranscriptionRun


ARTIFACT_MANIFEST_SCHEMA_VERSION = 1
ARTIFACT_JSON_SCHEMA_VERSION = 1
RUN_STATES = frozenset({"partial", "complete", "failed", "interrupted"})
RUN_ID_PATTERN = re.compile(
    r"^(?P<timestamp>\d{8}T\d{6}\.\d{6}Z)-(?P<uuid>[0-9a-f]{32})$"
)
SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")

MANIFEST_FILENAME = "manifest.json"
SETTINGS_FILENAME = "settings.json"
VERSIONS_FILENAME = "versions.json"
RAW_TRANSCRIPT_FILENAME = "raw_transcript.json"
GENERATED_SRT_FILENAME = "generated.srt"
PUBLISHED_SRT_FILENAME = "published.srt"

ARTIFACT_FILENAMES = {
    "settings": SETTINGS_FILENAME,
    "versions": VERSIONS_FILENAME,
    "raw_transcript": RAW_TRANSCRIPT_FILENAME,
    "generated_srt": GENERATED_SRT_FILENAME,
    "published_srt": PUBLISHED_SRT_FILENAME,
}
REQUIRED_COMPLETE_ARTIFACTS = frozenset(
    {"settings", "versions", "raw_transcript", "generated_srt"}
)


class GenerationArtifactError(ValueError):
    """Base error for invalid or unsafe generation-artifact operations."""


class RunNotFoundError(GenerationArtifactError):
    """Raised when a requested retained run does not exist."""


class ArtifactIntegrityError(GenerationArtifactError):
    """Raised when a retained manifest or immutable artifact is invalid."""


class SourceMediaChangedError(GenerationArtifactError):
    """Raised when source media changes while its digest is being calculated."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _format_timestamp(value: datetime) -> str:
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat(timespec="microseconds").replace(
        "+00:00", "Z"
    )


def create_run_id(
    *,
    now: datetime | None = None,
    uuid_value: uuid.UUID | None = None,
) -> str:
    """Return a sortable UTC-timestamp plus UUID run identifier."""

    timestamp = now or _utc_now()
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=timezone.utc)
    timestamp_label = timestamp.astimezone(timezone.utc).strftime(
        "%Y%m%dT%H%M%S.%fZ"
    )
    return f"{timestamp_label}-{(uuid_value or uuid.uuid4()).hex}"


def validate_run_id(run_id: object) -> str:
    """Validate and return an application-generated run identifier."""

    if not isinstance(run_id, str) or not RUN_ID_PATTERN.fullmatch(run_id):
        raise GenerationArtifactError(
            "Run ID must be an application-generated UTC timestamp and UUID."
        )
    timestamp = RUN_ID_PATTERN.fullmatch(run_id).group("timestamp")  # type: ignore[union-attr]
    try:
        datetime.strptime(timestamp, "%Y%m%dT%H%M%S.%fZ")
    except ValueError as error:
        raise GenerationArtifactError("Run ID contains an invalid UTC timestamp.") from error
    return run_id


def _is_link_or_junction(path: Path) -> bool:
    if path.is_symlink():
        return True
    isjunction = getattr(os.path, "isjunction", None)
    return bool(isjunction is not None and isjunction(path))


def _resolved_root(root: str | os.PathLike[str], *, create: bool) -> Path:
    try:
        root_path = Path(root).expanduser()
    except TypeError as error:
        raise GenerationArtifactError("Artifact root must be a filesystem path.") from error
    if create:
        root_path.mkdir(parents=True, exist_ok=True)
    try:
        resolved = root_path.resolve(strict=create)
    except OSError as error:
        raise GenerationArtifactError(
            f"Could not resolve artifact root '{root_path}': {error}"
        ) from error
    if create and not resolved.is_dir():
        raise GenerationArtifactError(
            f"Artifact root is not a directory: {resolved}"
        )
    return resolved


def _confined_child(root: Path, run_id: str, *, must_exist: bool) -> Path:
    validated_id = validate_run_id(run_id)
    candidate = root / validated_id
    if candidate.parent != root:
        raise GenerationArtifactError("Run path escapes the configured artifact root.")

    exists = os.path.lexists(candidate)
    if must_exist and not exists:
        raise RunNotFoundError(f"Retained run '{validated_id}' was not found.")
    if exists:
        if _is_link_or_junction(candidate):
            raise GenerationArtifactError(
                f"Retained run '{validated_id}' is a symlink or junction; refusing access."
            )
        try:
            resolved_candidate = candidate.resolve(strict=True)
        except OSError as error:
            raise GenerationArtifactError(
                f"Could not resolve retained run '{validated_id}': {error}"
            ) from error
        if resolved_candidate.parent != root:
            raise GenerationArtifactError(
                f"Retained run '{validated_id}' escapes the configured artifact root."
            )
        candidate = resolved_candidate
    return candidate


def _confined_artifact(run_path: Path, filename: str, *, must_exist: bool) -> Path:
    if not os.path.lexists(run_path):
        raise RunNotFoundError(f"Retained run directory was not found: {run_path.name}")
    if _is_link_or_junction(run_path):
        raise GenerationArtifactError(
            f"Retained run '{run_path.name}' is a symlink or junction; refusing access."
        )
    try:
        resolved_run_path = run_path.resolve(strict=True)
    except OSError as error:
        raise GenerationArtifactError(
            f"Could not resolve retained run '{run_path.name}': {error}"
        ) from error
    if resolved_run_path != run_path or not resolved_run_path.is_dir():
        raise GenerationArtifactError(
            f"Retained run '{run_path.name}' is not its expected directory."
        )
    run_path = resolved_run_path
    if filename not in set(ARTIFACT_FILENAMES.values()) | {MANIFEST_FILENAME}:
        raise GenerationArtifactError("Unknown retained artifact filename.")
    candidate = run_path / filename
    if candidate.parent != run_path:
        raise GenerationArtifactError("Artifact path escapes its retained run.")
    exists = os.path.lexists(candidate)
    if must_exist and not exists:
        raise ArtifactIntegrityError(f"Required artifact '{filename}' is missing.")
    if exists:
        if _is_link_or_junction(candidate):
            raise ArtifactIntegrityError(
                f"Artifact '{filename}' is a symlink or junction."
            )
        try:
            resolved_candidate = candidate.resolve(strict=True)
        except OSError as error:
            raise ArtifactIntegrityError(
                f"Could not resolve artifact '{filename}': {error}"
            ) from error
        if resolved_candidate.parent != run_path:
            raise ArtifactIntegrityError(
                f"Artifact '{filename}' escapes its retained run."
            )
        candidate = resolved_candidate
    return candidate


def _atomic_write_bytes(path: Path, content: bytes, *, replace: bool) -> None:
    """Commit bytes with a same-directory temporary file and ``os.replace``."""

    if not replace and os.path.lexists(path):
        raise GenerationArtifactError(
            f"Immutable retained artifact already exists: {path.name}"
        )
    temporary_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        with open(temporary_path, "xb") as file:
            file.write(content)
            file.flush()
            os.fsync(file.fileno())
        if not replace and os.path.lexists(path):
            raise GenerationArtifactError(
                f"Immutable retained artifact already exists: {path.name}"
            )
        os.replace(temporary_path, path)
    finally:
        try:
            temporary_path.unlink(missing_ok=True)
        except OSError:
            # The committed destination is authoritative.  A failed best-effort
            # cleanup can be surfaced by directory inspection without risking it.
            pass


def _json_bytes(value: object) -> bytes:
    try:
        serialized = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            indent=2,
            sort_keys=True,
        )
    except (TypeError, ValueError) as error:
        raise GenerationArtifactError(
            f"Artifact content is not valid JSON data: {error}"
        ) from error
    return f"{serialized}\n".encode("utf-8")


def _json_object(value: object, description: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise GenerationArtifactError(f"{description} must be a JSON object.")
    # Round-trip to reject non-JSON values, non-finite floats, and unusual
    # mapping implementations before anything reaches durable storage.
    try:
        normalized = json.loads(_json_bytes(value))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:  # pragma: no cover
        raise GenerationArtifactError(f"{description} is invalid JSON.") from error
    if not isinstance(normalized, dict):  # pragma: no cover - mapping serialized as object
        raise GenerationArtifactError(f"{description} must be a JSON object.")
    return normalized


def _versioned_json_object(value: object, description: str) -> Mapping[str, Any]:
    normalized = dict(_json_object(value, description))
    normalized.setdefault("schema_version", ARTIFACT_JSON_SCHEMA_VERSION)
    schema_version = normalized["schema_version"]
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != ARTIFACT_JSON_SCHEMA_VERSION
    ):
        raise GenerationArtifactError(
            f"Unsupported {description.lower()} schema version {schema_version!r}."
        )
    return normalized


def _sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class SourceIdentity:
    """Stable identity and path reference for source media (without a copy)."""

    media_id: str
    algorithm: str
    digest: str
    path: str
    size_bytes: int
    mtime_ns: int

    def to_dict(self) -> dict[str, object]:
        return {
            "media_id": self.media_id,
            "algorithm": self.algorithm,
            "digest": self.digest,
            "path": self.path,
            "size_bytes": self.size_bytes,
            "mtime_ns": self.mtime_ns,
        }


def identify_source_media(
    source_path: str | os.PathLike[str],
    *,
    chunk_size: int = 1024 * 1024,
) -> SourceIdentity:
    """Stream source media into SHA-256 and return stable identity metadata.

    The source is not copied.  Size and nanosecond mtime are checked before and
    after hashing so a changing input is never represented by a misleading ID.
    """

    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise GenerationArtifactError("Source hashing chunk_size must be positive.")
    try:
        path = Path(source_path).expanduser().resolve(strict=True)
    except (TypeError, OSError) as error:
        raise GenerationArtifactError(
            f"Could not resolve source media '{source_path}': {error}"
        ) from error
    if not path.is_file():
        raise GenerationArtifactError(f"Source media is not a file: {path}")

    try:
        before = path.stat()
        digest = _sha256_file(path, chunk_size=chunk_size)
        after = path.stat()
    except OSError as error:
        raise GenerationArtifactError(
            f"Could not read source media '{path}': {error}"
        ) from error
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise SourceMediaChangedError(
            f"Source media changed while its identity was calculated: {path}"
        )
    return SourceIdentity(
        media_id=f"sha256:{digest}",
        algorithm="sha256",
        digest=digest,
        path=str(path),
        size_bytes=after.st_size,
        mtime_ns=after.st_mtime_ns,
    )


def verify_source_media(source: SourceIdentity) -> None:
    """Require source path, metadata, and streamed digest to match its identity."""

    if not isinstance(source, SourceIdentity):
        raise GenerationArtifactError(
            "Source verification requires a SourceIdentity created from source media."
        )
    _validate_source(source.to_dict())
    try:
        path = Path(source.path).expanduser().resolve(strict=True)
    except (TypeError, OSError) as error:
        raise SourceMediaChangedError(
            f"Retained source media is no longer available at '{source.path}'."
        ) from error
    if not path.is_file() or str(path) != source.path:
        raise SourceMediaChangedError(
            f"Retained source media path changed after identification: {source.path}"
        )
    try:
        before = path.stat()
        digest = _sha256_file(path)
        after = path.stat()
    except OSError as error:
        raise SourceMediaChangedError(
            f"Could not verify retained source media '{path}': {error}"
        ) from error
    observed_before = (before.st_size, before.st_mtime_ns)
    observed_after = (after.st_size, after.st_mtime_ns)
    expected = (source.size_bytes, source.mtime_ns)
    if observed_before != observed_after:
        raise SourceMediaChangedError(
            f"Source media changed while its identity was verified: {path}"
        )
    if observed_after != expected or digest != source.digest:
        raise SourceMediaChangedError(
            f"Source media no longer matches its retained identity: {path}"
        )


@dataclass
class RunWorkspace:
    """One exact temporary child directory safe for scoped cleanup."""

    root: Path
    path: Path
    run_id: str

    def cleanup(self) -> None:
        """Remove only this run child, never its root or sibling workspaces."""

        if self.path.parent != self.root:
            raise GenerationArtifactError("Run workspace escapes its configured root.")
        if not os.path.lexists(self.path):
            return
        if _is_link_or_junction(self.path):
            # Never follow a workspace replaced by an attacker or stale process.
            if self.path.is_symlink():
                self.path.unlink()
                return
            raise GenerationArtifactError(
                "Run workspace is a junction; refusing recursive cleanup."
            )
        resolved = self.path.resolve(strict=True)
        if resolved.parent != self.root:
            raise GenerationArtifactError("Run workspace escapes its configured root.")
        shutil.rmtree(resolved)

    def __enter__(self) -> RunWorkspace:
        return self

    def __exit__(self, _type, _value, _traceback) -> None:
        self.cleanup()


def create_run_workspace(
    temporary_root: str | os.PathLike[str],
    *,
    run_id: str | None = None,
) -> RunWorkspace:
    """Create and return one exclusive child beneath ``temporary_root``."""

    root = _resolved_root(temporary_root, create=True)
    resolved_id = validate_run_id(run_id) if run_id is not None else create_run_id()
    path = _confined_child(root, resolved_id, must_exist=False)
    try:
        path.mkdir(exist_ok=False)
    except FileExistsError as error:
        raise GenerationArtifactError(
            f"Run workspace already exists for '{resolved_id}'."
        ) from error
    return RunWorkspace(root=root, path=path, run_id=resolved_id)


def _artifact_descriptor(filename: str, content: bytes) -> dict[str, object]:
    return {
        "path": filename,
        "sha256": hashlib.sha256(content).hexdigest(),
        "size_bytes": len(content),
    }


def _require_exact_fields(
    value: Mapping[str, Any], expected: set[str], description: str
) -> None:
    missing = sorted(expected - set(value))
    unknown = sorted(set(value) - expected)
    if missing:
        raise ArtifactIntegrityError(
            f"{description} is missing required field(s): {', '.join(missing)}."
        )
    if unknown:
        raise ArtifactIntegrityError(
            f"{description} contains unknown field(s): {', '.join(unknown)}."
        )


def _validate_timestamp(value: object, description: str, *, nullable: bool) -> None:
    if value is None and nullable:
        return
    if not isinstance(value, str):
        raise ArtifactIntegrityError(f"{description} must be a UTC timestamp.")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as error:
        raise ArtifactIntegrityError(f"{description} is not a valid timestamp.") from error
    if not value.endswith("Z") or parsed.tzinfo is None:
        raise ArtifactIntegrityError(f"{description} must be a UTC timestamp ending in Z.")


def _validate_source(value: object) -> None:
    if not isinstance(value, Mapping):
        raise ArtifactIntegrityError("manifest.source must be an object.")
    fields = {"media_id", "algorithm", "digest", "path", "size_bytes", "mtime_ns"}
    _require_exact_fields(value, fields, "manifest.source")
    digest = value["digest"]
    if value["algorithm"] != "sha256" or not isinstance(digest, str) or not SHA256_PATTERN.fullmatch(digest):
        raise ArtifactIntegrityError("manifest.source must contain a valid SHA-256 digest.")
    if value["media_id"] != f"sha256:{digest}":
        raise ArtifactIntegrityError("manifest.source media_id does not match its digest.")
    if not isinstance(value["path"], str) or not value["path"]:
        raise ArtifactIntegrityError("manifest.source.path must be a non-empty string.")
    for field_name in ("size_bytes", "mtime_ns"):
        field_value = value[field_name]
        if isinstance(field_value, bool) or not isinstance(field_value, int) or field_value < 0:
            raise ArtifactIntegrityError(
                f"manifest.source.{field_name} must be a non-negative integer."
            )


def _validate_failure(value: object, state: str) -> None:
    if state in {"partial", "complete"}:
        if value is not None:
            raise ArtifactIntegrityError(f"A {state} manifest cannot contain failure data.")
        return
    if not isinstance(value, Mapping):
        raise ArtifactIntegrityError(f"A {state} manifest requires failure data.")
    _require_exact_fields(value, {"stage", "type", "message"}, "manifest.failure")
    for field_name in ("stage", "type", "message"):
        if not isinstance(value[field_name], str) or not value[field_name]:
            raise ArtifactIntegrityError(
                f"manifest.failure.{field_name} must be a non-empty string."
            )


def _validate_artifacts(value: object, state: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ArtifactIntegrityError("manifest.artifacts must be an object.")
    unknown = sorted(set(value) - set(ARTIFACT_FILENAMES))
    if unknown:
        raise ArtifactIntegrityError(
            f"manifest.artifacts contains unknown artifact(s): {', '.join(unknown)}."
        )
    if state == "complete":
        missing = sorted(REQUIRED_COMPLETE_ARTIFACTS - set(value))
        if missing:
            raise ArtifactIntegrityError(
                "Complete run is missing required artifact(s): " + ", ".join(missing) + "."
            )
    for artifact_name, descriptor in value.items():
        if not isinstance(descriptor, Mapping):
            raise ArtifactIntegrityError(
                f"Artifact descriptor '{artifact_name}' must be an object."
            )
        _require_exact_fields(
            descriptor,
            {"path", "sha256", "size_bytes"},
            f"Artifact descriptor '{artifact_name}'",
        )
        if descriptor["path"] != ARTIFACT_FILENAMES[artifact_name]:
            raise ArtifactIntegrityError(
                f"Artifact descriptor '{artifact_name}' has an unexpected path."
            )
        digest = descriptor["sha256"]
        if not isinstance(digest, str) or not SHA256_PATTERN.fullmatch(digest):
            raise ArtifactIntegrityError(
                f"Artifact descriptor '{artifact_name}' has an invalid SHA-256 digest."
            )
        size = descriptor["size_bytes"]
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ArtifactIntegrityError(
                f"Artifact descriptor '{artifact_name}' has an invalid size."
            )
    return value


def _validate_manifest(value: object, expected_run_id: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ArtifactIntegrityError("Run manifest must be a JSON object.")
    fields = {
        "schema_version",
        "run_id",
        "state",
        "created_at",
        "updated_at",
        "finished_at",
        "source",
        "artifacts",
        "failure",
    }
    _require_exact_fields(value, fields, "Run manifest")
    schema_version = value["schema_version"]
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != ARTIFACT_MANIFEST_SCHEMA_VERSION
    ):
        raise ArtifactIntegrityError(
            f"Unsupported artifact manifest schema version {schema_version!r}."
        )
    if value["run_id"] != expected_run_id:
        raise ArtifactIntegrityError("Manifest run_id does not match its directory.")
    validate_run_id(value["run_id"])
    state = value["state"]
    if not isinstance(state, str) or state not in RUN_STATES:
        raise ArtifactIntegrityError(f"Unknown retained run state {state!r}.")
    _validate_timestamp(value["created_at"], "manifest.created_at", nullable=False)
    _validate_timestamp(value["updated_at"], "manifest.updated_at", nullable=False)
    _validate_timestamp(value["finished_at"], "manifest.finished_at", nullable=state == "partial")
    if state == "partial" and value["finished_at"] is not None:
        raise ArtifactIntegrityError("A partial manifest cannot have finished_at.")
    if state != "partial" and value["finished_at"] is None:
        raise ArtifactIntegrityError(f"A {state} manifest requires finished_at.")
    _validate_source(value["source"])
    _validate_failure(value["failure"], state)
    _validate_artifacts(value["artifacts"], state)
    return value


def _load_json_file(path: Path, description: str) -> Mapping[str, Any]:
    def reject_nonstandard_constant(value: str) -> None:
        raise ValueError(f"non-standard numeric constant {value!r}")

    try:
        with open(path, "r", encoding="utf-8") as file:
            value = json.load(file, parse_constant=reject_nonstandard_constant)
    except (OSError, UnicodeDecodeError, ValueError) as error:
        raise ArtifactIntegrityError(f"Could not read {description}: {error}") from error
    if not isinstance(value, Mapping):
        raise ArtifactIntegrityError(f"{description} must be a JSON object.")
    return value


def _canonical_transcript(
    value: object,
    *,
    expected_run_id: str,
    expected_source_media_id: str,
    integrity_error: bool,
) -> TranscriptionRun:
    """Validate one canonical transcript and bind it to its retained bundle."""

    error_type = ArtifactIntegrityError if integrity_error else GenerationArtifactError
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as error:
            raise error_type(
                f"Raw transcript is not valid JSON: {error.msg}."
            ) from error
    elif not isinstance(value, Mapping) and callable(getattr(value, "to_dict", None)):
        value = value.to_dict()

    try:
        transcript = TranscriptionRun.from_dict(value)
    except TranscriptionContractError as error:
        raise error_type(f"Raw transcript is not canonical: {error}") from error
    if transcript.run_id != expected_run_id:
        raise error_type(
            "Raw transcript run_id does not match its retained run."
        )
    if transcript.source_media_id != expected_source_media_id:
        raise error_type(
            "Raw transcript source_media_id does not match retained source identity."
        )
    return transcript


def _validate_versioned_artifact(
    value: object,
    description: str,
) -> Mapping[str, Any]:
    """Validate a stored JSON artifact without applying writer-side defaults."""

    if not isinstance(value, Mapping):
        raise ArtifactIntegrityError(f"{description} must be a JSON object.")
    schema_version = value.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
        or schema_version != ARTIFACT_JSON_SCHEMA_VERSION
    ):
        raise ArtifactIntegrityError(
            f"Unsupported {description.lower()} schema version {schema_version!r}."
        )
    return value


@dataclass(frozen=True)
class RetainedRunSummary:
    """One safe list result; corrupt bundles are reported rather than hidden."""

    run_id: str
    state: str
    created_at: str | None
    source_path: str | None
    usable: bool
    error: str | None = None


class RetainedRunSession:
    """Write-once builder for one retained run bundle."""

    def __init__(
        self,
        root: Path,
        run_path: Path,
        run_id: str,
        source: SourceIdentity,
        *,
        clock: Callable[[], datetime],
    ) -> None:
        self._root = root
        self.path = run_path
        self.run_id = run_id
        self._clock = clock
        try:
            initial_stat = run_path.stat(follow_symlinks=False)
        except OSError as error:
            raise GenerationArtifactError(
                f"Could not identify retained run directory '{run_id}': {error}"
            ) from error
        self._directory_identity = (initial_stat.st_dev, initial_stat.st_ino)
        created_at = _format_timestamp(clock())
        self._manifest: dict[str, Any] = {
            "schema_version": ARTIFACT_MANIFEST_SCHEMA_VERSION,
            "run_id": run_id,
            "state": "partial",
            "created_at": created_at,
            "updated_at": created_at,
            "finished_at": None,
            "source": source.to_dict(),
            "artifacts": {},
            "failure": None,
        }
        self._write_manifest()

    @property
    def state(self) -> str:
        return self._manifest["state"]

    def _ensure_partial(self) -> None:
        if self.state != "partial":
            raise GenerationArtifactError(
                f"Retained run '{self.run_id}' is already {self.state}."
            )

    def _active_run_path(self) -> Path:
        """Re-confine the active directory and reject replacement after creation."""

        run_path = _confined_child(self._root, self.run_id, must_exist=True)
        if run_path != self.path:
            raise GenerationArtifactError(
                f"Retained run '{self.run_id}' no longer resolves to its original directory."
            )
        try:
            current_stat = run_path.stat(follow_symlinks=False)
        except OSError as error:
            raise GenerationArtifactError(
                f"Could not identify retained run directory '{self.run_id}': {error}"
            ) from error
        if (current_stat.st_dev, current_stat.st_ino) != self._directory_identity:
            raise GenerationArtifactError(
                f"Retained run '{self.run_id}' directory was replaced; refusing access."
            )
        return run_path

    def _write_manifest(self, manifest: Mapping[str, Any] | None = None) -> None:
        content = _json_bytes(self._manifest if manifest is None else manifest)
        manifest_path = _confined_artifact(
            self._active_run_path(), MANIFEST_FILENAME, must_exist=False
        )
        _atomic_write_bytes(manifest_path, content, replace=True)

    def _write_artifact(self, artifact_name: str, content: bytes) -> Path:
        self._ensure_partial()
        if artifact_name in self._manifest["artifacts"]:
            raise GenerationArtifactError(
                f"Artifact '{artifact_name}' has already been written."
            )
        filename = ARTIFACT_FILENAMES[artifact_name]
        path = _confined_artifact(
            self._active_run_path(), filename, must_exist=False
        )
        _atomic_write_bytes(path, content, replace=False)
        candidate_manifest = json.loads(json.dumps(self._manifest))
        candidate_manifest["artifacts"][artifact_name] = _artifact_descriptor(
            filename, content
        )
        candidate_manifest["updated_at"] = _format_timestamp(self._clock())
        self._write_manifest(candidate_manifest)
        self._manifest = candidate_manifest
        return path

    def write_settings(self, settings: Mapping[str, Any]) -> Path:
        """Persist the complete effective, versioned settings object."""

        normalized = _versioned_json_object(settings, "Generation settings")
        return self._write_artifact("settings", _json_bytes(normalized))

    def write_versions(self, versions: Mapping[str, Any]) -> Path:
        """Persist application, runtime, backend, and formatter versions."""

        normalized = _versioned_json_object(versions, "Generation versions")
        return self._write_artifact("versions", _json_bytes(normalized))

    def write_raw_transcript(self, transcript: object) -> Path:
        """Persist one canonical transcript object without provider dictionaries."""

        canonical = _canonical_transcript(
            transcript,
            expected_run_id=self.run_id,
            expected_source_media_id=self._manifest["source"]["media_id"],
            integrity_error=False,
        )
        return self._write_artifact(
            "raw_transcript", _json_bytes(canonical.to_dict())
        )

    def write_generated_srt(self, content: str) -> Path:
        """Persist the immutable SRT draft produced from the raw transcript."""

        if not isinstance(content, str):
            raise GenerationArtifactError("Generated SRT content must be text.")
        return self._write_artifact("generated_srt", content.encode("utf-8"))

    def write_published_srt(self, content: str) -> Path:
        """Optionally persist the exact published/merged SRT as a derived output."""

        if not isinstance(content, str):
            raise GenerationArtifactError("Published SRT content must be text.")
        return self._write_artifact("published_srt", content.encode("utf-8"))

    def complete(self) -> Mapping[str, Any]:
        """Atomically publish ``complete`` only after required files validate."""

        self._ensure_partial()
        missing = sorted(
            REQUIRED_COMPLETE_ARTIFACTS - set(self._manifest["artifacts"])
        )
        if missing:
            raise GenerationArtifactError(
                "Cannot complete retained run; missing artifact(s): "
                + ", ".join(missing)
                + "."
            )
        finished_at = _format_timestamp(self._clock())
        candidate_manifest = json.loads(json.dumps(self._manifest))
        candidate_manifest["state"] = "complete"
        candidate_manifest["updated_at"] = finished_at
        candidate_manifest["finished_at"] = finished_at
        candidate_manifest["failure"] = None
        # This state transition is deliberately last: readers cannot mistake a
        # run with missing/uncommitted artifacts for a complete bundle.
        self._write_manifest(candidate_manifest)
        self._manifest = candidate_manifest
        return json.loads(json.dumps(self._manifest))

    def _finish_with_failure(
        self, state: str, error: BaseException, *, stage: str
    ) -> Mapping[str, Any]:
        self._ensure_partial()
        if state not in {"failed", "interrupted"}:
            raise GenerationArtifactError("Invalid retained failure state.")
        if not isinstance(stage, str) or not stage.strip():
            raise GenerationArtifactError("Failure stage must be non-empty text.")
        message = str(error).strip() or error.__class__.__name__
        finished_at = _format_timestamp(self._clock())
        candidate_manifest = json.loads(json.dumps(self._manifest))
        candidate_manifest["state"] = state
        candidate_manifest["updated_at"] = finished_at
        candidate_manifest["finished_at"] = finished_at
        candidate_manifest["failure"] = {
            "stage": stage.strip(),
            "type": error.__class__.__name__,
            "message": message,
        }
        self._write_manifest(candidate_manifest)
        self._manifest = candidate_manifest
        return json.loads(json.dumps(self._manifest))

    def mark_failed(
        self, error: BaseException, *, stage: str = "generation"
    ) -> Mapping[str, Any]:
        """Finalize a partial bundle as failed; it remains inspectable, not usable."""

        return self._finish_with_failure("failed", error, stage=stage)

    def mark_interrupted(
        self, error: BaseException, *, stage: str = "generation"
    ) -> Mapping[str, Any]:
        """Finalize a partial bundle as interrupted and therefore not usable."""

        return self._finish_with_failure("interrupted", error, stage=stage)


class GenerationArtifactStore:
    """Configured retained-run root with strict inspection and deletion APIs."""

    def __init__(
        self,
        root: str | os.PathLike[str],
        *,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.root = _resolved_root(root, create=True)
        self._clock = clock or _utc_now

    def start_run(
        self,
        source: SourceIdentity,
        *,
        run_id: str | None = None,
    ) -> RetainedRunSession:
        """Create one exclusive retained directory and its partial manifest."""

        if not isinstance(source, SourceIdentity):
            raise GenerationArtifactError(
                "Retained runs require a SourceIdentity created from source media."
            )
        _validate_source(source.to_dict())
        resolved_id = validate_run_id(run_id) if run_id is not None else create_run_id()
        run_path = _confined_child(self.root, resolved_id, must_exist=False)
        try:
            run_path.mkdir(exist_ok=False)
        except FileExistsError as error:
            raise GenerationArtifactError(
                f"Retained run '{resolved_id}' already exists."
            ) from error
        try:
            return RetainedRunSession(
                self.root,
                run_path,
                resolved_id,
                source,
                clock=self._clock,
            )
        except Exception:
            # No manifest became visible successfully, so the empty/partial
            # directory is not a retained run and may be removed exactly.
            if run_path.exists() and not _is_link_or_junction(run_path):
                shutil.rmtree(run_path)
            raise

    def _run_path(self, run_id: str) -> Path:
        return _confined_child(self.root, run_id, must_exist=True)

    def inspect_run(
        self, run_id: str, *, verify_artifacts: bool = True
    ) -> Mapping[str, Any]:
        """Load a strict manifest and optionally verify every declared digest."""

        run_path = self._run_path(run_id)
        manifest_path = _confined_artifact(
            run_path, MANIFEST_FILENAME, must_exist=True
        )
        manifest = _validate_manifest(
            _load_json_file(manifest_path, "run manifest"), run_id
        )
        if verify_artifacts:
            for artifact_name, descriptor in manifest["artifacts"].items():
                artifact_path = _confined_artifact(
                    run_path,
                    ARTIFACT_FILENAMES[artifact_name],
                    must_exist=True,
                )
                try:
                    size = artifact_path.stat().st_size
                    digest = _sha256_file(artifact_path)
                except OSError as error:
                    raise ArtifactIntegrityError(
                        f"Could not verify artifact '{artifact_name}': {error}"
                    ) from error
                if size != descriptor["size_bytes"]:
                    raise ArtifactIntegrityError(
                        f"Artifact '{artifact_name}' size does not match its manifest."
                    )
                if digest != descriptor["sha256"]:
                    raise ArtifactIntegrityError(
                        f"Artifact '{artifact_name}' digest does not match its manifest."
                    )
            if "raw_transcript" in manifest["artifacts"]:
                raw_transcript_path = _confined_artifact(
                    run_path, RAW_TRANSCRIPT_FILENAME, must_exist=True
                )
                raw_transcript = _load_json_file(
                    raw_transcript_path, "raw transcript"
                )
                _canonical_transcript(
                    raw_transcript,
                    expected_run_id=run_id,
                    expected_source_media_id=manifest["source"]["media_id"],
                    integrity_error=True,
                )
        return json.loads(json.dumps(manifest))

    def inspect_run_details(self, run_id: str) -> Mapping[str, Any]:
        """Return verified manifest, settings, versions, and canonical transcript."""

        manifest = self.inspect_run(run_id, verify_artifacts=True)
        run_path = self._run_path(run_id)

        settings = None
        if "settings" in manifest["artifacts"]:
            settings = _validate_versioned_artifact(
                _load_json_file(
                    _confined_artifact(
                        run_path, SETTINGS_FILENAME, must_exist=True
                    ),
                    "generation settings",
                ),
                "Generation settings",
            )

        versions = None
        if "versions" in manifest["artifacts"]:
            versions = _validate_versioned_artifact(
                _load_json_file(
                    _confined_artifact(
                        run_path, VERSIONS_FILENAME, must_exist=True
                    ),
                    "generation versions",
                ),
                "Generation versions",
            )

        raw_transcript = None
        if "raw_transcript" in manifest["artifacts"]:
            raw_value = _load_json_file(
                _confined_artifact(
                    run_path, RAW_TRANSCRIPT_FILENAME, must_exist=True
                ),
                "raw transcript",
            )
            raw_transcript = _canonical_transcript(
                raw_value,
                expected_run_id=run_id,
                expected_source_media_id=manifest["source"]["media_id"],
                integrity_error=True,
            ).to_dict()

        return json.loads(
            json.dumps(
                {
                    "manifest": manifest,
                    "settings": settings,
                    "versions": versions,
                    "raw_transcript": raw_transcript,
                },
                ensure_ascii=False,
            )
        )

    def list_runs(self) -> tuple[RetainedRunSummary, ...]:
        """List valid and corrupt bundles without one bad run hiding its siblings."""

        summaries: list[RetainedRunSummary] = []
        try:
            children = tuple(self.root.iterdir())
        except OSError as error:
            raise GenerationArtifactError(
                f"Could not list retained runs in '{self.root}': {error}"
            ) from error
        for child in children:
            if not RUN_ID_PATTERN.fullmatch(child.name):
                continue
            try:
                manifest = self.inspect_run(child.name)
                summaries.append(
                    RetainedRunSummary(
                        run_id=child.name,
                        state=manifest["state"],
                        created_at=manifest["created_at"],
                        source_path=manifest["source"]["path"],
                        usable=manifest["state"] == "complete",
                    )
                )
            except GenerationArtifactError as error:
                summaries.append(
                    RetainedRunSummary(
                        run_id=child.name,
                        state="invalid",
                        created_at=None,
                        source_path=None,
                        usable=False,
                        error=str(error),
                    )
                )
        return tuple(sorted(summaries, key=lambda item: item.run_id, reverse=True))

    def read_immutable_draft(self, run_id: str) -> str:
        """Read a verified generated draft only from a complete retained run."""

        manifest = self.inspect_run(run_id, verify_artifacts=True)
        if manifest["state"] != "complete":
            raise GenerationArtifactError(
                f"Retained run '{run_id}' is {manifest['state']}, not complete."
            )
        path = _confined_artifact(
            self._run_path(run_id), GENERATED_SRT_FILENAME, must_exist=True
        )
        try:
            content = path.read_bytes()
        except (OSError, UnicodeDecodeError) as error:
            raise ArtifactIntegrityError(
                f"Could not read immutable generated draft: {error}"
            ) from error
        descriptor = manifest["artifacts"]["generated_srt"]
        if len(content) != descriptor["size_bytes"] or hashlib.sha256(
            content
        ).hexdigest() != descriptor["sha256"]:
            raise ArtifactIntegrityError(
                "Generated draft changed while it was being read."
            )
        try:
            return content.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ArtifactIntegrityError(
                f"Could not decode immutable generated draft as UTF-8: {error}"
            ) from error

    def delete_run(self, run_id: str) -> None:
        """Delete exactly one validated, non-linked run directory and its contents."""

        run_path = self._run_path(run_id)
        # Resolve and confinement checks happen again immediately before the
        # destructive operation to keep the deletion boundary obvious.
        run_path = _confined_child(self.root, run_id, must_exist=True)
        shutil.rmtree(run_path)
