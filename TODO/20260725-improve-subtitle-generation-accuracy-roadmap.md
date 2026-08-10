# Improve Subtitle Generation Accuracy Roadmap

Date: 2026-07-25

Status: Active

Current step: `ACC-04`

Last updated: 2026-08-10

Application baseline: `0.1.1`

Supersedes: `TODO/20260428-customize-whisper-arguments.md`

## Purpose

This document is the implementation source of truth for improving subtitle-generation accuracy through a sequence of independently shippable pull requests.

The roadmap covers:

- objective accuracy and correction-effort measurement
- selectable built-in Whisper models
- trusted user-provided Whisper-compatible models
- transcription language, decoding, prompt, context, VAD, and chunking controls
- word-aware subtitle formatting
- durable and reproducible generation artifacts
- import and analysis of manually corrected SRT files
- approved correction memory and project glossaries
- feedback-driven subtitle-style and post-correction profiles
- export of verified audio/transcript training data
- offline Whisper fine-tuning with versioned model promotion and rollback

Each roadmap item is intended to become one pull request. Every merged pull request must leave the existing application functional and provide a concrete improvement in product capability, output quality, recoverability, observability, or safety.

## Intended Outcome

The completed workflow should be:

```text
media input
    -> configured transcription backend and model
    -> canonical word/segment transcript with confidence
    -> configurable subtitle formatter
    -> generated SRT plus reproducible run artifacts
    -> user review and corrected SRT import
    -> approved glossary/style/training feedback
    -> optional offline model adaptation
    -> evaluated candidate model
    -> explicit promotion or rollback
```

The main product metric is reduced manual correction effort while maintaining or improving faithful recognition and valid SRT timing.

## How This Document Controls Work

The version of this document on the default branch is authoritative.

### Status Vocabulary

| Status | Meaning |
| --- | --- |
| `Planned` | The item is defined, but at least one prerequisite is incomplete. |
| `Ready` | All prerequisites are complete and this is the next permitted implementation PR. |
| `In progress` | An implementation PR is open and active. |
| `Blocked` | Work cannot continue; the blocker and unblock condition are recorded here. |
| `Complete` | The PR was merged, acceptance criteria passed, and evidence was recorded. |
| `Deferred` | The item was intentionally removed from the active sequence with a recorded reason. |

### Status Transition Rules

1. Normally exactly one item is `Ready` or `In progress`.
2. A roadmap PR may begin only when its item is `Ready` and every dependency is `Complete`.
3. The first commit of an implementation branch changes the item to `In progress` and records the GitHub PR number or URL when known.
4. Scope discovered during implementation must be reconciled here. Material additions become later roadmap items rather than silently expanding the active PR.
5. Before merge, the active item is changed to `Complete`, its evidence and completion date are recorded, and exactly one eligible successor is promoted from `Planned` to `Ready`.
6. A `Complete` status reaches the default branch only when the corresponding implementation PR is merged. Closing a PR without merging leaves the default-branch status unchanged.
7. A canonical blocker should be recorded through a small documentation update that sets the item to `Blocked`, explains the cause, and states the exact unblock condition.
8. No item may be marked `Complete` if the previous default generation workflow can no longer produce an SRT.

### Required Completion Record

Every completed item must update its section with:

- GitHub PR number or URL
- merge date
- implementation summary
- automated test command and result
- manual or integration verification result
- benchmark comparison when output accuracy or formatting changed
- migrations or default changes
- known limitations or follow-up decisions

## Product and Engineering Principles

### Keep Separate Concerns Separate

The system must keep these stages distinct:

1. **ASR transcription**: faithful audio-to-timed-text recognition.
2. **Subtitle formatting**: cue boundaries, line wrapping, duration, punctuation, and reading constraints.
3. **Post-correction**: conservative correction of known terminology or recurring errors.
4. **Editorial policy**: optional removal, addition, labeling, censorship, paraphrasing, or translation.

A final SRT may contain all four types of decisions. It must not automatically be treated as a verbatim ASR label.

### Preserve Backward Compatibility

Until a later PR explicitly changes a default after benchmark evidence:

- `tiny` remains the default transcription model
- English remains the omitted-language behavior
- current CLI arguments continue to work
- checkpoints and explicit segments continue to work
- `--merge` continues to work
- `off`, `basic`, and `speechbrain` cleaning modes remain available
- new accuracy behavior is additive or opt-in
- requesting an unavailable model or backend fails explicitly without silently falling back
- disabling all new options produces semantically equivalent SRT output

### Prefer Reversible Improvements

- Keep the raw transcription and original generated SRT immutable.
- Apply formatters and post-correctors as versioned derived outputs.
- Make learned terminology and style rules viewable, editable, disableable, and deletable.
- Train models offline and activate them only through an explicit promotion step.
- Keep the previous working model profile available for immediate rollback.

### Protect User Data

- Retaining generation history is opt-in.
- Retaining or copying source audio is a separate opt-in decision.
- Corrected text and audio used for training require explicit approval.
- Retained artifacts are stored outside temporary working directories and ignored by Git.
- The user can inspect, export, and delete retained runs, feedback, datasets, and adapters.
- No audio, transcript, dataset, or model is uploaded automatically.
- API keys or model-host credentials are never stored in application configuration or passed as ordinary CLI arguments.

### Treat Model Files as Trusted Inputs

- Do not execute arbitrary model-supplied Python code.
- Do not expose `trust_remote_code` through the UI or CLI.
- Prefer `safetensors` where the backend supports it.
- Record a remote model revision and a local model checksum where possible.
- Explain that serialized PyTorch checkpoints must come from a trusted source.

## Success Measures

`ACC-01` must establish the baseline values and evaluation command. Later PRs update the evidence column when relevant.

| Measure | Use | Baseline | Promotion rule |
| --- | --- | --- | --- |
| Manual editing minutes per media hour | Primary product outcome | Pending approved evaluation corpus | Lower is better. |
| Normalized generated-to-final text edit distance | Overall correction effort | Pending approved evaluation corpus | Lower is better. |
| WER and CER on approved verbatim references | Recognition accuracy | Pending approved evaluation corpus | Must not regress outside an agreed tolerance. |
| Proper-name and glossary-term accuracy | Domain terminology | Pending approved evaluation corpus | Must improve for terminology-focused changes. |
| Insertions/hallucinations on silence | Recognition reliability | Pending approved evaluation corpus | Must not regress. |
| Cue-boundary and timestamp error | Timing quality | Pending approved evaluation corpus | Must not regress for timing changes. |
| Subtitle-format violations | Cue readability and validity | Pending approved evaluation corpus | Must decrease for formatter changes. |
| Generation failure rate and actionable errors | Runtime reliability | Pending approved evaluation corpus | Must not regress. |

WER and CER are meaningful only when the reference is an approved verbatim transcript. Display-oriented final subtitles should instead be evaluated with correction effort and subtitle-aware text/timing/segmentation measures.

## Current Baseline and Constraints

The roadmap starts from these verified implementation facts:

- `process_input.py` hard-codes `whisper.load_model("tiny")`.
- The CLI can provide a language, but omitted language resolves to English.
- The GUI exposes no language or transcription-model controls.
- The GUI always invokes the CLI with `30s` checkpoints.
- Each checkpoint is transcribed independently, so normal previous-text conditioning does not cross application-created chunk boundaries.
- `whisper_timestamped` already accepts built-in model names and compatible local or Hugging Face model sources, but the app does not expose that capability.
- `transformers` and training dependencies are not part of the base installation.
- Whisper returns word timing and confidence information, but current SRT generation consumes only segment start, end, and text.
- Temporary JSON filenames encode chunk offsets, losing structured provenance and limiting timing precision.
- `generate_output.process_directory()` logs some output errors instead of propagating them.
- `main.py` deletes the shared temporary directory after each run.
- `.app-config.json` keeps only keys declared in `APP_CONFIG_DEFAULTS`; new persisted settings need explicit defaults and migration coverage.
- Existing tests mock the media/model boundary and do not download or run real Whisper models in normal CI.
- Windows, Python 3.13, Torch, Torchaudio, and optional ML dependencies require real capability probing rather than install-time assumptions.

## Target Internal Contracts

The implementation should converge on application-owned structures rather than exposing provider-specific dictionaries throughout the pipeline.

Minimum transcription contract:

```text
TranscriptionRun
  run_id
  source_media_id
  model_spec
  language
  preprocessing_settings
  segmentation_settings
  decoding_settings
  segments[]

TranscriptionSegment
  id
  start_ms
  end_ms
  text
  confidence
  words[]

TranscriptionWord
  start_ms
  end_ms
  text
  confidence
```

Minimum feedback contract:

```text
GenerationArtifact
  run manifest
  immutable raw transcript
  immutable generated SRT
  optional derived SRT versions

AlignedCorrection
  generated time/text
  corrected time/text
  edit operations
  label kind
  alignment confidence
  user approval state
```

Supported correction label kinds should include at least:

- `verbatim`
- `formatting`
- `editorial`
- `non_speech`
- `translation`
- `unknown`

Only approved `verbatim` samples may be exported as ASR training labels.

## Global Definition of Done for Every Roadmap PR

Every roadmap PR must satisfy all applicable requirements below:

- the application still starts through both CLI and GUI
- the previous default workflow can still generate an SRT
- the full deterministic test suite passes with `python -m pytest`
- new behavior has unit and orchestration coverage
- CLI and GUI remain consistent when the feature exists in both surfaces
- old configuration files load safely and receive tested defaults
- optional dependencies do not become mandatory base dependencies
- ordinary CI performs no real model download or network call
- failures are explicit, actionable, and never trigger a silent model/backend fallback
- user-facing behavior and installation changes are documented
- output-affecting changes include benchmark or golden-output evidence
- retained data has an explicit lifecycle and deletion path
- this roadmap is updated according to the status rules above

## Roadmap Summary

| ID | Outcome | Status | Depends on | Default rollout | GitHub PR | Evidence |
| --- | --- | --- | --- | --- | --- | --- |
| `ACC-01` | Accuracy baseline, reliable success/failure reporting, and explicit/automatic language selection | `Complete` | None | Existing defaults retained | [#13](https://github.com/hrkns/subtitles-generator/pull/13) | 184 automated tests passed; approved corpus pending |
| `ACC-02` | Canonical transcriber contract and selectable built-in models in the CLI | `Complete` | `ACC-01` | `tiny` remains default | [#14](https://github.com/hrkns/subtitles-generator/pull/14) | 216 deterministic tests passed; cached `tiny`/CPU smoke passed |
| `ACC-03` | Versioned model profiles and GUI parity | `Complete` | `ACC-02` | Existing GUI profile migrates to `tiny`/English | [#15](https://github.com/hrkns/subtitles-generator/pull/15) | 340 deterministic tests passed; cached smoke and isolated GUI readiness verified |
| `ACC-04` | Durable, reproducible, and deletable generation-run artifacts | `In progress` | `ACC-02`, `ACC-03` | Retention opt-in | Pending | 415 deterministic tests passed; retained lifecycle and byte-compatible golden output verified |
| `ACC-05` | Trusted local and Hugging Face Whisper-compatible model sources | `Planned` | `ACC-03`, `ACC-04` | Custom sources opt-in | Pending | Pending |
| `ACC-06` | Measured decoding presets, terminology prompts, and cross-chunk context | `Planned` | `ACC-01`, `ACC-03` | Current decoding remains default initially | Pending | Pending |
| `ACC-07` | Speech-aware chunking and optional VAD | `Planned` | `ACC-04`, `ACC-06` | Existing checkpoints remain available | Pending | Pending |
| `ACC-08` | Word-aware, configurable subtitle formatting | `Planned` | `ACC-02`, `ACC-07` | Legacy formatter remains available | Pending | Pending |
| `ACC-09` | Corrected-SRT import, alignment, and correction report | `Planned` | `ACC-04`, `ACC-08` | Analysis only; no automatic learning | Pending | Pending |
| `ACC-10` | Approved correction memory and project glossary learning | `Planned` | `ACC-06`, `ACC-09` | Suggestions/prompt bias opt-in | Pending | Pending |
| `ACC-11` | Feedback-driven subtitle-style and conservative post-correction profiles | `Planned` | `ACC-08`, `ACC-09`, `ACC-10` | Preview required before activation | Pending | Pending |
| `ACC-12` | Verified, consented ASR dataset curation and export | `Planned` | `ACC-09`, `ACC-10` | Export only; no training | Pending | Pending |
| `ACC-13` | Reproducible offline Whisper LoRA/PEFT training and candidate evaluation | `Planned` | `ACC-01`, `ACC-05`, `ACC-12` | Candidate remains inactive | Pending | Pending |
| `ACC-14` | Fine-tuned model registry, inference, promotion, and rollback | `Planned` | `ACC-05`, `ACC-13` | Explicit promotion only | Pending | Pending |

## Milestone 1: Measurable and Selectable Transcription

### ACC-01 - Establish Accuracy Baseline, Language Control, and Reliable Outcomes

Status: `Complete`

Depends on: None

#### User-Visible Outcome

Users can explicitly select a transcription language or choose automatic language detection from the CLI. Generation failures reliably result in a failed command rather than looking like successful output.

#### Scope

- Add `auto` as an explicit language mode that passes no forced language to the recognizer.
- Preserve English as the omitted-language behavior for compatibility.
- Add a deterministic evaluation command that consumes a manifest of media, generated SRT, reference SRT, language, reference kind, and grouping metadata.
- Report text edit distance and subtitle timing/segmentation measures for all references.
- Report WER/CER only for references marked `verbatim`.
- Allow external/private evaluation manifests without committing user media or transcripts.
- Add golden-output coverage for the current default SRT workflow.
- Propagate transcription/output failures to a non-zero CLI exit and an explicit GUI failure state.
- Record the initial baseline metrics in this document when an approved evaluation corpus is available.

#### Non-Goals

- No model selection.
- No default model or language change.
- No training or correction ingestion.

#### Acceptance Criteria

- `--language en` retains existing behavior.
- `--language auto` reaches the recognizer as automatic detection.
- Invalid language/configuration states fail before expensive transcription begins.
- Output-writing or parsing failures cannot be reported as successful generation.
- The evaluation command is deterministic and groups train/evaluation data by complete source recording.
- The current default golden SRT output remains unchanged unless a documented correctness defect is fixed.

#### Verification and Accuracy Gate

- Run `python -m pytest`.
- Run the evaluation command twice and verify identical reports.
- Perform one manual CLI smoke run with `en` and one with `auto`.
- Record baseline values in the Success Measures table; this PR is not required to improve WER.

#### Rollout and Rollback

- The new language mode and evaluation command are additive.
- Removing the new flag restores the previous English behavior.

#### Completion Record

- GitHub PR: [#13](https://github.com/hrkns/subtitles-generator/pull/13)
- Completed: 2026-07-29
- Test evidence: `python -m pytest -q -p no:cacheprovider` - 184 passed; deterministic repeated-report, language-routing, non-zero failure, GUI-state, silence, and golden-output cases are covered.
- Benchmark evidence: The evaluation command is implemented and exercised with deterministic synthetic fixtures. No approved private evaluation corpus is available in the repository, so baseline values remain pending.
- Notes: Merged in `1ef2337`. Omitted language remains English, `tiny` remains the model default, and the default SRT golden output is unchanged. Real-media `en`/`auto` smoke runs and corpus baselines remain pending on an approved local sample.

### ACC-02 - Introduce the Transcriber Contract and Built-In Model Selection

Status: `Complete`

Depends on: `ACC-01`

#### User-Visible Outcome

CLI users can choose a built-in Whisper model appropriate to their accuracy, speed, and hardware needs.

#### Scope

- Introduce application-owned transcription run, segment, and word structures.
- Introduce a `Transcriber` boundary and a `WhisperTimestampedTranscriber` implementation.
- Load one model per run and reuse it for every segment.
- Add a CLI model option for installed built-in Whisper identifiers.
- Add a CLI device option such as `auto`, `cpu`, `cuda`, or `mps`, subject to runtime support.
- Validate built-in names dynamically and reject typos explicitly.
- Normalize provider output before SRT generation.
- Pin the transcription packages to versions validated by the project or document a tested compatibility range.

#### Non-Goals

- No arbitrary local checkpoint, Hugging Face ID, or LoRA adapter yet.
- No GUI model selector yet.
- No default promotion away from `tiny`.

#### Acceptance Criteria

- Omitting model options loads `tiny` exactly once.
- Selecting a supported built-in model forwards the correct model and device settings.
- An unsupported name or device fails without fallback.
- Existing cleaning, checkpoints, segments, merge, and output behavior remain functional.
- SRT generation depends only on the canonical transcription contract, not raw provider dictionaries.

#### Verification and Accuracy Gate

- Run `python -m pytest`.
- Add mocked contract tests for each supported settings path.
- Add an opt-in cached smoke test for at least `tiny`; do not run model downloads in ordinary CI.
- Benchmark at least `tiny` and one larger model when hardware and evaluation data are available.

#### Rollout and Rollback

- `tiny` remains the default.
- The old behavior is recovered by omitting the new model/device options.

#### Completion Record

- GitHub PR: [#14](https://github.com/hrkns/subtitles-generator/pull/14)
- Completed: 2026-07-30
- Implementation summary: Added canonical transcription run, segment, and word contracts; a reusable `Transcriber` boundary and `WhisperTimestampedTranscriber` adapter; dynamic built-in model validation; explicit device selection; one-model-per-run reuse; and canonical-only SRT generation.
- Test evidence: `python -m pytest` - 216 passed and one opt-in smoke skipped; contract serialization, dynamic model discovery, model reuse, device routing, no-fallback failures, canonical SRT generation, and existing cleaning/checkpoint/segment/merge paths are covered.
- Integration verification: `SUBTITLES_RUN_WHISPER_SMOKE=1 python -m pytest tests/test_whisper_smoke.py -q -p no:cacheprovider` - one passed with the validated cached `tiny` model on CPU, provider-version and checkpoint-checksum validation, and network access blocked. `python main.py --help` exited successfully and exposed `--model` and `--device`; invalid model and unavailable CUDA requests exited non-zero before media preprocessing.
- Benchmark evidence: The ACC-01 default SRT golden output remains unchanged. A comparative `tiny` versus larger-model accuracy benchmark remains pending because no approved evaluation corpus or target benchmark hardware is available.
- Migrations or default changes: No configuration migration is required. `tiny`, `auto` device selection, and omitted-language English behavior remain the defaults. `whisper-timestamped==1.15.9` and `openai-whisper==20250625` are pinned.
- Known limitations: Selection is CLI-only and limited to built-in models. GUI parity is deferred to `ACC-03`; local and Hugging Face models remain deferred to `ACC-05`. The cached smoke uses silence, so it validates real loading, inference, and contract normalization but not non-empty speech recognition accuracy.
- Notes: Merged in `5866d49`. `tiny`, automatic device selection, and omitted-language English behavior remain the defaults. GUI parity remains scoped to `ACC-03`, and trusted local or Hugging Face models remain scoped to `ACC-05`.

### ACC-03 - Add Versioned Model Profiles and GUI Parity

Status: `Complete`

Depends on: `ACC-02`

#### User-Visible Outcome

GUI users can select language, built-in model, and device settings, save a preferred profile, and see actionable readiness information before generation starts.

#### Scope

- Add an explicit application-config schema version.
- Add tested migration for existing `.app-config.json` files.
- Persist transcription profiles containing model, device, language, and later-compatible option groups.
- Add GUI language, model, and device controls.
- Add model-resource guidance and readiness validation without blocking GUI responsiveness.
- Preserve cancellation and window-close behavior during readiness checks and generation.
- Make GUI command construction reflect the selected profile rather than hard-coded transcription choices.

#### Non-Goals

- No custom model source.
- No model download initiated without an explicit user action.
- No automatic selection of a larger model.

#### Acceptance Criteria

- Existing configs migrate to a profile equivalent to `tiny` and English.
- CLI and GUI produce equivalent settings for the same profile.
- Invalid or unavailable devices are reported before media preprocessing.
- Saved and one-run override precedence is explicit and tested.
- Config saving preserves every declared transcription setting.

#### Verification and Accuracy Gate

- Run `python -m pytest`.
- Exercise config migration tests, GUI command tests, readiness failure tests, and cancellation tests.
- From a real GUI instance, verify readiness and exact GUI-to-CLI command materialization for the compatibility profile and one alternate built-in model without downloading model assets.
- Run a real cached-provider inference smoke for at least the compatibility model. Alternate-model inference as part of a larger-model accuracy comparison remains the deferred ACC-02 benchmark item until approved evaluation media, hardware, and model assets are available; it is not required to verify ACC-03 GUI/profile parity.

#### Rollout and Rollback

- Existing users retain equivalent behavior after migration.
- Selecting the compatibility profile restores the prior model/language behavior.

#### Completion Record

- GitHub PR: [#15](https://github.com/hrkns/subtitles-generator/pull/15)
- Completed: 2026-08-10
- Implementation summary: Added root config schema version 1 and immutable versioned transcription profiles; safe in-memory migration; atomic profile persistence; complete-run-profile then field-level explicit/saved/compatibility precedence; shared model, language, and device validation before preprocessing; GUI Preferred/Compatibility controls and one-run overrides; authoritative full-profile GUI-to-CLI materialization through `--transcription-profile-json`; qualitative resource/cache guidance; and cancellable asynchronous readiness in a non-Qt child process so the Windows PyQt and Torch runtimes remain isolated.
- Test evidence: `python -m pytest -q -p no:cacheprovider` - 340 passed and one opt-in smoke skipped. Coverage includes profile serialization/migration/preservation, complete-profile parsing and scalar-flag exclusivity, exact Preferred `option_groups` handoff and Compatibility group clearing, declared config/profile fallback with unrelated `ValueError` and `RuntimeError` fail-fast behavior, malformed/non-UTF-8/future-config no-overwrite behavior with explicit-run-profile preservation, CLI compatibility fallback (including built-in `basic`/`speechbrain` strategy defaults), CLI saved-profile and partial-override orchestration, invalid model/language/device no-fallback cases, GUI command-to-CLI round trips, selected-language output naming and messaging, readiness no-load/cache/failure behavior, and readiness/generation cancellation, post-exit outcome preservation, and close-startup races. `python -m py_compile` passed for all changed production modules, and `git diff --check` reported no whitespace errors.
- Integration verification: `python main.py --help` and `python main.py --version` succeeded. On 2026-08-07, a real offscreen PyQt instance resolved Compatibility to the complete `tiny`/`auto`/English profile with empty `option_groups` and an alternate Preferred profile to `small`/CPU/Spanish with a non-empty decoding option group. Both GUI commands used only `--transcription-profile-json`; parsing those commands reproduced the selected profiles exactly, with no scalar profile flags or saved-profile inheritance. Isolated readiness reported the compatibility model as cached and the alternate as uncached, while the Whisper cache remained unchanged (`tiny.pt` only). `SUBTITLES_RUN_WHISPER_SMOKE=1 python -m pytest tests/test_whisper_smoke.py -q -p no:cacheprovider` then passed a real cached `tiny`/CPU inference with network access blocked.
- Benchmark evidence: The ACC-01 default golden SRT remains covered and no transcription or formatter default changed. Speed, resource, recognition-accuracy, and correction-effort comparisons remain pending because there is no approved evaluation corpus or target hardware in the repository; no larger model was downloaded for this PR.
- Migrations or default changes: Unversioned/root-v0 app configs migrate in memory to schema version 1 with profile version 1 and `tiny`/`auto` device/English compatibility settings. A complete explicit run profile replaces the saved profile atomically, including `option_groups`; when it is absent, resolution remains per field from scalar CLI value to saved preferred profile to compatibility value. Existing cleaning and path settings are retained. Invalid, malformed, or unsupported future config/profile data is surfaced and never overwritten; CLI generation uses the explicit run profile when present and built-in defaults for other config-backed settings. Defaults and generated SRT semantics are unchanged.
- Known limitations: ACC-03 supports installed built-in Whisper identifiers only; trusted local and Hugging Face sources remain deferred to `ACC-05`. `option_groups` are preserved for later settings but are not yet editable. Cache inspection is best effort and may report unknown for compatible providers. Full alternate-model inference was explicitly removed from the ACC-03 merge gate because ACC-03 changes GUI/profile resolution and command handoff, while built-in model execution is covered by the ACC-02 transcriber contract. The ACC-02 larger-model benchmark remains pending because no alternate model, approved evaluation sample, or target hardware is available; no checkpoint is downloaded solely for GUI-parity verification.
- Notes: Merged through commit `e54a913`. ACC-04 is now the active implementation item.

## Milestone 2: Reproducible and Extensible Generation

### ACC-04 - Persist Durable, Reproducible Generation Artifacts

Status: `In progress`

Depends on: `ACC-02`, `ACC-03`

#### User-Visible Outcome

Users can opt to retain a generation run, inspect how it was produced, reopen its immutable draft, and delete its retained artifacts.

#### Scope

- Replace the shared temporary workspace with a run-scoped temporary directory.
- Use structured millisecond offsets instead of extracting provenance solely from filenames.
- Add opt-in retained run bundles outside the temporary directory.
- Persist a schema-versioned manifest, canonical raw transcript, immutable generated SRT, settings, versions, and completion/failure state.
- Record source identity using a stable media ID/hash and a path reference; do not copy source audio by default.
- Add list, inspect, and delete operations in the CLI and an appropriate GUI entry point.
- Make artifact writes atomic and distinguish complete from partial/failed runs.
- Add retained-data paths to `.gitignore` where appropriate.

#### Non-Goals

- No corrected-SRT import.
- No automatic learning.
- No default source-audio retention.

#### Acceptance Criteria

- Concurrent or stale runs cannot contaminate one another's JSON or SRT output.
- Normal temporary cleanup remains safe and scoped to the exact run directory.
- An opted-in retained run survives normal cleanup and contains sufficient information to reproduce its settings.
- Failed runs cannot be mistaken for valid training or benchmark artifacts.
- Users can delete a retained run completely.

#### Verification and Accuracy Gate

- Run `python -m pytest`.
- Test run isolation, atomic writes, interruption/failure states, Unicode paths, deletion, and cleanup boundaries.
- Confirm compatibility-profile SRT content does not change.

#### Rollout and Rollback

- Retention is opt-in.
- Disabling retention leaves only run-scoped temporary behavior.

#### Completion Record

- GitHub PR: Pending
- Completed: Pending merge
- Implementation summary: Replaced shared temporary output with timestamp/UUID run workspaces whose cleanup is confined to the exact child; threaded structured millisecond ranges, the selected profile, exact applied provider options, and transcription/cleaning settings into the canonical run; added streamed SHA-256 source identity with post-transcription revalidation; added atomic, schema-versioned retained bundles with partial/complete/failed/interrupted states, checksummed and identity-bound canonical transcript/settings/versions/generated SRT and optional merged published SRT; made user SRT publication atomic while preserving platform newline bytes; added CLI and scrollable GUI retention, verified detail inspection, immutable-draft view, and confirmed deletion; rejected credential-like profile option keys; and deferred media/transcription imports so version/help/retained-run management do not initialize the media or model stack.
- Test evidence: `python -m pytest -q -p no:cacheprovider` - 415 passed and one opt-in cached-provider smoke skipped. Coverage includes concurrent/stale workspace isolation, exact cleanup boundaries, source hashing, post-transcription revalidation and change detection, Unicode paths/content, canonical transcript/run/source binding, immutable and atomic artifact writes, manifest-last completion, corrupt/missing/digest-mismatched artifacts, strict JSON/schema handling, active-directory replacement, partial/failure/interruption states, traversal/symlink/junction-safe inspection and deletion, retention opt-out, selected-versus-applied settings/profile/segmentation serialization, credential-like option rejection at profile and CLI boundaries, CLI parsing and generation/management exclusivity (including empty IDs), management paths that bypass media/model work, GUI opt-in/non-persistence and list/detail-inspect/view/delete behavior in a scrollable live layout, merged draft/published separation, atomic output failure, and the byte-compatible ACC-01 golden SRT. `python -m py_compile` passed for all changed production modules and `git diff --check` reported no whitespace errors.
- Integration verification: `python main.py --help`, `python main.py --version`, and `python main.py --list-retained-runs` succeeded on 2026-08-10 without importing the locally unavailable libmagic runtime. The orchestration suite created a retained run from a Unicode-named source, verified its source digest, manifest and artifact digests, complete profile option groups, cleaning and millisecond ranges, canonical transcript, immutable SRT, versions, source non-copying, survival after exact temporary cleanup, then exercised inspection and complete deletion. Real model inference was not repeated because ACC-04 does not change recognition and the cached-provider smoke remains opt-in.
- Benchmark evidence: The ACC-01 compatibility-profile golden SRT is byte-for-byte unchanged. ACC-04 changes isolation and persistence rather than recognition or formatting, so no new accuracy benchmark is required.
- Migrations or default changes: No app-config migration is required because retention is a per-run option and is not persisted. Retention remains disabled by default. Temporary workspaces remain under `./tmp/` but are unique run children; opted-in bundles use the Git-ignored `./retained_runs/` root. Source media is hashed, revalidated, and referenced, never copied by default. Existing profiles remain schema version 1, with credential-like option keys now rejected rather than stored or sent through ordinary CLI profile JSON.
- Known limitations: Immutability is enforced by write-once application APIs plus manifest digests rather than filesystem permissions. A hard process termination can leave a visible non-usable `partial` bundle. Bundles are directly portable directories, but there is no separate archive/export command. Retained reproduction still depends on access to the recorded source path or another file with the recorded SHA-256 identity and compatible local model/runtime assets.
- Notes: Implementation and deterministic verification are complete locally. Keep `ACC-04` In progress and `ACC-05` Planned until the implementation PR is merged; then record the PR/merge date and promote the eligible successor according to the status rules.

### ACC-05 - Support Trusted User-Provided Whisper-Compatible Models

Status: `Planned`

Depends on: `ACC-03`, `ACC-04`

#### User-Visible Outcome

Users can select a trusted compatible local checkpoint/folder or a pinned Hugging Face Whisper model and receive a clear readiness result before transcription.

#### Scope

- Support compatible local `.pt` checkpoints through the OpenAI Whisper backend.
- Support compatible local model folders and Hugging Face model IDs through an optional Transformers installation.
- Add backend, source, cache, and revision fields to versioned model profiles.
- Add CLI paths/identifiers and GUI file/folder/model-ID selection.
- Validate source classification, dependency availability, device support, and model readiness.
- Record remote revision or local checksum in retained manifests.
- Add a separate optional requirements/install path for Transformers support.
- Reject raw HTTP model URLs and unknown ambiguous identifiers.

#### Non-Goals

- No arbitrary Python model plugins.
- No unrelated ASR architecture without a dedicated provider implementation.
- No standalone PEFT/LoRA adapter inference yet.

#### Acceptance Criteria

- Built-in and custom sources use the same canonical transcription result contract.
- Missing files, missing optional dependencies, incompatible checkpoints, download failures, and device errors are actionable.
- Requested custom models never silently fall back to `tiny`.
- Model load occurs once per run.
- Ordinary CI uses fakes/local fixtures and performs no remote download.

#### Verification and Accuracy Gate

- Run `python -m pytest`.
- Add opt-in smoke coverage for a cached Hugging Face Whisper model and a trusted local checkpoint.
- Benchmark a custom candidate before recommending or saving it as a preferred profile.

#### Rollout and Rollback

- Custom sources are opt-in.
- Switching the profile back to a built-in model requires no reinstall or config deletion.

#### Completion Record

- GitHub PR: Pending
- Completed: Pending
- Test evidence: Pending
- Benchmark evidence: Pending
- Notes: Pending

## Milestone 3: Accuracy Controls and Better SRT Construction

### ACC-06 - Add Decoding Presets, Terminology Prompts, and Chunk Context

Status: `Planned`

Depends on: `ACC-01`, `ACC-03`

#### User-Visible Outcome

Users can select measured speed/accuracy decoding presets, provide project terminology, and preserve relevant context across application-created audio chunks.

#### Scope

- Add named `fast`, `balanced`, and `accurate` decoding presets rather than initially exposing every low-level Whisper argument.
- Define and validate the exact decoding parameters in each preset.
- Add optional manual prompt text and terminology-file input.
- Carry a bounded tail of approved or sufficiently confident previous-chunk text into the next chunk's initial prompt.
- Prioritize terminology and recent context within the model's prompt limit.
- Record the effective prompt source and decoding settings in retained manifests without duplicating sensitive content unnecessarily.
- Expose the settings in CLI profiles and GUI controls.
- Preserve low-confidence word information for review and later active-learning workflows.

#### Non-Goals

- No automatically learned glossary yet.
- No default promotion of `accurate` without benchmark evidence.
- No unconstrained text postprocessor.

#### Acceptance Criteria

- Each preset maps to a documented, validated parameter set.
- Invalid parameter combinations fail before transcription.
- Context does not cross unrelated explicit segments or retained runs.
- A bad previous prediction cannot grow the prompt without bounds.
- The compatibility preset reproduces existing decoding behavior.

#### Verification and Accuracy Gate

- Run `python -m pytest`.
- Benchmark all presets on the frozen corpus.
- Measure proper-name accuracy with and without terminology prompting.
- Keep any non-winning preset opt-in and record the result rather than claiming an accuracy gain.

#### Rollout and Rollback

- The compatibility/fast preset remains the initial default.
- Clearing prompt/context settings restores independent chunk transcription.

#### Completion Record

- GitHub PR: Pending
- Completed: Pending
- Test evidence: Pending
- Benchmark evidence: Pending
- Notes: Pending

### ACC-07 - Add Speech-Aware Chunking and Optional VAD

Status: `Planned`

Depends on: `ACC-04`, `ACC-06`

#### User-Visible Outcome

Users can avoid cutting speech at arbitrary fixed boundaries and can optionally reduce silence-related hallucinations with a validated VAD strategy.

#### Scope

- Replace the GUI's hard-coded `30s` decision with selectable chunking strategies.
- Preserve fixed checkpoints and explicit segments as supported strategies.
- Add silence-aware chunk boundary selection using existing lightweight audio capabilities.
- Add optional VAD only behind an explicit optional dependency/readiness check.
- Define overlap, boundary padding, context, and duplicate-resolution rules.
- Store original/global timestamps directly in canonical results.
- Remap timestamps deterministically after VAD or overlapping chunks.
- Expose strategy and limits in CLI profiles and GUI controls.

#### Non-Goals

- No speaker diarization.
- No claim that audio cleaning or VAD universally improves every input.
- No removal of checkpoints or explicit segment regeneration.

#### Acceptance Criteria

- No speech interval is silently dropped by chunk remapping.
- Global timestamps remain monotonic and within media duration.
- Overlap does not produce duplicate final cues.
- Unavailable VAD fails explicitly and leaves other strategies usable.
- Explicit user-selected ranges remain authoritative.

#### Verification and Accuracy Gate

- Run `python -m pytest`.
- Add synthetic boundary, overlap, silence, and timestamp-remapping tests.
- Run opt-in real-media smoke tests for fixed, silence-aware, and VAD strategies.
- Compare deletions, insertions, silence hallucinations, and boundary errors against fixed checkpoints.

#### Rollout and Rollback

- Existing fixed checkpoints remain selectable.
- Any new default requires a measured win and a documented rollback profile.

#### Completion Record

- GitHub PR: Pending
- Completed: Pending
- Test evidence: Pending
- Benchmark evidence: Pending
- Notes: Pending

### ACC-08 - Generate Word-Aware, Configurable Subtitle Cues

Status: `Planned`

Depends on: `ACC-02`, `ACC-07`

#### User-Visible Outcome

Users can produce more readable SRT cues using word timing, pauses, punctuation, and configurable display constraints instead of receiving raw Whisper segments only.

#### Scope

- Introduce a subtitle formatter operating on canonical words/segments.
- Add a `legacy` profile matching current cue construction.
- Add a measured readable profile using pause and punctuation boundaries.
- Support configurable cue duration, line count, line length, and reading-speed constraints.
- Preserve raw recognized text separately from formatted display text.
- Add deterministic handling for long media, overlaps, empty cues, Unicode, and multiline text.
- Validate and serialize SRT through application-owned cue structures.
- Expose formatter profiles in CLI and GUI.

#### Non-Goals

- No translation.
- No automatic removal or invention of spoken text.
- No feedback learning yet.

#### Acceptance Criteria

- Legacy profile passes golden-output compatibility tests.
- Readable profile produces valid, ordered, non-empty SRT cues.
- Formatter rules are deterministic and reversible by regenerating from immutable raw transcription.
- Text formatting cannot mutate raw transcription artifacts.
- Merge behavior remains defined and covered.

#### Verification and Accuracy Gate

- Run `python -m pytest`.
- Add golden SRT cases for pauses, punctuation, long words, Unicode, long media, and split/merge boundaries.
- Compare formatter violations and manual formatting edits against the legacy profile.

#### Rollout and Rollback

- Legacy profile remains available.
- Promote another default only after lower formatting/correction effort is demonstrated.

#### Completion Record

- GitHub PR: Pending
- Completed: Pending
- Test evidence: Pending
- Benchmark evidence: Pending
- Notes: Pending

## Milestone 4: Capture and Reuse Human Corrections

### ACC-09 - Import and Align Corrected SRT Files

Status: `Planned`

Depends on: `ACC-04`, `ACC-08`

#### User-Visible Outcome

Users can associate a manually corrected SRT with its retained generation run and receive an auditable report of text, timing, insertion, deletion, split, and merge changes.

#### Scope

- Add CLI and GUI operations to import a final SRT for a retained run.
- Preserve the immutable generated SRT and store the final SRT as a separate version.
- Match cues using ordered time overlap, center distance, and text similarity rather than cue index.
- Support `1:1`, `1:many`, `many:1`, inserted, deleted, and retimed cue relationships.
- Produce word-level insert/delete/substitute operations within aligned windows.
- Assign alignment confidence and quarantine ambiguous matches for review.
- Produce correction-effort, timing, and segmentation reports.
- Make import idempotent and preserve multiple explicitly versioned final revisions if supported.

#### Non-Goals

- No automatic glossary updates.
- No model weight updates.
- No assumption that every final edit is verbatim speech.

#### Acceptance Criteria

- Cue indices are never the sole alignment key.
- Mismatched media/run imports fail safely.
- Ambiguous alignment is visible and excluded from downstream learning by default.
- Original and final Unicode/multiline text remain lossless.
- Re-importing the same final file does not duplicate feedback.

#### Verification and Accuracy Gate

- Run `python -m pytest`.
- Cover replace, insert, delete, retime, split, merge, Unicode, and ambiguous alignment fixtures.
- Manually validate reports for representative historical generated/final pairs.
- Record alignment precision on an approved reviewed sample before enabling downstream automation.

#### Rollout and Rollback

- Import is additive and analysis-only.
- Deleting imported feedback leaves the immutable generated run intact.

#### Completion Record

- GitHub PR: Pending
- Completed: Pending
- Test evidence: Pending
- Benchmark evidence: Pending
- Notes: Pending

### ACC-10 - Add Approved Correction Memory and Project Glossaries

Status: `Planned`

Depends on: `ACC-06`, `ACC-09`

#### User-Visible Outcome

Users can approve recurring proper names and terminology corrections, scope them to a language/project, and reuse them as transparent recognition hints and review suggestions.

#### Scope

- Derive candidate substitutions from high-confidence aligned corrections.
- Require explicit user approval before adding a glossary entry.
- Store alias, canonical form, language, project scope, case behavior, support count, and provenance.
- Let users inspect, edit, disable, and delete entries.
- Inject bounded approved terminology through the prompt mechanism from `ACC-06`.
- Apply deterministic replacements only for explicitly marked unambiguous entries.
- Present context-dependent entries as suggestions rather than silent replacements.
- Track whether a glossary suggestion was accepted or reverted.

#### Non-Goals

- No automatic acceptance based only on frequency.
- No global cross-user sharing.
- No model fine-tuning.

#### Acceptance Criteria

- Unapproved corrections never influence later output.
- Glossary scope and language are enforced.
- Prompt construction is deterministic, bounded, and recorded in the run manifest.
- Disabling or deleting an entry immediately removes its future influence.
- Raw transcription and original generated SRT remain immutable.

#### Verification and Accuracy Gate

- Run `python -m pytest`.
- Test approval, scope, prompt priority, ambiguity, deletion, and rollback.
- Demonstrate improved proper-name accuracy or reduced repeated manual corrections on the frozen terminology subset.

#### Rollout and Rollback

- Glossary influence is opt-in per profile initially.
- Disable the glossary profile to restore the prior transcription path.

#### Completion Record

- GitHub PR: Pending
- Completed: Pending
- Test evidence: Pending
- Benchmark evidence: Pending
- Notes: Pending

### ACC-11 - Learn Subtitle Style and Offer Conservative Post-Corrections

Status: `Planned`

Depends on: `ACC-08`, `ACC-09`, `ACC-10`

#### User-Visible Outcome

Users can derive previewable project-specific subtitle-style settings and conservative correction suggestions from approved feedback without changing the acoustic model.

#### Scope

- Separate recognition, formatting, editorial, non-speech, and translation edits.
- Derive candidate formatter-profile changes from approved formatting edits.
- Support punctuation, capitalization, speaker-label, filler-word, line-layout, and cue-layout preferences as explicit rules/settings.
- Start post-correction with glossary, rules, and retrieval of approved analogous corrections.
- Include neighboring cues and no-change examples in any later learned text corrector.
- Require preview/acceptance before applying new style or correction profiles by default.
- Preserve text/timing provenance for every suggested or applied change.
- Re-run formatting/alignment when a post-correction materially changes cue text.

#### Non-Goals

- No unconstrained model may silently rewrite dialogue.
- No text-only corrector may be treated as evidence of what was acoustically spoken.
- No automatic training-data approval.

#### Acceptance Criteria

- Users can inspect why each rule or correction was suggested.
- A no-op profile leaves generated output unchanged.
- Rejected/reverted suggestions are recorded and stop recurring according to documented rules.
- Formatting/editorial preferences never enter the ASR training label pool.
- Applied changes create a derived SRT version and do not mutate the original.

#### Verification and Accuracy Gate

- Run `python -m pytest`.
- Test no-change, preview, accept, reject, revert, provenance, and timing reformat paths.
- Measure false corrections as well as accepted corrections.
- Promote only profiles that reduce manual edit effort without increasing invented text.

#### Rollout and Rollback

- Preview-only mode is the initial default.
- Deactivate the profile to regenerate from raw transcription and the selected base formatter.

#### Completion Record

- GitHub PR: Pending
- Completed: Pending
- Test evidence: Pending
- Benchmark evidence: Pending
- Notes: Pending

## Milestone 5: Curated Offline Model Adaptation

### ACC-12 - Curate and Export Verified ASR Training Data

Status: `Planned`

Depends on: `ACC-09`, `ACC-10`

#### User-Visible Outcome

Users can review and export a consented, auditable dataset containing audio clips paired only with approved verbatim transcripts.

#### Scope

- Add explicit correction-label classification and approval workflows.
- Export only approved `verbatim` audio/text pairs for ASR training.
- Resolve corrected timing against source audio; use reviewed forced alignment when timing changes make cue boundaries unreliable.
- Cut model-compatible audio clips with documented boundary padding and duration limits.
- Preserve raw and normalized reference text separately.
- Record media ID, language, project, speaker when known, source model/version, alignment method/confidence, consent, and provenance.
- Create train/validation/test splits by complete media/session/project and preferably speaker, never random neighboring cues.
- Produce a dataset audit report covering duration, label counts, duplicates, overlap, missing media, and split leakage.
- Support dataset export and cascading deletion without automatic upload.

#### Non-Goals

- No training in this PR.
- No use of unreviewed automatic corrections as labels.
- No automatic audio retention when consent is absent.

#### Acceptance Criteria

- Formatting, editorial, translation, unknown, and low-confidence samples are excluded by default.
- Every exported sample traces back to an approved correction and source run.
- The audit detects duplicated media across evaluation splits.
- Deleting consented source data removes or invalidates dependent export records according to a documented policy.
- Export format is consumable by the planned Transformers training pipeline.

#### Verification and Accuracy Gate

- Run `python -m pytest`.
- Test label filtering, clip boundaries, source mismatch, consent withdrawal, split grouping, duplicate detection, and Unicode.
- Manually audit a sample of exported audio/text pairs before allowing a training run.

#### Rollout and Rollback

- Dataset export is explicit and local.
- Removing the exported dataset does not affect normal generation or retained correction history.

#### Completion Record

- GitHub PR: Pending
- Completed: Pending
- Test evidence: Pending
- Benchmark evidence: Pending
- Notes: Pending

### ACC-13 - Train and Evaluate an Inactive Whisper Adapter Offline

Status: `Planned`

Depends on: `ACC-01`, `ACC-05`, `ACC-12`

#### User-Visible Outcome

Advanced users can run a reproducible offline LoRA/PEFT Whisper adaptation job and receive an inactive versioned candidate plus a comparison report.

#### Scope

- Add a separate optional training dependency set and installer/environment guidance.
- Keep training dependencies out of the normal application runtime.
- Add validated training configuration for base model, language/task, dataset version, seed, precision, adapter settings, and checkpoints.
- Support cancellation, resumption, and explicit failure states.
- Produce an adapter/checkpoint, immutable training manifest, logs, dataset fingerprint, and model card/report.
- Evaluate the base and candidate on the same frozen held-out groups.
- Report WER/CER, terminology accuracy, silence hallucinations, and subgroup regressions.
- Mark all training output as `candidate`; do not activate it in generation.
- Never upload datasets or adapters automatically.

#### Non-Goals

- No online weight update after each corrected SRT.
- No automatic candidate promotion.
- No claim of improvement without held-out evidence.

#### Acceptance Criteria

- Repeating the same configuration and data seed produces traceable comparable results.
- Training and evaluation groups have no detected media leakage.
- Failed or cancelled jobs cannot appear as valid candidates.
- The normal base install and generation workflow remain unaffected.
- Candidate metadata records the exact base-model dependency.

#### Verification and Accuracy Gate

- Run `python -m pytest` for application regressions.
- Run training-pipeline unit tests with tiny synthetic fixtures.
- Run one opt-in real training smoke job in a documented supported environment.
- Do not advance `ACC-14` to `Ready` unless the candidate pipeline produces a valid evaluation report; a candidate need not beat the baseline for this infrastructure PR.

#### Rollout and Rollback

- Training is a separate explicit command/environment.
- Candidate output remains inactive and can be deleted without affecting generation.

#### Completion Record

- GitHub PR: Pending
- Completed: Pending
- Test evidence: Pending
- Benchmark evidence: Pending
- Notes: Pending

### ACC-14 - Register, Run, Promote, and Roll Back Fine-Tuned Models

Status: `Planned`

Depends on: `ACC-05`, `ACC-13`

#### User-Visible Outcome

Users can register a compatible fine-tuned candidate, test it through the normal subtitle pipeline, explicitly promote it after evaluation, and immediately roll back to a previous working model profile.

#### Scope

- Add a model registry with `candidate`, `active`, `archived`, and `invalid` lifecycle states.
- Add explicit base-model plus PEFT-adapter loading or a validated merged-checkpoint path.
- Normalize fine-tuned inference through the existing transcriber contract.
- Run readiness and compatibility validation before generation.
- Compare candidate and active model output on the frozen evaluation corpus.
- Define configurable promotion gates for aggregate and protected-subset regressions.
- Require explicit user promotion; record promoter, evidence, date, versions, and settings.
- Keep at least one prior known-good profile available for rollback.
- Add GUI/CLI registry inspection, candidate trial, promotion, deactivation, and rollback.
- Validate the complete corrected-SRT-to-trained-model loop without making continual learning automatic.

#### Non-Goals

- No automatic promotion based solely on training loss.
- No irreversible replacement of base models.
- No shared/federated learning or cross-user data pooling.

#### Acceptance Criteria

- A standalone adapter cannot load without its exact compatible base model.
- Invalid candidates fail before media preprocessing and never silently fall back.
- Trial runs identify the candidate in retained manifests.
- Promotion requires stored evaluation evidence.
- Rollback restores the prior profile without reinstalling dependencies or deleting the candidate.
- Deleting a model reports dependent profiles/runs and follows a documented retention policy.

#### Verification and Accuracy Gate

- Run `python -m pytest`.
- Add registry lifecycle, adapter compatibility, promotion gate, rollback, and deletion tests.
- Run an opt-in end-to-end smoke test with a small compatible adapter.
- Promote only a candidate that reduces correction effort and passes WER/CER, terminology, timing, silence, and protected-subset non-regression gates.

#### Rollout and Rollback

- Candidate models remain inactive until promoted.
- One operation restores the previous known-good active profile.

#### Completion Record

- GitHub PR: Pending
- Completed: Pending
- Test evidence: Pending
- Benchmark evidence: Pending
- Notes: Pending

## Milestone Review Gates

At these points, update this document with observed results before proceeding:

### After ACC-03

- Confirm language and built-in model selection work in both CLI and GUI.
- Record model speed/resource/accuracy comparisons.
- Reorder later model work if a built-in model already meets the desired correction-effort target.

### After ACC-08

- Compare model, decoding, chunking, and formatting combinations.
- Select recommended profiles by language/hardware rather than assuming one universal default.
- Confirm retained raw transcript and formatted SRT remain separately reproducible.

### After ACC-11

- Measure how much correction memory and style profiles reduce manual work.
- Proceed to ASR fine-tuning only if sufficient approved verbatim data exists and lower-cost methods leave a material accuracy gap.

### After ACC-14

- Compare the full pipeline against the `ACC-01` baseline.
- Document the recommended default and rollback profile.
- Move any remaining experiments to separate dated TODO documents rather than leaving this roadmap indefinitely active.

## Deferred Follow-Up Candidates

These are intentionally outside the active PR sequence unless evidence promotes them into a new roadmap item:

- remote/cloud transcription providers that require a separate timestamp-alignment stage
- speaker diarization and speaker-specific adaptation
- translation of generated subtitles
- federated or cross-user learning
- automatic active-learning queues beyond confidence-based review suggestions
- unconstrained generative rewriting of subtitle text
- automatic model promotion
- automatic upload of audio, corrections, datasets, or models

## Decision Log

Record material roadmap decisions here so later PRs do not need to rediscover them.

| Date | Decision | Reason | Affected items |
| --- | --- | --- | --- |
| 2026-07-25 | Use stable `ACC-##` roadmap IDs and record GitHub PR numbers separately. | Dependencies remain stable even if GitHub PR numbering differs. | All |
| 2026-07-25 | Keep new quality behavior opt-in until benchmark evidence supports a default change. | Accuracy, speed, and hardware tradeoffs vary by input and environment. | `ACC-02` through `ACC-14` |
| 2026-07-25 | Treat corrected SRTs as review events, not automatic ASR labels. | Final subtitles can contain formatting and editorial changes that were not spoken. | `ACC-09` through `ACC-14` |
| 2026-07-25 | Train offline and promote models explicitly. | Prevent overfitting, regressions, and self-reinforcing errors. | `ACC-12` through `ACC-14` |

## References

- [`whisper_timestamped` model loading and transcription options](https://github.com/linto-ai/whisper-timestamped)
- [OpenAI Whisper model variants](https://github.com/openai/whisper#available-models-and-languages)
- [OpenAI speech-to-text prompting and reliability guidance](https://developers.openai.com/api/docs/guides/speech-to-text)
- [Hugging Face Whisper fine-tuning guide](https://huggingface.co/blog/fine-tune-whisper)
- [Hugging Face PEFT Whisper ASR guide](https://huggingface.co/docs/peft/main/task_guides/int8-asr)
- [SubER subtitle-quality metric paper](https://arxiv.org/abs/2205.05805)
