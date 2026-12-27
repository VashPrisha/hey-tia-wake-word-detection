# Hey Tia Recall Head V6 training source handoff

This archive contains the byte-identical V6 trainer and data adapter, their local
Python dependency closure, the successful preflight/smoke/final run records, the
selected checkpoint, the exported ONNX model, pinned environment information,
and the manifests needed to audit the run. It contains no WAV/audio files,
virtual environment, feature cache, augmentation cache, Android source, APK, or
intermediate model.

The final model is an experimental candidate selected on development data. It is
not a blind-test result and still requires new live-phone and independent-speaker
testing before deployment. Creating this handoff did not run training.

## Directory structure

| Path | Purpose |
| --- | --- |
| `source/package_root/project/` | Exact importable V6 source layout. The original `project` relationship to `PACKAGE_MANIFEST.json` is preserved. |
| `source/package_root/PACKAGE_MANIFEST.json` | Original complete package inventory used by integrity validation. It lists audio but does not contain audio. |
| `source/vendor_reference/` | Exact LiveKit WakeWord 2.1.2 augmentation source used by the run, plus its license. This is reference vendor code, not locally authored V6 code. |
| `configs/training_config.json` | Exact configuration extracted from the historical final `protocol.json`. |
| `tests/` | V6 adapter/loss/gate tests and the runtime parity-helper test. |
| `environment/` | Direct pinned requirements, full forensic `pip freeze`, system versions, commands, and test/ONNX checks. |
| `run_record/final/` | Unmodified final split, protocol, validation, metrics, selection, completion, report, and log files. |
| `run_record/preflight/` | Unmodified successful zero-update preflight record. |
| `run_record/smoke/` | Unmodified successful 25-step timing smoke record. |
| `artifacts/` | Selected V6 PyTorch checkpoint and final ONNX model. |
| `docs/` | Dependency closure, schemas/examples, hash verification, and provenance documents. |
| `MANIFEST.json` | File size, SHA-256, and purpose for every non-manifest package member. |
| `SHA256SUMS.txt` | Standard checksum list for the payload. |

`MANIFEST.json` and `SHA256SUMS.txt` follow the usual self-reference exception:
neither attempts to contain its own checksum. The final ZIP SHA-256 protects the
archive as a whole.

## Important source files

- `train_recall_head_v6.py` owns sampling, augmentation integration, loss and
  distillation, preflight, smoke training, full training, development evaluation,
  checkpoint gates, EMA selection, ONNX export, and runtime parity.
- `recall_head_v6_data.py` validates the original package, validates the dataset
  manifest, deduplicates by decoded-file SHA-256 identity, constructs the stable
  fit/development split, enriches metadata, and decodes/resamples masters only in
  memory.
- `manual_voice_tools.py` supplies `score_clip`, used by final ONNX/runtime parity.
- `model_repair_v3/common.py`, `evaluation.py`, `features.py`, and `train_head.py`
  are included because the unchanged V6 trainer imports functions through this
  package. `features.py` is imported transitively by `train_head.py` even though
  V6 does not call the V3 feature-cache builder.
- `training_handoff_metadata/` contains the four non-audio metadata inputs read
  directly by the adapter.
- `derived/recall_head_v4/run_20261117_042910_c350e5/` contains the necessary V4
  starting/teacher checkpoint and personal split. The V4 trainer itself is not
  imported by V6 and is intentionally excluded.

See `docs/dependency_closure.json` for the checked local-import closure.

## Dataset manifest schema

The private dataset is expected at
`source/package_root/project/accepted_dataset_v1/`. Its `manifest.jsonl` is
included, but all referenced audio is intentionally absent. Each nonblank line is
a JSON object with these required fields:

- `bytes`: integer file size.
- `category`: source category string.
- `clip_id`: stable source clip identifier.
- `label`: integer `0` or `1`.
- `relative_path`: safe POSIX-style path below `accepted_dataset_v1`; absolute
  paths and `..` are rejected.
- `selection_status`: audit/adjudication status.
- `sha256`: 64-character SHA-256 of the referenced audio file.
- `source_corpus`: corpus identifier such as `azure`, `livekit`, `new_samples`,
  `personal`, or `additional_real`.

The exact JSON Schema and a synthetic example are in `docs/`. The original full
dataset manifest and original package manifest are also included because their
hashes are part of the historical protocol.

## Deduplication and deterministic split

Rows are grouped by audio SHA-256. A hash appearing with both labels is a hard
error. Otherwise the canonical row is the lexicographic minimum of
`(relative_path, clip_id)`. The original manifest had 54,791 rows; the canonical
set has 54,597 unique audio hashes, 78 duplicate groups, and 194 extra duplicate
rows.

Personal data preserves the V4 assignment by audio hash: 20 fit and 5 development
clips for each of Hey Tia, Hey Kia, Hey Chia, Hey Pia, and Hey Dia. All other
records are stratified by `(source_corpus, training_category)`, ranked by
`SHA256("recall-head-v6-split-v1|1711|<audio-sha256>")`, and assigned approximately
20% to development while keeping at least one fit record for strata larger than
one. The result is 43,677 fit and 10,920 development hashes with zero hash
leakage. `split_manifest.jsonl` is the complete enriched historical split.

## Training recipe

- Seed: `1711`; planned optimizer steps: `5000`; evaluation every `250` steps.
- Starting model and frozen teacher: V4 selected checkpoint SHA-256
  `e9214581c847ba33c8ba67e4e5ead3d69ba96fc686e37d2bca4909034daf6cf8`.
- Effective batch: 256 = 64 positive + 64 adversarial slots + 96 official
  training-speech crops + 32 noise-only rows. An adversarial slot samples ordinary
  packaged speech with probability 0.2 and an adversarial clip otherwise.
- Compute microbatch: 16.
- Optimizer: AdamW, head learning rate `1e-4`, weight decay `0.01`, 500-step
  warmup, cosine decay to zero.
- Negative weight ramps from 1.0 to 4.0. EMA decay target is 0.999.
- Loss: calibrated hard-label BCE plus teacher BCE distillation with weight 1.0
  and temperature 2.0 (therefore the distillation term is multiplied by 4).
- Augmentation uses LiveKit WakeWord 2.1.2 `augment.py`; the exact complete
  configuration is in `configs/training_config.json` and the exact vendor file is
  in `source/vendor_reference/`.
- Deterministic development noise uses a SHA-seeded local noise segment at 12 dB
  SNR.

The encoder, detector normalization, and `head.out` affine are frozen. Only
internal `head.*` tensors excluding `head.out.*` are trainable. The exact changed
tensors are recorded in `run_record/final/completion.json`.

## Environment and commands

Use Python 3.12 on Windows with the CUDA 12.6 PyTorch wheels. The original run
used Python 3.12.16, PyTorch 2.11.0+cu126, an NVIDIA RTX 3060, and driver 610.88.
See `environment/system_info.json`, `requirements-direct.txt`, and
`pip-freeze.txt` for exact details. `pip-freeze.txt` is forensic evidence; use the
portable direct requirements for a new environment.

All validation, preflight, smoke, training, integrated evaluation/export, and
standalone ONNX-check commands are in `environment/COMMANDS.md`. Evaluation runs
inside the full trainer every 250 steps. Final export and parity run automatically
after an eligible checkpoint is selected; there is no separate historical export
CLI.

## Private inputs and omitted caches

These steps work without audio: Python compilation, local-import checks, the
packaged source tests, JSON/JSONL validation, checksum verification, and ONNX
structural/runtime-load validation.

These steps require the separately held private/original package:

- `plan` requires the dataset manifest, metadata, and V4 human split but does not
  decode audio.
- Full integrity validation requires every file listed in the original
  `PACKAGE_MANIFEST.json`, including all private audio. This source handoff alone
  intentionally cannot pass full-package integrity.
- Preflight requires packaged fit audio, the V4 checkpoint, local noise/RIR
  resources, a CUDA GPU, and performs no optimizer update.
- Smoke/full training additionally require the official streamed training-speech
  source; internet may be required.
- Development evaluation requires the private development audio. Final parity
  requires the personal development clips.

The trainer expects `derived/mixed_model_v1/cache/pools/noise.npy`,
`rirs.npy`, and `cache/negative_speech_files.json`. These augmentation/public-data
caches are deliberately excluded by the handoff requirements. Restore or rebuild
them on the original PC before preflight/training. Feature `.npy` caches and
development record caches from the completed run are also excluded.

## Results and limitations

The selected checkpoint is step 5000. It passed all development gates. Historical
clean/noisy AUROC values are 0.994172/0.992547; ordinary-speech false activations
were zero in both development conditions. The ONNX model passes `onnx.checker`
and CPU ONNX Runtime session creation. The original audio-based runtime parity
maximum error was `1.9431114196777344e-05`, below the required `1e-4`.

Limitations:

- Development selected the checkpoint and is not a blind test.
- Personal development represents one speaker/session.
- Synthetic/provisional positive labels retain their original handoff caveats.
- Official streamed background speech is not bitwise reproducible.
- Audio, public datasets, augmentation caches, and feature caches are absent.
- No Android source or APK is included; this archive is intended to be combined
  with the separately prepared clean Android V6 source package.

Historical JSON/log files are preserved byte-for-byte and may retain original
absolute path provenance. Newly written documentation and commands use portable
relative paths. One stale `Set-Location` path in the packaged copy of
`RECALL_HEAD_V4.md` was replaced with `<ORIGINAL_V4_PROJECT_ROOT>`; the original
file was not modified, and both original and packaged hashes are recorded in
`docs/provenance/ORIGINAL_DOCUMENT_HASHES.json`.

## Source hash verification

The included trainer SHA-256 is
`34b066f7caed35b00ad527c7f047768d8a7a7cc0d03f9f10994fd0821d723f0a` and
the included adapter SHA-256 is
`d574d029cb99ee3f51ebdde5b83a8539bf4ffda0ff879738ab3335579c9e2eed`.
Both match `run_record/final/protocol.json`. The machine-generated verification is
in `docs/source_hash_verification.json`.
