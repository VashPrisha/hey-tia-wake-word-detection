# Hey Tia Recall V6 team source handoff

This package contains the clean source and reproducibility record for the Hey Tia Recall Head V6
candidate and its standalone Android evaluation app.

## Contents

- `android_app/`: standalone V6 Android project with the reviewed ONNX model and detection cue.
- `training_pipeline/`: exact hash-verified V6 trainer, data adapter, tests, configuration,
  environment record, deterministic split record, selected checkpoint, ONNX model and run evidence.
- `PACKAGE_MANIFEST.json`: size, SHA-256 and purpose/category for every packaged payload file.
- `SHA256SUMS.txt`: payload checksums.
- `VERIFICATION_REPORT.json`: final independent checks performed before ZIP creation.
- `NOTICE.md`: ownership, third-party and data-handling notes.

`PACKAGE_MANIFEST.json` and `SHA256SUMS.txt` omit themselves to avoid checksum recursion. The ZIP
sidecar checksum authenticates the completed archive as a whole.

Start with `android_app/README.md` for the application and `training_pipeline/README.md` for training.

## What is deliberately excluded

- all WAV and other audio files;
- accepted-dataset audio, downloaded public audio and augmentation/feature caches;
- virtual environments, Gradle caches, IDE settings, build outputs and APKs;
- credentials, API keys and machine-private configuration;
- earlier V3/V4 Android model assets and unrelated repository material.

The manifests and split record contain training metadata, phrase text, file identities and hashes,
but not audio. Share them only with team members authorized to receive project training metadata.

## Verified model identity

- Recall Head V6 ONNX SHA-256:
  `08715777c0f0325b7df9c4b8337e35411b9e8f74ad124f8f295288cb42231cbf`
- V6 checkpoint SHA-256:
  `378deefc1f3db676d70d94d42f5933a4f2a152077cee1a4547ad751c0b456b54`
- V4 starting checkpoint SHA-256:
  `e9214581c847ba33c8ba67e4e5ead3d69ba96fc686e37d2bca4909034daf6cf8`

The included trainer and adapter match the hashes recorded in the successful V6 protocol. The
included metadata reconstructs all 54,597 enriched deterministic split rows exactly except for the
historical machine-specific `audio_path` field.

## Model status

V6 is an experimental candidate ready for independent testing, not a production-certified model.
At threshold 0.50 on the checkpoint-selection development set:

- clean positive recall: 99.410%; clean adversarial false acceptance: 6.301%;
- noisy positive recall: 99.339%; noisy adversarial false acceptance: 7.254%.

Development selected the checkpoint. Long-form false positives per hour, independent speakers,
multiple devices/rooms and final live-phone behavior remain required before release.

## Reproducing training

Source-level checks and ONNX inspection work from this package. Full integrity validation,
preflight, training and development evaluation require the separately controlled private audio and
the omitted augmentation/public-data caches described in `training_pipeline/README.md`. The package
does not pretend to be a redistributable audio dataset.

PyTorch checkpoints use Python serialization. Load them only in a trusted environment and verify
their SHA-256 first. The ONNX model is the reviewed deployment candidate.
