# Hey Tia GPU training handoff v1

## Objective

Create a new experimental Hey Tia wake-word model from the packaged accepted dataset while
preserving the parts of Recall Head V4 that performed well. The work must be versioned and must
not overwrite V4, the accepted dataset, or any source evidence.

The package prepares the evidence and reference implementation. The GPU-side agent must first
implement and validate a new dataset adapter and versioned trainer (suggested name:
`train_recall_head_v6.py`). The old `train_recall_head_v4.py` is a reference, not a command that
can consume the new dataset directly.

## Dataset snapshot

The packaged `accepted_dataset_v1` contains:

- 54,791 manifest rows and 54,791 WAV files.
- 21,184 positive rows.
- 33,607 negative rows.
- 54,597 unique audio SHA-256 values.
- 78 duplicate-hash groups containing 194 extra rows, all negative and with no cross-label
  conflicts. Deduplicate identical audio before training, or at minimum bind every identical hash
  to one split. The recommended policy is one canonical training row per SHA-256.
- 9,147 new-sample positives are risk-filtered provisional positives, not individually
  human-confirmed.
- 35 additional real positives are user-labelled and were not passed through the phoneme audit.
- 125 active personal recordings: 25 Hey Tia positives and 100 Kia/Chia/Pia/Dia confusers.
- The 953 new-sample review candidates, 3 inactive/reset personal takes, ambiguous old positive
  exclusions, and within-folder duplicate additions are excluded.

Source/label row counts in the manifest:

- Azure: 9,994 positives and 23,004 negatives (the negative count includes four reviewed
  positive-to-negative relabels).
- LiveKit: 1,983 positives and 10,503 negatives (including three reviewed relabels).
- New samples: 9,147 provisional positives.
- Personal session: 25 positives and 100 confusers.
- Additional real: 35 user-labelled positives.

## Required V4 lineage

Use `project/derived/recall_head_v4/run_20261117_042910_c350e5/best_uncalibrated.pt` as the
starting checkpoint and initial teacher unless a documented preflight proves a different lineage
is intentional. Do not fine-tune the calibrated ONNX file.

V4 reference hash and result:

- Exported ONNX SHA-256: `baea4e9b3f3224222212afa780e7ef626d8aed3a38d4e81f15bb6845fc9e9ae5`.
- Selected checkpoint: step 5,000.
- V4 kept the encoder, detector normalization, and `head.out` affine frozen.
- Only internal `head.*` parameters except `head.out.*` were trainable.
- Head learning rate: 0.0001.
- Effective batch 256: 64 positives, 64 adversarial slots, 96 ordinary-speech slots, 32 noise.
- Official LiveKit augmentation, noise/RIR pools, streamed training speech, AdamW, clipping,
  warmup/cosine decay, EMA, fixed calibration, and baseline-teacher distillation were retained.
- Negative temporal coverage used all available head positions with row-mass normalization;
  positive temporal supervision retained the last-eight-position policy.
- V4 evaluated every 250 steps and accepted only a checkpoint that preserved recall while not
  worsening confuser and ordinary-speech gates.

Read `project/RECALL_HEAD_V4.md`, the V4 `protocol.json`, `selected.json`, and `REPORT.md` before
designing the new run.

## New adapter requirements

1. Validate `accepted_dataset_v1/manifest.jsonl`, `summary.json`, all file paths, byte sizes, and
   SHA-256 hashes before optimizer updates.
2. Deduplicate by audio SHA-256 before splitting. Reject any cross-label hash conflict.
3. Normalize training audio to mono float/PCM at 16 kHz without modifying packaged masters.
   Original masters include 16, 24, and 44.1 kHz WAVs.
4. Map labels to V4 categories:
   - label 1 -> `positive`;
   - ordinary synthesized speech / LiveKit speech -> `speech`;
   - every other label-0 row -> `adversarial`.
5. Recover phrase endpoints where authoritative metadata exists:
   - Azure: `training_handoff_metadata/azure_production_manifest.csv`;
   - LiveKit: `training_handoff_metadata/livekit_metadata.parquet`;
   - isolated new/personal/additional clips: measured active-energy endpoint, recorded as an
     estimate rather than claimed phoneme truth.
6. Split before augmentation and group identical hashes. Use a deterministic, stratified
   fit/development split. Preserve the V4 personal-session 20-fit/5-development assignment per
   phrase from `human_split.json` where possible. Do not put every row into gradient updates.
7. Write the exact split, dataset snapshot hash, input hashes, resampling policy, source counts,
   and exclusions into the new run protocol.
8. Keep a genuinely unused test set if suitable new speakers are available. Do not describe a
   reused development set as blind testing.

## Training requirements

- First reproduce a zero-update or one-batch preflight: data mapping, finite gradients, frozen
  tensors, loss mask, augmentation, checkpoint load, export, and ONNX/runtime parity.
- Then run a short 25-step timing/numerical smoke test on the actual GPU.
- Recommended full controlled run: 5,000 steps, evaluation every 250, V4 trainable scope and
  effective batch composition unchanged.
- Starting model and teacher should be V4 for a continuation experiment. Record this explicitly;
  it is not a from-baseline reproduction of V4.
- Preserve V4 as the comparison model. A candidate is not automatically better because its
  training loss is lower.
- Development gates should at least prevent loss of positive recall, increased aggregate
  confuser triggers, increased ordinary-speech triggers, and regression on the reserved personal
  clips. Report clean and deterministic noisy development separately.
- Export only a checkpoint that passes the gates. Give the candidate a new model name and output
  directory. Do not replace Android assets.

## GPU environment

The old environment snapshot is `project/requirements_train_2026-11-21.freeze.txt`. It records
the working packages but its CUDA PyTorch wheel is not guaranteed to match the new GPU driver.

On the GPU PC:

1. Run `nvidia-smi` and record the GPU, driver, and VRAM.
2. Create a fresh Python environment.
3. Install a CUDA-enabled PyTorch build compatible with that machine from official PyTorch
   instructions.
4. Install `livekit-wakeword==2.1.2` and the remaining compatible dependencies without replacing
   the chosen CUDA PyTorch build.
5. Verify `torch.cuda.is_available()` and run package/import checks before any training.

The included noise and RIR arrays are local. LiveKit background-speech streaming may require
internet access. Log whether the stream actually fills; training progress alone does not prove
fresh background speech is available.

## Completion contract

Return the entire versioned run directory, not just the ONNX file. It should include:

- uncalibrated selected checkpoint;
- exported streaming ONNX;
- protocol and immutable split manifests;
- training history and sampling/exposure counts;
- baseline/V4/candidate clean and noisy development comparisons;
- direct-WAV and ONNX parity results;
- completion status and SHA-256 hashes;
- a concise report of limitations and the exact command used.

The final model should come back to the original PC for offline comparison and a fresh live-phone
test. Do not call it production-ready solely from training/development results.

