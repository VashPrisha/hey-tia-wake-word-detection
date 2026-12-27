# First retraining experiment: recall-preserving head adaptation

Prepared 17 November 2026; continuity update at **05:05 IST** the same day.
The user has launched the full run in PowerShell. The implementation is `train_recall_head_v4.py`.
Active run at this snapshot: `derived/recall_head_v4/run_20261117_042910_c350e5/`.
Progress and early findings are recorded below; inspect its artifacts for newer status.

## Run

```powershell
Set-Location -LiteralPath '<ORIGINAL_V4_PROJECT_ROOT>'
& '.\.venv_train\Scripts\python.exe' -X utf8 -u '.\train_recall_head_v4.py' --steps 5000 --eval-every 250
```

Leave internet available: the official LiveKit background-speech stream reads public **training**
speech from Hugging Face. Existing wake-word audio, noise, room responses and model weights are
reused locally. No TTS generation, paid API calls or upload of personal recordings is performed.
The preflight checked local augmentation with a zero background fixture; it did not test the
remote speech stream. A real run stops before optimizer updates if background speech cannot load.

Each invocation makes a new `derived/recall_head_v4/run_<time>_<suffix>/` directory, prints that
location and writes `run.log`. Audio mapping is checked first, then background speech buffers,
then training progress is printed every 25 steps. The displayed time estimate becomes useful
after the initial steps; it excludes remaining evaluation/export time. Interrupted runs preserve
saved checkpoints and logs, but this initial runner does not resume optimizer state. Running the
command again starts a separate experiment and does not overwrite the earlier run.

## What stays close to LiveKit

- Uses the installed `livekit-wakeword` standard model and the **original baseline checkpoint**.
- Calls the installed `default_aug`, `augment`, `_speed`, temporal-label and export implementations.
- Random augmentation happens anew per training batch. There is no fixed 50/50 clean/noisy
  training cache and no manual clean/audio mixture replacing the official augmentation.
- Uses official noise/RIR pools, random speaking speed and placement, noise, babble/party
  interference, EQ, bandwidth, level, clipping, codec, small-mic high-pass, quiet input,
  device noise and PCM quantization according to the installed model's augmentation config.
- Party probability follows the official standard pipeline. Effects are probabilistic, so not
  every effect applies to every row. Augmentations are generated in memory, not saved as a new
  directory of thousands of WAVs.
- Uses official background training speech, AdamW, gradient clipping, learning-rate warmup/decay,
  and the EMA averaging formula. GPU work is processed in groups of 16 while retaining the
  same effective batch of 256; full-batch gradient normalization is preserved.

## Data and split

The existing conservative Azure + LiveKit adapter has **8,846 positives** across its existing
train/evaluation partitions. None of those source datasets is regenerated or relabeled.

The 33,868 synthetic training rows are separated using the previous repair's fixed voice split:
26,844 fitting rows and 7,024 development rows. The 8,485 historical evaluation rows remain
outside new gradient updates and checkpoint selection. Those evaluation rows have been used in
earlier project decisions, so their final score is a reused comparison, not a fresh blind test.

All 125 active human recordings are used, as explicitly requested:

| Phrase | Fit | Development | Training category |
|---|---:|---:|---|
| Hey Tia | 20 | 5 | positive |
| Hey Kia | 20 | 5 | adversarial negative |
| Hey Chia | 20 | 5 | adversarial negative |
| Hey Pia | 20 | 5 | adversarial negative |
| Hey Dia | 20 | 5 | adversarial negative |

The split is deterministic from clip IDs, independent of previous trigger outcomes. An original
recording and its augmented versions never cross that split. Phone trigger labels are **not**
training targets: a Pia recording remains negative even if the phone woke to it.

Human recordings are appended to the matching category pools. There is **no fixed human mixing
percentage or forced oversampling**. Fitting pools contain 5,582 positives (20 human), 19,159
adversarial negatives (80 human), and 2,203 synthetic ordinary-speech clips. Sampling follows
pool sizes; actual human draws are logged individually in `sampling.json`.

The expected human exposure over 5,000 steps is approximately 1,147 positive draws and 1,069
confuser draws in total, or about 57 and 13 draws per original human clip, respectively. These
are expectations, not guarantees; the saved sampling counts establish actual exposure.

All human data comes from one speaker and one session, and all clips have already been inspected
during diagnosis. The reserved 25 clips are development data. The user's **new live utterances**
will be the next test; other people/devices are still needed to assess generalization.

## Deliberate changes and why

This is a targeted adaptation, **not a claim that the official training loop is unmodified**.

1. **Only internal head weights are trained.** Encoder, encoder normalization, final output
   affine and baseline calibration remain fixed. This is the selected first experiment;
   upper-encoder fine-tuning is deferred. Head learning rate is 0.0001.
2. **Hard-confuser slots increase from 16 to 64.** Ordinary real-speech slots decrease from
   144 to 96; positives stay 64 and noise stays 32. The official 20% ordinary-TTS substitution
   inside adversarial slots remains. Actual hard-confuser exposure rises from about 5% to 20%
   of the effective batch. This addresses the audited low exposure without eliminating speech/noise.
3. **Negative placement uses the measured energy endpoint**, rather than a padding/file end.
   Human onset/end estimates also come from signal energy. These are approximate timing
   estimates, not validated phoneme boundaries; original audio and manifests are unchanged.
4. **Negative loss covers all 17 available head positions in the 2.56-second window**, versus
   only the last eight. This is wider within-window coverage, not scoring every possible position
   of the original long recording. Positive hard-label supervision retains the official last-eight
   positions and timing mask. Negative row weights are rescaled so wider coverage does not silently
   multiply their total influence by 17/8.
5. **Baseline teacher distillation preserves positive/ordinary-speech behavior**, using LiveKit's
   existing KD temperature/weight defaults. Adversarial rows do not inherit the baseline's false
   detections as soft targets. Loss uses the fixed baseline calibration; there is no threshold tuning.
6. **Checkpoint selection checks recall as well as confusers.** It scores the EMA model on
   synthetic clean/noisy development and the reserved human development set. The synthetic noisy
   cache is reused only for development, not as the new training augmentation method.

Acceptance gates: no lost human development Tia count relative to baseline (baseline is 4/5),
no increase in combined human development confuser count, synthetic clean recall drop at most
0.5 percentage points overall / 1 point per source, synthetic noisy recall drop at most
1 point overall / 2 points per source, no increase in synthetic confuser rates, and ordinary-speech
false-trigger rate increase at most 0.5 points. Eligible checkpoints must improve the combined
development objective over baseline. Gates are development safeguards, not a guarantee about
new speech. They may reject every checkpoint; that is a valid experimental outcome.

## Outputs

- `protocol.json`, `human_split.json`: immutable recipe, source IDs, hashes, exact augmentation
  settings, and split. The installed augmentation code's hash is recorded.
- `history.json`, `sampling.json`: development results, rejection reasons and actual source exposure.
- `last_uncalibrated.pt`: most recently evaluated EMA checkpoint, even if it fails the gates.
- `best_uncalibrated.pt`, `selected.json`: only created when a checkpoint improves the objective
  while passing the gates.
- If a candidate qualifies: `hey_tia_recall_head_v4.onnx`, `human_results.csv`, `human_scores.json`,
  `synthetic_evaluation_scores.npz`, `comparison.json`, and `REPORT.md`.
- If no checkpoint qualifies: `completion.json` and `REPORT.md` explicitly say so; there is no
  candidate ONNX to install.

Final reporting separates human fit and development rows, compares baseline/v3/candidate, verifies
the frozen tensors, and checks per-frame ONNX/checkpoint parity on the 125 human files. These
metrics do not substitute for new live speech. Android assets and the installed app are never
updated by this command.

## Completed preflight

Latest successful local preflight used zero optimizer steps. It checked recorded-file hashes,
stable split and labels, synthetic cache ordering with 18 byte-verified samples, all-human baseline
feature/ONNX score parity, actual official random augmentation, finite nonzero head gradients,
frozen tensors, and export/runtime parity on one recording per phrase. A full run additionally
byte-verifies every cached synthetic training row before optimization.

- Five meaningful tests passed: split/labels, negative temporal coverage and row mass, rejection
  of recall loss, acceptance of an eligible improvement, and microbatch/full-batch gradient equality.
- Peak CUDA allocation dropped from about 9.6 GB in the first implementation to **1.54 GB**.
- Export parity maximum difference was about **0.00000101**.
- This zero-update preflight did not exercise remote background streaming. The subsequent full
  run has loaded speech and performed optimizer updates, but had not completed 5,000 steps at
  the snapshot below.

The earlier `WAKEWORD_DIAGNOSIS.md` remains the failure-analysis record. This file records the
subsequently authorized experiment and does not change its observations into proven fixes.

## Running experiment snapshot: 2026-11-17 05:05 IST

Source: the active run's `run.log`, `history.json` and `baseline_development.json`.
Latest recorded step was **1250/5000**, total loss **0.78607**, gradient norm **0.0187**.
The full mapping check had verified all **33,868** cached synthetic training rows before updates.
Training was progressing with finite logged losses/gradients. `selected.json` and
`completion.json` did not exist; no checkpoint had passed all gates and no candidate was deployed.

| Development measurement | Baseline | Step 1250 |
|---|---:|---:|
| Human Tia detections | 4/5 | 5/5 |
| Human confuser detections | 17/20 | 16/20 |
| Human Kia / Chia / Pia / Dia detections | 5 / 5 / 5 / 2, each out of 5 | 5 / 5 / 5 / 1, each out of 5 |
| Synthetic clean Tia recall | 100% | 100% |
| Synthetic noisy Tia recall | 99.24% | 99.70% |
| Synthetic clean confuser trigger rate | 13.19% | 11.54% |
| Synthetic noisy confuser trigger rate | 17.37% | 18.21% |

The remaining rejection reason was **noisy synthetic confusers**. Earlier checkpoints at
250 and 500 also failed clean and human confuser gates; at 750 and 1000 only the noisy gate
failed. This is an early trend, not evidence that the final model will qualify. One human
clip changes a phrase's development percentage by 20 points; do not generalize from five clips.
Computer development improvements do not establish improved live or speaker-to-phone behavior.

For later handoff, re-read the run artifacts instead of repeating this historical snapshot.
Do not restart the command merely to refresh status: the runner currently starts a new run
and does not resume optimizer state. The user runs lengthy commands; short read-only checks
can be performed locally. Current progress checks did not modify the running recipe.

## Counts clarified during the run

| Pool | Positive | Confusers | Ordinary synthetic speech | Total |
|---|---:|---:|---:|---:|
| Fit, including 100 human clips | 5,582 | 19,159 | 2,203 | 26,944 |
| Development, including 25 human clips | 1,323 | 5,122 | 604 | 7,049 |
| Historical synthetic comparison | 1,966 | 5,826 | 693 | 8,485 |

The original **8,846 synthetic positives** are 5,562 fit + 1,318 development + 1,966 comparison.
Adding the user's 25 Tia recordings gives **8,871** positives across all partitions. The
previously discussed **6,905** was only fit plus development, including human positives;
it did not include the separate comparison pool. No clips disappeared in that accounting.
Random augmentations and streamed public speech are additional draws, not additional original
clips in this table. Historical comparison data has been used before and is not a fresh blind test.

## Why a logged loss near 0.8 is not itself a failure

The runner logs the current training batch's combined student loss, not an error percentage,
not a running average, and not the EMA model's development loss:

`total = classification_BCE + kd_weight * kd_temperature^2 * teacher_BCE`

Here `kd_weight=1` and `kd_temperature=2`, so the teacher term is multiplied by four.
In the successful zero-update preflight the terms were approximately 0.06435 and 0.17909,
giving 0.78069 total even while student and teacher started identically. Soft-target BCE
includes the teacher distribution's entropy; exact agreement need not give zero BCE.
That preflight used a zero background-speech fixture, so its number is an illustration of
loss scale, not an identical-batch comparison with the live stream.

Every batch has new samples/augmentation, and the negative weight changes over training.
Individual readings can fluctuate. Finite gradients and continued steps show numerical
operation; they do not show useful recognition. Judge progress using Tia recall and separate
confuser/ordinary-speech rates as well as loss. Current checkpoint evaluation uses EMA weights.

## Local noise and streamed background speech are different sources

- Existing positive/confuser/synthetic-sentence clips, all human recordings, pretrained weights,
  `derived/mixed_model_v1/cache/pools/noise.npy` (904,190,864 bytes) and `rirs.npy`
  (17,216,128 bytes) are local and reused. The run loads these noise/room arrays directly.
- `cache/negative_speech_files.json` is a list of public training-shard paths. The installed
  `StreamPool` reads actual speech through Hugging Face into a rolling RAM buffer. It supplies
  ordinary-speech negatives and speech interference used by babble/party augmentation.
- Observed errors were DNS resolution failures (`getaddrinfo failed`) for Common Voice and
  FLEURS speech requests. These did not establish that local noise mixing had stopped.
- Sampling copies speech from the buffer; it does not consume or empty it. Failed refreshes
  can therefore leave training running on already buffered speech. The nominal capacity is
  1,800 seconds and the nominal initial fill target is 300 seconds; the runner's hard startup
  check only requires at least one full 2.56-second window after its wait. The actual current
  fill and diversity are not logged, so do not claim that the full buffer was verified.
- If fewer than 40,960 samples load at startup, the full runner raises before optimizer updates.
  The zero-speech fixture belongs to preflight. Later network errors do not empty the buffer
  or automatically stop the optimizer. Persistent failures may limit fresh speech diversity.
- A separate DNS check resolved the host after errors appeared, but that is not proof that
  subsequent speech reads succeeded. Keep internet available and inspect later errors; do not
  assert that streaming has recovered solely because the training step counter advances.

## Official standard encoder fine-tuning, checked 17 November 2026

The [official guide](https://github.com/livekit/livekit-wakeword/blob/main/client/python/TRAINING.md)
describes setup, training, calibration/export and separate evaluation. The installed
`livekit/wakeword_train/pipeline.py`, `loop.py`, `encoders.py` and `nn.py` were inspected,
and the public [training loop](https://github.com/livekit/livekit-wakeword/blob/main/client/python/src/livekit/wakeword_train/loop.py)
was checked against the relevant local defaults.

1. Load the pretrained standard detector and bake the requested phrase into its parameters.
   Setup supplies phrase positives, hard confusers and ordinary sentences; training uses the
   prepared data and streams additional public background speech.
2. Build 2.56-second windows with randomized speed/placement and the official dynamic audio
   augmentation. The standard default uses 5,000 updates.
3. With `ft_top_blocks=2`, train the **last two encoder blocks and `encoder.out`**, plus the
   **full detector head and detector normalization**. Earlier encoder modules stay frozen.
   Our standard encoder has four blocks. These are the final blocks, not the starting layers.
4. Default head learning rate is **0.001**, encoder rate **0.0001**; AdamW uses a 500-step
   warmup, cosine decay and gradient clipping. The loop maintains averaged model weights (EMA).
   Its temporal BCE uses the last eight score positions, with labels tied to the phrase endpoint.
5. Calibrate the trained model on held-out speech and noise toward the configured false alarms
   per hour, then export the streaming ONNX. The default target is 0.5 false alarms/hour at
   score 0.5 on calibration conditions; this is not a guarantee on arbitrary phones or audio.
6. Run separate evaluation on held-out voices, confusers, speech and acoustic conditions.

Official standard training does **not** pass a teacher by default. The shared loop supports
an optional teacher; the official micro path uses the phrase's standard model as teacher and
opens all micro encoder blocks. Our baseline teacher in v4 is a deliberate adaptation.
Other v4 differences are documented above: frozen encoder/norm/output affine, wider normalized
negative supervision, adjusted batch composition, development gates and fixed calibration.

## Possible next experiment and what would justify it

The discussion is a conditional plan, not a completed implementation or a launched second run.
Finish interpreting the current head-only experiment before choosing the next training command.

- **Fit good, development poor:** examine overfitting, source/accent coverage and data diversity.
  Opening more layers is not automatically the remedy. Compare both sets under matched scoring
  and augmentation conditions; augmented training loss is not comparable to clean detection rates.
- **Fit and development both poor:** inspect labels/ambiguity, phrase timing, effective human
  and confuser exposure, loss balance and optimization. This pattern alone does not prove that
  the encoder lacks the necessary information.
- **Direct digital inference good, phone behavior poor:** investigate matching PCM/runtime,
  speaker-room-mic changes, timing and live capture. Encoder tuning alone does not isolate these.

Current `history.json` records batch loss and development detection rates, but not matching
fixed-set fit detection rates. Obtain those from saved checkpoints before claiming overfitting
or underfitting. If a candidate qualifies, final human reporting already separates fit and
development; a rejected run still needs the additional diagnostic comparison if used to choose
the next experiment. Preserve the original 100-fit/25-development assignments and all phone labels.

A useful controlled comparison starts from the **same baseline**, keeps data split, augmentation,
loss and checkpoint criteria the same, and enables the last two encoder blocks plus projection
along with the current trainable head parameters. Keep the current norm/output-affine policy
explicit: adopting the official full-head/norm scope as well would change additional variables.
An initial candidate rate discussed was head **0.0001**, encoder **0.00001**; these are proposed
adaptation rates, not the official defaults or validated choices. Compare human Tia recall,
each confuser, synthetic clean/noisy performance and ordinary speech, then obtain new live/phone
tests and eventually independent speakers. One run or five Tia development clips cannot prove
generalization; repeated seeds or further independent data may be needed to establish a trend.

Implementation requirements before any encoder experiment:

- Remove the current unconditional `no_grad()` around the student encoder and include only the
  intended encoder parameters in an optimizer group with their own learning rate. Verify real
  gradients/updates there and unchanged tensors in the modules intended to remain frozen.
- The current teacher reuses student encoder features only because both encoders are identical
  and frozen. Once the student encoder changes, run the frozen teacher's **own encoder** on the
  same augmented PCM. Otherwise teacher targets would drift with the student.
- Recompute development features with the candidate encoder. Existing synthetic clean/noisy
  and human feature caches belong to the fixed baseline encoder; reusing them would not evaluate
  the encoder being trained. Preserve the evaluation audio/augmentation itself for a fair comparison.
- Update EMA/frozen-tensor checks and export/report assumptions; existing checks correctly reject
  encoder changes in v4 and cannot be carried over as if the encoder were still fixed.
- Run a short memory/gradient/export-parity check on the 6 GB GPU before handing a long command
  to the user. Encoder backpropagation needs more memory than the head-only preflight.
- Keep threshold/calibration comparisons explicit. Official post-training recalibration is a
  separate stage; current v4 uses fixed baseline calibration. Do not attribute a score-scale change
  alone to better Tia/confuser separation.

No upper-encoder weights, training code, Android assets, recordings or review labels were changed
as part of this documentation update.
