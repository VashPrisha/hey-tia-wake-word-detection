"""Recall Head V6 continuation trainer for the packaged accepted dataset.

The V4 selected checkpoint is both the starting model and frozen teacher.  The
encoder, detector normalization, and head output affine stay frozen; only the
internal head parameters are trainable.  Masters are decoded/resampled in memory
and are never modified.
"""
from __future__ import annotations

import argparse
from collections import Counter, OrderedDict
import copy
from dataclasses import asdict, replace
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid
import warnings

import numpy as np
import soundfile as sf

# PyTorch's CUDA wheel contains cuDNN in torch/lib.  On this Windows setup the
# directory is not retained in the DLL search path after importing torch, which
# makes the first cuDNN operation fail even though every DLL is present.  Add it
# before importing torch and keep the handle alive for the process lifetime.
_TORCH_LIB = (
    Path(sys.executable).resolve().parent / "Lib" / "site-packages" / "torch" / "lib"
)
_TORCH_DLL_HANDLE = None
if os.name == "nt" and _TORCH_LIB.is_dir():
    os.environ["PATH"] = str(_TORCH_LIB) + os.pathsep + os.environ.get("PATH", "")
    _TORCH_DLL_HANDLE = os.add_dll_directory(str(_TORCH_LIB))

import torch
import torch.nn.functional as F

from livekit.wakeword_train import augment as aug_module
from livekit.wakeword_train.augment import GpuNoise, augment
from livekit.wakeword_train.loop import TrainConfig, W, _labels, _speed, default_aug
from livekit.wakeword_train.pipeline import STANDARD_P_PARTY

from model_repair_v3.common import CALIBRATION, TEMPERATURE, detector, runtime_setup, sha
from model_repair_v3.evaluation import metrics, score_head
from model_repair_v3.train_head import compact
from recall_head_v6_data import (
    PACKAGE_MANIFEST,
    ROOT,
    SEED,
    V4_CHECKPOINT,
    enrich_split_rows,
    load_audio_16k,
    plan,
    read_json,
    sha256_file,
    validate_integrity,
    write_json,
    write_jsonl,
)


OUT = ROOT / "derived/recall_head_v6"
BASE = ROOT / "derived/mixed_model_v1"
MODEL_NAME = "hey_tia_recall_head_v6"


class Tee:
    def __init__(self, original, log):
        self.original = original
        self.log = log

    def write(self, text):
        self.original.write(text)
        self.log.write(text)
        self.log.flush()

    def flush(self):
        self.original.flush()
        self.log.flush()


def save_weights(model: torch.nn.Module, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {name: value.detach().cpu().clone() for name, value in model.state_dict().items()},
        temporary,
    )
    temporary.replace(path)


def freeze_head_only(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    model.eval()
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(
            name.startswith("head.") and not name.startswith("head.out.")
        )
    return [parameter for parameter in model.parameters() if parameter.requires_grad]


def verify_frozen(
    model: torch.nn.Module, baseline: dict[str, torch.Tensor]
) -> list[str]:
    changed: list[str] = []
    for name, value in model.state_dict().items():
        same = torch.equal(value.detach().cpu(), baseline[name].detach().cpu())
        if not name.startswith("head.") or name.startswith("head.out."):
            if not same:
                raise AssertionError(f"Frozen tensor changed: {name}")
        elif not same:
            changed.append(name)
    return changed


def loss_mask(
    phrase_ends: torch.Tensor,
    frame_ends: torch.Tensor,
    n_positive: int,
    negative_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    target, valid = _labels(phrase_ends, frame_ends)
    valid[:n_positive, :-8] = 0
    weight = valid * torch.where(
        target > 0,
        torch.ones_like(target),
        torch.full_like(target, negative_weight),
    )
    weight[n_positive:] *= 8 / len(frame_ends)
    return target, weight


def loss_for_batch(
    model: torch.nn.Module,
    teacher: torch.nn.Module,
    audio: torch.Tensor,
    phrase_ends: torch.Tensor,
    config: TrainConfig,
    step: int,
    *,
    microbatch: int = 16,
    backward: bool = False,
) -> tuple[torch.Tensor, dict[str, float | int]]:
    positions = W // 1280 - 15
    frame_ends = torch.as_tensor(
        model.encoder.frame_end_samples(W // 1280)[-positions:], device=audio.device
    )
    negative_weight = config.neg_weight[0] + (
        config.neg_weight[1] - config.neg_weight[0]
    ) * step / config.steps
    target, weight = loss_mask(
        phrase_ends, frame_ends, config.n_pos, negative_weight
    )
    distill_rows = torch.ones(len(audio), device=audio.device)
    distill_rows[config.n_pos : config.n_pos + config.n_adv] = 0
    distill_mask = distill_rows[:, None].expand(-1, positions)
    bce_denominator = weight.sum()
    distill_denominator = distill_mask.sum()
    bce_total = 0.0
    distill_total = 0.0
    pieces: list[torch.Tensor] = []
    for start in range(0, len(audio), microbatch):
        stop = min(start + microbatch, len(audio))
        section = slice(start, stop)
        with torch.no_grad():
            features = model.encoder(audio[section])
            teacher_logits = teacher.head_windows(features, last=None)
            soft = torch.sigmoid(
                (teacher_logits - CALIBRATION) / (TEMPERATURE * config.kd_temp)
            )
        logits = model.head_windows(features, last=None)
        calibrated = (logits - CALIBRATION) / TEMPERATURE
        bce = (
            F.binary_cross_entropy_with_logits(
                calibrated, target[section], reduction="none"
            )
            * weight[section]
        ).sum() / bce_denominator
        distillation = F.binary_cross_entropy_with_logits(
            calibrated / config.kd_temp, soft, reduction="none"
        )
        distillation = (
            distillation * distill_mask[section]
        ).sum() / distill_denominator
        part = bce + config.kd_weight * config.kd_temp**2 * distillation
        if not torch.isfinite(part):
            raise RuntimeError("Non-finite training loss")
        if backward:
            part.backward()
        else:
            pieces.append(part)
        bce_total += float(bce.detach())
        distill_total += float(distillation.detach())
    if backward:
        total = torch.tensor(
            bce_total + config.kd_weight * config.kd_temp**2 * distill_total,
            device=audio.device,
        )
    else:
        total = torch.stack(pieces).sum()
    return total, {
        "bce": bce_total,
        "distillation": distill_total,
        "positions": positions,
        "microbatch": microbatch,
    }


class AudioCache:
    """Bounded in-memory 16 kHz cache; packaged masters remain untouched."""

    def __init__(self, max_items: int = 512):
        self.max_items = max_items
        self.items: OrderedDict[str, tuple[np.ndarray, float, float]] = OrderedDict()

    def get(self, row: dict) -> tuple[np.ndarray, float, float]:
        key = row["sha256"]
        if key in self.items:
            value = self.items.pop(key)
            self.items[key] = value
            return value
        audio, onset, energy_end = load_audio_16k(row)
        value = (
            np.rint(np.clip(audio, -1, 1) * 32767).astype(np.int16),
            onset,
            energy_end,
        )
        self.items[key] = value
        while len(self.items) > self.max_items:
            self.items.popitem(last=False)
        return value


class Batches:
    """V4 batch composition with the V6 accepted-data fit pools."""

    def __init__(self, model: torch.nn.Module, rows: list[dict], steps: int):
        self.rows = rows
        self.rng = np.random.default_rng(SEED + 21)
        self.generator = torch.Generator(device="cuda").manual_seed(SEED + 22)
        self.config = TrainConfig(
            steps=steps,
            n_adv=64,
            n_speech=96,
            ft_top_blocks=0,
            lr_head=1e-4,
            aug=replace(default_aug(model), p_party=STANDARD_P_PARTY),
            seed=SEED,
        )
        self.pools = {
            category: [
                row
                for row in rows
                if row["role"] == "fit" and row["training_category"] == category
            ]
            for category in ("positive", "adversarial", "speech")
        }
        if any(not pool for pool in self.pools.values()):
            raise ValueError(
                f"One or more V6 fit pools are empty: "
                f"{ {name: len(pool) for name, pool in self.pools.items()} }"
            )
        self.cache = AudioCache()
        self.noise = GpuNoise(np.load(BASE / "cache/pools/noise.npy", mmap_mode="r"))
        self.rirs = torch.from_numpy(np.load(BASE / "cache/pools/rirs.npy")).cuda()
        self.speech = None
        self.counts: Counter[str] = Counter()

    def open_speech(self) -> None:
        from livekit.wakeword_train.data import StreamPool

        files = json.loads((BASE / "cache/negative_speech_files.json").read_text())
        if not files or not all("train" in name for _, name in files):
            raise ValueError("Background-speech list is missing or not training-only")
        self.speech = StreamPool([tuple(item) for item in files], seed=SEED)
        print("Buffering official training speech; internet may be required.", flush=True)
        self.speech.crop(self.rng, W, max_wait_s=180)
        if self.speech.filled < W:
            self.close()
            raise RuntimeError(
                "Official background speech did not load; no optimizer step was performed"
            )

    def crop_speech(self) -> np.ndarray:
        if self.speech is None:
            return np.zeros(W, np.int16)
        return self.speech.crop(self.rng, W, max_wait_s=0)

    def sample(self, category: str) -> tuple[np.ndarray, int]:
        pool = self.pools[category]
        row = pool[int(self.rng.integers(len(pool)))]
        audio, _, energy_end = self.cache.get(row)
        if category == "positive" and row.get("phrase_offset_s") is not None:
            end_s = float(row["phrase_offset_s"])
        else:
            end_s = energy_end
        self.counts[f"{row['source_corpus']}|{category}"] += 1
        clip, end = _speed(
            audio, min(len(audio), round(end_s * 16_000)), self.rng, self.config
        )
        return clip, end

    def batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        config = self.config
        batch_size = (
            config.n_pos + config.n_adv + config.n_speech + config.n_noise
        )
        audio = np.zeros((batch_size, W), np.int16)
        phrase_ends = np.full(batch_size, -1, np.int64)
        cursor = 0
        for _ in range(config.n_pos):
            clip, end = self.sample("positive")
            end_at = W - int(self.rng.uniform(0, 0.6) * 16_000)
            start = end_at - end
            left, right = max(0, start), min(W, start + len(clip))
            if right > left:
                audio[cursor, left:right] = clip[left - start : right - start]
            phrase_ends[cursor] = end_at
            cursor += 1
        for _ in range(config.n_adv):
            category = "speech" if self.rng.random() < 0.2 else "adversarial"
            clip, end = self.sample(category)
            start = W - int(self.rng.uniform(-0.3, 1.2) * 16_000) - end
            left, right = max(0, start), min(W, start + len(clip))
            if right > left:
                audio[cursor, left:right] = clip[left - start : right - start]
            cursor += 1
        for _ in range(config.n_speech):
            audio[cursor] = self.crop_speech()
            cursor += 1
        babble = np.stack([self.crop_speech() for _ in range(batch_size)])
        noise_only = torch.zeros(batch_size, dtype=torch.bool, device="cuda")
        noise_only[-config.n_noise :] = True
        with torch.no_grad():
            augmented, _ = augment(
                torch.from_numpy(audio).cuda().float() / 32767,
                config.aug,
                self.noise,
                self.rirs,
                babble=torch.from_numpy(babble).cuda().float() / 32767,
                gen=self.generator,
                noise_only=noise_only,
            )
        return augmented, torch.from_numpy(phrase_ends).cuda()

    def close(self) -> None:
        if self.speech is not None:
            self.speech.stop()
            self.speech = None


class DeterministicDevelopmentNoise:
    def __init__(self):
        self.pool = np.load(BASE / "cache/pools/noise.npy", mmap_mode="r").reshape(-1)

    def apply(self, audio: np.ndarray, digest: str) -> np.ndarray:
        seed = int(digest[:16], 16) ^ SEED
        rng = np.random.default_rng(seed)
        if len(self.pool) >= len(audio):
            start = int(rng.integers(len(self.pool) - len(audio) + 1))
            noise = np.asarray(self.pool[start : start + len(audio)], dtype=np.float32)
        else:
            repeats = math.ceil(len(audio) / len(self.pool))
            noise = np.tile(np.asarray(self.pool, dtype=np.float32), repeats)[: len(audio)]
        if np.max(np.abs(noise)) > 2:
            noise /= 32768.0
        clean_rms = max(1e-5, float(np.sqrt(np.mean(audio**2))))
        noise_rms = max(1e-5, float(np.sqrt(np.mean(noise**2))))
        target_snr_db = 12.0
        scale = clean_rms / (noise_rms * 10 ** (target_snr_db / 20))
        return np.clip(audio + noise * scale, -1, 1).astype(np.float32)


@torch.no_grad()
def features_for_rows(
    model: torch.nn.Module,
    rows: list[dict],
    *,
    noisy: bool,
) -> tuple[list[dict], np.ndarray]:
    noise = DeterministicDevelopmentNoise() if noisy else None
    records: list[dict] = []
    feature_blocks: list[np.ndarray] = []
    feature_offset = 0
    for start in range(0, len(rows), 8):
        selected = rows[start : start + 8]
        loaded = []
        for row in selected:
            audio, energy_onset, energy_end = load_audio_16k(row)
            if noise is not None:
                audio = noise.apply(audio, row["sha256"])
            n_frames = max(1, math.ceil(len(audio) / 1280))
            loaded.append((audio, energy_onset, energy_end, n_frames))
        padded = np.zeros(
            (len(selected), 32_000 + max(item[3] for item in loaded) * 1280),
            np.float32,
        )
        for index, (audio, _, _, _) in enumerate(loaded):
            padded[index, 32_000 : 32_000 + len(audio)] = audio
        encoded = model.norm(model.encoder(torch.from_numpy(padded).cuda())).cpu().numpy()
        for index, (row, (_, energy_onset, energy_end, n_frames)) in enumerate(
            zip(selected, loaded)
        ):
            feature = encoded[index, 10 : 25 + n_frames].copy()
            record = dict(row)
            record["corpus"] = row["source_corpus"]
            record["category"] = row["training_category"]
            record["duration_s"] = len(loaded[index][0]) / 16_000.0
            if record.get("phrase_onset_s") is None:
                record["phrase_onset_s"] = energy_onset
            if record.get("phrase_offset_s") is None:
                record["phrase_offset_s"] = energy_end
            record["energy_end_s"] = energy_end
            record["feature_offset"] = feature_offset
            record["feature_length"] = len(feature)
            feature_offset += len(feature)
            records.append(record)
            feature_blocks.append(feature)
        if (start + len(selected)) % 1000 < 8:
            print(
                f"Built {'noisy' if noisy else 'clean'} development features "
                f"{start + len(selected)}/{len(rows)}",
                flush=True,
            )
    return records, np.concatenate(feature_blocks)


def development_metrics(
    model: torch.nn.Module, records: list[dict], features: np.ndarray
) -> dict:
    return metrics(records, score_head(model, records, features))


def acceptance_gates(
    base_clean: dict, clean: dict, base_noisy: dict, noisy: dict
) -> list[str]:
    reasons: list[str] = []
    for name, baseline, candidate, overall_drop, source_drop in (
        ("clean", base_clean, clean, 0.005, 0.01),
        ("noisy", base_noisy, noisy, 0.01, 0.02),
    ):
        if candidate["positive"]["rate"] < baseline["positive"]["rate"] - overall_drop:
            reasons.append(f"{name} overall positive recall")
        for source in ("azure", "livekit", "new_samples", "personal", "additional_real"):
            key = f"{source}|positive"
            if key in baseline and key in candidate:
                if candidate[key]["rate"] < baseline[key]["rate"] - source_drop:
                    reasons.append(f"{name} recall {key}")
        if candidate["adversarial"]["rate"] > baseline["adversarial"]["rate"] + 1e-12:
            reasons.append(f"{name} confusers")
        if candidate["speech"]["rate"] > baseline["speech"]["rate"] + 0.005:
            reasons.append(f"{name} ordinary speech")
    return reasons


def objective(clean: dict, noisy: dict) -> float:
    return 0.5 * (
        float(clean["adversarial"]["rate"])
        + float(noisy["adversarial"]["rate"])
    )


def export_onnx(
    model: torch.nn.Module, path: Path, checkpoint: Path, *, preflight: bool
) -> None:
    from livekit.wakeword_train.export import calibrate, export_streaming

    ready = calibrate(copy.deepcopy(model).cpu().eval(), CALIBRATION, TEMPERATURE)
    for parameter in ready.parameters():
        parameter.requires_grad_(False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        export_streaming(
            ready,
            path,
            metadata={
                "wake_word": "Hey Tia",
                "language": "en",
                "threshold": "0.5",
                "format": "livekit-wakeword-v2",
                "recipe": "recall_head_v6_accepted_dataset",
                "source_checkpoint_sha256": sha(checkpoint),
                "calibration_logit": str(CALIBRATION),
                "calibration_temperature": str(TEMPERATURE),
                "status": "preflight_only"
                if preflight
                else "experimental_requires_new_live_test",
            },
        )


def onnx_parity(
    model: torch.nn.Module, artifact: Path, rows: list[dict]
) -> float:
    from livekit.wakeword import WakeWordModel
    from manual_voice_tools import score_clip
    from onnxruntime import SessionOptions

    selected = []
    seen_categories: set[str] = set()
    for row in rows:
        if row["category"] not in seen_categories:
            selected.append(row)
            seen_categories.add(row["category"])
    selected = selected[:5]
    records, features = features_for_rows(model, selected, noisy=False)
    expected = score_head(model, records, features)
    options = SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    runtime = WakeWordModel(sess_options=options, sample_rate=16_000)
    runtime.load_model(artifact, model_name="candidate")
    maximum = 0.0
    for row in selected:
        pcm, _ = AudioCache(max_items=1).get(row)[:2]
        actual = np.asarray(score_clip(runtime, pcm)["candidate"])
        reference = np.asarray(expected[row["id"]])
        maximum = max(maximum, float(np.max(np.abs(actual - reference))))
    return maximum


def prepare_run(args, run: Path) -> tuple[list[dict], dict, dict]:
    if not args.full_hash_validation and args.integrity_report is None:
        raise RuntimeError(
            "Preflight/smoke/training require --full-hash-validation or a prior "
            "--integrity-report before any optimizer update"
        )
    if args.full_hash_validation:
        integrity = validate_integrity(full_hash=True)
    else:
        integrity = read_json(args.integrity_report.resolve())
        required = {
            "status": "passed",
            "full_physical_hash_verification": True,
            "package_manifest_sha256": sha256_file(PACKAGE_MANIFEST),
        }
        for key, expected in required.items():
            if integrity.get(key) != expected:
                raise RuntimeError(
                    f"Integrity report is not reusable: {key}={integrity.get(key)!r}, "
                    f"expected {expected!r}"
                )
        if integrity.get("physical_hashes_checked") != integrity.get("physical_hashes_total"):
            raise RuntimeError("Integrity report did not hash every original package file")
        current = validate_integrity(full_hash=False)
        if current["dataset_manifest_sha256"] != integrity.get("dataset_manifest_sha256"):
            raise RuntimeError("Dataset manifest changed after the full integrity pass")
        integrity = dict(integrity)
        integrity["reused_report"] = str(args.integrity_report.resolve())
        integrity["current_structural_recheck_elapsed_s"] = current["elapsed_s"]
    write_json(run / "dataset_validation.json", integrity)
    split_rows, plan_summary = plan()
    rows = enrich_split_rows(split_rows)
    write_jsonl(run / "split_manifest.jsonl", rows)
    write_json(run / "split_summary.json", plan_summary)
    return rows, plan_summary, integrity


def run_experiment(args, run: Path) -> None:
    runtime_setup()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA PyTorch is required")
    if sha256_file(V4_CHECKPOINT) != "e9214581c847ba33c8ba67e4e5ead3d69ba96fc686e37d2bca4909034daf6cf8":
        raise RuntimeError("V4 starting checkpoint hash changed")
    start = time.monotonic()
    rows, plan_summary, integrity = prepare_run(args, run)
    model = detector(V4_CHECKPOINT).cuda().eval()
    baseline_state = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }
    trainable = freeze_head_only(model)
    teacher = copy.deepcopy(model).eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    steps = args.smoke_steps if args.smoke_steps else args.steps
    # A smoke test exercises the first N steps of the planned 5,000-step
    # schedule; it must not compress the schedule into 25 steps.
    batches = Batches(model, rows, args.steps)
    config = batches.config
    protocol = {
        "schema": "recall-head-v6",
        "mode": "preflight"
        if args.preflight
        else ("timing_smoke" if args.smoke_steps else "train"),
        "seed": SEED,
        "steps": steps,
        "planned_full_steps": 5000,
        "eval_every": args.eval_every,
        "starting_checkpoint": str(V4_CHECKPOINT.relative_to(ROOT)),
        "starting_checkpoint_sha256": sha(V4_CHECKPOINT),
        "teacher_checkpoint_sha256": sha(V4_CHECKPOINT),
        "package_manifest_sha256": sha(PACKAGE_MANIFEST),
        "script_sha256": sha(Path(__file__)),
        "data_adapter_sha256": sha(ROOT / "recall_head_v6_data.py"),
        "official_augmentation_file": str(Path(aug_module.__file__).resolve()),
        "official_augmentation_sha256": sha(Path(aug_module.__file__)),
        "train_config": asdict(config),
        "frozen": ["encoder", "norm", "head.out"],
        "trainable_scope": "internal head.* excluding head.out.*",
        "calibration": [CALIBRATION, TEMPERATURE],
        "threshold": 0.5,
        "effective_batch_size": 256,
        "batch_composition": {
            "positive": 64,
            "adversarial_slots": 64,
            "ordinary_speech": 96,
            "noise": 32,
        },
        "compute_microbatch": 16,
        "split": plan_summary,
        "integrity": integrity,
        "resampling": "decode masters, downmix to mono, scipy resample_poly to 16 kHz in memory; masters unchanged",
        "development_noise": "local packaged noise, SHA-seeded segment, deterministic 12 dB SNR",
        "limitations": [
            "Development is checkpoint-selection data, not a blind test",
            "Personal development represents one speaker/session",
            "Synthetic/provisional positive labels retain the handoff caveats",
            "Official streamed background speech is not bitwise reproducible",
        ],
    }
    write_json(run / "protocol.json", protocol)
    print(
        "V6 split:",
        plan_summary["split"]["fit"],
        "fit /",
        plan_summary["split"]["development"],
        "development",
        flush=True,
    )
    try:
        if args.preflight:
            audio, phrase_ends = batches.batch()
            model.zero_grad(set_to_none=True)
            loss, supervision = loss_for_batch(
                model,
                teacher,
                audio,
                phrase_ends,
                config,
                1,
                backward=True,
            )
            gradient_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 5.0))
            if not math.isfinite(float(loss)) or not math.isfinite(gradient_norm) or gradient_norm <= 0:
                raise RuntimeError("Preflight loss/gradient is invalid")
            if any(
                parameter.grad is not None
                for parameter in model.parameters()
                if not parameter.requires_grad
            ):
                raise RuntimeError("Frozen tensor received a gradient")
            if verify_frozen(model, baseline_state):
                raise RuntimeError("Weights changed during zero-update preflight")
            artifact = run / "SMOKE_ONLY_v4_start.onnx"
            export_onnx(model, artifact, V4_CHECKPOINT, preflight=True)
            personal_development = [
                row
                for row in rows
                if row["source_corpus"] == "personal"
                and row["role"] == "development"
            ]
            parity = onnx_parity(model, artifact, personal_development)
            if parity >= 1e-4:
                raise RuntimeError(f"ONNX/runtime parity failed: {parity}")
            completion = {
                "status": "preflight_passed",
                "optimizer_steps": 0,
                "loss": float(loss),
                "gradient_norm": gradient_norm,
                "supervision": supervision,
                "onnx_runtime_parity_max_error": parity,
                "background_speech": "zero fixture; network not tested",
                "gpu_peak_gb": torch.cuda.max_memory_allocated() / 1e9,
                "elapsed_s": time.monotonic() - start,
            }
            write_json(run / "completion.json", completion)
            print(json.dumps(completion, indent=2), flush=True)
            return

        batches.open_speech()
        if args.smoke_steps:
            optimizer = torch.optim.AdamW(
                trainable, lr=config.lr_head, weight_decay=config.weight_decay
            )
            smoke_start = time.monotonic()
            last_loss = float("nan")
            last_gradient = float("nan")
            for step in range(1, args.smoke_steps + 1):
                audio, phrase_ends = batches.batch()
                optimizer.zero_grad(set_to_none=True)
                loss, _ = loss_for_batch(
                    model,
                    teacher,
                    audio,
                    phrase_ends,
                    config,
                    step,
                    backward=True,
                )
                last_gradient = float(torch.nn.utils.clip_grad_norm_(trainable, 5.0))
                if not math.isfinite(float(loss)) or not math.isfinite(last_gradient):
                    raise RuntimeError("Smoke test produced non-finite loss/gradient")
                learning_rate = (
                    config.lr_head
                    * min(1.0, step / config.warmup)
                    * 0.5
                    * (1 + math.cos(math.pi * step / args.steps))
                )
                for group in optimizer.param_groups:
                    group["lr"] = learning_rate
                optimizer.step()
                last_loss = float(loss)
                if step == 1 or step % 5 == 0:
                    print(
                        f"smoke step {step}/{args.smoke_steps} loss={last_loss:.5f} "
                        f"grad={last_gradient:.5f}",
                        flush=True,
                    )
            elapsed = time.monotonic() - smoke_start
            changed = verify_frozen(model, baseline_state)
            if not changed:
                raise RuntimeError("Smoke test did not change any trainable tensor")
            save_weights(model, run / "smoke_last_uncalibrated.pt")
            completion = {
                "status": "timing_smoke_passed",
                "optimizer_steps": args.smoke_steps,
                "loss": last_loss,
                "gradient_norm": last_gradient,
                "training_elapsed_s": elapsed,
                "seconds_per_step": elapsed / args.smoke_steps,
                "estimated_5000_step_training_hours_excluding_evaluation": elapsed
                / args.smoke_steps
                * 5000
                / 3600,
                "gpu_peak_gb": torch.cuda.max_memory_allocated() / 1e9,
                "background_stream_filled_samples": int(batches.speech.filled),
                "changed_trainable_tensors": changed,
            }
            write_json(run / "sampling.json", dict(batches.counts))
            write_json(run / "completion.json", completion)
            print(json.dumps(completion, indent=2), flush=True)
            return

        development_rows = [row for row in rows if row["role"] == "development"]
        clean_records, clean_features = features_for_rows(
            model, development_rows, noisy=False
        )
        noisy_records, noisy_features = features_for_rows(
            model, development_rows, noisy=True
        )
        if [row["id"] for row in clean_records] != [row["id"] for row in noisy_records]:
            raise RuntimeError("Clean/noisy development ordering differs")
        np.save(run / "development_clean_features.npy", clean_features)
        np.save(run / "development_noisy_features.npy", noisy_features)
        write_jsonl(run / "development_records.jsonl", clean_records)
        base_clean = development_metrics(model, clean_records, clean_features)
        base_noisy = development_metrics(model, noisy_records, noisy_features)
        write_json(
            run / "baseline_development.json",
            {"clean": base_clean, "noisy": base_noisy},
        )
        ema = copy.deepcopy(model).eval()
        for parameter in ema.parameters():
            parameter.requires_grad_(False)
        optimizer = torch.optim.AdamW(
            trainable, lr=config.lr_head, weight_decay=config.weight_decay
        )
        history: list[dict] = []
        best_objective = objective(base_clean, base_noisy)
        best_step = None
        best_path = run / "best_uncalibrated.pt"
        trainable_names = {
            name for name, parameter in model.named_parameters() if parameter.requires_grad
        }
        training_start = time.monotonic()
        for step in range(1, args.steps + 1):
            audio, phrase_ends = batches.batch()
            optimizer.zero_grad(set_to_none=True)
            loss, _ = loss_for_batch(
                model,
                teacher,
                audio,
                phrase_ends,
                config,
                step,
                backward=True,
            )
            gradient_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 5.0))
            if not math.isfinite(float(loss)) or not math.isfinite(gradient_norm):
                raise RuntimeError("Training produced non-finite loss/gradient")
            learning_rate = (
                config.lr_head
                * min(1.0, step / config.warmup)
                * 0.5
                * (1 + math.cos(math.pi * step / args.steps))
            )
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            optimizer.step()
            decay = min(config.ema, step / (step + 9))
            with torch.no_grad():
                for name, averaged in ema.state_dict().items():
                    current = model.state_dict()[name]
                    if name in trainable_names:
                        averaged.mul_(decay).add_(current, alpha=1 - decay)
                    else:
                        averaged.copy_(current)
            if step == 1 or step % 25 == 0:
                elapsed = time.monotonic() - training_start
                print(
                    f"step {step}/{args.steps} loss={float(loss):.5f} "
                    f"grad={gradient_norm:.5f} elapsed={elapsed:.1f}s "
                    f"estimated_remaining={(args.steps-step)*elapsed/max(1,step)/60:.1f}min",
                    flush=True,
                )
            if step % args.eval_every == 0 or step == args.steps:
                clean = development_metrics(ema, clean_records, clean_features)
                noisy = development_metrics(ema, noisy_records, noisy_features)
                reasons = acceptance_gates(base_clean, clean, base_noisy, noisy)
                value = objective(clean, noisy)
                result = {
                    "step": step,
                    "eligible": not reasons,
                    "rejection_reasons": reasons,
                    "objective": value,
                    "loss": float(loss),
                    "gradient_norm": gradient_norm,
                    "learning_rate": learning_rate,
                    "seconds": time.monotonic() - training_start,
                    "clean": compact(clean),
                    "noisy": compact(noisy),
                }
                history.append(result)
                write_json(run / "history.json", history)
                write_json(run / "sampling.json", dict(batches.counts))
                save_weights(ema, run / "last_uncalibrated.pt")
                print("development", json.dumps(result), flush=True)
                if not reasons and value < best_objective - 1e-12:
                    best_objective = value
                    best_step = step
                    save_weights(ema, best_path)
                    write_json(run / "selected.json", result)
        if best_step is None:
            completion = {
                "status": "no_acceptable_candidate",
                "steps": args.steps,
                "seconds": time.monotonic() - start,
                "android_changed": False,
            }
            write_json(run / "completion.json", completion)
            (run / "REPORT.md").write_text(
                "# Recall Head V6\n\nNo checkpoint improved confusers while passing "
                "the recall gates. No deployable ONNX was exported. Android assets "
                "and source data are unchanged.\n",
                encoding="utf-8",
            )
            return
        candidate = detector(best_path).cuda().eval()
        changed = verify_frozen(candidate, baseline_state)
        artifact = run / f"{MODEL_NAME}.onnx"
        export_onnx(candidate, artifact, best_path, preflight=False)
        personal_development = [
            row
            for row in rows
            if row["source_corpus"] == "personal" and row["role"] == "development"
        ]
        parity = onnx_parity(candidate, artifact, personal_development)
        if parity >= 1e-4:
            raise RuntimeError(f"Final ONNX/runtime parity failed: {parity}")
        completion = {
            "status": "candidate_ready_for_new_live_test",
            "steps": args.steps,
            "best_step": best_step,
            "seconds": time.monotonic() - start,
            "candidate_sha256": sha(artifact),
            "checkpoint_sha256": sha(best_path),
            "onnx_runtime_parity_max_error": parity,
            "changed_trainable_tensors": changed,
            "android_changed": False,
        }
        write_json(run / "completion.json", completion)
        (run / "REPORT.md").write_text(
            "# Recall Head V6\n\nExperimental candidate only; Android assets and "
            "source data were not changed. Development selected the checkpoint and "
            "is not a blind test. New live-phone and independent-speaker tests remain "
            "required. See protocol.json, split_manifest.jsonl, history.json, "
            "selected.json, sampling.json, and completion.json.\n",
            encoding="utf-8",
        )
    finally:
        batches.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--preflight",
        action="store_true",
        help="One batch, finite-gradient/frozen/export/runtime checks, zero optimizer steps",
    )
    mode.add_argument(
        "--smoke-steps",
        type=int,
        default=0,
        help="Short actual-GPU optimizer timing run (use 25)",
    )
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--eval-every", type=int, default=250)
    parser.add_argument(
        "--full-hash-validation",
        action="store_true",
        help="Required: physically hash every original package file before work",
    )
    parser.add_argument(
        "--integrity-report",
        type=Path,
        help="Reuse a prior complete report produced by recall_head_v6_data.py validate --full-hash",
    )
    args = parser.parse_args()
    if args.steps < 1 or args.eval_every < 1 or args.smoke_steps < 0:
        parser.error("steps/eval interval must be positive and smoke steps non-negative")
    prefix = "preflight" if args.preflight else ("smoke" if args.smoke_steps else "run")
    run = OUT / (
        f"{prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    )
    run.mkdir(parents=True, exist_ok=False)
    with (run / "run.log").open("w", encoding="utf-8", buffering=1) as log:
        original_stdout, original_stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(original_stdout, log), Tee(original_stderr, log)
        try:
            print("Output:", run, flush=True)
            run_experiment(args, run)
        except BaseException as exc:
            write_json(
                run / "completion.json",
                {
                    "status": "interrupted"
                    if isinstance(exc, KeyboardInterrupt)
                    else "failed",
                    "error": str(exc),
                    "android_changed": False,
                },
            )
            raise
        finally:
            sys.stdout, sys.stderr = original_stdout, original_stderr


if __name__ == "__main__":
    main()
