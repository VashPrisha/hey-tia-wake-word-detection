"""Local, resumable voice collection and read-only wake-word evaluation."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parent
SESSIONS = ROOT / "derived/manual_voice_sessions"
PHRASES = ("Hey Tia", "Hey Kia", "Hey Chia", "Hey Pia", "Hey Dia")
MODELS = {
    "baseline": ROOT / "derived/mixed_model_v1/artifacts/hey_tia.onnx",
    "latest": ROOT / "derived/model_audit_repair_v3/artifacts/hey_tia_v3_robust_head.onnx",
}
RATE = 16000
FRAME = 1280
THRESHOLD = 0.5


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, data) -> None:
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def checked_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    path.relative_to(root.resolve())
    return path


def model_audio(audio: np.ndarray, rate: int) -> np.ndarray:
    """Resample only: no denoising, silence trimming, or gain normalization."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim != 1 or not len(audio) or not np.isfinite(audio).all():
        raise ValueError("Expected non-empty, finite mono audio.")
    if rate <= 0:
        raise ValueError("Sample rate must be positive.")
    if rate != RATE:
        factor = math.gcd(int(rate), RATE)
        audio = resample_poly(audio, RATE // factor, int(rate) // factor).astype(np.float32)
    return audio


def quality(audio: np.ndarray) -> dict:
    x = np.asarray(audio, dtype=np.float64)
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(x * x)))
    clipped = float(np.mean(np.abs(x) >= 0.999))
    flags = []
    if peak < 0.003:
        flags.append("very_quiet_or_silent")
    if clipped > 0.001:
        flags.append("clipping")
    return {
        "peak": peak,
        "rms_dbfs": float(20 * np.log10(max(rms, 1e-12))),
        "clipped_fraction": clipped,
        "quality_flags": flags,
    }


class Session:
    def __init__(self, folder: Path):
        self.folder = Path(folder).resolve()
        self._lock_file = None
        self.data = json.loads((self.folder / "session.json").read_text(encoding="utf-8"))
        if self.data.get("schema") != "manual-voice-v1":
            raise ValueError("This is not a supported voice-recording session.")
        if self.data["phrases"][0] != "Hey Tia":
            raise ValueError("The positive phrase must be Hey Tia.")

    def acquire(self) -> None:
        """Prevent two recorder windows from overwriting the same session manifest."""
        if self._lock_file is not None:
            return
        handle = (self.folder / ".recording.lock").open("a+b")
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            raise RuntimeError("This session is already open in another recorder window.") from exc
        self._lock_file = handle
        self.data = json.loads((self.folder / "session.json").read_text(encoding="utf-8"))

    def release(self) -> None:
        if self._lock_file is not None:
            self._lock_file.close()
            self._lock_file = None

    @classmethod
    def create(cls, parent: Path = SESSIONS, clips: int = 25, seconds: float = 3.2,
               phrases=PHRASES) -> "Session":
        phrases = list(phrases)
        if not 1 <= clips <= 100 or not 2 <= seconds <= 10:
            raise ValueError("Use 1-100 clips per phrase and 2-10 seconds per clip.")
        if len(phrases) < 2 or phrases[0] != "Hey Tia" or len(set(phrases)) != len(phrases):
            raise ValueError("Choose distinct phrases, beginning with Hey Tia.")
        folder = Path(parent) / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6])
        folder.mkdir(parents=True, exist_ok=False)
        (folder / "audio").mkdir()
        (folder / "raw").mkdir()
        write_json(folder / "session.json", {
            "schema": "manual-voice-v1", "created_at": now(), "phrases": phrases,
            "target_per_phrase": clips, "seconds_per_clip": seconds,
            "capture_source": "selected_computer_microphone",
            "purpose": "diagnostic_evaluation_only", "clips": [],
        })
        return cls(folder)

    @property
    def active(self) -> list[dict]:
        return [c for c in self.data["clips"] if c.get("active", True)]

    @property
    def counts(self) -> Counter:
        return Counter(c["phrase"] for c in self.active)

    @property
    def complete(self) -> bool:
        return all(self.counts[p] >= self.data["target_per_phrase"] for p in self.data["phrases"])

    def next_phrase(self) -> str | None:
        remaining = [p for p in self.data["phrases"] if self.counts[p] < self.data["target_per_phrase"]]
        return remaining[0] if remaining else None

    def save_take(self, audio: np.ndarray, sample_rate: int, phrase: str,
                  device: dict, speaker: str, notes: str = "", overflow_count: int = 0,
                  replaces: str | None = None) -> dict:
        if phrase not in self.data["phrases"]:
            raise ValueError("Unknown phrase.")
        previous = None
        if replaces:
            previous = next((c for c in self.active if c["id"] == replaces), None)
            if previous is None or previous["phrase"] != phrase:
                raise ValueError("The take to replace is no longer active or has another phrase.")
        elif self.counts[phrase] >= self.data["target_per_phrase"]:
            raise ValueError("This category is already complete.")
        resampled = model_audio(audio, sample_rate)
        clip_id = uuid.uuid4().hex
        slug = phrase.lower().replace(" ", "_")
        ordinal = previous["ordinal"] if previous else self.counts[phrase] + 1
        filename = f"{slug}_{ordinal:02d}_{clip_id[:8]}.wav"
        raw = self.folder / "raw" / filename
        wav = self.folder / "audio" / filename
        # Raw float WAV preserves the capture; PCM16 is exactly what inference reads.
        sf.write(raw, audio, int(sample_rate), subtype="FLOAT")
        sf.write(wav, np.clip(resampled, -1.0, 1.0), RATE, subtype="PCM_16")
        q = quality(audio)
        if overflow_count:
            q["quality_flags"].append("input_overflow")
        row = {
            "id": clip_id, "phrase": phrase, "label": int(phrase == "Hey Tia"),
            "ordinal": ordinal, "active": True, "recorded_at": now(),
            "speaker": speaker.strip() or "speaker_01", "notes": notes,
            "device": device, "capture_rate": int(sample_rate), "sample_rate": RATE,
            "duration_s": len(audio) / sample_rate, "input_overflows": overflow_count,
            "raw_path": raw.relative_to(self.folder).as_posix(),
            "path": wav.relative_to(self.folder).as_posix(),
            "sha256": digest(wav), "raw_sha256": digest(raw),
            "replaces": replaces, **q,
        }
        # A replacement becomes active only after its audio has been saved successfully.
        old_data = json.loads(json.dumps(self.data))
        if previous:
            previous["active"] = False
        self.data["clips"].append(row)
        try:
            write_json(self.folder / "session.json", self.data)
        except Exception:
            self.data = old_data
            raise
        return row


def latest_unfinished(parent: Path = SESSIONS) -> Session | None:
    if not parent.exists():
        return None
    for path in sorted(parent.glob("*/session.json"), reverse=True):
        try:
            session = Session(path.parent)
            if not session.complete:
                return session
        except (OSError, ValueError, KeyError):
            continue
    return None


def score_clip(model, audio: np.ndarray) -> dict:
    """Fresh warm state per clip; continuous 80 ms frames, no reset inside a clip."""
    model.reset()
    traces = {name: [] for name in model.model_names}
    complete_frames = len(audio) // FRAME
    for frame in range(complete_frames):
        scores = model.predict(audio[frame * FRAME:(frame + 1) * FRAME])
        for name, value in scores.items():
            if not math.isfinite(value):
                raise ValueError("Model returned a non-finite score.")
            traces[name].append(float(value))
    # Deliberately match existing evaluation: do not pad or invent a partial last frame.
    return traces


def analyze_session(session: Session, progress: Callable[[str], None] = lambda _: None,
                    models: dict[str, Path] | None = None) -> Path:
    from livekit.wakeword import WakeWordModel
    from onnxruntime import SessionOptions

    clips = list(session.active)
    if not clips:
        raise ValueError("Record at least one clip before analysis.")
    models = MODELS if models is None else models
    options = SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    model = WakeWordModel(sess_options=options, sample_rate=RATE)
    fingerprints = {}
    for name, path in models.items():
        progress(f"Loading {name} model...")
        model.load_model(path, model_name=name)
        fingerprints[name] = {"path": str(path.resolve()), "sha256": digest(path)}
    rows, traces = [], []
    for index, clip in enumerate(clips):
        progress(f"Analyzing {index + 1}/{len(clips)}: {clip['phrase']}")
        path = checked_path(session.folder, clip["path"])
        if digest(path) != clip["sha256"]:
            raise ValueError(f"Recording changed after capture: {path.name}")
        pcm, rate = sf.read(path, dtype="int16")
        if rate != RATE or pcm.ndim != 1 or len(pcm) < FRAME:
            raise ValueError(f"Expected 16 kHz mono PCM with a complete frame: {path.name}")
        result = score_clip(model, pcm)
        row = {k: clip[k] for k in ["id", "phrase", "label", "speaker", "path"]}
        row["quality_flags"] = ";".join(clip["quality_flags"])
        row["dropped_tail_samples"] = len(pcm) % FRAME
        for name, values in result.items():
            maximum = max(values)
            hit = maximum >= THRESHOLD
            row.update({f"{name}_max_score": maximum, f"{name}_triggered": hit,
                        f"{name}_error": hit != bool(clip["label"]),
                        f"{name}_first_hit_s": next(((i + 1) * .08 for i, s in enumerate(values)
                                                     if s >= THRESHOLD), None)})
        rows.append(row)
        traces.append({"id": clip["id"], "frame_seconds": .08, "scores": result})
    groups = []
    for phrase in session.data["phrases"]:
        subset = [r for r in rows if r["phrase"] == phrase]
        for name in models:
            hits = sum(r[f"{name}_triggered"] for r in subset)
            groups.append({"phrase": phrase, "model": name, "n": len(subset), "triggers": hits,
                           "metric": "recall" if phrase == "Hey Tia" else "false_trigger_rate",
                           "rate": hits / len(subset) if subset else None})
    output = session.folder / ("analysis_" + datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6])
    output.mkdir(exist_ok=False)
    with (output / "per_clip.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output / "scores.json", traces)
    summary = {
        "created_at": now(), "session": str(session.folder), "threshold": THRESHOLD,
        "models": fingerprints, "recordings": len(clips), "planned_recordings":
        len(session.data["phrases"]) * session.data["target_per_phrase"],
        "collection_complete": session.complete, "groups": groups,
        "speakers": sorted(set(r["speaker"] for r in rows)),
        "quality_flagged_clips": sum(bool(r["quality_flags"]) for r in rows),
        "protocol": {"sample_rate": RATE, "frame_samples": FRAME, "warmup_silence_seconds": 2,
                     "fresh_state_per_clip": True, "reset_after_trigger": False,
                     "decision": "any complete frame reaches threshold", "normalization": "none",
                     "scope": "isolated utterance diagnosis; not Android mic parity or false alarms per hour"},
        "training_performed": False,
    }
    write_json(output / "summary.json", summary)
    lines = ["# Manual voice diagnostic", "", f"Recorded clips: {len(clips)} / {summary['planned_recordings']}",
             "", "Threshold: 0.50. Fresh, silence-warmed model state for each clip.", "",
             "| Phrase | Model | Triggers / clips | Metric | Rate |",
             "|---|---|---:|---|---:|"]
    for g in groups:
        percent = f"{g['rate']:.1%}" if g["rate"] is not None else "not recorded"
        lines.append(f"| {g['phrase']} | {g['model']} | {g['triggers']}/{g['n']} | {g['metric']} | {percent} |")
    lines += ["", "Scores are diagnostic model outputs, not confidence percentages.",
              "All active takes are included, including quality-flagged recordings. Retakes remain on disk but are excluded.",
              "These recordings use the selected computer microphone, not the Android microphone.",
              "A small set from one speaker does not establish performance on other speakers or false alarms per hour.",
              "No training or threshold tuning was performed. See per_clip.csv and scores.json for every result."]
    (output / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output
