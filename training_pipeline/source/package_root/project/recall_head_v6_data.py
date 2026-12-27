"""Accepted-dataset adapter for the Recall Head V6 continuation experiment.

This module never writes below accepted_dataset_v1.  It validates the portable
package, chooses one canonical row per audio SHA-256, preserves the V4 personal
20-fit/5-development assignments, and creates a deterministic 80/20 split for
the remaining source/category strata.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import time
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parent
PACKAGE_ROOT = ROOT.parent
DATASET = ROOT / "accepted_dataset_v1"
MANIFEST = DATASET / "manifest.jsonl"
PACKAGE_MANIFEST = PACKAGE_ROOT / "PACKAGE_MANIFEST.json"
METADATA = ROOT / "training_handoff_metadata"
V4_RUN = ROOT / "derived/recall_head_v4/run_20261117_042910_c350e5"
V4_CHECKPOINT = V4_RUN / "best_uncalibrated.pt"
V4_PERSONAL_SPLIT = V4_RUN / "human_split.json"
SEED = 1711
SPLIT_NAMESPACE = "recall-head-v6-split-v1"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False)
                + "\n"
            )
    temporary.replace(path)


def resolve_dataset_path(relative: str) -> Path:
    posix = PurePosixPath(relative)
    if posix.is_absolute() or ".." in posix.parts:
        raise ValueError(f"Unsafe dataset path: {relative!r}")
    candidate = (DATASET / Path(*posix.parts)).resolve()
    candidate.relative_to(DATASET.resolve())
    return candidate


def training_category(row: dict[str, Any]) -> str:
    if int(row["label"]) == 1:
        return "positive"
    if row["category"] in {"ordinary_synthesized_speech", "speech"}:
        return "speech"
    return "adversarial"


def load_manifest() -> list[dict[str, Any]]:
    rows = read_jsonl(MANIFEST)
    required = {
        "bytes",
        "category",
        "clip_id",
        "label",
        "relative_path",
        "selection_status",
        "sha256",
        "source_corpus",
    }
    if len(rows) != 54_791:
        raise ValueError(f"Expected 54,791 manifest rows, found {len(rows)}")
    paths: set[str] = set()
    for index, row in enumerate(rows, 1):
        missing = required.difference(row)
        if missing:
            raise ValueError(f"Manifest row {index} missing {sorted(missing)}")
        if row["relative_path"] in paths:
            raise ValueError(f"Duplicate manifest path: {row['relative_path']}")
        paths.add(row["relative_path"])
        if int(row["label"]) not in (0, 1):
            raise ValueError(f"Invalid label in row {index}: {row['label']!r}")
        if len(str(row["sha256"])) != 64:
            raise ValueError(f"Invalid SHA-256 in row {index}")
    return rows


def deduplicate(rows: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_hash[str(row["sha256"])].append(row)
    conflicts = {
        digest: group
        for digest, group in by_hash.items()
        if len({int(row["label"]) for row in group}) != 1
    }
    if conflicts:
        raise ValueError(f"Cross-label duplicate audio hashes: {sorted(conflicts)[:5]}")
    canonical = [
        min(group, key=lambda row: (row["relative_path"], row["clip_id"]))
        for _, group in sorted(by_hash.items())
    ]
    report = {
        "manifest_rows": sum(len(group) for group in by_hash.values()),
        "unique_audio_sha256": len(canonical),
        "duplicate_hash_groups": sum(len(group) > 1 for group in by_hash.values()),
        "duplicate_extra_rows": sum(len(group) - 1 for group in by_hash.values()),
        "cross_label_conflicts": 0,
    }
    return canonical, report


def _stable_rank(audio_sha256: str) -> tuple[str, str]:
    value = f"{SPLIT_NAMESPACE}|{SEED}|{audio_sha256}".encode("utf-8")
    return hashlib.sha256(value).hexdigest(), audio_sha256


def _personal_roles() -> dict[str, str]:
    data = read_json(V4_PERSONAL_SPLIT)
    roles = {row["file_sha256"]: row["role"] for row in data["rows"]}
    counts = Counter((row["phrase"], row["role"]) for row in data["rows"])
    for phrase in ("Hey Tia", "Hey Kia", "Hey Chia", "Hey Pia", "Hey Dia"):
        if counts[phrase, "fit"] != 20 or counts[phrase, "development"] != 5:
            raise ValueError(f"Unexpected V4 personal split for {phrase}: {counts}")
    return roles


def split_unique_rows(
    unique_rows: Iterable[dict[str, Any]], development_fraction: float = 0.20
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not 0 < development_fraction < 0.5:
        raise ValueError("development_fraction must be between 0 and 0.5")
    rows = [dict(row) for row in unique_rows]
    personal_roles = _personal_roles()
    personal_hashes = {
        row["sha256"] for row in rows if row["source_corpus"] == "personal"
    }
    if personal_hashes != set(personal_roles):
        raise ValueError("Packaged personal audio differs from the V4 human split")

    roles: dict[str, str] = dict(personal_roles)
    strata: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["source_corpus"] != "personal":
            strata[(row["source_corpus"], training_category(row))].append(row)
    for _, items in sorted(strata.items()):
        ranked = sorted(items, key=lambda row: _stable_rank(row["sha256"]))
        if len(ranked) == 1:
            n_development = 0
        else:
            n_development = max(1, round(len(ranked) * development_fraction))
            n_development = min(n_development, len(ranked) - 1)
        for index, row in enumerate(ranked):
            roles[row["sha256"]] = (
                "development" if index < n_development else "fit"
            )

    output: list[dict[str, Any]] = []
    for row in sorted(rows, key=lambda item: (item["sha256"], item["relative_path"])):
        adapted = dict(row)
        adapted["id"] = f"{row['source_corpus']}:{row['clip_id']}"
        adapted["training_category"] = training_category(row)
        adapted["role"] = roles[row["sha256"]]
        adapted["master_path"] = row["relative_path"]
        output.append(adapted)

    fit_hashes = {row["sha256"] for row in output if row["role"] == "fit"}
    development_hashes = {
        row["sha256"] for row in output if row["role"] == "development"
    }
    if fit_hashes & development_hashes:
        raise AssertionError("Identical audio crossed fit/development")
    by_role_category = Counter(
        (row["role"], row["training_category"]) for row in output
    )
    by_role_source_category = Counter(
        (row["role"], row["source_corpus"], row["training_category"])
        for row in output
    )
    summary = {
        "schema": "recall-head-v6-split-v1",
        "seed": SEED,
        "namespace": SPLIT_NAMESPACE,
        "development_fraction": development_fraction,
        "unique_rows": len(output),
        "fit": sum(row["role"] == "fit" for row in output),
        "development": sum(row["role"] == "development" for row in output),
        "by_role_category": {
            "|".join(key): value for key, value in sorted(by_role_category.items())
        },
        "by_role_source_category": {
            "|".join(key): value
            for key, value in sorted(by_role_source_category.items())
        },
        "hash_leakage_count": 0,
        "personal_assignment": "V4 human_split.json preserved by audio SHA-256",
        "split_sha256": canonical_sha256(
            [(row["sha256"], row["role"]) for row in output]
        ),
    }
    return output, summary


def validate_integrity(
    *, full_hash: bool = False, hash_sample: int = 0, progress_every: int = 5000
) -> dict[str, Any]:
    start = time.perf_counter()
    rows = load_manifest()
    package = read_json(PACKAGE_MANIFEST)
    entries = {entry["path"]: entry for entry in package["files"]}
    expected_files = set(entries)
    actual_files = {
        path.relative_to(PACKAGE_ROOT).as_posix()
        for path in PACKAGE_ROOT.rglob("*")
        if path.is_file() and path != PACKAGE_MANIFEST
    }
    missing_expected = expected_files - actual_files
    added_after_handoff = actual_files - expected_files
    if missing_expected:
        raise ValueError(
            f"Package file-set mismatch: missing={len(missing_expected)}, "
            f"added_after_handoff={len(added_after_handoff)}"
        )

    size_errors: list[str] = []
    manifest_package_errors: list[str] = []
    for row in rows:
        path = resolve_dataset_path(row["relative_path"])
        package_key = "project/accepted_dataset_v1/" + row["relative_path"]
        package_entry = entries.get(package_key)
        if package_entry is None:
            manifest_package_errors.append(package_key)
            continue
        if int(package_entry["bytes"]) != int(row["bytes"]):
            manifest_package_errors.append(package_key + ":bytes")
        if package_entry["sha256"] != row["sha256"]:
            manifest_package_errors.append(package_key + ":sha256")
        if not path.is_file() or path.stat().st_size != int(row["bytes"]):
            size_errors.append(row["relative_path"])
    if size_errors or manifest_package_errors:
        raise ValueError(
            f"Integrity mismatch: sizes={size_errors[:5]}, "
            f"manifest/package={manifest_package_errors[:5]}"
        )

    for key, entry in entries.items():
        path = PACKAGE_ROOT / Path(*PurePosixPath(key).parts)
        if path.stat().st_size != int(entry["bytes"]):
            size_errors.append(key)
    if size_errors:
        raise ValueError(f"Package byte-size mismatch: {size_errors[:5]}")

    checked: list[str]
    if full_hash:
        checked = sorted(entries)
    elif hash_sample:
        ranked = sorted(
            entries,
            key=lambda key: hashlib.sha256(
                f"v6-integrity-sample|{key}".encode("utf-8")
            ).hexdigest(),
        )
        checked = ranked[: min(hash_sample, len(ranked))]
    else:
        checked = []
    hash_errors: list[str] = []
    for index, key in enumerate(checked, 1):
        path = PACKAGE_ROOT / Path(*PurePosixPath(key).parts)
        if sha256_file(path) != entries[key]["sha256"]:
            hash_errors.append(key)
        if progress_every and index % progress_every == 0:
            print(f"Hashed {index}/{len(checked)} package files", flush=True)
    if hash_errors:
        raise ValueError(f"Package SHA-256 mismatch: {hash_errors[:5]}")

    unique, dedup = deduplicate(rows)
    actual_bytes = sum(
        (PACKAGE_ROOT / Path(*PurePosixPath(key).parts)).stat().st_size
        for key in entries
    )
    report = {
        "schema": "recall-head-v6-integrity-v1",
        "status": "passed" if full_hash else "structural_passed_hashes_incomplete",
        "package_manifest_sha256": sha256_file(PACKAGE_MANIFEST),
        "dataset_manifest_sha256": sha256_file(MANIFEST),
        "package_files": len(entries),
        "added_files_not_in_original_package_manifest": len(added_after_handoff),
        "package_bytes": actual_bytes,
        "package_declared_bytes": package["uncompressed_bytes_excluding_this_manifest"],
        "manifest_package_hash_links_checked": len(rows),
        "physical_hashes_checked": len(checked),
        "physical_hashes_total": len(entries),
        "full_physical_hash_verification": full_hash,
        "deduplication": dedup,
        "category_counts_unique": dict(
            sorted(Counter(training_category(row) for row in unique).items())
        ),
        "elapsed_s": time.perf_counter() - start,
    }
    if actual_bytes != int(package["uncompressed_bytes_excluding_this_manifest"]):
        raise ValueError("Package total byte count differs from PACKAGE_MANIFEST.json")
    return report


def _read_csv_index(path: Path, key: str) -> dict[str, dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return {row[key]: row for row in rows}


def _read_livekit_metadata() -> dict[str, dict[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "pyarrow is required to recover LiveKit phrase/voice metadata"
        ) from exc
    path = METADATA / "livekit_metadata.parquet"
    return {row["id"]: row for row in pq.read_table(path).to_pylist()}


def enrich_split_rows(split_rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Attach authoritative metadata and explicit timing provenance.

    Isolated new/additional clips intentionally keep phrase timing unset here;
    the trainer measures their active-energy span after in-memory 16 kHz resampling.
    """
    azure = _read_csv_index(METADATA / "azure_production_manifest.csv", "clip_id")
    livekit = _read_livekit_metadata()
    new_by_hash = {
        row["audio_sha256"]: row
        for row in read_jsonl(METADATA / "new_samples_provisional_not_shortlisted.jsonl")
    }
    personal = {
        row["sha256"]: row
        for row in read_json(METADATA / "personal_session.json")["clips"]
        if row.get("active", True)
    }
    old_personal = {
        row["file_sha256"]: row for row in read_json(V4_PERSONAL_SPLIT)["rows"]
    }
    output: list[dict[str, Any]] = []
    for source in split_rows:
        row = dict(source)
        corpus = row["source_corpus"]
        meta: dict[str, Any] = {}
        timing_source = "active_energy_estimate_after_resample"
        phrase_onset: float | None = None
        phrase_offset: float | None = None
        if corpus == "azure":
            meta = azure.get(row["clip_id"], {})
            row["provider"] = "azure"
            row["voice_id"] = meta.get("voice") or "unknown"
            row["text"] = meta.get("text") or ""
            if row["label"] == 1 and meta.get("wake_word_start_ms"):
                phrase_onset = float(meta["wake_word_start_ms"]) / 1000.0
                phrase_offset = float(meta["wake_word_end_ms"]) / 1000.0
                timing_source = "azure_bookmarks"
        elif corpus == "livekit":
            meta = livekit.get(row["clip_id"], {})
            row["provider"] = str(meta.get("provider") or "livekit")
            row["voice_id"] = str(meta.get("voice_id") or "unknown")
            row["text"] = str(meta.get("text") or "")
            if row["label"] == 1 and meta.get("phrase_offset_s") is not None:
                phrase_onset = float(meta.get("phrase_onset_s") or 0.0)
                phrase_offset = float(meta["phrase_offset_s"])
                timing_source = "livekit_metadata"
        elif corpus == "new_samples":
            meta = new_by_hash.get(row["sha256"], {})
            row["provider"] = str(meta.get("provider") or "new_samples")
            row["voice_id"] = str(meta.get("voice_id") or row["clip_id"])
            row["text"] = str(meta.get("text") or "Hey Tia")
        elif corpus == "personal":
            meta = personal.get(row["sha256"], {})
            prior = old_personal.get(row["sha256"], {})
            row["provider"] = "human"
            row["voice_id"] = str(meta.get("speaker") or "speaker_01")
            row["text"] = str(meta.get("phrase") or prior.get("phrase") or "")
            phrase_onset = float(prior["phrase_onset_s"])
            phrase_offset = float(prior["phrase_offset_s"])
            timing_source = "v4_personal_energy_estimate"
        else:
            stem = Path(row["relative_path"]).stem
            row["provider"] = "additional_real"
            row["voice_id"] = "additional:" + stem.split("_")[0].lower()
            row["text"] = "Hey Tia" if row["label"] else ""
        row["phrase_onset_s"] = phrase_onset
        row["phrase_offset_s"] = phrase_offset
        row["timing_source"] = timing_source
        row["audio_path"] = str(resolve_dataset_path(row["relative_path"]))
        output.append(row)
    return output


def load_audio_16k(row: dict[str, Any]) -> tuple[Any, float, float]:
    """Return mono float32 audio and active-energy onset/end without writing a file."""
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    audio, sample_rate = sf.read(row["audio_path"], dtype="float32", always_2d=True)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError(f"Invalid audio: {row['audio_path']}")
    audio = audio.mean(axis=1)
    if int(sample_rate) != 16_000:
        divisor = math.gcd(int(sample_rate), 16_000)
        audio = resample_poly(audio, 16_000 // divisor, int(sample_rate) // divisor)
        audio = np.asarray(audio, dtype=np.float32)
    frame = 160
    padded = np.pad(audio, (0, (-len(audio)) % frame))
    rms = np.sqrt(np.mean(padded.reshape(-1, frame) ** 2, axis=1))
    active = np.flatnonzero(rms > max(1e-4, float(rms.max()) * 0.03))
    if not len(active):
        raise ValueError(f"No active audio: {row['audio_path']}")
    onset = float(active[0]) * 0.01
    end = min(len(audio) / 16_000.0, float(active[-1] + 1) * 0.01)
    return audio, onset, end


def plan() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows = load_manifest()
    unique, dedup = deduplicate(rows)
    split_rows, split_summary = split_unique_rows(unique)
    summary = {
        "deduplication": dedup,
        "split": split_summary,
        "dataset_manifest_sha256": sha256_file(MANIFEST),
        "package_manifest_sha256": sha256_file(PACKAGE_MANIFEST),
        "v4_checkpoint_sha256": sha256_file(V4_CHECKPOINT),
    }
    return split_rows, summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("plan", help="Print deduplication and deterministic split counts")
    validate = sub.add_parser("validate", help="Validate package paths, sizes, and hashes")
    validate.add_argument("--full-hash", action="store_true")
    validate.add_argument("--hash-sample", type=int, default=0)
    validate.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "plan":
        _, summary = plan()
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    result = validate_integrity(
        full_hash=args.full_hash, hash_sample=args.hash_sample
    )
    if args.output is not None:
        write_json(args.output.resolve(), result)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
