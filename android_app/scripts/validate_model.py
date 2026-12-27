from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


FRAME_SAMPLES = 1280
WARMUP_FRAMES = 25


def fixed_shape(name: str, shape: list[int | str | None]) -> tuple[int, ...]:
    if not shape or any(not isinstance(value, int) or value <= 0 for value in shape):
        raise ValueError(f"{name} has a dynamic or invalid shape: {shape}")
    return tuple(int(value) for value in shape)


def validate(model_path: Path) -> dict[str, object]:
    options = ort.SessionOptions()
    options.add_session_config_entry("mlas.disable_kleidiai", "1")
    session = ort.InferenceSession(
        str(model_path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    inputs = {item.name: item for item in session.get_inputs()}
    outputs = {item.name: item for item in session.get_outputs()}
    if "chunk" not in inputs:
        raise ValueError("Model is missing input 'chunk'")
    if inputs["chunk"].type != "tensor(float)" or inputs["chunk"].shape != [1, 1280]:
        raise ValueError(
            f"Expected chunk tensor(float) [1,1280], got "
            f"{inputs['chunk'].type} {inputs['chunk'].shape}"
        )
    if "score" not in outputs:
        raise ValueError("Model is missing output 'score'")

    state_names = [name for name in inputs if name != "chunk"]
    if not state_names:
        raise ValueError("Streaming model has no persistent state inputs")
    feed: dict[str, np.ndarray] = {
        "chunk": np.zeros((1, FRAME_SAMPLES), dtype=np.float32)
    }
    state_contract: list[dict[str, object]] = []
    for name in state_names:
        item = inputs[name]
        shape = fixed_shape(name, item.shape)
        if item.type == "tensor(float)":
            dtype = np.float32
        elif item.type == "tensor(int64)":
            dtype = np.int64
        else:
            raise ValueError(f"Unsupported state type: {name} {item.type}")
        output_name = f"{name}_out"
        if output_name not in outputs:
            raise ValueError(f"Missing streaming state output: {output_name}")
        feed[name] = np.zeros(shape, dtype=dtype)
        state_contract.append({"name": name, "type": item.type, "shape": list(shape)})

    output_names = [item.name for item in session.get_outputs()]
    score = float("nan")
    for _ in range(WARMUP_FRAMES + 1):
        values = session.run(output_names, feed)
        result = dict(zip(output_names, values, strict=True))
        score = float(np.asarray(result["score"]).reshape(-1)[0])
        if not np.isfinite(score):
            raise ValueError("Model produced a non-finite silence score")
        for name in state_names:
            feed[name] = result[f"{name}_out"]

    digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
    return {
        "status": "valid",
        "model_bytes": model_path.stat().st_size,
        "model_sha256": digest,
        "sample_rate_hz": 16000,
        "frame_samples": FRAME_SAMPLES,
        "frame_milliseconds": 80,
        "warmup_frames": WARMUP_FRAMES,
        "state_inputs": state_contract,
        "silence_score_after_warmup": score,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    path = args.model.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    print(json.dumps(validate(path), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
