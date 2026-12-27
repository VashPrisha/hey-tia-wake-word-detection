# Portable PowerShell commands

The historical run used the same trainer arguments shown below. Paths are made
portable by deriving them from the extracted handoff. Do not run preflight,
smoke, or training until the omitted private audio and augmentation/public-data
caches described in the root README have been restored.

## Select paths

```powershell
$handoff = (Resolve-Path -LiteralPath '.').Path
$project = Join-Path $handoff 'source\package_root\project'
$environment = Join-Path $handoff '.venv_train_v6'
Set-Location -LiteralPath $project
```

## Environment creation

The historical install commands were:

```powershell
conda create --prefix $environment python=3.12 pip -y
$py = (Resolve-Path -LiteralPath (Join-Path $environment 'python.exe')).Path

& $py -m pip install --upgrade pip
& $py -m pip install torch==2.11.0 torchaudio==2.11.0 --index-url https://download.pytorch.org/whl/cu126
& $py -m pip install 'livekit-wakeword[train]==2.1.2' 'livekit-wakeword-bench==0.1.1' scipy scikit-learn pytest
& $py -m pip check
```

For a closer reconstruction of all direct versions captured after training:

```powershell
& $py -m pip install -r (Join-Path $handoff 'environment\requirements-direct.txt')
& $py -m pip check
```

The forensic `pip-freeze.txt` includes all transitives and may contain a Conda
build-origin URL; it is evidence, not the recommended portable install input.

## GPU/environment check

```powershell
& $py -X utf8 -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0)); assert torch.cuda.is_available()"
```

## Full package/dataset validation

This requires the complete original package, including every audio file listed
by `source\package_root\PACKAGE_MANIFEST.json`.

```powershell
& $py -X utf8 -u '.\recall_head_v6_data.py' validate --full-hash --output '.\derived\recall_head_v6\integrity_full.json'
```

## Source-level tests (no training)

The two historical V6 test files were run before training. The handoff audit also
adds the parity-helper test:

```powershell
& $py -m pytest -q '.\tests\test_recall_head_v6_data.py' '.\tests\test_recall_head_v6.py' '.\tests\test_manual_voice_tools.py'
```

When testing directly from this handoff, the tests live at the handoff root:

```powershell
$env:PYTHONPATH = $project
Set-Location -LiteralPath $handoff
& $py -m pytest -q '.\tests\test_recall_head_v6_data.py' '.\tests\test_recall_head_v6.py' '.\tests\test_manual_voice_tools.py'
Set-Location -LiteralPath $project
```

## Zero-update preflight

```powershell
& $py -X utf8 -u '.\train_recall_head_v6.py' --preflight --integrity-report '.\derived\recall_head_v6\integrity_full.json'
```

## 25-step smoke test

`--steps 5000` preserves the intended full-run learning-rate schedule while only
25 optimizer steps are executed.

```powershell
& $py -X utf8 -u '.\train_recall_head_v6.py' --smoke-steps 25 --steps 5000 --eval-every 250 --integrity-report '.\derived\recall_head_v6\integrity_full.json'
```

## Full 5,000-step training

```powershell
& $py -X utf8 -u '.\train_recall_head_v6.py' --steps 5000 --eval-every 250 --integrity-report '.\derived\recall_head_v6\integrity_full.json'
```

## Evaluation and ONNX export

There was no separate historical evaluation/export command. The full command
above evaluates clean and deterministic-noisy development at steps 250, 500,
..., 5000; writes history/selection files; exports the best eligible EMA
checkpoint; then runs audio-based LiveKit runtime parity. Calling private
functions as a substitute would not reproduce the historical protocol.

## Non-training ONNX structural/runtime-load check

```powershell
$model = Join-Path $handoff 'artifacts\hey_tia_recall_head_v6.onnx'
& $py -X utf8 -c "import onnx,onnxruntime as ort,sys; m=onnx.load(sys.argv[1]); onnx.checker.check_model(m); ort.InferenceSession(sys.argv[1], providers=['CPUExecutionProvider']); print('ONNX checker and runtime load passed')" $model
```

The original audio-based parity result is preserved in
`run_record\final\completion.json`.
