# Hey Tia: On-Device Wake Word Detection

An Android app and training pipeline that detect the wake phrase "Hey Tia" from live microphone audio. Detection runs entirely on the device, with no network requests.

## Features

- Real-time streaming inference on 80 ms audio frames with ONNX Runtime
- Adjustable detection threshold and repeat-trigger suppression
- Event logging, plus in-app review and ZIP export of detected clips
- PyTorch training pipeline using transfer learning, knowledge distillation and audio augmentation

## Results

Measured on a 10,920-clip development set at a threshold of 0.50:

| Metric | Clean audio | Noisy audio |
| --- | --- | --- |
| Recall | 99.4% | 99.3% |
| False activations on similar-sounding phrases | 6.3% | 7.3% |
| False activations on ordinary speech | 0% | 0% |
| AUROC | 0.994 | 0.993 |

On clean audio, this version has 44% fewer missed detections and 15% fewer false activations on similar-sounding phrases than the previous version.

## Tech stack

Python, PyTorch, CUDA, ONNX Runtime, LiveKit WakeWord, NumPy, SciPy, scikit-learn, Java, Android SDK

## Project structure

- `android_app/`: Android app with the trained ONNX model
- `training_pipeline/`: training code, configuration, tests, results and model files

## Build the Android app

Requires Windows, Java 17, Android SDK 36, and Python with `numpy` and `onnxruntime`.

```powershell
cd android_app
Set-ExecutionPolicy -Scope Process Bypass
.\build_app.ps1
.\install_app.ps1
```

## Limitations

- This is an experimental model. The results come from development data, made up mostly of synthetic voices, that was also used to select the model.
- Very similar phrases such as "Hey Kia" and "Hey Pia" can still trigger it.
- The training audio and dataset records are not included, so the model can't be retrained from this repository alone.

## Credits

Built on [LiveKit WakeWord](https://github.com/livekit). See `NOTICE.md` for ownership and third-party information.
