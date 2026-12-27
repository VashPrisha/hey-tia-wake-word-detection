# Hey Tia Recall V6 Android evaluation app

This is the standalone Android source for the Recall Head V6 evaluation app. It contains only the
V6 application, model and detection cue. It does not contain the earlier V3 or V4 model assets.

## Identity and runtime contract

- Application ID: `org.airawat.heytia.recallv6`
- App label: `Hey Tia Recall V6`
- Minimum Android API: 26; compile/target API: 36
- Input: mono PCM16 microphone audio at 16 kHz
- Streaming frame: 1,280 samples / 80 ms
- Warm-up: 25 silent frames
- Default threshold: 0.50
- Detection debounce: 2 seconds
- Model state resets after each emitted detection

The app preserves the Recall V4 evaluation workflow: adjustable threshold, private event log,
detection cue, 2.56-second rolling pre-detection WAV capture, in-app clip review/delete, and ZIP
export through Android's system file picker. It makes no network request at runtime.

## Pinned model

The embedded model is `app/src/main/assets/hey_tia.onnx` with SHA-256:

`08715777c0f0325b7df9c4b8337e35411b9e8f74ad124f8f295288cb42231cbf`

`build_app.ps1` refuses to build if the model or cue checksum differs from the reviewed artifact.
`validate_model.ps1` checks the streaming ONNX input/output/state contract and a finite warm-up
score before Gradle runs.

## Requirements

- Windows PowerShell
- Android Studio Java 17 runtime or another Java 17 installation
- Android SDK Platform 36 and Build Tools
- Python with `numpy` and `onnxruntime` for the pre-build model validator
- Internet access for Gradle/Maven dependency download on the first build

## Build and install

From this directory:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\build_app.ps1
.\install_app.ps1
```

The default build is ARM64 and writes `app/build/outputs/apk/debug/app-debug.apk`. The build is a
debug-signed evaluation artifact. Production distribution requires the team's release signing,
release policy, privacy review, and independent live/long-form evaluation.

## Important evaluation limitation

The 0.50 threshold and development metrics are not production certification. The checkpoint was
selected on development data. Keep independent speakers/devices and long ordinary-audio tests blind
until the final model, threshold and runtime policy are frozen.
