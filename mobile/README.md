# AgroLens for Android

From this directory, use Flutter 3.50.4, Java 21 and an Android SDK with API 36. Gradle downloads required components on the initial build. Subsequent inspection is offline.

```sh
flutter pub get
flutter analyze --no-fatal-infos
flutter test
flutter run -d <android-device-id>
flutter build apk --release --target-platform android-arm64
```

For emulator builds use `--target-platform android-x64`. The Android application ID is `ge.agrolens.inspection`. Release-mode local APKs use the debug signing key for demonstrations. Do not submit them to a store. The repository has no provisioned production signing keys. The web target cannot run the native LiteRT interpreter.

## Pixel 10 verification

The release build for Android arm64 and x64 ran on a Google Pixel 10 with Android 17. The guided sample requested more views after the first image and returned “Intact shell” at five views. Switching to Georgian and back preserved the inspection interface. See the [screenshot walkthrough](../docs/walkthrough.mp4).

The [device log](../docs/pixel-benchmark.json) records a median of **69.149 ms** and a nearest-rank 95th percentile of **98.630 ms**. The benchmark used three bundled images, each with two warm-ups followed by ten timed runs. It includes reading a local file, decoding, preprocessing, inference and calibration. It excludes startup, camera use, quality checks and rendering.

All three top labels matched the [Python reference](test/fixtures/inspection.json). The largest absolute difference in a calibrated class score was 0.002561. These three examples check deployment consistency only. Broader device testing and independent field evaluation remain open.

## Running an inspection

The application validates the Float32 model digest, tensor types, shapes and canonical label order. An unavailable model disables inspection. The older five-class mock is archived outside the active navigation. The English and Georgian interfaces use the same policy. Only summaries are persisted on explicit save, with a local limit of 100. The picker and operating system can retain temporary photos.

Try **Start inspection → Try a guided sample**. The images belong to test nut 105 in Güneş V2. Each tap adds a new view using the bundled model. The three single-angle tiles use separate source samples. Sample runs cannot be saved as personal inspections.

Use **Settings → Measure speed** to time 30 sample analyses on the current device. For an automated offline benchmark build add `--dart-define=AGROLENS_BENCHMARK=true` to a Flutter build command. The QA build logs one `AGROLENS_QA` record with calibrated sample vectors and elapsed local file-to-score times for 30 runs after two warm-ups per sample. It does not upload photos. Compare against `test/fixtures/inspection.json`. Benchmark mode is off by default.
