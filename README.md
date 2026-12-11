# ActuatorLab CV

Measure how a soft pneumatic actuator bends or changes shape in a video. The Android app runs OpenCV on the device, overlays the detected shape, plots measurements over time, and exports a CSV. You can try it without a camera, a server, or a sensor log.

**[Download the Android APK](https://github.com/yankeezee/soft_robotics_cv/raw/refs/heads/main/bin/ActuatorLab-CV-debug.apk)** · **[Get the bending test video](https://github.com/yankeezee/soft_robotics_cv/raw/refs/heads/main/examples/bending.mp4)**

## App demo

Watch the app trace a bending actuator, plot its angle over time, and export measurements to CSV.

<p align="center">
  <video src="https://github.com/user-attachments/assets/ec071c25-b58d-4924-a744-f2c7ac4ca723" width="320" controls></video>
</p>

<details>
<summary>Watch the full 44-second demo here without signing in (GIF)</summary>

<p align="center">
  <img src="docs/walkthrough.gif" width="360" alt="Full Android demo showing video import, the changing actuator angle, the curved centerline, and CSV export">
</p>
</details>

<details>
<summary>View screenshots of the app</summary>

<p>
  <img src="docs/home.png" width="30%" alt="Choose a local video or run the built-in synthetic demo">
  <img src="docs/bending.png" width="30%" alt="Blue centerline following a bent actuator at a projected angle of 38.4 degrees">
  <img src="docs/markers.png" width="30%" alt="Four detected markers and a spacing graph with gaps during folding">
</p>
</details>

[Download the walkthrough (MP4, 44 seconds)](https://github.com/yankeezee/soft_robotics_cv/raw/refs/heads/main/docs/walkthrough.mp4)

## Try it on Android

1. Install [ActuatorLab CV 1.2](bin/ActuatorLab-CV-debug.apk). The debug APK supports Android 9 or later on `arm64-v8a` and `x86_64`. It was tested on an Android 12 x86_64 emulator.
2. Tap **Run demo** for an eight-second synthetic example. To see the curved centerline, download **bending.mp4** below and use **Choose video** instead.
3. Select **Angle** and drag across the graph. Around 2.7 seconds, the actuator is bent and the blue line follows its center. Tap the image to hide the overlay, or hold it to see the full frame.
4. Tap **Save CSV** and choose a destination. Each row represents one requested sample. Blank cells indicate unavailable measurements.

On an Android Studio emulator, drag the APK onto the running emulator to install it. Drag an MP4 into the emulator, then select it from **Downloads**. With one device connected, the equivalent commands are

```sh
adb install -r bin/ActuatorLab-CV-debug.apk
adb push examples/bending.mp4 /sdcard/Download/
adb push examples/markers.mp4 /sdcard/Download/
adb shell am start -n org.actuatorlab.vision/.MainActivity
```

## Test recordings

Both clips are silent 720 × 1280 recordings of the bench at 30 fps. The top and bottom margins hide the camera overlay and surrounding room. The original framing of the measurement area is preserved.

| Sample | What to look for | Android result |
| --- | --- | --- |
| [Bending, 6 s](https://github.com/yankeezee/soft_robotics_cv/raw/refs/heads/main/examples/bending.mp4) | The actuator bends and returns to its starting position. Try **Angle** and **Height**. | [25 samples](examples/bending-android.csv), projected angle from 1.1° to 38.7° |
| [Markers, 8.5 s](https://github.com/yankeezee/soft_robotics_cv/raw/refs/heads/main/examples/markers.mp4) | The round sample folds and some markers disappear. Try **Markers**. | [35 samples](examples/markers-android.csv), all four markers detected in 19 |
| [Synthetic demo, 8 s](bin/bench-demo.mp4) | Two repeatable expansion cycles with four dark dots. Also bundled in the APK. | Use **Run demo** to process it offline. |

## Read the overlay and measurements

- **Orange outline** shows the visible silhouette below the fixture. Height and width are the dimensions of its axis-aligned bounding box. Area counts pixels inside the filled contour.
- **Blue centerline** follows the body of an elongated actuator. The algorithm finds a path through the interior, centers it between opposite edges of cross-sections, and smooths it while keeping both endpoints fixed. If smoothing crosses the boundary, the original interior path is used. A compact specimen gets a straight reference segment.
- **Angle** is the signed direction from the fixture to the distal part of the silhouette, measured from downward vertical. Rightward displacement is positive. This is a separate measurement from the local curvature of the blue line.
- **Pink quadrilateral** joins four markers. Spacing is the mean of the top, bottom, left, and right side lengths. The graph has gaps when a reliable match is missing.
- **Mask overlap** is the intersection over union of two silhouettes obtained at different saturation thresholds. **Δ** is the change from the first valid reading, in percent for size and spacing or in degrees for angle.

The app requests about four frames per second, up to 180 samples spread across the clip. Android decodes the nearest frame for each request. The CSV column `requested_s` records the requested time. Playback steps through these samples at a fixed interval. The desktop implementation processes every decoded frame and records its video timestamp.

## Record your own video

Use a fixed camera facing a green background. Keep the light horizontal fixture visible in the upper right, with the pale actuator hanging near the center. Start with the actuator at rest so its initial proportions identify the specimen type. Keep the whole body in the frame and limit shadows and reflections. For marker tracking, place one dark mark in each quadrant of a compact sample.

The detector was tuned for this bench geometry. A moving camera, a different background, occlusions, or out-of-plane motion can invalidate results. Measurements are 2D projections in source pixels, square pixels, and degrees. Physical length, force, and pressure cannot be inferred from these videos alone.

## Run the Python analysis

Use Python 3.11 or later with a virtual environment. From the repository root, install the computer vision dependencies and run both sample clips in geometry-only mode.

```sh
python -m pip install -r requirements-cv.txt
python tools/bench_deformation.py examples - output
```

Choose a **new output directory** on each run. Each clip produces `geometry.csv`, `overlay.mp4`, `review.png`, and `summary.json`. The top-level `summary.json` lists detection counts. The two example videos contain 180 and 255 frames respectively.

For an instrumented experiment, replace `-` with a directory of matching Arduino `.teleplot` logs and supply the original video with audio.

```sh
python tools/bench_deformation.py my_videos my_logs experiment_01
```

The desktop pipeline compares acoustic clicks with relay timestamps. When the clock fit passes its checks, it adds synchronized pressure and flow data, cycle summaries, and a deformation plot. The Android app analyzes video geometry only.

## Build the APK

On Linux or WSL, set `ANDROID_HOME` to an Android SDK containing platform 33 and Build-Tools 35.0.0. The build uses JDK 21, Bash, curl, zip, unzip, and sha256sum.

```sh
bash mobile/build.sh
```

The [build script](mobile/build.sh) downloads OpenCV 4.12.0 from Maven Central, checks its SHA-256 digest, and signs `bin/ActuatorLab-CV-debug.apk` with a local debug key. A locally generated key differs from the one used for the published APK. Android requires matching signatures for an in-place update. Use a separate emulator for locally signed builds if you want to keep the downloaded version installed.

## Check the results

```sh
python -m unittest discover
python tools/test_bench_deformation.py
python tools/test_membrane_regions.py
python mobile/compare.py examples/bending-android.csv output/bending/geometry.csv
python mobile/compare.py examples/markers-android.csv output/markers/geometry.csv
# Requires the OpenCV AAR cached by the build and java/javac on PATH
python mobile/tests/check_centerline.py examples/bending.mp4
```

On the supplied bending clip, the median absolute difference between Android and the nearest desktop frame was 0 px for height and 0.273° for angle across 25 samples. On the marker clip, the median absolute difference in spacing was 0 px across 19 matched samples. This comparison checks agreement between implementations. Physical accuracy requires a calibrated reference.

## Source guide

| Path | Purpose |
| --- | --- |
| [mobile/src](mobile/src) | Android UI, video decoding, OpenCV segmentation, curved centerline, and CSV export |
| [tools/bench_shape.py](tools/bench_shape.py) | Python reference for fixture detection, silhouette, endpoint, centerline, and markers |
| [tools/bench_deformation.py](tools/bench_deformation.py) | Desktop batch analysis and experiment reports |
| [tools/bench_clock.py](tools/bench_clock.py) | Audio and relay clock alignment |
| [tools/bench_individual.py](tools/bench_individual.py) | Partial marker trajectories between complete detections |
| [tools/bench_video.py](tools/bench_video.py) | Report video renderer for the original instrumented experiments, with experiment-specific framing and Windows fonts |
| [main.py](main.py) and [synthetic_target](synthetic_target) | Earlier Kivy prototype for stereo measurements and synthetic 3D replay. Install `requirements.txt` and run `python main.py` to explore it. |

The Android package includes OpenCV 4.12.0 under the [Apache License 2.0](mobile/Apache-2.0.txt).
