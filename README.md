# flutter_tflite_image_classification_engine

> **Offline AI expansion (0.0.6-dev.1, Git branch):** OCR, XLSX/PDF analysis, sales forecasting and local document Q&A are available for testing via the new unified entry point. See [Offline AI data analysis guide](docs/offline_ai_data_analysis.md) for setup, APIs, platform changes and limitations. Existing vision APIs remain unchanged. Not yet published to pub.dev.

<p align="center">
  <img src="https://img.shields.io/badge/Flutter-AI%20Vision-02569B?style=for-the-badge&logo=flutter&logoColor=white" alt="Flutter AI Vision" />
  <img src="https://img.shields.io/badge/TensorFlow%20Lite-Image%20Classification-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow Lite" />
  <img src="https://img.shields.io/badge/Platform-Android%20%7C%20iOS-success?style=for-the-badge" alt="Platform" />
</p>

<p align="center">
  <a href="https://pub.dev/packages/flutter_tflite_image_classification_engine"><img src="https://img.shields.io/pub/v/flutter_tflite_image_classification_engine" alt="pub.dev version"/></a>
  <a href="https://github.com/NafimAhmed/flutter_tflite_image_classification_engine"><img src="https://img.shields.io/github/stars/NafimAhmed/flutter_tflite_image_classification_engine?style=flat" alt="GitHub stars"/></a>
  <img src="https://img.shields.io/badge/Inference-On--device-087F72" alt="On-device inference"/>
  <img src="https://img.shields.io/badge/Industrial%20vision-Experimental-E09A26" alt="Experimental industrial vision"/>
</p>

**Bring custom TensorFlow Lite models to Flutter — without a cloud AI API, a mandatory camera plugin, or a UI framework inside the inference engine.**

The core package supports offline image classification, camera-frame classification, custom labels, configurable image preprocessing and structured prediction results. The experimental GitHub development branch adds optional fixed-camera computer vision utilities, object tracking and line-crossing counting, image quality diagnostics, reference vector matching, and a local Python MobileNetV3 training toolkit.

> **Release note:** The pub.dev package and the development branch are not the same. Published version 0.0.3 contains the classification engine. Industrial utilities, new example screens and Python tooling described here are development-branch features, not a verified pub.dev release.

**Explore:** [Installation](#installation-channels) · [Architecture](#architecture) · [Example app](#example-app-guide) · [Industrial vision](#industrial-vision-guide) · [Training toolkit](#local-python-training-toolkit) · [Limitations](#limitations-and-validation)

---

## At a glance

| Capability | Core release | Development branch |
|---|---|---|
| Offline image classification, custom .tflite models | Yes | Yes |
| Camera-frame and encoded image streams | Yes | Yes |
| Top-K scores, normalization, activation and FPS | Yes | Yes |
| Background-based bounding boxes and cropping | — | Experimental |
| Tracking, directional line crossing and class totals | — | Experimental |
| Brightness, contrast, sharpness diagnostics | — | Experimental |
| Reference embedding vector similarity | — | Experimental; supplied vectors only |
| Python classifier training and gated TFLite export | — | Experimental |
| General learned detection / instance segmentation | — | Not included |

## Architecture

```text
Images / camera frames / gallery files
                |
       Preprocessing (resize, RGB, normalization)
                |
       Custom TensorFlow Lite classifier
                |
       Labels, confidence, Top-K, timing

Optional industrial pipeline (fixed camera):
    Empty reference + current frame
                |
    Foreground components -> boxes -> cropped images
                |
    Classify each crop -> observations
                |
    Centroid / IoU tracking -> directional line crossing
                |
    Per-class counts, unknown count and crossing events
```

No paid AI inference API is required. The local Python trainer may need an initial download of ImageNet weights; inference with local assets does not need a network.

## 📱 Demo Preview

<p align="center">
  <img src="https://media4.giphy.com/media/v1.Y2lkPTc5MGI3NjExMWNzNWFyamZyaXNkZTF2NXJpNjB1ZTluNWFkYTZramd2YWdwaTRnZCZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9Zw/DwQKhsxNPIG0hlTTyE/giphy.gif" width="280" alt="Normal Image Classification Demo" />
  &nbsp;&nbsp;
  <img src="https://media3.giphy.com/media/v1.Y2lkPTc5MGI3NjExdmtxMnE4ZjJhNDVzODA5aTVteDcydzh4NjF6MHdvNmFwZ2d1a2s1aSZlcD12MV9pbnRlcm5hbF9naWZfYnlfaWQmY3Q9Zw/TVSkZeOxsUS5yFjVen/giphy.gif" width="280" alt="Realtime Image Classification Demo" />
</p>

<p align="center">
  <b>Normal Image Classification</b> &nbsp;&nbsp; | &nbsp;&nbsp; <b>Realtime Stream Classification</b>
</p>

---

## ✨ Features

- ✅ TensorFlow Lite image classification
- ✅ Custom `.tflite` model support
- ✅ Custom `labels.txt` support
- ✅ Model loading from asset, file, path, or bytes
- ✅ Label loading from asset, file, path, raw text, or list
- ✅ Image classification from `File`
- ✅ Image classification from image path
- ✅ Image classification from image bytes
- ✅ Single image classification mode
- ✅ Realtime image stream classification mode
- ✅ Realtime frame stream classification mode
- ✅ Auto input tensor shape detection
- ✅ RGB, BGRA8888, YUV420, and grayscale support
- ✅ Configurable top-K predictions
- ✅ Configurable confidence threshold
- ✅ Configurable normalization
- ✅ Output activation support: none, softmax, sigmoid
- ✅ Resize strategy support: stretch, center crop, fit contain, letterbox
- ✅ Optional model validation
- ✅ Optional isolate-based image preprocessing
- ✅ Structured result with predictions, timing, FPS, and JSON support
- ✅ No camera dependency in core package
- ✅ No gallery picker dependency in core package
- ✅ No file picker dependency in core package

---

## 🚀 Supported Modes

| Mode | Description |
|---|---|
| Normal Classification | Classify a single image from file, path, or bytes |
| Image Stream Classification | Classify a stream of image inputs |
| Frame Stream Classification | Classify realtime camera frames from your own camera layer |
| Dynamic Model Mode | Load model from asset, file, path, or bytes |
| Dynamic Label Mode | Load labels from asset, file, path, text, or list |

---

## Installation channels

### Published classification package

```bash
flutter pub add flutter_tflite_image_classification_engine
```

Or add the published version manually:

```yaml
dependencies:
  flutter_tflite_image_classification_engine: ^0.0.5
```

### Experimental industrial vision development branch

To try the new utilities and examples before a published release:

```yaml
dependencies:
  flutter_tflite_image_classification_engine: 0.0.5
```

Then run `flutter pub get`. The Git reference moves as development continues; pin a reviewed commit SHA for reproducible builds.

The existing classification import is unchanged. The optional industrial utilities have a separate entry point:

```dart
import 'package:flutter_tflite_image_classification_engine/flutter_tflite_image_classification_engine.dart';
import 'package:flutter_tflite_image_classification_engine/industrial_vision.dart';
```

The second import requires the development branch. The core dependencies are Flutter, `tflite_flutter`, `image`, and `crypto` (SHA-256 model verification). Camera and image picker integrations belong to the example or consuming app.

---

## 📁 Assets Setup

Add your model and labels file:

```text
assets/
  models/
    model.tflite
    labels.txt
```

Register assets in your `pubspec.yaml`:

```yaml
flutter:
  assets:
    - assets/models/model.tflite
    - assets/models/labels.txt
```

---

## ⚡ Quick Start

### 1. Import package

```dart
import 'dart:io';

import 'package:flutter_tflite_image_classification_engine/flutter_tflite_image_classification_engine.dart';
```

---

### 2. Create engine from assets

```dart
final FlutterTfliteImageClassificationEngine engine =
    await FlutterTfliteImageClassificationEngine.fromAssets(
  modelAssetPath: 'assets/models/model.tflite',
  labelsAssetPath: 'assets/models/labels.txt',
  options: TfliteClassifierOptions.mobileNet(
    topK: 5,
    minConfidence: 0.40,
  ),
);
```

Alternative classic API:

```dart
final FlutterTfliteImageClassificationEngine engine =
    await FlutterTfliteImageClassificationEngine.create(
  model: TfliteModel.asset('assets/models/model.tflite'),
  labels: TfliteLabels.asset('assets/models/labels.txt'),
  options: const TfliteClassifierOptions(
    topK: 5,
    minConfidence: 0.40,
  ),
);
```

---

### 3. Classify image

```dart
final ClassificationResult result = await engine.classifyFile(
  File('/storage/emulated/0/Pictures/image.jpg'),
);

print('Best Label: ${result.bestLabel}');
print('Confidence: ${result.bestConfidencePercent}');

engine.close();
```

---

## 🧠 Normal Image Classification

Use `classifyFile()`, `classifyPath()`, `classifyBytes()`, or `classifyImage()` for single image classification.

```dart
Future<void> runNormalClassification(File imageFile) async {
  final engine = await FlutterTfliteImageClassificationEngine.fromAssets(
    modelAssetPath: 'assets/models/model.tflite',
    labelsAssetPath: 'assets/models/labels.txt',
    options: const TfliteClassifierOptions(
      mode: ClassificationMode.normal,
      topK: 3,
      minConfidence: 0.40,
      threads: 4,
      normalizationType: NormalizationType.zeroToOne,
      outputActivation: OutputActivation.none,
      resizeStrategy: ResizeStrategy.stretch,
      channelOrder: ChannelOrder.rgb,
      interpolation: ResizeInterpolation.linear,
      unknownLabel: 'Unknown',
      runPreprocessInIsolate: true,
    ),
  );

  final ClassificationResult result = await engine.classifyFile(imageFile);

  if (result.isSuccess && !result.isUnknown) {
    print('Best: ${result.bestLabel}');
    print('Confidence: ${result.bestConfidencePercent}');

    for (final TflitePrediction prediction in result.predictions) {
      print('${prediction.label}: ${prediction.confidencePercent}');
    }
  } else {
    print(result.error ?? result.message ?? 'Classification failed');
  }

  engine.close();
}
```

---

## 🖼️ Classify from Different Image Sources

```dart
await engine.classifyFile(File('/storage/emulated/0/image.jpg'));

await engine.classifyPath('/storage/emulated/0/image.jpg');

await engine.classifyBytes(imageBytes);

await engine.classifyImage(ImageInput.file(imageFile));
```

---

## ⚡ Realtime Image Stream Classification

This package does not open the camera directly. You can use any camera package or any custom stream and pass image/frame input to this engine.

```dart
Future<void> runRealtimeImageStream(
  Stream<ImageInput> imageStream,
) async {
  final engine = await FlutterTfliteImageClassificationEngine.fromAssets(
    modelAssetPath: 'assets/models/model.tflite',
    labelsAssetPath: 'assets/models/labels.txt',
    options: const TfliteClassifierOptions(
      mode: ClassificationMode.realtimeStream,
      topK: 3,
      minConfidence: 0.40,
      realtimeOptions: RealtimeClassifierOptions(
        frameIntervalMs: 300,
        skipBusyFrames: true,
        emitSkippedFrames: false,
        maxStreamErrors: 5,
      ),
    ),
  );

  engine.classifyImageStream(imageStream).listen((ClassificationResult result) {
    if (result.isSkipped) return;

    if (result.isSuccess && !result.isUnknown) {
      print('${result.bestLabel}: ${result.bestConfidencePercent}');
      print('FPS: ${result.fps}');
      print('Inference: ${result.inferenceTimeMs} ms');
    } else {
      print(result.error ?? result.message ?? 'Unknown result');
    }
  });
}
```

---

## 🎥 Realtime Camera Frame Classification

For camera stream integration, convert your camera frame into `FrameInput`, then pass it to `classifyFrameStream()`.

```dart
Stream<ClassificationResult> runFrameStream(
  FlutterTfliteImageClassificationEngine engine,
  Stream<FrameInput> frameStream,
) {
  return engine.classifyFrameStream(frameStream);
}
```

Example frame input:

```dart
final FrameInput frame = FrameInput.rgb(
  bytes: rgbBytes,
  width: width,
  height: height,
  rotation: 90,
);
```

YUV420 input:

```dart
final FrameInput frame = FrameInput.yuv420(
  width: width,
  height: height,
  rotation: 90,
  planes: <FramePlane>[
    FramePlane(
      bytes: yPlaneBytes,
      bytesPerRow: yBytesPerRow,
      bytesPerPixel: 1,
    ),
    FramePlane(
      bytes: uPlaneBytes,
      bytesPerRow: uBytesPerRow,
      bytesPerPixel: uBytesPerPixel,
    ),
    FramePlane(
      bytes: vPlaneBytes,
      bytesPerRow: vBytesPerRow,
      bytesPerPixel: vBytesPerPixel,
    ),
  ],
);
```

---

## 🔧 Dynamic Model Sources

You can load your `.tflite` model in multiple ways:

```dart
TfliteModel.asset('assets/models/model.tflite');

TfliteModel.file(File('/storage/emulated/0/model.tflite'));

TfliteModel.path('/storage/emulated/0/model.tflite');

TfliteModel.bytes(modelBytes);
```

---

## 🏷️ Dynamic Label Sources

```dart
TfliteLabels.asset('assets/models/labels.txt');

TfliteLabels.file(File('/storage/emulated/0/labels.txt'));

TfliteLabels.path('/storage/emulated/0/labels.txt');

TfliteLabels.text('cat\ndog\nbird');

TfliteLabels.list(<String>['cat', 'dog', 'bird']);
```

---

## ⚙️ Configuration Options

```dart
const TfliteClassifierOptions(
  mode: ClassificationMode.normal,
  topK: 3,
  minConfidence: 0.40,
  threads: 4,
  normalizationType: NormalizationType.zeroToOne,
  outputActivation: OutputActivation.none,
  resizeStrategy: ResizeStrategy.stretch,
  channelOrder: ChannelOrder.rgb,
  interpolation: ResizeInterpolation.linear,
  inputLayout: InputTensorLayout.nhwc,
  unknownLabel: 'Unknown',
  runPreprocessInIsolate: true,
  modelValidationMode: ModelValidationMode.warning,
  errorHandlingMode: ErrorHandlingMode.returnResult,
  realtimeOptions: RealtimeClassifierOptions(
    frameIntervalMs: 300,
    skipBusyFrames: true,
    emitSkippedFrames: false,
    maxStreamErrors: 5,
  ),
);
```

---

## 🎯 Preset Options

Use presets for common model types.

```dart
TfliteClassifierOptions.mobileNet(
  topK: 5,
  minConfidence: 0.40,
);
```

```dart
TfliteClassifierOptions.efficientNetLite(
  topK: 5,
  minConfidence: 0.40,
);
```

```dart
TfliteClassifierOptions.custom(
  topK: 3,
  minConfidence: 0.50,
  normalizationType: NormalizationType.minusOneToOne,
);
```

---

## 🔢 Normalization Types

| Type | Formula |
|---|---|
| `NormalizationType.zeroToOne` | `value = pixel / 255.0` |
| `NormalizationType.minusOneToOne` | `value = (pixel - 127.5) / 127.5` |
| `NormalizationType.none` | `value = raw pixel value 0..255` |

---

## 📈 Output Activation

| Activation | Best For |
|---|---|
| `OutputActivation.none` | Model already returns probabilities |
| `OutputActivation.softmax` | Single-label classifier with logits |
| `OutputActivation.sigmoid` | Multi-label classifier with independent scores |

Example:

```dart
const TfliteClassifierOptions(
  outputActivation: OutputActivation.softmax,
);
```

---

## 🧩 Resize Strategy

| Strategy | Description |
|---|---|
| `ResizeStrategy.stretch` | Resize directly to model input size |
| `ResizeStrategy.centerCrop` | Crop center area while preserving aspect ratio |
| `ResizeStrategy.fitContain` | Fit image inside input size |
| `ResizeStrategy.letterbox` | Preserve aspect ratio and add padding |

Example:

```dart
const TfliteClassifierOptions(
  resizeStrategy: ResizeStrategy.centerCrop,
);
```

---

## 📊 Classification Result

The engine returns a structured `ClassificationResult`.

```dart
final ClassificationResult result = await engine.classifyPath(imagePath);

print(result.isSuccess);
print(result.isUnknown);
print(result.isSkipped);
print(result.bestLabel);
print(result.bestConfidence);
print(result.bestConfidencePercent);
print(result.predictions);
print(result.rawScores);
print(result.inferenceTimeMs);
print(result.preprocessTimeMs);
print(result.totalTimeMs);
print(result.fps);
print(result.processedFrameCount);
print(result.skippedFrameCount);
print(result.toJson());
```

---

## 🏆 Prediction Data

Each prediction contains index, label, and confidence.

```dart
for (final TflitePrediction prediction in result.predictions) {
  print('${prediction.index}');
  print('${prediction.label}');
  print('${prediction.confidence}');
  print('${prediction.confidencePercent}');
}
```

---

## 🔍 Useful Result Helpers

```dart
result.bestLabel;

result.bestConfidence;

result.bestConfidencePercent;

result.top(3);

result.predictionByLabel('cat');

result.labelConfidenceMap;

result.toJson();
```

---

## 📌 Full Usage Example

```dart
import 'dart:io';

import 'package:flutter_tflite_image_classification_engine/flutter_tflite_image_classification_engine.dart';

class ClassificationService {
  FlutterTfliteImageClassificationEngine? _engine;

  Future<void> load() async {
    _engine = await FlutterTfliteImageClassificationEngine.fromAssets(
      modelAssetPath: 'assets/models/model.tflite',
      labelsAssetPath: 'assets/models/labels.txt',
      options: TfliteClassifierOptions.mobileNet(
        topK: 3,
        minConfidence: 0.40,
      ),
    );
  }

  Future<ClassificationResult> classify(File imageFile) async {
    final engine = _engine;

    if (engine == null) {
      throw StateError('Classification engine is not loaded');
    }

    return engine.classifyFile(imageFile);
  }

  void dispose() {
    _engine?.close();
  }
}
```

---

## 🛡️ Performance Tips

For realtime image classification, follow these rules:

- Load the model once and reuse the same engine
- Do not process every camera frame
- Use frame throttling
- Use `skipBusyFrames: true`
- Use low or medium camera resolution
- Do not call classification inside `build()`
- Stop image stream before disposing camera controller
- Close the engine when the screen is disposed
- Use isolate-based preprocessing for large images

Recommended realtime options:

```dart
const RealtimeClassifierOptions(
  frameIntervalMs: 300,
  skipBusyFrames: true,
  emitSkippedFrames: false,
  maxStreamErrors: 5,
);
```

---

## Example app guide

The development branch includes **AI Vision Lab**, a Material 3 example dashboard with model status, selectable preprocessing, and six practical tools.

| Screen | What to try |
|---|---|
| Image classification | Capture a photo or choose an image; inspect Top-K labels, confidence and latency |
| Realtime classification | Start/stop camera-frame classification; inspect frame-level predictions |
| Industrial vision | Capture a fixed empty background, configure a counting line, detect and classify foreground crops, count crossings |
| Image quality | Capture/select an image and inspect brightness, contrast and Laplacian variance |
| Embedding similarity | Register supplied vectors, query cosine similarity, reject ambiguous matches and remove references |
| Model benchmark | Warm up the classifier and measure mean, p50, p95, minimum and maximum encoded-image latency |

### Run the demo

```bash
git clone https://github.com/NafimAhmed/flutter_tflite_image_classification_engine.git
cd flutter_tflite_image_classification_engine
git checkout feature/industrial-vision-toolkit
cd example
flutter pub get
flutter run
```

The included model is a five-class **fruit demo** (watermelon, lemon, mango, pineapple, banana). It is not a trained factory-product detector. Grant camera/gallery permissions when prompted. Use the model configuration controls to match your classifier's required normalization and output activation.

### Use your own trained classifier

1. Train or obtain a compatible single-image TFLite classification model.
2. Replace `example/assets/models/model.tflite` and `example/assets/models/labels.txt`.
3. Keep labels in exactly the output-tensor class order; plain one-label-per-line files and numbered labels are accepted by the demo.
4. Run the example. Select normalization and output activation that match training.
5. For the Python toolkit export below, choose **Raw RGB (0–255)** and **No output activation**.
6. Test ordinary classification first. Then calibrate Industrial vision with the same model.

### Industrial vision walkthrough

1. Mount the camera securely above a belt. Keep lighting, focus, orientation and camera position fixed.
2. Open **Industrial vision** and choose **Open camera**.
3. When the belt is empty, tap **Set empty reference**.
4. Choose movement axis, direction, counting-line position, foreground difference and class confidence. Recapture the reference after changing the foreground threshold.
5. Tap **Start new count**. Move separated objects across the yellow line; inspect their boxes, labels, last crossing event and per-class totals.
6. Tap **Stop** to finish. Starting a new session resets counts. Reopening the camera invalidates calibration.
7. Without a camera, use **Load frame** with a sequence of equally sized, identically oriented gallery frames. Load an empty reference first, start counting and load successive frames in chronological order.

The industrial preview displays the processed image itself so the overlay uses the same image coordinates. Frames are throttled and downscaled to at most 480 pixels on the longest side to limit work; this trades resolution for responsiveness and is not a throughput guarantee. Low-confidence observations vote for UNKNOWN; the track's accumulated confidence votes determine the crossing label. A true product count must be compared against independently measured ground truth.

### Embedding similarity walkthrough

Open the screen, select **Load synthetic example**, and press **Find matching reference**. You can also enter your own comma-separated vectors and register labels. This particular screen compares existing embeddings; it does not extract vectors from images, train a model or persist references after exit. The separate library API supports image embedding inference with a compatible feature model and local JSON snapshots.

### Image quality walkthrough

Take or select a photo. Compare brightness, contrast and sharpness metrics against known-good examples under the same capture conditions. The app intentionally does not assign arbitrary pass/fail thresholds.

---

## 🧱 Platform Support

| Platform | Status |
|---|---|
| Android | ✅ Supported |
| iOS | ✅ Supported |
| Web | ❌ Not supported |
| Windows | ❌ Not supported |
| macOS | ❌ Not supported |
| Linux | ❌ Not supported |

---

## Bounding boxes: classification versus detection

This package is for **image classification**.

Image classification models return:

```text
label + confidence
```

They do not return object position or bounding boxes.

The classification engine alone cannot return true object positions. The development branch can draw fixed-reference foreground bounding boxes using its optional industrial pipeline. A general learned detector is not included.

For moving object rectangles, use an object detection model such as:

- SSD MobileNet
- YOLO
- EfficientDet

---

## ✅ Best For

- Fruit classification
- Product category classification
- Plant classification
- Food classification
- Document image classification
- Realtime category classification
- Custom TFLite classifier integration
- Lightweight AI feature integration in Flutter apps
- Offline AI classification features

---

## What is intentionally outside the core package

The published classification engine does not include:

- Camera UI
- Gallery picker
- File picker
- Object detection bounding box parser
- Model training
- Dataset annotation tools

This keeps the classification core lightweight, clean, and flexible. The development branch provides optional foreground detection and a local Python classifier training script, not a general learned detector or annotation suite.

---

## Development roadmap

| Area | Status |
|---|---|
| Core classification and realtime frame API | Existing |
| Optional foreground detection, counting and quality metrics | Development implementation |
| Industrial and diagnostics example screens | Development implementation |
| Local Python two-phase classifier training | Development implementation |
| Real-device validation, Android/iOS compatibility and CI | Required before release |
| Opt-in 8-bit tensor quantization discovery and score margin | Development implementation |
| Metadata parsing and hardware acceleration | Planned |
| SSD-style postprocessed output decoder, NMS, ROI and global track association | Development implementation |
| End-to-end SSD / EfficientDet runtime, Kalman tracking and segmentation | Planned |
| Image embedding model adapter, reference registration and JSON snapshot storage | Development implementation; supply a compatible feature model |
| Complete image-based registration UI and large-scale vector database | Planned |
| Web and desktop runtime support | Planned |

---

## ❓ Troubleshooting

### Model file not found

Make sure your model path is correct:

```dart
TfliteModel.asset('assets/models/model.tflite');
```

And make sure the asset is registered:

```yaml
flutter:
  assets:
    - assets/models/model.tflite
```

---

### Labels file not found

Make sure your labels path is correct:

```dart
TfliteLabels.asset('assets/models/labels.txt');
```

And make sure the labels file is registered:

```yaml
flutter:
  assets:
    - assets/models/labels.txt
```

---

### Labels and output size mismatch

Make sure your `labels.txt` order and count match the model output.

For strict validation:

```dart
const TfliteClassifierOptions(
  modelValidationMode: ModelValidationMode.strict,
);
```

---

### Wrong prediction result

Try changing normalization type:

```dart
normalizationType: NormalizationType.zeroToOne,
```

or:

```dart
normalizationType: NormalizationType.minusOneToOne,
```

If your model returns logits, try:

```dart
outputActivation: OutputActivation.softmax,
```

Also make sure your labels order matches your model output order.

---

### App is slow in realtime mode

Use these settings:

```dart
const TfliteClassifierOptions(
  runPreprocessInIsolate: true,
  realtimeOptions: RealtimeClassifierOptions(
    frameIntervalMs: 300,
    skipBusyFrames: true,
  ),
);
```

Also use low or medium camera resolution in your app.

---

## 🤝 Contributing

Contributions are welcome.

You can help by adding:

- More example apps
- Better camera frame examples
- Ready-made UI widgets
- iOS optimization examples
- Documentation improvements
- More model preset examples

---

## 📄 License

See the `LICENSE` file for details.

---

## 👨‍💻 Author

Created by **Nafim Ahmed.( https://github.com/NafimAhmed )**



Flutter developer focused on AI vision, automation, ERP integrations, and realtime mobile applications.


## Industrial vision guide

The optional `industrial_vision.dart` entry point adds reference-background
foreground proposals, cropping, centroid/IoU tracking, directional line crossing,
per-class counting and confidence thresholds, weighted temporal voting, image
quality diagnostics, and an in-memory cosine-similarity reference index.
The existing classification API is unchanged. No YOLO or paid API is required.

```dart
import 'package:image/image.dart' as img;
import 'package:flutter_tflite_image_classification_engine/flutter_tflite_image_classification_engine.dart';
import 'package:flutter_tflite_image_classification_engine/industrial_vision.dart';

// Initialize engine with your own trained model before starting the camera.
final detector = ReferenceBeltDetector(emptyBeltImage, minArea: 100);
final counter = LineCrossingCounter(line: 320, minConfidence: 0.90);

Future<void> processFrame(img.Image uprightFrame) async {
  final objects = await classifyBeltFrame(uprightFrame, detector, (crop) async {
    final result = await engine.classifyBytes(crop);
    if (!result.isSuccess) {
      throw StateError(result.error ?? 'Classification failed');
    }
    return (
      label: result.isUnknown ? 'UNKNOWN' : result.bestLabel ?? 'UNKNOWN',
      confidence: result.bestConfidence ?? 0.0,
    );
  });
  for (final event in counter.update(objects)) {
    print('${event.trackId}: ${event.label}');
  }
  print(counter.counts);
}
```

Call frames sequentially in chronological order. The empty reference frame and
live frames must have the same dimensions and orientation. Set the line and
distance thresholds in frame pixels; calibrate for belt speed, frame rate,
exposure and lighting. Do not count a foreground proposal as a valid product
without verifying it. Touching objects may merge, shadows can cause false
proposals, and missed tracks can cause incorrect counts. The optional
`VisionDetector` callback contract can accept observations from an external
object detector; no SSD/EfficientDet tensor decoder or segmentation model is
included yet. An embedding index accepts externally generated embeddings;
it is not itself an embedding inference engine or persistent database; use the optional embedding and storage modules.
Use `ImageQualityMetrics.measure` for brightness, contrast and Laplacian
variance; quality thresholds must be calibrated against real capture conditions.

### Local Python training toolkit

Use Python 3.11 in a compatible environment:
```bash
python -m pip install tensorflow numpy pillow scikit-learn
python tool/train_classifier.py --manifest dataset/manifest.csv --output runs/run01
```

Example manifest (image paths relative to the manifest):
```csv
path,label,group
item_a/a001.jpg,item_a,session_01
item_a/a002.jpg,item_a,session_02
item_b/b001.jpg,item_b,session_01
item_b/b002.jpg,item_b,session_02
```
The example shows the format only; collect many independent capture sessions
for each class, with enough sessions for train, validation and test. Use the
same group for related images (including adjacent video frames). The script
removes exact file duplicates and unreadable images, rejects conflicting
duplicate labels, searches group-disjoint splits targeting 70:30 development/test
and takes 20% of the development set for validation. Exact ratios may differ
because groups are kept intact. It trains MobileNetV3Small at 0.001 then
fine-tunes at 0.00001, reducing LR on validation-loss plateaus, stopping early,
and selecting the lowest-validation-loss checkpoint. A new output directory
contains labels, checkpoints, split manifest, filtration log, histories and
evaluation report. The TFLite export is gated by 95% validation/test accuracy,
per-class precision/recall and macro F1, a maximum 3-point training/validation
gap, and a second TFLite test. These are prototype targets, not guarantees of
generalization or production counting accuracy. Near duplicates, semantic
label errors, and unsafe augmentations still need human review. Do not tune
using the independent test set; collect a new holdout if it has been used
for development. For the exported float32 or float16-weight model (float32 input/output), use
`NormalizationType.none` and `OutputActivation.none` (0–255 RGB input,
embedded preprocessing and softmax).

Hardware delegates, automatic metadata parsing, native instance segmentation,
additional platform backends and real-device validation remain future work. The optional embedding module now provides model-backed feature extraction and durable JSON snapshots. No new native runtime dependency is introduced
by these utilities.

## Additional industrial API examples

### Image quality diagnostics

```dart
import 'package:image/image.dart' as img;
import 'package:flutter_tflite_image_classification_engine/industrial_vision.dart';

final decoded = img.decodeImage(imageBytes);
if (decoded != null) {
  final metrics = ImageQualityMetrics.measure(img.bakeOrientation(decoded));
  print('Brightness: ${metrics.brightness}');
  print('Contrast: ${metrics.contrast}');
  print('Sharpness: ${metrics.sharpness}');
}
```

### Similarity search with reference embeddings

```dart
final index = EmbeddingIndex();
index.add('Item A', [1.0, 0.0, 0.0]);
index.add('Item B', [0.0, 1.0, 0.0]);

final match = index.match(
  [0.95, 0.10, 0.0],
  minSimilarity: 0.8,
  minMargin: 0.05,
);

if (match != null) {
  print('${match.label}: ${match.similarity}');
}
```

The numeric vectors above are synthetic examples, not features extracted from real products. Use the same embedding model, dimension and preprocessing for reference and query vectors. Calibrate the similarity and margin thresholds on known and unknown samples.

### Key industrial configuration

| Parameter | Purpose |
|---|---|
| ReferenceBeltDetector.threshold | Minimum per-pixel channel difference (1–255) |
| ReferenceBeltDetector.minArea | Minimum connected foreground component area in pixels |
| ReferenceBeltDetector.padding | Extra pixels around a proposed box |
| LineCrossingCounter.line | Line position in processed-frame pixels |
| LineCrossingCounter.axis | X for horizontal movement; Y for vertical movement |
| LineCrossingCounter.direction | Positive, negative, or both |
| LineCrossingCounter.deadBand | Hysteresis region around the counting line |
| LineCrossingCounter.maxDistance | Association distance in processed-frame pixels |
| LineCrossingCounter.maxMissed | Frames tolerated before removing a track |
| LineCrossingCounter.minHits | Minimum observed hits for a count |
| LineCrossingCounter.minConfidence / classThresholds | Classification acceptance thresholds |
| LineCrossingCounter.counts / total | Snapshot of class totals and total crossings |
| LineCrossingCounter.reset() | Clear tracks, IDs and session counts |

## Android build troubleshooting

The development example currently uses Gradle 8.14.3, AGP 8.13.2 and Kotlin 2.3.20. Use a compatible JDK and installed Android SDK. The example contains compatibility workarounds for the older `tflite_flutter` Android library: matching Kotlin and Java bytecode targets, raising library compileSdk to at least 36, and disabling Kotlin incremental compilation to avoid Windows cross-drive cache errors. These are example-specific changes, not a promise that every consuming application builds unchanged.

On Windows, run commands from the **example** directory rather than the package root:

```powershell
flutter doctor -v
flutter doctor --android-licenses
cd android
.\gradlew.bat --stop
cd ..
flutter clean
flutter pub get
flutter run
```

If `JAVA_HOME` is invalid, inspect `flutter doctor -v` and point it to the actual installed JDK directory (not its bin folder). Do not copy a machine-specific absolute path into shared source files. Check that API 36 is installed if Gradle requests it. If a dependency fails, retain the full error log; a deprecation warning alone is not a build failure.

## Limitations and validation

- The bundled fruit classifier does not recognize arbitrary industrial products. Train and test on the intended classes.
- Background subtraction assumes a fixed camera and stable empty reference. Shadows, moving backgrounds, touching items and low contrast can merge or generate false detections.
- Line crossing and duplicate prevention work per tracked identity; occlusion, lost identities, skipped frames and multiple overlapping products can produce incorrect counts.
- Confidence is a model score, not a guarantee of correctness. UNKNOWN detection is threshold-based unless you supply a separate calibrated recognition pipeline.
- The reference index is in memory during use; `EmbeddingSnapshot` can persist it to a local file. `TfliteImageEmbedder` requires a separately supplied compatible feature model. This is not a large-scale vector database.
- Hardware acceleration, learned detection/segmentation, automatic metadata parsing and additional runtime backends are not included in this development implementation.
- Classification accuracy is not conveyor counting accuracy. Use held-out capture sessions for training evaluation and independent physical runs for count precision, recall, throughput and error rates.
- No new real-device benchmark, successful full APK build, or production accuracy claim is made for these example changes.

## Developer checks

From the package root:

```bash
flutter pub get
flutter analyze
flutter test
cd example
flutter pub get
flutter analyze
flutter test
flutter run
```

Regression tests cover reference foreground proposals, crops, crossing events, direction, confidence, embedding matching and image quality metrics. Device-specific camera formats, lifecycle behavior, classifier compatibility and industrial throughput still require integration tests.


## Advanced development APIs

These additions are opt-in. The existing classifier API and its default manual quantization behavior are unchanged. All paths below refer to the development branch; validate on your model and device before production use.

### Automatic tensor quantization and ambiguity rejection

```dart
const options = TfliteClassifierOptions(
  normalizationType: NormalizationType.none,
  autoQuantization: true,
  minConfidence: 0.80,
  minScoreMargin: 0.12,
);
```

For INT8/UINT8 models, `autoQuantization` requests the per-tensor scale and zero point from the native TensorFlow Lite tensor API. Explicit values override discovered values. If parameters are missing or invalid, loading fails rather than silently guessing. Native quantization access may be platform-dependent with the current TFLite dependency; supply manual parameters from the export report when needed. This does not infer preprocessing or normalization from model metadata. The margin rule compares the two largest scores even when topK is one; calibrate thresholds for the specific probability-producing model. It is not an OOD detector.

### Postprocessed SSD outputs, NMS and region of interest

```dart
import 'package:flutter_tflite_image_classification_engine/vision_detection.dart';

final detections = decodeSsdDetections(
  boxes: [[0.1, 0.2, 0.5, 0.6]],
  classes: [0],
  scores: [0.94],
  count: 1,
  frameWidth: 640,
  frameHeight: 480,
  labels: ['Product A'],
);
final kept = nonMaximumSuppression(detections, iouThreshold: 0.5);
```

The decoder expects already-postprocessed normalized boxes in [ymin, xmin, ymax, xmax] order, class IDs and probability scores. It does not run a detection model or decode raw anchors; the caller must obtain tensors and undo model resize/padding transforms. NMS supports class-aware or class-agnostic matching. Wrap an existing `VisionDetector` with `regionOfInterest(detector, roi)` to run on a crop and restore full-frame coordinates.

### Global track association and reporting

```dart
import 'package:flutter_tflite_image_classification_engine/industrial_vision.dart';
import 'package:flutter_tflite_image_classification_engine/vision_reporting.dart';

final session = MultiLineCountingSession({
  'entry': LineCrossingCounter(
    line: 100,
    associationStrategy: AssociationStrategy.optimal,
  ),
  'exit': LineCrossingCounter(
    line: 300,
    associationStrategy: AssociationStrategy.optimal,
  ),
});
// For each frame, supply the detected/classified observations in order.
final events = session.update(observations);
for (final event in events) {
  print(event.toJson());
}
// Call session.finish() when the session is over.
final json = session.encodeJson();
final csv = session.toCsv();
final rate = session.crossingsPerMinute('entry');
```

Optimal association uses the Hungarian algorithm with gated centroid/IoU and velocity-based costs. It is opt-in; greedy matching remains the default. It does not implement full SORT, Kalman filtering, ReID or ByteTrack. Each line owns its own track identities: line totals measure crossings, not unique products across lines. Use returned events for ERP callbacks or application-controlled persistence. The session keeps history in memory; export or rotate sessions for long production runs.

### Model-backed image embeddings and local reference snapshots

```dart
import 'dart:io';
import 'package:flutter_tflite_image_classification_engine/vision_embedding.dart';
import 'package:flutter_tflite_image_classification_engine/vision_storage.dart';
import 'package:flutter_tflite_image_classification_engine/industrial_vision.dart';

final embedder = await TfliteImageEmbedder.create(
  model: TfliteModel.asset('assets/models/feature_model.tflite'),
  modelId: 'feature-model-v1-rgb-0to1',
  options: const TfliteClassifierOptions(
    normalizationType: NormalizationType.zeroToOne,
  ),
);
final index = EmbeddingIndex();
// imageBytes must be an encoded photo of the reference item.
await embedder.register(index, 'Product A', imageBytes);
await EmbeddingSnapshot.save(File(snapshotPath), index,
  modelId: embedder.modelId);
final restored = await EmbeddingSnapshot.load(File(snapshotPath),
  modelId: embedder.modelId);
final match = await embedder.recognize(restored, queryImageBytes);
embedder.close();
```

Provide a separate compatible feature extraction model with a single [1, N] or [N] vector output. Use its required preprocessing; the existing fruit classifier is not an embedding model. Reference snapshots use an explicit model/preprocessing ID to reject incompatible data. New-product recognition depends on feature quality, independent references and calibrated thresholds. It is not retraining or a guarantee that unseen objects are recognized.

### Verified model artifacts

```dart
import 'dart:io';
import 'package:flutter_tflite_image_classification_engine/vision_storage.dart';

final store = VerifiedModelStore(Directory(appPrivateModelDirectory));
final modelFile = await store.download(
  Uri.parse(modelHttpsUrl),
  expectedSha256: trustedModelSha256,
);
// Validate compatibility before switching the active model.
final model = TfliteModel.file(modelFile);
// To roll back, open a previously validated digest:
final previousFile = await store.openVerified(previousSha256);
```

The store accepts HTTPS only, disables redirects, enforces byte limits, checks the TFLite file identifier and verifies SHA-256. It keeps immutable digest-addressed artifacts. The application must obtain the expected hash from a trusted manifest, keep track of its active version and explicitly validate/switch/roll back models. A hash alone does not authenticate an untrusted manifest.

### Benchmark and warm-up

```dart
import 'package:flutter_tflite_image_classification_engine/vision_benchmark.dart';

final benchmark = await benchmarkClassifier(
  engine, imageBytes, warmupIterations: 3, iterations: 20,
);
print(benchmark.toJson());
```

Stop live inference before benchmarking. The result reports actual sequential encoded-image latency, including preprocessing, and estimated sequential images per second. It is not camera FPS or a claim of hardware acceleration. The example dashboard exposes this as Model benchmark.

### Enhanced training command

```bash
python -m pip install tensorflow numpy pillow scikit-learn matplotlib
python tool/train_classifier.py --manifest dataset/manifest.csv --output runs/run02 --class-balance --export int8 --plots
```

Optional flags:

| Flag | Purpose |
|---|---|
| `--min-sharpness 40` | Example threshold for resized grayscale Laplacian variance; calibrate before enabling |
| `--class-balance` | Train-only inverse-frequency class weights |
| `--export float32\|float16\|int8` | Candidate TFLite export type; defaults to float32 |
| `--representative-count 200` | Maximum train-only calibration samples for INT8 |
| `--plots` | Save PNG training/validation accuracy, loss and confusion matrix; requires matplotlib |

The run writes a dataset fingerprint and configuration report, split manifest, checkpoints and evaluation JSON. INT8 input/output quantization is recorded in the report and used for the TFLite evaluation. The same accuracy gates still apply; conversion may fail for unsupported operators, and quantized export is not guaranteed to pass. Select Raw RGB (0–255) with no activation for these trained models; enable auto quantization or supply the report's manual parameters for INT8. No near-duplicate clustering, hyperparameter search, cross-validation or full resume pipeline is included yet.

### Automated checks

The development branch includes a GitHub Actions workflow for package and example analysis, Flutter tests and Python syntax compilation. It does not train TensorFlow models or run an Android/iOS device benchmark. Review the Actions result and perform real-device testing before merging or publishing.
