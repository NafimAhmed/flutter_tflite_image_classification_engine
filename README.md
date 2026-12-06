

# flutter_tflite_image_classification_engine

<p align="center">
  <img src="https://img.shields.io/badge/Flutter-AI%20Vision-02569B?style=for-the-badge&logo=flutter&logoColor=white" alt="Flutter AI Vision" />
  <img src="https://img.shields.io/badge/TensorFlow%20Lite-Image%20Classification-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white" alt="TensorFlow Lite" />
  <img src="https://img.shields.io/badge/Platform-Android%20%7C%20iOS-success?style=for-the-badge" alt="Platform" />
</p>

A lightweight, flexible, and UI-free Flutter engine for running **TensorFlow Lite image classification** with custom `.tflite` models and custom label files.

`flutter_tflite_image_classification_engine` helps Flutter developers add on-device image classification to their apps without forcing any camera, gallery, picker, or UI dependency into the core package.

<p align="center">
  <strong>Classify from File, Path, Bytes, Image Stream, or Camera Frame Stream.</strong>
</p>

---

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

## 📦 Installation

Add this package to your `pubspec.yaml`:

```yaml
dependencies:
  flutter_tflite_image_classification_engine: ^0.0.3
```

Then run:

```bash
flutter pub get
```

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

## 🧪 Example App

Run the example project:

```bash
cd example
flutter clean
flutter pub get
flutter run
```

The example app can show:

- Normal image classification
- Realtime stream classification
- Camera preview integration
- Classification result overlay
- Top prediction display
- Inference timing and FPS display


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

## ⚠️ Important Note About Bounding Boxes

This package is for **image classification**.

Image classification models return:

```text
label + confidence
```

They do not return object position or bounding boxes.

So this package cannot draw a real moving rectangle around objects like object detection models.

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

## 🚫 Not Included

This package does not include:

- Camera UI
- Gallery picker
- File picker
- Object detection bounding box parser
- Model training
- Dataset annotation tools

This keeps the package lightweight, clean, and flexible.

---

## 🗺️ Roadmap

- [x] Normal image classification
- [x] Realtime stream classification
- [x] Dynamic model source
- [x] Dynamic label source
- [x] Dynamic image source
- [x] Structured classification result
- [x] Isolate-based preprocessing
- [x] Easy asset/path shortcut constructors
- [x] Output activation options
- [x] Resize strategy options
- [ ] More polished example apps
- [ ] Camera helper example
- [ ] Ready-made result widgets
- [ ] Metadata-based model loading
- [ ] More iOS optimization examples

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


## Experimental industrial vision toolkit (GitHub development branch)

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
it is not itself an embedding inference engine or persistent database.
Use `ImageQualityMetrics.measure` for brightness, contrast and Laplacian
variance; quality thresholds must be calibrated against real capture conditions.

### Local Python training toolkit

Use Python 3.11 in a compatible environment:
```bash
python -m pip install tensorflow numpy pillow scikit-learn
python tools/train_classifier.py --manifest dataset/manifest.csv --output runs/run01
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
for development. For the exported float32 model, use
`NormalizationType.none` and `OutputActivation.none` (0–255 RGB input,
embedded preprocessing and softmax).

Hardware delegates, automatic metadata parsing, native instance segmentation,
persistent embedding storage, additional platform backends and real-device
validation remain future work. No new native runtime dependency is introduced
by these utilities.
