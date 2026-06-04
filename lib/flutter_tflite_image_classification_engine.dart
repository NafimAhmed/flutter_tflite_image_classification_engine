



library flutter_tflite_image_classification_engine;

import 'dart:async';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

/// A UI-free, picker-free TensorFlow Lite image classification engine.
///
/// This package only receives model, labels, image/frame input and returns
/// structured classification results. Camera, gallery, file picker, or UI
/// should be handled by the user app or example app.
class FlutterTfliteImageClassificationEngine {
  FlutterTfliteImageClassificationEngine._({
    required Interpreter interpreter,
    required List<String> labels,
    required TfliteClassifierOptions options,
    required ModelInputInfo inputInfo,
    required ModelOutputInfo outputInfo,
  })  : _interpreter = interpreter,
        _labels = labels,
        _options = options,
        _inputInfo = inputInfo,
        _outputInfo = outputInfo;

  final Interpreter _interpreter;
  final List<String> _labels;
  final TfliteClassifierOptions _options;
  final ModelInputInfo _inputInfo;
  final ModelOutputInfo _outputInfo;

  bool _closed = false;

  List<String> get labels => List.unmodifiable(_labels);

  TfliteClassifierOptions get options => _options;

  ModelInputInfo get inputInfo => _inputInfo;

  ModelOutputInfo get outputInfo => _outputInfo;

  /// Creates and loads the classifier engine.
  static Future<FlutterTfliteImageClassificationEngine> create({
    required TfliteModel model,
    required TfliteLabels labels,
    TfliteClassifierOptions options = const TfliteClassifierOptions(),
  }) async {
    final interpreterOptions = InterpreterOptions()..threads = options.threads;

    final interpreter = await _loadInterpreter(
      model,
      interpreterOptions,
    );

    interpreter.allocateTensors();

    final loadedLabels = await labels.load();

    final inputTensor = interpreter.getInputTensor(0);
    final outputTensor = interpreter.getOutputTensor(0);

    final inputInfo = ModelInputInfo.fromTensor(
      shape: inputTensor.shape,
      type: inputTensor.type.toString(),
      layout: options.inputLayout,
      overrideWidth: options.inputWidth,
      overrideHeight: options.inputHeight,
      overrideChannels: options.inputChannels,
    );

    final outputSize = outputTensor.shape.fold<int>(
      1,
          (previousValue, element) => previousValue * element,
    );

    final outputInfo = ModelOutputInfo(
      shape: List<int>.from(outputTensor.shape),
      type: outputTensor.type.toString(),
      outputSize: outputSize,
      labelsCount: loadedLabels.length,
    );

    return FlutterTfliteImageClassificationEngine._(
      interpreter: interpreter,
      labels: loadedLabels,
      options: options,
      inputInfo: inputInfo,
      outputInfo: outputInfo,
    );
  }

  static Future<Interpreter> _loadInterpreter(
      TfliteModel model,
      InterpreterOptions options,
      ) async {
    switch (model.sourceType) {
      case TfliteModelSourceType.asset:
        return Interpreter.fromAsset(
          model.assetPath!,
          options: options,
        );
      case TfliteModelSourceType.file:
        return Interpreter.fromFile(
          model.file!,
          options: options,
        );
      case TfliteModelSourceType.path:
        return Interpreter.fromFile(
          File(model.path!),
          options: options,
        );
      case TfliteModelSourceType.bytes:
        return Interpreter.fromBuffer(
          model.bytes!,
          options: options,
        );
    }
  }

  /// Normal single-image classification mode.
  Future<ClassificationResult> classifyImage(ImageInput input) async {
    _ensureOpen();

    final totalWatch = Stopwatch()..start();
    final preprocessWatch = Stopwatch()..start();

    try {
      final imageBytes = await input.readBytes();

      final modelInput = await _preprocessEncodedImage(
        imageBytes: imageBytes,
      );

      preprocessWatch.stop();

      final result = _runInterpreter(
        modelInput: modelInput,
        preprocessTimeMs: preprocessWatch.elapsedMilliseconds,
        totalWatch: totalWatch,
      );

      return result;
    } catch (e, s) {
      debugPrint('TFLITE CLASSIFY IMAGE ERROR => $e');
      debugPrint('STACKTRACE => $s');

      totalWatch.stop();

      return ClassificationResult.failure(
        error: e.toString(),
        totalTimeMs: totalWatch.elapsedMilliseconds,
        inputInfo: _inputInfo,
        outputInfo: _outputInfo,
      );
    }
  }

  /// Single frame classification. Useful when user has their own camera stream.
  Future<ClassificationResult> classifyFrame(FrameInput frame) async {
    _ensureOpen();

    final totalWatch = Stopwatch()..start();
    final preprocessWatch = Stopwatch()..start();

    try {
      final modelInput = await _preprocessFrameInput(frame: frame);

      preprocessWatch.stop();

      final result = _runInterpreter(
        modelInput: modelInput,
        preprocessTimeMs: preprocessWatch.elapsedMilliseconds,
        totalWatch: totalWatch,
      );

      return result;
    } catch (e, s) {
      debugPrint('TFLITE CLASSIFY FRAME ERROR => $e');
      debugPrint('STACKTRACE => $s');

      totalWatch.stop();

      return ClassificationResult.failure(
        error: e.toString(),
        totalTimeMs: totalWatch.elapsedMilliseconds,
        inputInfo: _inputInfo,
        outputInfo: _outputInfo,
      );
    }
  }

  /// Realtime stream classification mode.
  ///
  /// The package does not open camera. The user provides a stream of [FrameInput].
  /// Busy frames and fast frames can be skipped using [RealtimeClassifierOptions].
  Stream<ClassificationResult> classifyFrameStream(
      Stream<FrameInput> frameStream,
      ) {
    _ensureOpen();

    final controller = StreamController<ClassificationResult>();
    final realtimeOptions = _options.realtimeOptions;

    bool isProcessing = false;
    int streamErrorCount = 0;
    DateTime lastRunTime = DateTime.fromMillisecondsSinceEpoch(0);

    late StreamSubscription<FrameInput> subscription;

    subscription = frameStream.listen(
          (frame) async {
        if (controller.isClosed) return;

        final now = DateTime.now();
        final diff = now.difference(lastRunTime).inMilliseconds;

        if (diff < realtimeOptions.frameIntervalMs) {
          if (realtimeOptions.emitSkippedFrames && !controller.isClosed) {
            controller.add(
              ClassificationResult.skipped(
                message: 'Frame skipped by frameIntervalMs',
                inputInfo: _inputInfo,
                outputInfo: _outputInfo,
              ),
            );
          }
          return;
        }

        if (isProcessing && realtimeOptions.skipBusyFrames) {
          if (realtimeOptions.emitSkippedFrames && !controller.isClosed) {
            controller.add(
              ClassificationResult.skipped(
                message: 'Frame skipped because previous frame is processing',
                inputInfo: _inputInfo,
                outputInfo: _outputInfo,
              ),
            );
          }
          return;
        }

        isProcessing = true;
        lastRunTime = now;

        try {
          final result = await classifyFrame(frame);
          streamErrorCount = result.isSuccess ? 0 : streamErrorCount + 1;

          if (!controller.isClosed) {
            controller.add(result);
          }

          if (streamErrorCount >= realtimeOptions.maxStreamErrors) {
            await controller.close();
            await subscription.cancel();
          }
        } catch (e) {
          streamErrorCount++;

          if (!controller.isClosed) {
            controller.add(
              ClassificationResult.failure(
                error: e.toString(),
                totalTimeMs: 0,
                inputInfo: _inputInfo,
                outputInfo: _outputInfo,
              ),
            );
          }

          if (streamErrorCount >= realtimeOptions.maxStreamErrors) {
            await controller.close();
            await subscription.cancel();
          }
        } finally {
          isProcessing = false;
        }
      },
      onError: (Object error, StackTrace stackTrace) {
        if (!controller.isClosed) {
          controller.addError(error, stackTrace);
        }
      },
      onDone: () async {
        if (!controller.isClosed) {
          await controller.close();
        }
      },
      cancelOnError: false,
    );

    controller.onCancel = () async {
      await subscription.cancel();
    };

    return controller.stream;
  }

  Future<Object> _preprocessEncodedImage({
    required Uint8List imageBytes,
  }) async {
    final params = _PreprocessParams(
      sourceType: _PreprocessSourceType.encodedImage,
      imageBytes: imageBytes,
      frameBytes: null,
      frameBytesPerRow: null,
      framePlanes: const [],
      frameWidth: 0,
      frameHeight: 0,
      frameFormat: FrameFormat.rgb,
      frameRotation: 0,
      inputWidth: _inputInfo.width,
      inputHeight: _inputInfo.height,
      inputChannels: _inputInfo.channels,
      inputTensorTypeName: _inputInfo.type,
      inputLayout: _options.inputLayout,
      normalizationType: _options.normalizationType,
      channelOrder: _options.channelOrder,
      interpolation: _options.interpolation,
      imageMean: _options.imageMean,
      imageStd: _options.imageStd,
    ).toMap();

    if (_options.runPreprocessInIsolate) {
      return compute(_preprocessForModel, params);
    }

    return _preprocessForModel(params);
  }

  Future<Object> _preprocessFrameInput({
    required FrameInput frame,
  }) async {
    final params = _PreprocessParams(
      sourceType: _PreprocessSourceType.frame,
      imageBytes: null,
      frameBytes: frame.bytes,
      frameBytesPerRow: frame.bytesPerRow,
      framePlanes: frame.planes,
      frameWidth: frame.width,
      frameHeight: frame.height,
      frameFormat: frame.format,
      frameRotation: frame.rotation,
      inputWidth: _inputInfo.width,
      inputHeight: _inputInfo.height,
      inputChannels: _inputInfo.channels,
      inputTensorTypeName: _inputInfo.type,
      inputLayout: _options.inputLayout,
      normalizationType: _options.normalizationType,
      channelOrder: _options.channelOrder,
      interpolation: _options.interpolation,
      imageMean: _options.imageMean,
      imageStd: _options.imageStd,
    ).toMap();

    if (_options.runPreprocessInIsolate) {
      return compute(_preprocessForModel, params);
    }

    return _preprocessForModel(params);
  }

  ClassificationResult _runInterpreter({
    required Object modelInput,
    required int preprocessTimeMs,
    required Stopwatch totalWatch,
  }) {
    final outputTensor = _interpreter.getOutputTensor(0);
    final outputShape = outputTensor.shape;
    final outputTypeName = outputTensor.type.toString().toLowerCase();
    final outputSize = outputShape.fold<int>(
      1,
          (previousValue, element) => previousValue * element,
    );

    final Object output;

    if (outputTypeName.contains('uint8') ||
        outputTypeName.contains('int8') ||
        outputTypeName.contains('int32') ||
        outputTypeName.contains('int64')) {
      output = List<int>.filled(outputSize, 0).reshape(outputShape);
    } else {
      output = List<double>.filled(outputSize, 0.0).reshape(outputShape);
    }

    final inferenceWatch = Stopwatch()..start();
    _interpreter.run(modelInput, output);
    inferenceWatch.stop();

    var rawScores = _flattenOutputScores(output);

    if (_options.useSoftmax) {
      rawScores = _softmax(rawScores);
    }

    final predictions = _buildPredictions(rawScores);
    final bestPrediction = predictions.isEmpty ? null : predictions.first;

    final isUnknown = bestPrediction == null ||
        bestPrediction.confidence < _options.minConfidence;

    totalWatch.stop();

    if (isUnknown) {
      return ClassificationResult.success(
        isUnknown: true,
        message: _options.unknownLabel,
        bestPrediction: bestPrediction,
        predictions: predictions,
        rawScores: rawScores,
        rawOutput: {
          'shape': outputShape,
          'type': outputTensor.type.toString(),
        },
        inferenceTimeMs: inferenceWatch.elapsedMilliseconds,
        preprocessTimeMs: preprocessTimeMs,
        totalTimeMs: totalWatch.elapsedMilliseconds,
        inputInfo: _inputInfo,
        outputInfo: _outputInfo,
      );
    }

    return ClassificationResult.success(
      isUnknown: false,
      message: 'Classification completed',
      bestPrediction: bestPrediction,
      predictions: predictions,
      rawScores: rawScores,
      rawOutput: {
        'shape': outputShape,
        'type': outputTensor.type.toString(),
      },
      inferenceTimeMs: inferenceWatch.elapsedMilliseconds,
      preprocessTimeMs: preprocessTimeMs,
      totalTimeMs: totalWatch.elapsedMilliseconds,
      inputInfo: _inputInfo,
      outputInfo: _outputInfo,
    );
  }

  List<TflitePrediction> _buildPredictions(List<double> scores) {
    final predictions = <TflitePrediction>[];

    for (int i = 0; i < scores.length; i++) {
      final label = i < _labels.length ? _labels[i] : 'Class $i';

      predictions.add(
        TflitePrediction(
          index: i,
          label: label,
          confidence: scores[i],
        ),
      );
    }

    predictions.sort((a, b) => b.confidence.compareTo(a.confidence));

    return predictions.take(_options.topK).toList();
  }

  List<double> _flattenOutputScores(Object output) {
    final scores = <double>[];

    void visit(Object? value) {
      if (value is List) {
        for (final item in value) {
          visit(item);
        }
      } else if (value is num) {
        scores.add(value.toDouble());
      }
    }

    visit(output);
    return scores;
  }

  List<double> _softmax(List<double> values) {
    if (values.isEmpty) return values;

    final maxValue = values.reduce(math.max);
    final exps = values.map((e) => math.exp(e - maxValue)).toList();
    final sum = exps.fold<double>(0.0, (a, b) => a + b);

    if (sum == 0) return values;

    return exps.map((e) => e / sum).toList();
  }

  void close() {
    if (_closed) return;
    _interpreter.close();
    _closed = true;
  }

  void _ensureOpen() {
    if (_closed) {
      throw StateError('Classifier engine is already closed');
    }
  }
}

class TfliteModel {
  const TfliteModel._({
    required this.sourceType,
    this.assetPath,
    this.file,
    this.path,
    this.bytes,
  });

  factory TfliteModel.asset(String assetPath) {
    return TfliteModel._(
      sourceType: TfliteModelSourceType.asset,
      assetPath: assetPath,
    );
  }

  factory TfliteModel.file(File file) {
    return TfliteModel._(
      sourceType: TfliteModelSourceType.file,
      file: file,
    );
  }

  factory TfliteModel.path(String path) {
    return TfliteModel._(
      sourceType: TfliteModelSourceType.path,
      path: path,
    );
  }

  factory TfliteModel.bytes(Uint8List bytes) {
    return TfliteModel._(
      sourceType: TfliteModelSourceType.bytes,
      bytes: bytes,
    );
  }

  final TfliteModelSourceType sourceType;
  final String? assetPath;
  final File? file;
  final String? path;
  final Uint8List? bytes;
}

enum TfliteModelSourceType {
  asset,
  file,
  path,
  bytes,
}

class TfliteLabels {
  const TfliteLabels._({
    required this.sourceType,
    this.assetPath,
    this.file,
    this.path,
    this.text,
    this.values,
  });

  factory TfliteLabels.asset(String assetPath) {
    return TfliteLabels._(
      sourceType: TfliteLabelsSourceType.asset,
      assetPath: assetPath,
    );
  }

  factory TfliteLabels.file(File file) {
    return TfliteLabels._(
      sourceType: TfliteLabelsSourceType.file,
      file: file,
    );
  }

  factory TfliteLabels.path(String path) {
    return TfliteLabels._(
      sourceType: TfliteLabelsSourceType.path,
      path: path,
    );
  }

  factory TfliteLabels.text(String text) {
    return TfliteLabels._(
      sourceType: TfliteLabelsSourceType.text,
      text: text,
    );
  }

  factory TfliteLabels.list(List<String> labels) {
    return TfliteLabels._(
      sourceType: TfliteLabelsSourceType.list,
      values: labels,
    );
  }

  final TfliteLabelsSourceType sourceType;
  final String? assetPath;
  final File? file;
  final String? path;
  final String? text;
  final List<String>? values;

  Future<List<String>> load() async {
    final String raw;

    switch (sourceType) {
      case TfliteLabelsSourceType.asset:
        raw = await rootBundle.loadString(assetPath!);
        return _parseLabels(raw);
      case TfliteLabelsSourceType.file:
        raw = await file!.readAsString();
        return _parseLabels(raw);
      case TfliteLabelsSourceType.path:
        raw = await File(path!).readAsString();
        return _parseLabels(raw);
      case TfliteLabelsSourceType.text:
        raw = text ?? '';
        return _parseLabels(raw);
      case TfliteLabelsSourceType.list:
        return values!
            .map((e) => e.trim())
            .where((e) => e.isNotEmpty)
            .toList();
    }
  }

  List<String> _parseLabels(String raw) {
    return raw
        .split('\n')
        .map((e) => e.trim())
        .where((e) => e.isNotEmpty)
        .toList();
  }
}

enum TfliteLabelsSourceType {
  asset,
  file,
  path,
  text,
  list,
}

abstract class ImageInput {
  const ImageInput();

  factory ImageInput.file(File file) = FileImageInput;

  factory ImageInput.path(String path) = PathImageInput;

  factory ImageInput.bytes(Uint8List bytes) = BytesImageInput;

  Future<Uint8List> readBytes();
}

class FileImageInput extends ImageInput {
  const FileImageInput(this.file);

  final File file;

  @override
  Future<Uint8List> readBytes() {
    return file.readAsBytes();
  }
}

class PathImageInput extends ImageInput {
  const PathImageInput(this.path);

  final String path;

  @override
  Future<Uint8List> readBytes() {
    return File(path).readAsBytes();
  }
}

class BytesImageInput extends ImageInput {
  const BytesImageInput(this.bytes);

  final Uint8List bytes;

  @override
  Future<Uint8List> readBytes() async {
    return bytes;
  }
}

class FrameInput {
  const FrameInput._({
    required this.width,
    required this.height,
    required this.rotation,
    required this.format,
    required this.planes,
    required this.bytes,
    required this.bytesPerRow,
  });

  factory FrameInput.yuv420({
    required int width,
    required int height,
    required int rotation,
    required List<FramePlane> planes,
  }) {
    return FrameInput._(
      width: width,
      height: height,
      rotation: rotation,
      format: FrameFormat.yuv420,
      planes: planes,
      bytes: null,
      bytesPerRow: null,
    );
  }

  factory FrameInput.rgb({
    required Uint8List bytes,
    required int width,
    required int height,
    int rotation = 0,
    int? bytesPerRow,
  }) {
    return FrameInput._(
      width: width,
      height: height,
      rotation: rotation,
      format: FrameFormat.rgb,
      planes: const [],
      bytes: bytes,
      bytesPerRow: bytesPerRow,
    );
  }

  factory FrameInput.bgra8888({
    required Uint8List bytes,
    required int width,
    required int height,
    int rotation = 0,
    int? bytesPerRow,
  }) {
    return FrameInput._(
      width: width,
      height: height,
      rotation: rotation,
      format: FrameFormat.bgra8888,
      planes: const [],
      bytes: bytes,
      bytesPerRow: bytesPerRow,
    );
  }

  final int width;
  final int height;
  final int rotation;
  final FrameFormat format;
  final List<FramePlane> planes;
  final Uint8List? bytes;
  final int? bytesPerRow;
}

class FramePlane {
  const FramePlane({
    required this.bytes,
    required this.bytesPerRow,
    required this.bytesPerPixel,
  });

  final Uint8List bytes;
  final int bytesPerRow;
  final int bytesPerPixel;

  Map<String, Object> toMap() {
    return {
      'bytes': bytes,
      'bytesPerRow': bytesPerRow,
      'bytesPerPixel': bytesPerPixel,
    };
  }
}

enum FrameFormat {
  yuv420,
  rgb,
  bgra8888,
}

class TfliteClassifierOptions {
  const TfliteClassifierOptions({
    this.mode = ClassificationMode.normal,
    this.topK = 3,
    this.minConfidence = 0.0,
    this.threads = 4,
    this.normalizationType = NormalizationType.zeroToOne,
    this.channelOrder = ChannelOrder.rgb,
    this.interpolation = ResizeInterpolation.linear,
    this.inputLayout = InputTensorLayout.nhwc,
    this.inputWidth,
    this.inputHeight,
    this.inputChannels,
    this.imageMean = const [0.0, 0.0, 0.0],
    this.imageStd = const [1.0, 1.0, 1.0],
    this.useSoftmax = false,
    this.unknownLabel = 'Unknown',
    this.runPreprocessInIsolate = true,
    this.realtimeOptions = const RealtimeClassifierOptions(),
  });

  /// Optional semantic mode flag. The actual public APIs are classifyImage()
  /// and classifyFrameStream().
  final ClassificationMode mode;

  final int topK;
  final double minConfidence;
  final int threads;
  final NormalizationType normalizationType;
  final ChannelOrder channelOrder;
  final ResizeInterpolation interpolation;
  final InputTensorLayout inputLayout;

  /// Override model input size if needed. Null means auto-detect from tensor.
  final int? inputWidth;
  final int? inputHeight;
  final int? inputChannels;

  /// Extra per-channel normalization after normalizationType.
  /// Formula: value = (value - mean[channel]) / std[channel]
  final List<double> imageMean;
  final List<double> imageStd;

  /// Use this when model output is logits instead of probabilities.
  final bool useSoftmax;

  final String unknownLabel;
  final bool runPreprocessInIsolate;
  final RealtimeClassifierOptions realtimeOptions;
}

class RealtimeClassifierOptions {
  const RealtimeClassifierOptions({
    this.frameIntervalMs = 300,
    this.skipBusyFrames = true,
    this.emitSkippedFrames = false,
    this.maxStreamErrors = 5,
  });

  final int frameIntervalMs;
  final bool skipBusyFrames;
  final bool emitSkippedFrames;
  final int maxStreamErrors;
}

enum ClassificationMode {
  normal,
  realtimeStream,
}

enum NormalizationType {
  /// value = pixel / 255.0
  zeroToOne,

  /// value = (pixel - 127.5) / 127.5
  minusOneToOne,

  /// value = raw pixel 0..255
  none,
}

enum ChannelOrder {
  rgb,
  bgr,
}

enum ResizeInterpolation {
  nearest,
  linear,
  cubic,
}

enum InputTensorLayout {
  /// [1, height, width, channels]
  nhwc,

  /// [1, channels, height, width]
  nchw,
}

class ClassificationResult {
  const ClassificationResult({
    required this.isSuccess,
    required this.isUnknown,
    required this.isSkipped,
    required this.message,
    required this.error,
    required this.bestPrediction,
    required this.predictions,
    required this.rawScores,
    required this.rawOutput,
    required this.inferenceTimeMs,
    required this.preprocessTimeMs,
    required this.totalTimeMs,
    required this.inputInfo,
    required this.outputInfo,
  });

  final bool isSuccess;
  final bool isUnknown;
  final bool isSkipped;
  final String? message;
  final String? error;

  final TflitePrediction? bestPrediction;
  final List<TflitePrediction> predictions;

  final List<double> rawScores;
  final Map<String, dynamic> rawOutput;

  final int inferenceTimeMs;
  final int preprocessTimeMs;
  final int totalTimeMs;

  final ModelInputInfo inputInfo;
  final ModelOutputInfo outputInfo;

  String? get bestLabel => bestPrediction?.label;

  double? get bestConfidence => bestPrediction?.confidence;

  String? get bestConfidencePercent {
    final value = bestConfidence;
    if (value == null) return null;
    return '${(value * 100).toStringAsFixed(2)}%';
  }

  bool get hasPredictions => predictions.isNotEmpty;

  List<TflitePrediction> top(int count) {
    return predictions.take(count).toList();
  }

  TflitePrediction? predictionByLabel(String label) {
    for (final item in predictions) {
      if (item.label.toLowerCase() == label.toLowerCase()) {
        return item;
      }
    }
    return null;
  }

  Map<String, double> get labelConfidenceMap {
    return {
      for (final item in predictions) item.label: item.confidence,
    };
  }

  Map<String, dynamic> toJson() {
    return {
      'isSuccess': isSuccess,
      'isUnknown': isUnknown,
      'isSkipped': isSkipped,
      'message': message,
      'error': error,
      'bestPrediction': bestPrediction?.toJson(),
      'predictions': predictions.map((e) => e.toJson()).toList(),
      'rawScores': rawScores,
      'rawOutput': rawOutput,
      'inferenceTimeMs': inferenceTimeMs,
      'preprocessTimeMs': preprocessTimeMs,
      'totalTimeMs': totalTimeMs,
      'inputInfo': inputInfo.toJson(),
      'outputInfo': outputInfo.toJson(),
    };
  }

  factory ClassificationResult.success({
    required bool isUnknown,
    required String message,
    required TflitePrediction? bestPrediction,
    required List<TflitePrediction> predictions,
    required List<double> rawScores,
    required Map<String, dynamic> rawOutput,
    required int inferenceTimeMs,
    required int preprocessTimeMs,
    required int totalTimeMs,
    required ModelInputInfo inputInfo,
    required ModelOutputInfo outputInfo,
  }) {
    return ClassificationResult(
      isSuccess: true,
      isUnknown: isUnknown,
      isSkipped: false,
      message: message,
      error: null,
      bestPrediction: bestPrediction,
      predictions: predictions,
      rawScores: rawScores,
      rawOutput: rawOutput,
      inferenceTimeMs: inferenceTimeMs,
      preprocessTimeMs: preprocessTimeMs,
      totalTimeMs: totalTimeMs,
      inputInfo: inputInfo,
      outputInfo: outputInfo,
    );
  }

  factory ClassificationResult.failure({
    required String error,
    required int totalTimeMs,
    required ModelInputInfo inputInfo,
    required ModelOutputInfo outputInfo,
  }) {
    return ClassificationResult(
      isSuccess: false,
      isUnknown: false,
      isSkipped: false,
      message: null,
      error: error,
      bestPrediction: null,
      predictions: const [],
      rawScores: const [],
      rawOutput: const {},
      inferenceTimeMs: 0,
      preprocessTimeMs: 0,
      totalTimeMs: totalTimeMs,
      inputInfo: inputInfo,
      outputInfo: outputInfo,
    );
  }

  factory ClassificationResult.skipped({
    required String message,
    required ModelInputInfo inputInfo,
    required ModelOutputInfo outputInfo,
  }) {
    return ClassificationResult(
      isSuccess: false,
      isUnknown: false,
      isSkipped: true,
      message: message,
      error: null,
      bestPrediction: null,
      predictions: const [],
      rawScores: const [],
      rawOutput: const {},
      inferenceTimeMs: 0,
      preprocessTimeMs: 0,
      totalTimeMs: 0,
      inputInfo: inputInfo,
      outputInfo: outputInfo,
    );
  }
}

class TflitePrediction {
  const TflitePrediction({
    required this.index,
    required this.label,
    required this.confidence,
  });

  final int index;
  final String label;
  final double confidence;

  String get confidencePercent {
    return '${(confidence * 100).toStringAsFixed(2)}%';
  }

  Map<String, dynamic> toJson() {
    return {
      'index': index,
      'label': label,
      'confidence': confidence,
      'confidencePercent': confidencePercent,
    };
  }

  @override
  String toString() {
    return '$label: $confidencePercent';
  }
}

class ModelInputInfo {
  const ModelInputInfo({
    required this.shape,
    required this.type,
    required this.layout,
    required this.width,
    required this.height,
    required this.channels,
  });

  factory ModelInputInfo.fromTensor({
    required List<int> shape,
    required String type,
    required InputTensorLayout layout,
    int? overrideWidth,
    int? overrideHeight,
    int? overrideChannels,
  }) {
    if (shape.length != 4) {
      throw UnsupportedError('Only 4D image input tensor is supported: $shape');
    }

    final int detectedWidth;
    final int detectedHeight;
    final int detectedChannels;

    switch (layout) {
      case InputTensorLayout.nhwc:
        detectedHeight = shape[1];
        detectedWidth = shape[2];
        detectedChannels = shape[3];
        break;
      case InputTensorLayout.nchw:
        detectedChannels = shape[1];
        detectedHeight = shape[2];
        detectedWidth = shape[3];
        break;
    }

    return ModelInputInfo(
      shape: List<int>.from(shape),
      type: type,
      layout: layout,
      width: overrideWidth ?? detectedWidth,
      height: overrideHeight ?? detectedHeight,
      channels: overrideChannels ?? detectedChannels,
    );
  }

  final List<int> shape;
  final String type;
  final InputTensorLayout layout;
  final int width;
  final int height;
  final int channels;

  Map<String, dynamic> toJson() {
    return {
      'shape': shape,
      'type': type,
      'layout': layout.name,
      'width': width,
      'height': height,
      'channels': channels,
    };
  }
}

class ModelOutputInfo {
  const ModelOutputInfo({
    required this.shape,
    required this.type,
    required this.outputSize,
    required this.labelsCount,
  });

  final List<int> shape;
  final String type;
  final int outputSize;
  final int labelsCount;

  Map<String, dynamic> toJson() {
    return {
      'shape': shape,
      'type': type,
      'outputSize': outputSize,
      'labelsCount': labelsCount,
    };
  }
}

enum _PreprocessSourceType {
  encodedImage,
  frame,
}

class _PreprocessParams {
  const _PreprocessParams({
    required this.sourceType,
    required this.imageBytes,
    required this.frameBytes,
    required this.frameBytesPerRow,
    required this.framePlanes,
    required this.frameWidth,
    required this.frameHeight,
    required this.frameFormat,
    required this.frameRotation,
    required this.inputWidth,
    required this.inputHeight,
    required this.inputChannels,
    required this.inputTensorTypeName,
    required this.inputLayout,
    required this.normalizationType,
    required this.channelOrder,
    required this.interpolation,
    required this.imageMean,
    required this.imageStd,
  });

  final _PreprocessSourceType sourceType;
  final Uint8List? imageBytes;
  final Uint8List? frameBytes;
  final int? frameBytesPerRow;
  final List<FramePlane> framePlanes;
  final int frameWidth;
  final int frameHeight;
  final FrameFormat frameFormat;
  final int frameRotation;
  final int inputWidth;
  final int inputHeight;
  final int inputChannels;
  final String inputTensorTypeName;
  final InputTensorLayout inputLayout;
  final NormalizationType normalizationType;
  final ChannelOrder channelOrder;
  final ResizeInterpolation interpolation;
  final List<double> imageMean;
  final List<double> imageStd;

  Map<String, Object?> toMap() {
    return {
      'sourceType': sourceType.index,
      'imageBytes': imageBytes,
      'frameBytes': frameBytes,
      'frameBytesPerRow': frameBytesPerRow,
      'framePlanes': framePlanes.map((e) => e.toMap()).toList(),
      'frameWidth': frameWidth,
      'frameHeight': frameHeight,
      'frameFormat': frameFormat.index,
      'frameRotation': frameRotation,
      'inputWidth': inputWidth,
      'inputHeight': inputHeight,
      'inputChannels': inputChannels,
      'inputTensorTypeName': inputTensorTypeName,
      'inputLayout': inputLayout.index,
      'normalizationType': normalizationType.index,
      'channelOrder': channelOrder.index,
      'interpolation': interpolation.index,
      'imageMean': imageMean,
      'imageStd': imageStd,
    };
  }
}

Object _preprocessForModel(Map<String, Object?> params) {
  final sourceType = _PreprocessSourceType.values[params['sourceType']! as int];
  final inputWidth = params['inputWidth']! as int;
  final inputHeight = params['inputHeight']! as int;
  final inputChannels = params['inputChannels']! as int;
  final inputTensorTypeName = params['inputTensorTypeName']! as String;
  final inputLayout = InputTensorLayout.values[params['inputLayout']! as int];
  final normalizationType =
  NormalizationType.values[params['normalizationType']! as int];
  final channelOrder = ChannelOrder.values[params['channelOrder']! as int];
  final interpolation = ResizeInterpolation.values[params['interpolation']! as int];
  final imageMean = (params['imageMean']! as List).cast<double>();
  final imageStd = (params['imageStd']! as List).cast<double>();

  final img.Image decodedImage;

  switch (sourceType) {
    case _PreprocessSourceType.encodedImage:
      final imageBytes = params['imageBytes']! as Uint8List;
      final image = img.decodeImage(imageBytes);
      if (image == null) {
        throw Exception('Image decode failed');
      }
      decodedImage = image;
      break;
    case _PreprocessSourceType.frame:
      decodedImage = _decodeFrameToImage(params);
      break;
  }

  final resizedImage = img.copyResize(
    decodedImage,
    width: inputWidth,
    height: inputHeight,
    interpolation: _toImageInterpolation(interpolation),
  );

  final isFloatInput = _isFloatTensor(inputTensorTypeName);
  final isUint8Input = _isUint8Tensor(inputTensorTypeName);
  final isInt8Input = _isInt8Tensor(inputTensorTypeName);

  num convertValue(double pixel, int channelIndex) {
    if (isUint8Input) {
      return pixel.round().clamp(0, 255);
    }

    if (isInt8Input) {
      return (pixel - 128).round().clamp(-128, 127);
    }

    double value;

    switch (normalizationType) {
      case NormalizationType.zeroToOne:
        value = pixel / 255.0;
        break;
      case NormalizationType.minusOneToOne:
        value = (pixel - 127.5) / 127.5;
        break;
      case NormalizationType.none:
        value = pixel;
        break;
    }

    final mean = channelIndex < imageMean.length ? imageMean[channelIndex] : 0.0;
    final std = channelIndex < imageStd.length ? imageStd[channelIndex] : 1.0;

    if (std != 0) {
      value = (value - mean) / std;
    }

    return isFloatInput ? value : value.round();
  }

  final nhwc = List.generate(inputHeight, (y) {
    return List.generate(inputWidth, (x) {
      final pixel = resizedImage.getPixel(x, y);

      final r = pixel.r.toDouble();
      final g = pixel.g.toDouble();
      final b = pixel.b.toDouble();

      if (inputChannels == 1) {
        final gray = (0.299 * r) + (0.587 * g) + (0.114 * b);
        return [convertValue(gray, 0)];
      }

      if (inputChannels == 3) {
        final values = channelOrder == ChannelOrder.rgb
            ? [r, g, b]
            : [b, g, r];

        return [
          convertValue(values[0], 0),
          convertValue(values[1], 1),
          convertValue(values[2], 2),
        ];
      }

      throw Exception('Unsupported input channel count: $inputChannels');
    });
  });

  switch (inputLayout) {
    case InputTensorLayout.nhwc:
      return [nhwc];
    case InputTensorLayout.nchw:
      return [
        List.generate(inputChannels, (channel) {
          return List.generate(inputHeight, (y) {
            return List.generate(inputWidth, (x) {
              return nhwc[y][x][channel];
            });
          });
        }),
      ];
  }
}

img.Image _decodeFrameToImage(Map<String, Object?> params) {
  final frameFormat = FrameFormat.values[params['frameFormat']! as int];
  final width = params['frameWidth']! as int;
  final height = params['frameHeight']! as int;
  final rotation = params['frameRotation']! as int;

  img.Image image;

  switch (frameFormat) {
    case FrameFormat.yuv420:
      final planes = (params['framePlanes']! as List)
          .map((e) => Map<String, Object>.from(e as Map))
          .toList();
      image = _yuv420ToImage(
        width: width,
        height: height,
        planes: planes,
      );
      break;
    case FrameFormat.rgb:
      final bytes = params['frameBytes']! as Uint8List;
      final bytesPerRow = params['frameBytesPerRow'] as int?;
      image = _rgbBytesToImage(
        bytes: bytes,
        width: width,
        height: height,
        bytesPerRow: bytesPerRow,
      );
      break;
    case FrameFormat.bgra8888:
      final bytes = params['frameBytes']! as Uint8List;
      final bytesPerRow = params['frameBytesPerRow'] as int?;
      image = _bgra8888ToImage(
        bytes: bytes,
        width: width,
        height: height,
        bytesPerRow: bytesPerRow,
      );
      break;
  }

  final normalizedRotation = ((rotation % 360) + 360) % 360;

  if (normalizedRotation == 0) {
    return image;
  }

  return img.copyRotate(
    image,
    angle: normalizedRotation,
  );
}

img.Image _yuv420ToImage({
  required int width,
  required int height,
  required List<Map<String, Object>> planes,
}) {
  if (planes.length < 3) {
    throw Exception('YUV420 requires 3 planes');
  }

  final yPlane = planes[0];
  final uPlane = planes[1];
  final vPlane = planes[2];

  final yBytes = yPlane['bytes']! as Uint8List;
  final uBytes = uPlane['bytes']! as Uint8List;
  final vBytes = vPlane['bytes']! as Uint8List;

  final yRowStride = yPlane['bytesPerRow']! as int;
  final uRowStride = uPlane['bytesPerRow']! as int;
  final vRowStride = vPlane['bytesPerRow']! as int;

  final uPixelStride = uPlane['bytesPerPixel']! as int;
  final vPixelStride = vPlane['bytesPerPixel']! as int;

  final image = img.Image(width: width, height: height);

  for (int y = 0; y < height; y++) {
    for (int x = 0; x < width; x++) {
      final yIndex = y * yRowStride + x;
      final uvX = x ~/ 2;
      final uvY = y ~/ 2;
      final uIndex = uvY * uRowStride + uvX * uPixelStride;
      final vIndex = uvY * vRowStride + uvX * vPixelStride;

      final yValue = yBytes[yIndex].toDouble();
      final uValue = uBytes[uIndex].toDouble() - 128.0;
      final vValue = vBytes[vIndex].toDouble() - 128.0;

      final r = (yValue + 1.402 * vValue).round().clamp(0, 255);
      final g = (yValue - 0.344136 * uValue - 0.714136 * vValue)
          .round()
          .clamp(0, 255);
      final b = (yValue + 1.772 * uValue).round().clamp(0, 255);

      image.setPixelRgb(x, y, r, g, b);
    }
  }

  return image;
}

img.Image _rgbBytesToImage({
  required Uint8List bytes,
  required int width,
  required int height,
  int? bytesPerRow,
}) {
  final rowStride = bytesPerRow ?? width * 3;
  final image = img.Image(width: width, height: height);

  for (int y = 0; y < height; y++) {
    for (int x = 0; x < width; x++) {
      final index = y * rowStride + x * 3;
      final r = bytes[index];
      final g = bytes[index + 1];
      final b = bytes[index + 2];
      image.setPixelRgb(x, y, r, g, b);
    }
  }

  return image;
}

img.Image _bgra8888ToImage({
  required Uint8List bytes,
  required int width,
  required int height,
  int? bytesPerRow,
}) {
  final rowStride = bytesPerRow ?? width * 4;
  final image = img.Image(width: width, height: height);

  for (int y = 0; y < height; y++) {
    for (int x = 0; x < width; x++) {
      final index = y * rowStride + x * 4;
      final b = bytes[index];
      final g = bytes[index + 1];
      final r = bytes[index + 2];
      image.setPixelRgb(x, y, r, g, b);
    }
  }

  return image;
}

img.Interpolation _toImageInterpolation(ResizeInterpolation interpolation) {
  switch (interpolation) {
    case ResizeInterpolation.nearest:
      return img.Interpolation.nearest;
    case ResizeInterpolation.linear:
      return img.Interpolation.linear;
    case ResizeInterpolation.cubic:
      return img.Interpolation.cubic;
  }
}

bool _isFloatTensor(String typeName) {
  final value = typeName.toLowerCase();
  return value.contains('float') || value.contains('float32');
}

bool _isUint8Tensor(String typeName) {
  return typeName.toLowerCase().contains('uint8');
}

bool _isInt8Tensor(String typeName) {
  final value = typeName.toLowerCase();
  return value.contains('int8') && !value.contains('uint8');
}
