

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
    _validateOptions(options);

    final interpreterOptions = InterpreterOptions()..threads = options.threads;

    final interpreter = await _loadInterpreter(model, interpreterOptions);
    try {
      interpreter.allocateTensors();

      final loadedLabels = await labels.load();

      final inputTensor = interpreter.getInputTensor(0);
      final outputTensor = interpreter.getOutputTensor(0);
      if (options.autoQuantization) {
        options = _resolveQuantization(options, inputTensor, outputTensor);
      }

      final inputInfo = ModelInputInfo.fromTensor(
        shape: inputTensor.shape,
        type: inputTensor.type.toString(),
        layout: options.inputLayout,
        overrideWidth: options.inputWidth,
        overrideHeight: options.inputHeight,
        overrideChannels: options.inputChannels,
        scale: options.inputScale,
        zeroPoint: options.inputZeroPoint,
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
        scale: options.outputScale,
        zeroPoint: options.outputZeroPoint,
      );

      _validateModel(
        labelsCount: loadedLabels.length,
        outputSize: outputSize,
        mode: options.modelValidationMode,
      );

      return FlutterTfliteImageClassificationEngine._(
        interpreter: interpreter,
        labels: loadedLabels,
        options: options,
        inputInfo: inputInfo,
        outputInfo: outputInfo,
      );
    } catch (_) {
      interpreter.close();
      rethrow;
    }
  }

  /// Beginner-friendly shortcut for loading model and labels from assets.
  static Future<FlutterTfliteImageClassificationEngine> fromAssets({
    required String modelAssetPath,
    required String labelsAssetPath,
    TfliteClassifierOptions options = const TfliteClassifierOptions(),
    bool stripLabelIndexPrefix = false,
  }) {
    return create(
      model: TfliteModel.asset(modelAssetPath),
      labels: TfliteLabels.asset(
        labelsAssetPath,
        stripIndexPrefix: stripLabelIndexPrefix,
      ),
      options: options,
    );
  }

  /// Beginner-friendly shortcut for loading model and labels from file paths.
  static Future<FlutterTfliteImageClassificationEngine> fromPaths({
    required String modelPath,
    required String labelsPath,
    TfliteClassifierOptions options = const TfliteClassifierOptions(),
    bool stripLabelIndexPrefix = false,
  }) {
    return create(
      model: TfliteModel.path(modelPath),
      labels: TfliteLabels.path(
        labelsPath,
        stripIndexPrefix: stripLabelIndexPrefix,
      ),
      options: options,
    );
  }

  static Future<Interpreter> _loadInterpreter(
      TfliteModel model,
      InterpreterOptions options,
      ) async {
    switch (model.sourceType) {
      case TfliteModelSourceType.asset:
        return Interpreter.fromAsset(model.assetPath!, options: options);
      case TfliteModelSourceType.file:
        return Interpreter.fromFile(model.file!, options: options);
      case TfliteModelSourceType.path:
        return Interpreter.fromFile(File(model.path!), options: options);
      case TfliteModelSourceType.bytes:
        return Interpreter.fromBuffer(model.bytes!, options: options);
    }
  }

  // Native quantization metadata describes tensor encoding, not image normalization.
  // Explicit settings always win; unsupported/missing metadata fails clearly.
  static TfliteClassifierOptions _resolveQuantization(
    TfliteClassifierOptions options, Tensor input, Tensor output,
  ) {
    ({double? scale, int? zeroPoint}) resolve(
        Tensor tensor, double? scale, int? zeroPoint) {
      final type = tensor.type.toString().toLowerCase();
      final signed = type.contains('int8') && !type.contains('uint8');
      if (!signed && !type.contains('uint8')) {
        return (scale: scale, zeroPoint: zeroPoint);
      }
      if (scale == null || zeroPoint == null) {
        final params = tensor.params;
        scale ??= params.scale;
        zeroPoint ??= params.zeroPoint;
      }
      if (!scale.isFinite || scale <= 0 ||
          zeroPoint < (signed ? -128 : 0) || zeroPoint > (signed ? 127 : 255)) {
        throw StateError('Invalid or unavailable 8-bit quantization parameters; supply explicit scale and zero point.');
      }
      return (scale: scale, zeroPoint: zeroPoint);
    }
    final i = resolve(input, options.inputScale, options.inputZeroPoint);
    final o = resolve(output, options.outputScale, options.outputZeroPoint);
    return options.copyWith(inputScale: i.scale, inputZeroPoint: i.zeroPoint,
      outputScale: o.scale, outputZeroPoint: o.zeroPoint);
  }

  static void _validateModel({
    required int labelsCount,
    required int outputSize,
    required ModelValidationMode mode,
  }) {
    if (mode == ModelValidationMode.none) return;

    if (labelsCount == outputSize) return;

    final message = 'TFLite model/labels mismatch: labelsCount=$labelsCount, '
        'outputSize=$outputSize. Predictions will use fallback labels like '
        '"Class 0" for missing labels.';

    if (mode == ModelValidationMode.strict) {
      throw StateError(message);
    }

    debugPrint('WARNING: $message');
  }


  static void _validateOptions(TfliteClassifierOptions options) {
    if (!options.minScoreMargin.isFinite || options.minScoreMargin < 0) {
      throw ArgumentError.value(options.minScoreMargin, 'minScoreMargin');
    }
    if (options.letterboxColor.length != 3) {
      throw ArgumentError.value(
        options.letterboxColor,
        'letterboxColor',
        'Must contain exactly 3 values: [r, g, b]',
      );
    }

    for (final value in options.letterboxColor) {
      if (value < 0 || value > 255) {
        throw ArgumentError.value(
          options.letterboxColor,
          'letterboxColor',
          'RGB values must be between 0 and 255',
        );
      }
    }
  }

  /// Normal single-image classification mode.
  Future<ClassificationResult> classifyImage(ImageInput input) async {
    _ensureOpen();

    final totalWatch = Stopwatch()..start();
    final preprocessWatch = Stopwatch()..start();

    try {
      final imageBytes = await input.readBytes();
      final modelInput = await _preprocessEncodedImage(imageBytes: imageBytes);

      preprocessWatch.stop();

      return _runInterpreter(
        modelInput: modelInput,
        preprocessTimeMs: preprocessWatch.elapsedMilliseconds,
        totalWatch: totalWatch,
      );
    } catch (error, stackTrace) {
      return _handleFailure(
        error: error,
        stackTrace: stackTrace,
        totalWatch: totalWatch,
        source: 'TFLITE CLASSIFY IMAGE ERROR',
      );
    }
  }

  /// Shortcut for classifying a file directly.
  Future<ClassificationResult> classifyFile(File file) {
    return classifyImage(ImageInput.file(file));
  }

  /// Shortcut for classifying an image path directly.
  Future<ClassificationResult> classifyPath(String path) {
    return classifyImage(ImageInput.path(path));
  }

  /// Shortcut for classifying encoded image bytes directly.
  Future<ClassificationResult> classifyBytes(Uint8List bytes) {
    return classifyImage(ImageInput.bytes(bytes));
  }

  /// Classifies a stream of encoded image inputs.
  ///
  /// This is useful for apps that already have a gallery/file/bytes stream.
  Stream<ClassificationResult> classifyImageStream(
      Stream<ImageInput> imageStream,
      ) {
    _ensureOpen();

    final controller = StreamController<ClassificationResult>();
    late StreamSubscription<ImageInput> subscription;

    bool isProcessing = false;
    ImageInput? latestInput;
    int streamErrorCount = 0;
    DateTime lastRunTime = DateTime.fromMillisecondsSinceEpoch(0);

    Future<void> processLoop(ImageInput firstInput) async {
      isProcessing = true;
      var currentInput = firstInput;

      while (!controller.isClosed) {
        final result = await classifyImage(currentInput);
        streamErrorCount = result.isSuccess ? 0 : streamErrorCount + 1;

        if (!controller.isClosed) {
          controller.add(result);
        }

        if (streamErrorCount >= _options.realtimeOptions.maxStreamErrors) {
          await controller.close();
          await subscription.cancel();
          break;
        }

        final nextInput = latestInput;
        latestInput = null;
        if (nextInput == null) break;
        currentInput = nextInput;
      }

      isProcessing = false;
    }

    subscription = imageStream.listen(
          (input) {
        if (controller.isClosed) return;

        final now = DateTime.now();
        final diff = now.difference(lastRunTime).inMilliseconds;

        if (diff < _options.realtimeOptions.frameIntervalMs) {
          _emitSkipped(
            controller,
            'Image skipped by frameIntervalMs',
          );
          return;
        }

        lastRunTime = now;

        if (isProcessing) {
          if (_options.realtimeOptions.skipBusyFrames) {
            _emitSkipped(
              controller,
              'Image skipped because previous image is processing',
            );
            return;
          }

          latestInput = input;
          return;
        }

        unawaited(processLoop(input));
      },
      onError: (Object error, StackTrace stackTrace) {
        if (!controller.isClosed) controller.addError(error, stackTrace);
      },
      onDone: () async {
        if (!controller.isClosed) await controller.close();
      },
      cancelOnError: false,
    );

    controller.onCancel = () async {
      await subscription.cancel();
    };

    return controller.stream;
  }

  /// Single frame classification. Useful when user has their own camera stream.
  Future<ClassificationResult> classifyFrame(FrameInput frame) async {
    _ensureOpen();

    final totalWatch = Stopwatch()..start();
    final preprocessWatch = Stopwatch()..start();

    try {
      final modelInput = await _preprocessFrameInput(frame: frame);
      preprocessWatch.stop();

      return _runInterpreter(
        modelInput: modelInput,
        preprocessTimeMs: preprocessWatch.elapsedMilliseconds,
        totalWatch: totalWatch,
      );
    } catch (error, stackTrace) {
      return _handleFailure(
        error: error,
        stackTrace: stackTrace,
        totalWatch: totalWatch,
        source: 'TFLITE CLASSIFY FRAME ERROR',
      );
    }
  }

  /// Realtime stream classification mode.
  ///
  /// The package does not open camera. The user provides a stream of [FrameInput].
  /// Busy frames and fast frames can be skipped using [RealtimeClassifierOptions].
  ///
  /// Important fix: this method never runs multiple interpreter calls in parallel.
  /// When [RealtimeClassifierOptions.skipBusyFrames] is false, it keeps only the
  /// latest pending frame instead of building an unsafe queue.
  Stream<ClassificationResult> classifyFrameStream(
      Stream<FrameInput> frameStream,
      ) {
    _ensureOpen();

    final controller = StreamController<ClassificationResult>();
    final realtimeOptions = _options.realtimeOptions;

    bool isProcessing = false;
    int streamErrorCount = 0;
    int processedFrameCount = 0;
    int skippedFrameCount = 0;
    DateTime lastRunTime = DateTime.fromMillisecondsSinceEpoch(0);
    DateTime streamStartTime = DateTime.now();
    FrameInput? latestPendingFrame;

    late StreamSubscription<FrameInput> subscription;

    Future<void> processLoop(FrameInput firstFrame) async {
      isProcessing = true;
      var currentFrame = firstFrame;

      while (!controller.isClosed) {
        final result = await classifyFrame(currentFrame);
        processedFrameCount++;
        streamErrorCount = result.isSuccess ? 0 : streamErrorCount + 1;

        final elapsedSeconds = math.max(
          DateTime.now().difference(streamStartTime).inMilliseconds / 1000.0,
          0.001,
        );

        final enrichedResult = result.copyWith(
          streamFrameIndex: processedFrameCount,
          processedFrameCount: processedFrameCount,
          skippedFrameCount: skippedFrameCount,
          fps: processedFrameCount / elapsedSeconds,
        );

        if (!controller.isClosed) {
          controller.add(enrichedResult);
        }

        if (streamErrorCount >= realtimeOptions.maxStreamErrors) {
          await controller.close();
          await subscription.cancel();
          break;
        }

        final nextFrame = latestPendingFrame;
        latestPendingFrame = null;
        if (nextFrame == null) break;
        currentFrame = nextFrame;
      }

      isProcessing = false;
    }

    subscription = frameStream.listen(
          (frame) {
        if (controller.isClosed) return;

        final now = DateTime.now();
        final diff = now.difference(lastRunTime).inMilliseconds;

        if (diff < realtimeOptions.frameIntervalMs) {
          skippedFrameCount++;
          _emitSkipped(
            controller,
            'Frame skipped by frameIntervalMs',
            skippedFrameCount: skippedFrameCount,
            processedFrameCount: processedFrameCount,
          );
          return;
        }

        lastRunTime = now;

        if (isProcessing) {
          if (realtimeOptions.skipBusyFrames) {
            skippedFrameCount++;
            _emitSkipped(
              controller,
              'Frame skipped because previous frame is processing',
              skippedFrameCount: skippedFrameCount,
              processedFrameCount: processedFrameCount,
            );
            return;
          }

          latestPendingFrame = frame;
          return;
        }

        if (processedFrameCount == 0) {
          streamStartTime = DateTime.now();
        }

        unawaited(processLoop(frame));
      },
      onError: (Object error, StackTrace stackTrace) {
        if (!controller.isClosed) controller.addError(error, stackTrace);
      },
      onDone: () async {
        if (!controller.isClosed) await controller.close();
      },
      cancelOnError: false,
    );

    controller.onCancel = () async {
      await subscription.cancel();
    };

    return controller.stream;
  }

  void _emitSkipped(
      StreamController<ClassificationResult> controller,
      String message, {
        int? processedFrameCount,
        int? skippedFrameCount,
      }) {
    if (!_options.realtimeOptions.emitSkippedFrames || controller.isClosed) {
      return;
    }

    controller.add(
      ClassificationResult.skipped(
        message: message,
        inputInfo: _inputInfo,
        outputInfo: _outputInfo,
        processedFrameCount: processedFrameCount,
        skippedFrameCount: skippedFrameCount,
      ),
    );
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
      resizeStrategy: _options.resizeStrategy,
      letterboxColor: _options.letterboxColor,
      imageMean: _options.imageMean,
      imageStd: _options.imageStd,
      inputScale: _options.inputScale,
      inputZeroPoint: _options.inputZeroPoint,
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
      resizeStrategy: _options.resizeStrategy,
      letterboxColor: _options.letterboxColor,
      imageMean: _options.imageMean,
      imageStd: _options.imageStd,
      inputScale: _options.inputScale,
      inputZeroPoint: _options.inputZeroPoint,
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
    _ensureOpen();
    final outputTensor = _interpreter.getOutputTensor(0);
    final outputShape = outputTensor.shape;
    final outputTypeName = outputTensor.type.toString().toLowerCase();
    final outputSize = outputShape.fold<int>(
      1,
          (previousValue, element) => previousValue * element,
    );

    final Object output;

    if (_isIntegerTensor(outputTypeName)) {
      output = List<int>.filled(outputSize, 0).reshape(outputShape);
    } else {
      output = List<double>.filled(outputSize, 0.0).reshape(outputShape);
    }

    final inferenceWatch = Stopwatch()..start();
    _interpreter.run(modelInput, output);
    inferenceWatch.stop();

    var rawScores = _flattenOutputScores(output);

    if (_isIntegerTensor(outputTypeName) &&
        _options.outputScale != null &&
        _options.outputZeroPoint != null) {
      rawScores = _dequantizeScores(
        rawScores,
        scale: _options.outputScale!,
        zeroPoint: _options.outputZeroPoint!,
      );
    }

    rawScores = _applyOutputActivation(
      rawScores,
      _options.effectiveOutputActivation,
    );

    if (rawScores.any((score) => !score.isFinite)) {
      throw StateError('Model returned a non-finite score');
    }
    final ranked = List<double>.of(rawScores)..sort((a, b) => b.compareTo(a));
    final marginRejected = _options.minScoreMargin > 0 && ranked.length >= 2 &&
        ranked[0] - ranked[1] < _options.minScoreMargin;
    final predictions = _buildPredictions(rawScores);
    final bestPrediction = predictions.isEmpty ? null : predictions.first;

    final isUnknown = bestPrediction == null ||
        bestPrediction.confidence < _options.minConfidence || marginRejected;

    totalWatch.stop();

    return ClassificationResult.success(
      isUnknown: isUnknown,
      message: isUnknown ? _options.unknownLabel : 'Classification completed',
      bestPrediction: bestPrediction,
      predictions: predictions,
      rawScores: rawScores,
      rawOutput: {
        'shape': outputShape,
        'type': outputTensor.type.toString(),
        'activation': _options.effectiveOutputActivation.name,
        'scoreMargin': ranked.length >= 2 ? ranked[0] - ranked[1] : null,
        'marginRejected': marginRejected,
      },
      inferenceTimeMs: inferenceWatch.elapsedMilliseconds,
      preprocessTimeMs: preprocessTimeMs,
      totalTimeMs: totalWatch.elapsedMilliseconds,
      inputInfo: _inputInfo,
      outputInfo: _outputInfo,
    );
  }

  ClassificationResult _handleFailure({
    required Object error,
    required StackTrace stackTrace,
    required Stopwatch totalWatch,
    required String source,
  }) {
    debugPrint('$source => $error');
    debugPrint('STACKTRACE => $stackTrace');

    if (totalWatch.isRunning) totalWatch.stop();

    if (_options.errorHandlingMode == ErrorHandlingMode.throwException) {
      Error.throwWithStackTrace(error, stackTrace);
    }

    return ClassificationResult.failure(
      error: error.toString(),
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
    return predictions.take(math.min(_options.topK, predictions.length)).toList();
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

  List<double> _applyOutputActivation(
      List<double> values,
      OutputActivation activation,
      ) {
    switch (activation) {
      case OutputActivation.none:
        return values;
      case OutputActivation.softmax:
        return _softmax(values);
      case OutputActivation.sigmoid:
        return _sigmoid(values);
    }
  }

  List<double> _softmax(List<double> values) {
    if (values.isEmpty) return values;

    final maxValue = values.reduce(math.max);
    final exps = values.map((e) => math.exp(e - maxValue)).toList();
    final sum = exps.fold<double>(0.0, (a, b) => a + b);

    if (sum == 0) return values;
    return exps.map((e) => e / sum).toList();
  }

  List<double> _sigmoid(List<double> values) {
    return values.map((e) => 1.0 / (1.0 + math.exp(-e))).toList();
  }

  List<double> _dequantizeScores(
      List<double> values, {
        required double scale,
        required int zeroPoint,
      }) {
    return values.map((e) => scale * (e - zeroPoint)).toList();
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

enum TfliteModelSourceType { asset, file, path, bytes }

class TfliteLabels {
  const TfliteLabels._({
    required this.sourceType,
    this.assetPath,
    this.file,
    this.path,
    this.text,
    this.values,
    this.stripIndexPrefix = false,
  });

  factory TfliteLabels.asset(
      String assetPath, {
        bool stripIndexPrefix = false,
      }) {
    return TfliteLabels._(
      sourceType: TfliteLabelsSourceType.asset,
      assetPath: assetPath,
      stripIndexPrefix: stripIndexPrefix,
    );
  }

  factory TfliteLabels.file(
      File file, {
        bool stripIndexPrefix = false,
      }) {
    return TfliteLabels._(
      sourceType: TfliteLabelsSourceType.file,
      file: file,
      stripIndexPrefix: stripIndexPrefix,
    );
  }

  factory TfliteLabels.path(
      String path, {
        bool stripIndexPrefix = false,
      }) {
    return TfliteLabels._(
      sourceType: TfliteLabelsSourceType.path,
      path: path,
      stripIndexPrefix: stripIndexPrefix,
    );
  }

  factory TfliteLabels.text(
      String text, {
        bool stripIndexPrefix = false,
      }) {
    return TfliteLabels._(
      sourceType: TfliteLabelsSourceType.text,
      text: text,
      stripIndexPrefix: stripIndexPrefix,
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

  /// Many public label files use formats like `0 cat`, `1 dog`, or `0:cat`.
  /// Set this to true if you want only the clean label text.
  final bool stripIndexPrefix;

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
            .map((e) => _cleanLabel(e))
            .where((e) => e.isNotEmpty)
            .toList();
    }
  }

  List<String> _parseLabels(String raw) {
    return raw
        .split(RegExp(r'\r?\n'))
        .map((e) => _cleanLabel(e))
        .where((e) => e.isNotEmpty)
        .toList();
  }

  String _cleanLabel(String value) {
    var label = value.trim();
    if (!stripIndexPrefix) return label;

    label = label.replaceFirst(RegExp(r'^\d+\s*[:,-]?\s*'), '').trim();
    return label;
  }
}

enum TfliteLabelsSourceType { asset, file, path, text, list }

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
  Future<Uint8List> readBytes() => file.readAsBytes();
}

class PathImageInput extends ImageInput {
  const PathImageInput(this.path);

  final String path;

  @override
  Future<Uint8List> readBytes() => File(path).readAsBytes();
}

class BytesImageInput extends ImageInput {
  const BytesImageInput(this.bytes);

  final Uint8List bytes;

  @override
  Future<Uint8List> readBytes() async => bytes;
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

enum FrameFormat { yuv420, rgb, bgra8888 }

class TfliteClassifierOptions {
  const TfliteClassifierOptions({
    this.mode = ClassificationMode.normal,
    this.topK = 3,
    this.minConfidence = 0.0,
    this.threads = 4,
    this.normalizationType = NormalizationType.zeroToOne,
    this.channelOrder = ChannelOrder.rgb,
    this.interpolation = ResizeInterpolation.linear,
    this.resizeStrategy = ResizeStrategy.stretch,
    this.letterboxColor = const [0, 0, 0],
    this.inputLayout = InputTensorLayout.nhwc,
    this.inputWidth,
    this.inputHeight,
    this.inputChannels,
    this.imageMean = const [0.0, 0.0, 0.0],
    this.imageStd = const [1.0, 1.0, 1.0],
    this.outputActivation = OutputActivation.none,
    this.useSoftmax = false,
    this.unknownLabel = 'Unknown',
    this.runPreprocessInIsolate = true,
    this.realtimeOptions = const RealtimeClassifierOptions(),
    this.modelValidationMode = ModelValidationMode.warning,
    this.errorHandlingMode = ErrorHandlingMode.returnResult,
    this.inputScale,
    this.inputZeroPoint,
    this.outputScale,
    this.outputZeroPoint,
    this.autoQuantization = false,
    this.minScoreMargin = 0.0,
  })  : assert(topK > 0, 'topK must be greater than 0'),
        assert(minConfidence >= 0.0 && minConfidence <= 1.0,
        'minConfidence must be between 0.0 and 1.0'),
        assert(threads > 0, 'threads must be greater than 0');

  /// Optional semantic mode flag. The actual public APIs are classifyImage(),
  /// classifyFrame(), classifyImageStream(), and classifyFrameStream().
  final ClassificationMode mode;

  final int topK;
  final double minConfidence;
  final int threads;
  final NormalizationType normalizationType;
  final ChannelOrder channelOrder;
  final ResizeInterpolation interpolation;
  final ResizeStrategy resizeStrategy;

  /// Background color used for [ResizeStrategy.fitContain] and
  /// [ResizeStrategy.letterbox]. Format: [r, g, b].
  final List<int> letterboxColor;

  final InputTensorLayout inputLayout;

  /// Override model input size if needed. Null means auto-detect from tensor.
  final int? inputWidth;
  final int? inputHeight;
  final int? inputChannels;

  /// Extra per-channel normalization after [normalizationType].
  /// Formula: value = (value - mean[channel]) / std[channel].
  final List<double> imageMean;
  final List<double> imageStd;

  /// Preferred output activation.
  final OutputActivation outputActivation;

  /// Backward-compatible flag. Prefer [outputActivation] for new code.
  @Deprecated('Use outputActivation: OutputActivation.softmax instead.')
  final bool useSoftmax;

  OutputActivation get effectiveOutputActivation {
    if (useSoftmax) return OutputActivation.softmax;
    return outputActivation;
  }

  final String unknownLabel;
  final bool runPreprocessInIsolate;
  final RealtimeClassifierOptions realtimeOptions;
  final ModelValidationMode modelValidationMode;
  final ErrorHandlingMode errorHandlingMode;

  /// Optional manual quantization info for quantized input models.
  /// If null, uint8 input uses raw 0..255 and int8 input uses pixel - 128.
  final double? inputScale;
  final int? inputZeroPoint;

  /// Optional manual quantization info for quantized output models.
  /// If both values are provided, integer output is dequantized to real scores.
  final double? outputScale;
  final int? outputZeroPoint;

  /// Opt-in tensor quantization discovery (native runtime support required).
  /// Manual scale/zero point values take precedence.
  final bool autoQuantization;

  /// Optional rejection margin between the two highest output scores.
  /// Use probability outputs and calibrate on independent data.
  final double minScoreMargin;

  factory TfliteClassifierOptions.mobileNet({
    int topK = 3,
    double minConfidence = 0.0,
    int threads = 4,
    bool runPreprocessInIsolate = true,
    RealtimeClassifierOptions realtimeOptions = const RealtimeClassifierOptions(),
  }) {
    return TfliteClassifierOptions(
      topK: topK,
      minConfidence: minConfidence,
      threads: threads,
      normalizationType: NormalizationType.zeroToOne,
      channelOrder: ChannelOrder.rgb,
      inputLayout: InputTensorLayout.nhwc,
      outputActivation: OutputActivation.none,
      runPreprocessInIsolate: runPreprocessInIsolate,
      realtimeOptions: realtimeOptions,
    );
  }

  factory TfliteClassifierOptions.efficientNetLite({
    int topK = 3,
    double minConfidence = 0.0,
    int threads = 4,
    bool runPreprocessInIsolate = true,
    RealtimeClassifierOptions realtimeOptions = const RealtimeClassifierOptions(),
  }) {
    return TfliteClassifierOptions(
      topK: topK,
      minConfidence: minConfidence,
      threads: threads,
      normalizationType: NormalizationType.zeroToOne,
      channelOrder: ChannelOrder.rgb,
      resizeStrategy: ResizeStrategy.centerCrop,
      inputLayout: InputTensorLayout.nhwc,
      outputActivation: OutputActivation.none,
      runPreprocessInIsolate: runPreprocessInIsolate,
      realtimeOptions: realtimeOptions,
    );
  }

  TfliteClassifierOptions copyWith({
    ClassificationMode? mode,
    int? topK,
    double? minConfidence,
    int? threads,
    NormalizationType? normalizationType,
    ChannelOrder? channelOrder,
    ResizeInterpolation? interpolation,
    ResizeStrategy? resizeStrategy,
    List<int>? letterboxColor,
    InputTensorLayout? inputLayout,
    int? inputWidth,
    int? inputHeight,
    int? inputChannels,
    List<double>? imageMean,
    List<double>? imageStd,
    OutputActivation? outputActivation,
    bool? useSoftmax,
    String? unknownLabel,
    bool? runPreprocessInIsolate,
    RealtimeClassifierOptions? realtimeOptions,
    ModelValidationMode? modelValidationMode,
    ErrorHandlingMode? errorHandlingMode,
    double? inputScale,
    int? inputZeroPoint,
    double? outputScale,
    int? outputZeroPoint,
    bool? autoQuantization,
    double? minScoreMargin,
  }) {
    return TfliteClassifierOptions(
      mode: mode ?? this.mode,
      topK: topK ?? this.topK,
      minConfidence: minConfidence ?? this.minConfidence,
      threads: threads ?? this.threads,
      normalizationType: normalizationType ?? this.normalizationType,
      channelOrder: channelOrder ?? this.channelOrder,
      interpolation: interpolation ?? this.interpolation,
      resizeStrategy: resizeStrategy ?? this.resizeStrategy,
      letterboxColor: letterboxColor ?? this.letterboxColor,
      inputLayout: inputLayout ?? this.inputLayout,
      inputWidth: inputWidth ?? this.inputWidth,
      inputHeight: inputHeight ?? this.inputHeight,
      inputChannels: inputChannels ?? this.inputChannels,
      imageMean: imageMean ?? this.imageMean,
      imageStd: imageStd ?? this.imageStd,
      outputActivation: outputActivation ?? this.outputActivation,
      useSoftmax: useSoftmax ?? this.useSoftmax,
      unknownLabel: unknownLabel ?? this.unknownLabel,
      runPreprocessInIsolate:
      runPreprocessInIsolate ?? this.runPreprocessInIsolate,
      realtimeOptions: realtimeOptions ?? this.realtimeOptions,
      modelValidationMode: modelValidationMode ?? this.modelValidationMode,
      errorHandlingMode: errorHandlingMode ?? this.errorHandlingMode,
      inputScale: inputScale ?? this.inputScale,
      inputZeroPoint: inputZeroPoint ?? this.inputZeroPoint,
      outputScale: outputScale ?? this.outputScale,
      outputZeroPoint: outputZeroPoint ?? this.outputZeroPoint,
      autoQuantization: autoQuantization ?? this.autoQuantization,
      minScoreMargin: minScoreMargin ?? this.minScoreMargin,
    );
  }
}

class RealtimeClassifierOptions {
  const RealtimeClassifierOptions({
    this.frameIntervalMs = 300,
    this.skipBusyFrames = true,
    this.emitSkippedFrames = false,
    this.maxStreamErrors = 5,
  })  : assert(frameIntervalMs >= 0, 'frameIntervalMs must be >= 0'),
        assert(maxStreamErrors > 0, 'maxStreamErrors must be greater than 0');

  final int frameIntervalMs;
  final bool skipBusyFrames;
  final bool emitSkippedFrames;
  final int maxStreamErrors;

  RealtimeClassifierOptions copyWith({
    int? frameIntervalMs,
    bool? skipBusyFrames,
    bool? emitSkippedFrames,
    int? maxStreamErrors,
  }) {
    return RealtimeClassifierOptions(
      frameIntervalMs: frameIntervalMs ?? this.frameIntervalMs,
      skipBusyFrames: skipBusyFrames ?? this.skipBusyFrames,
      emitSkippedFrames: emitSkippedFrames ?? this.emitSkippedFrames,
      maxStreamErrors: maxStreamErrors ?? this.maxStreamErrors,
    );
  }
}

enum ClassificationMode { normal, realtimeStream }

enum NormalizationType {
  /// value = pixel / 255.0
  zeroToOne,

  /// value = (pixel - 127.5) / 127.5
  minusOneToOne,

  /// value = raw pixel 0..255
  none,
}

enum ChannelOrder { rgb, bgr }

enum ResizeInterpolation { nearest, linear, cubic }

enum ResizeStrategy {
  /// Direct resize. Fastest, but aspect ratio can be changed.
  stretch,

  /// Crop center area to match model aspect ratio, then resize.
  centerCrop,

  /// Keep full image and pad empty area with [TfliteClassifierOptions.letterboxColor].
  fitContain,

  /// Alias-like option for contain with padding. Common term in CV pipelines.
  letterbox,
}

enum InputTensorLayout {
  /// [1, height, width, channels]
  nhwc,

  /// [1, channels, height, width]
  nchw,
}

enum OutputActivation { none, softmax, sigmoid }

enum ModelValidationMode { none, warning, strict }

enum ErrorHandlingMode { returnResult, throwException }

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
    this.streamFrameIndex,
    this.processedFrameCount,
    this.skippedFrameCount,
    this.fps,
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

  final int? streamFrameIndex;
  final int? processedFrameCount;
  final int? skippedFrameCount;
  final double? fps;

  String? get bestLabel => bestPrediction?.label;

  double? get bestConfidence => bestPrediction?.confidence;

  String? get bestConfidencePercent {
    final value = bestConfidence;
    if (value == null) return null;
    return '${(value * 100).toStringAsFixed(2)}%';
  }

  String? get fpsText {
    final value = fps;
    if (value == null) return null;
    return value.toStringAsFixed(2);
  }

  bool get hasPredictions => predictions.isNotEmpty;

  List<TflitePrediction> top(int count) => predictions.take(count).toList();

  TflitePrediction? predictionByLabel(String label) {
    for (final item in predictions) {
      if (item.label.toLowerCase() == label.toLowerCase()) {
        return item;
      }
    }
    return null;
  }

  Map<String, double> get labelConfidenceMap {
    return {for (final item in predictions) item.label: item.confidence};
  }

  ClassificationResult copyWith({
    bool? isSuccess,
    bool? isUnknown,
    bool? isSkipped,
    String? message,
    String? error,
    TflitePrediction? bestPrediction,
    List<TflitePrediction>? predictions,
    List<double>? rawScores,
    Map<String, dynamic>? rawOutput,
    int? inferenceTimeMs,
    int? preprocessTimeMs,
    int? totalTimeMs,
    ModelInputInfo? inputInfo,
    ModelOutputInfo? outputInfo,
    int? streamFrameIndex,
    int? processedFrameCount,
    int? skippedFrameCount,
    double? fps,
  }) {
    return ClassificationResult(
      isSuccess: isSuccess ?? this.isSuccess,
      isUnknown: isUnknown ?? this.isUnknown,
      isSkipped: isSkipped ?? this.isSkipped,
      message: message ?? this.message,
      error: error ?? this.error,
      bestPrediction: bestPrediction ?? this.bestPrediction,
      predictions: predictions ?? this.predictions,
      rawScores: rawScores ?? this.rawScores,
      rawOutput: rawOutput ?? this.rawOutput,
      inferenceTimeMs: inferenceTimeMs ?? this.inferenceTimeMs,
      preprocessTimeMs: preprocessTimeMs ?? this.preprocessTimeMs,
      totalTimeMs: totalTimeMs ?? this.totalTimeMs,
      inputInfo: inputInfo ?? this.inputInfo,
      outputInfo: outputInfo ?? this.outputInfo,
      streamFrameIndex: streamFrameIndex ?? this.streamFrameIndex,
      processedFrameCount: processedFrameCount ?? this.processedFrameCount,
      skippedFrameCount: skippedFrameCount ?? this.skippedFrameCount,
      fps: fps ?? this.fps,
    );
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
      'streamFrameIndex': streamFrameIndex,
      'processedFrameCount': processedFrameCount,
      'skippedFrameCount': skippedFrameCount,
      'fps': fps,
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
    int? processedFrameCount,
    int? skippedFrameCount,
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
      processedFrameCount: processedFrameCount,
      skippedFrameCount: skippedFrameCount,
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

  String get confidencePercent => '${(confidence * 100).toStringAsFixed(2)}%';

  bool isAbove(double threshold) => confidence >= threshold;

  Map<String, dynamic> toJson() {
    return {
      'index': index,
      'label': label,
      'confidence': confidence,
      'confidencePercent': confidencePercent,
    };
  }

  @override
  String toString() => '$label: $confidencePercent';
}

class ModelInputInfo {
  const ModelInputInfo({
    required this.shape,
    required this.type,
    required this.layout,
    required this.width,
    required this.height,
    required this.channels,
    this.scale,
    this.zeroPoint,
  });

  factory ModelInputInfo.fromTensor({
    required List<int> shape,
    required String type,
    required InputTensorLayout layout,
    int? overrideWidth,
    int? overrideHeight,
    int? overrideChannels,
    double? scale,
    int? zeroPoint,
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
      scale: scale,
      zeroPoint: zeroPoint,
    );
  }

  final List<int> shape;
  final String type;
  final InputTensorLayout layout;
  final int width;
  final int height;
  final int channels;
  final double? scale;
  final int? zeroPoint;

  Map<String, dynamic> toJson() {
    return {
      'shape': shape,
      'type': type,
      'layout': layout.name,
      'width': width,
      'height': height,
      'channels': channels,
      'scale': scale,
      'zeroPoint': zeroPoint,
    };
  }
}

class ModelOutputInfo {
  const ModelOutputInfo({
    required this.shape,
    required this.type,
    required this.outputSize,
    required this.labelsCount,
    this.scale,
    this.zeroPoint,
  });

  final List<int> shape;
  final String type;
  final int outputSize;
  final int labelsCount;
  final double? scale;
  final int? zeroPoint;

  bool get labelsMatchOutput => labelsCount == outputSize;

  Map<String, dynamic> toJson() {
    return {
      'shape': shape,
      'type': type,
      'outputSize': outputSize,
      'labelsCount': labelsCount,
      'labelsMatchOutput': labelsMatchOutput,
      'scale': scale,
      'zeroPoint': zeroPoint,
    };
  }
}

enum _PreprocessSourceType { encodedImage, frame }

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
    required this.resizeStrategy,
    required this.letterboxColor,
    required this.imageMean,
    required this.imageStd,
    required this.inputScale,
    required this.inputZeroPoint,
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
  final ResizeStrategy resizeStrategy;
  final List<int> letterboxColor;
  final List<double> imageMean;
  final List<double> imageStd;
  final double? inputScale;
  final int? inputZeroPoint;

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
      'resizeStrategy': resizeStrategy.index,
      'letterboxColor': letterboxColor,
      'imageMean': imageMean,
      'imageStd': imageStd,
      'inputScale': inputScale,
      'inputZeroPoint': inputZeroPoint,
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
  final resizeStrategy = ResizeStrategy.values[params['resizeStrategy']! as int];
  final letterboxColor = (params['letterboxColor']! as List).cast<int>();
  final imageMean = (params['imageMean']! as List).cast<double>();
  final imageStd = (params['imageStd']! as List).cast<double>();
  final inputScale = params['inputScale'] as double?;
  final inputZeroPoint = params['inputZeroPoint'] as int?;

  final img.Image decodedImage;

  switch (sourceType) {
    case _PreprocessSourceType.encodedImage:
      final imageBytes = params['imageBytes']! as Uint8List;
      final image = img.decodeImage(imageBytes);
      if (image == null) {
        throw Exception('Image decode failed. Unsupported or corrupted image.');
      }
      decodedImage = image;
      break;
    case _PreprocessSourceType.frame:
      decodedImage = _decodeFrameToImage(params);
      break;
  }

  final resizedImage = _resizeForModel(
    decodedImage,
    width: inputWidth,
    height: inputHeight,
    interpolation: interpolation,
    strategy: resizeStrategy,
    letterboxColor: letterboxColor,
  );

  final isFloatInput = _isFloatTensor(inputTensorTypeName);
  final isUint8Input = _isUint8Tensor(inputTensorTypeName);
  final isInt8Input = _isInt8Tensor(inputTensorTypeName);

  num convertValue(double pixel, int channelIndex) {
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

    if (isUint8Input) {
      if (inputScale != null && inputZeroPoint != null && inputScale != 0) {
        return (value / inputScale + inputZeroPoint).round().clamp(0, 255);
      }
      return pixel.round().clamp(0, 255);
    }

    if (isInt8Input) {
      if (inputScale != null && inputZeroPoint != null && inputScale != 0) {
        return (value / inputScale + inputZeroPoint).round().clamp(-128, 127);
      }
      return (pixel - 128).round().clamp(-128, 127);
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
        final values = channelOrder == ChannelOrder.rgb ? [r, g, b] : [b, g, r];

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

img.Image _resizeForModel(
    img.Image source, {
      required int width,
      required int height,
      required ResizeInterpolation interpolation,
      required ResizeStrategy strategy,
      required List<int> letterboxColor,
    }) {
  switch (strategy) {
    case ResizeStrategy.stretch:
      return img.copyResize(
        source,
        width: width,
        height: height,
        interpolation: _toImageInterpolation(interpolation),
      );
    case ResizeStrategy.centerCrop:
      return _centerCropResize(
        source,
        width: width,
        height: height,
        interpolation: interpolation,
      );
    case ResizeStrategy.fitContain:
    case ResizeStrategy.letterbox:
      return _containResize(
        source,
        width: width,
        height: height,
        interpolation: interpolation,
        backgroundColor: letterboxColor,
      );
  }
}

img.Image _centerCropResize(
    img.Image source, {
      required int width,
      required int height,
      required ResizeInterpolation interpolation,
    }) {
  final sourceAspect = source.width / source.height;
  final targetAspect = width / height;

  int cropWidth;
  int cropHeight;

  if (sourceAspect > targetAspect) {
    cropHeight = source.height;
    cropWidth = (source.height * targetAspect).round();
  } else {
    cropWidth = source.width;
    cropHeight = (source.width / targetAspect).round();
  }

  final cropX = ((source.width - cropWidth) / 2)
      .round()
      .clamp(0, source.width - 1)
      .toInt();
  final cropY = ((source.height - cropHeight) / 2)
      .round()
      .clamp(0, source.height - 1)
      .toInt();

  cropWidth = math.min(cropWidth, source.width - cropX);
  cropHeight = math.min(cropHeight, source.height - cropY);

  final cropped = img.copyCrop(
    source,
    x: cropX,
    y: cropY,
    width: cropWidth,
    height: cropHeight,
  );

  return img.copyResize(
    cropped,
    width: width,
    height: height,
    interpolation: _toImageInterpolation(interpolation),
  );
}

img.Image _containResize(
    img.Image source, {
      required int width,
      required int height,
      required ResizeInterpolation interpolation,
      required List<int> backgroundColor,
    }) {
  final sourceAspect = source.width / source.height;
  final targetAspect = width / height;

  final int resizedWidth;
  final int resizedHeight;

  if (sourceAspect > targetAspect) {
    resizedWidth = width;
    resizedHeight = math.max(1, (width / sourceAspect).round());
  } else {
    resizedHeight = height;
    resizedWidth = math.max(1, (height * sourceAspect).round());
  }

  final resized = img.copyResize(
    source,
    width: resizedWidth,
    height: resizedHeight,
    interpolation: _toImageInterpolation(interpolation),
  );

  final canvas = img.Image(width: width, height: height);
  final r = backgroundColor[0].clamp(0, 255);
  final g = backgroundColor[1].clamp(0, 255);
  final b = backgroundColor[2].clamp(0, 255);

  for (var y = 0; y < height; y++) {
    for (var x = 0; x < width; x++) {
      canvas.setPixelRgb(x, y, r, g, b);
    }
  }

  final offsetX = ((width - resizedWidth) / 2).round();
  final offsetY = ((height - resizedHeight) / 2).round();

  for (var y = 0; y < resized.height; y++) {
    for (var x = 0; x < resized.width; x++) {
      final pixel = resized.getPixel(x, y);
      canvas.setPixelRgb(
        offsetX + x,
        offsetY + y,
        pixel.r,
        pixel.g,
        pixel.b,
      );
    }
  }

  return canvas;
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
      image = _yuv420ToImage(width: width, height: height, planes: planes);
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
  if (normalizedRotation == 0) return image;

  return img.copyRotate(image, angle: normalizedRotation);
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

  for (var y = 0; y < height; y++) {
    for (var x = 0; x < width; x++) {
      final yIndex = y * yRowStride + x;
      final uvX = x ~/ 2;
      final uvY = y ~/ 2;
      final uIndex = uvY * uRowStride + uvX * uPixelStride;
      final vIndex = uvY * vRowStride + uvX * vPixelStride;

      if (yIndex >= yBytes.length ||
          uIndex >= uBytes.length ||
          vIndex >= vBytes.length) {
        throw RangeError('Invalid YUV420 plane data or row/pixel stride.');
      }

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
  final minBytes = rowStride * height;

  if (bytes.length < minBytes) {
    throw RangeError(
      'RGB byte data is too small. Expected at least $minBytes bytes, '
          'got ${bytes.length}.',
    );
  }

  final image = img.Image(width: width, height: height);

  for (var y = 0; y < height; y++) {
    for (var x = 0; x < width; x++) {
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
  final minBytes = rowStride * height;

  if (bytes.length < minBytes) {
    throw RangeError(
      'BGRA8888 byte data is too small. Expected at least $minBytes bytes, '
          'got ${bytes.length}.',
    );
  }

  final image = img.Image(width: width, height: height);

  for (var y = 0; y < height; y++) {
    for (var x = 0; x < width; x++) {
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

bool _isIntegerTensor(String typeName) {
  final value = typeName.toLowerCase();
  return value.contains('uint8') ||
      value.contains('int8') ||
      value.contains('int32') ||
      value.contains('int64');
}
