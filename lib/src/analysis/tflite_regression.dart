import 'dart:typed_data';
import 'package:tflite_flutter/tflite_flutter.dart';

/// Optional custom, pre-trained float32 scalar regression model.
/// Input must be [1, featureCount] and output [1, 1] or [1].
/// The caller must supply the feature engineering and normalization used in training.
class TfliteRegressionEngine {
  TfliteRegressionEngine._(this._interpreter, this.featureCount, this._matrix);
  final Interpreter _interpreter;
  final int featureCount;
  final bool _matrix;
  bool _closed = false;

  static TfliteRegressionEngine fromBytes(Uint8List modelBytes) {
    final interpreter = Interpreter.fromBuffer(modelBytes);
    try {
      final inputs = interpreter.getInputTensors();
      final outputs = interpreter.getOutputTensors();
      if (inputs.length != 1 || outputs.length != 1) {
        throw UnsupportedError('Regression requires exactly one input and output.');
      }
      final input = inputs.single, output = outputs.single;
      final shape = input.shape, out = output.shape;
      bool float32(Tensor tensor) => tensor.type.toString().toLowerCase().contains('float32');
      final matrix = out.length == 2 && out[0] == 1 && out[1] == 1;
      if (shape.length != 2 || shape[0] != 1 || shape[1] < 1 ||
          !(matrix || (out.length == 1 && out[0] == 1)) ||
          !float32(input) || !float32(output)) {
        throw UnsupportedError('Expected float32 [1,N] input and [1,1] or [1] output.');
      }
      return TfliteRegressionEngine._(interpreter, shape[1], matrix);
    } catch (_) {
      interpreter.close();
      rethrow;
    }
  }

  double predict(List<num> features) {
    if (_closed) throw StateError('Regression engine closed.');
    if (features.length != featureCount || features.any((v) => !v.isFinite)) {
      throw ArgumentError('Expected ${featureCount} finite numeric features.');
    }
    final input = [features.map((v) => v.toDouble()).toList()];
    final output = <double>[0];
    final matrixOutput = [output];
    _interpreter.run(input, _matrix ? matrixOutput : output);
    final value = _matrix ? matrixOutput.single.single : output.single;
    if (!value.isFinite) throw StateError('Nonfinite model prediction.');
    return value;
  }

  void close() {
    if (!_closed) {
      _closed = true;
      _interpreter.close();
    }
  }
}
