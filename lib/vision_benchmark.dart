library;

import 'dart:typed_data';
import 'dart:math' as math;
import 'flutter_tflite_image_classification_engine.dart';

class VisionBenchmarkResult {
  VisionBenchmarkResult._(List<double> samples)
      : milliseconds = List.unmodifiable(samples);
  final List<double> milliseconds;

  double get meanMs => milliseconds.reduce((a,b) => a+b) / milliseconds.length;
  double get minMs => milliseconds.reduce(math.min);
  double get maxMs => milliseconds.reduce(math.max);
  double percentile(double fraction) {
    if (!fraction.isFinite || fraction < 0 || fraction > 1) {
      throw ArgumentError('Percentile fraction must be 0–1');
    }
    final sorted = List<double>.of(milliseconds)..sort();
    final index = (sorted.length - 1) * fraction;
    final low = index.floor(), high = index.ceil();
    return sorted[low] + (sorted[high] - sorted[low]) * (index - low);
  }
  double get p50Ms => percentile(.5);
  double get p95Ms => percentile(.95);
  double? get sequentialImagesPerSecond => meanMs > 0 ? 1000 / meanMs : null;

  Map<String, Object?> toJson() => {
    'iterations': milliseconds.length,
    'meanMs': meanMs, 'minMs': minMs, 'maxMs': maxMs,
    'p50Ms': p50Ms, 'p95Ms': p95Ms,
    'sequentialImagesPerSecond': sequentialImagesPerSecond,
    'samplesMs': milliseconds,
  };
}

/// Benchmarks actual encoded-image classification, including preprocessing.
/// Run exclusively (stop camera streams first). Not a live camera FPS metric.
Future<VisionBenchmarkResult> benchmarkClassifier(
    FlutterTfliteImageClassificationEngine engine, Uint8List image, {
    int warmupIterations = 3,
    int iterations = 20,
}) async {
  if (warmupIterations < 0 || iterations < 1 ||
      warmupIterations + iterations > 10000) {
    throw ArgumentError('Invalid benchmark iteration count');
  }
  final samples = <double>[];
  for (var i = 0; i < warmupIterations + iterations; i++) {
    final timer = Stopwatch()..start();
    final result = await engine.classifyBytes(image);
    timer.stop();
    if (!result.isSuccess) {
      throw StateError(result.error ?? 'Benchmark classification failed');
    }
    if (i >= warmupIterations) samples.add(timer.elapsedMicroseconds / 1000.0);
  }
  return VisionBenchmarkResult._(samples);
}
