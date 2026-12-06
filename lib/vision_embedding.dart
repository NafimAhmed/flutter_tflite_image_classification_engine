/// Optional image embedding inference using a compatible TFLite feature model.
library;

import 'dart:math' as math;
import 'dart:typed_data';
import 'flutter_tflite_image_classification_engine.dart';
import 'industrial_vision.dart';

/// Requires a single-image input and a single [1, N] or [N] feature vector
/// output. A classification model's probabilities are not general embeddings.
class TfliteImageEmbedder {
  TfliteImageEmbedder._(this._engine, this.modelId);

  final FlutterTfliteImageClassificationEngine _engine;

  /// Must identify the model bytes AND preprocessing configuration.
  final String modelId;

  int get dimension => _engine.outputInfo.outputSize;

  static Future<TfliteImageEmbedder> create({
    required TfliteModel model,
    required String modelId,
    TfliteClassifierOptions options = const TfliteClassifierOptions(),
  }) async {
    if (modelId.trim().isEmpty) throw ArgumentError('modelId required');
    final engine = await FlutterTfliteImageClassificationEngine.create(
      model: model,
      labels: TfliteLabels.list(const []),
      options: options.copyWith(
        topK: 1,
        minConfidence: 0,
        minScoreMargin: 0,
        outputActivation: OutputActivation.none,
        useSoftmax: false,
        modelValidationMode: ModelValidationMode.none,
      ),
    );
    try {
      final shape = engine.outputInfo.shape;
      if (!((shape.length == 1 && shape.first > 1) ||
            (shape.length == 2 && shape.first == 1 && shape.last > 1))) {
        throw UnsupportedError('Expected a single feature vector, got $shape');
      }
      final type = engine.outputInfo.type.toLowerCase();
      if (!type.contains('float') &&
          (engine.outputInfo.scale == null || engine.outputInfo.zeroPoint == null)) {
        throw UnsupportedError('Integer embeddings require quantization parameters');
      }
      return TfliteImageEmbedder._(engine, modelId);
    } catch (_) {
      engine.close();
      rethrow;
    }
  }

  /// Returns L2-normalized features without applying softmax or sigmoid.
  Future<List<double>> extract(Uint8List encodedImage) async {
    final result = await _engine.classifyBytes(encodedImage);
    if (!result.isSuccess) throw StateError(result.error ?? 'Embedding failed');
    final vector = result.rawScores;
    if (vector.length != dimension || vector.any((v) => !v.isFinite)) {
      throw StateError('Invalid embedding output');
    }
    final norm = math.sqrt(vector.fold<double>(0, (sum,v) => sum + v*v));
    if (norm == 0 || !norm.isFinite) throw StateError('Invalid embedding norm');
    return List.unmodifiable(vector.map((v) => v/norm));
  }

  /// Register a reference photo; repeat with independent views of the item.
  Future<void> register(EmbeddingIndex index, String label, Uint8List image) async {
    index.add(label, await extract(image));
  }

  Future<({String label, double similarity})?> recognize(
      EmbeddingIndex index, Uint8List image, {
      double minSimilarity = .8, double minMargin = .05,
    }) async {
    return index.match(await extract(image),
      minSimilarity: minSimilarity, minMargin: minMargin);
  }

  void close() => _engine.close();
}
