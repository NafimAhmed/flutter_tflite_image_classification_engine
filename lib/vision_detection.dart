/// Model-independent detection helpers. No native interpreter or model assets.
library;

import 'dart:math' as math;
import 'package:image/image.dart' as img;
import 'industrial_vision.dart';

/// Stable score ordering, class-aware by default. Boxes use frame pixels.
List<VisionObservation> nonMaximumSuppression(
  Iterable<VisionObservation> observations, {
  double iouThreshold = .5,
  double minConfidence = .25,
  int maxDetections = 100,
  bool classAgnostic = false,
}) {
  if (!iouThreshold.isFinite || iouThreshold < 0 || iouThreshold > 1 ||
      !minConfidence.isFinite || minConfidence < 0 || minConfidence > 1 ||
      maxDetections < 1) {
    throw ArgumentError('Invalid NMS configuration');
  }
  final sorted = observations.indexed.where((p) => p.$2.confidence >= minConfidence).toList()
    ..sort((a,b) {
      final order = b.$2.confidence.compareTo(a.$2.confidence);
      return order == 0 ? a.$1.compareTo(b.$1) : order;
    });
  final kept = <VisionObservation>[];
  for (final entry in sorted) {
    final candidate = entry.$2;
    if (kept.any((o) =>
        (classAgnostic || o.label == candidate.label) &&
        o.box.iou(candidate.box) > iouThreshold)) {
      continue;
    }
    kept.add(candidate);
    if (kept.length == maxDetections) break;
  }
  return List.unmodifiable(kept);
}

/// Wrap a detector to process a cropped ROI, restoring original coordinates.
VisionDetector regionOfInterest(VisionDetector detector, VisionBox roi) {
  return (img.Image frame) async {
    final cropped = roi.crop(frame);
    final results = await detector(cropped);
    return results.map((o) {
      final b = o.box;
      if (b.right > cropped.width || b.bottom > cropped.height) {
        throw ArgumentError('Detector returned a box outside ROI');
      }
      return VisionObservation(VisionBox(
        b.left + roi.left, b.top + roi.top,
        b.right + roi.left, b.bottom + roi.top), o.label, o.confidence);
    }).toList(growable: false);
  };
}

/// Decode already-extracted SSD-style postprocessed tensors.
/// Boxes must be normalized [ymin, xmin, ymax, xmax] in the original image
/// coordinates (direct resize only). Undo letterbox/crop before calling.
/// Does not run a model, identify output tensor order, or decode raw anchors.
List<VisionObservation> decodeSsdDetections({
  required List<List<num>> boxes,
  required List<num> classes,
  required List<num> scores,
  required int count,
  required int frameWidth,
  required int frameHeight,
  required List<String> labels,
  int classIndexOffset = 0,
  double minConfidence = .25,
}) {
  if (frameWidth <= 0 || frameHeight <= 0 || count < 0 ||
      count > math.min(boxes.length, math.min(classes.length, scores.length)) ||
      !minConfidence.isFinite || minConfidence < 0 || minConfidence > 1) {
    throw ArgumentError('Invalid SSD output dimensions/count');
  }
  final result = <VisionObservation>[];
  for (var i = 0; i < count; i++) {
    final score = scores[i].toDouble();
    final classId = classes[i];
    final b = boxes[i];
    if (!score.isFinite || score < 0 || score > 1 ||
        !classId.isFinite || classId != classId.round() ||
        b.length != 4 || b.any((v) => !v.isFinite)) {
      throw FormatException('Invalid SSD detection at index $i');
    }
    if (score < minConfidence) continue;
    final labelIndex = classId.toInt() - classIndexOffset;
    if (labelIndex < 0 || labelIndex >= labels.length) {
      throw FormatException('Class index $classId outside labels');
    }
    if (b[0] >= b[2] || b[1] >= b[3]) continue;
    final left = (b[1].clamp(0,1) * frameWidth).floor();
    final top = (b[0].clamp(0,1) * frameHeight).floor();
    final right = (b[3].clamp(0,1) * frameWidth).ceil();
    final bottom = (b[2].clamp(0,1) * frameHeight).ceil();
    if (right <= left || bottom <= top) continue;
    result.add(VisionObservation(VisionBox(left, top, right, bottom),
      labels[labelIndex], score));
  }
  return List.unmodifiable(result);
}
