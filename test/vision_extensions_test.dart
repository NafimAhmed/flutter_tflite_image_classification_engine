import 'dart:convert';
import 'dart:io';

import 'package:crypto/crypto.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:flutter_tflite_image_classification_engine/flutter_tflite_image_classification_engine.dart';
import 'package:flutter_tflite_image_classification_engine/industrial_vision.dart';
import 'package:flutter_tflite_image_classification_engine/vision_detection.dart';
import 'package:flutter_tflite_image_classification_engine/vision_assignment.dart';
import 'package:flutter_tflite_image_classification_engine/vision_reporting.dart';
import 'package:flutter_tflite_image_classification_engine/vision_storage.dart';

void main() {
  VisionObservation object(int x, {String label = 'A', double confidence = .9}) =>
    VisionObservation(VisionBox(x, 10, x+10, 20), label, confidence);

  test('Optimal assignment maximizes valid matches before cost', () {
    expect(minimumCostAssignment([[.1,.2],[.11,null]]),[1,0]);
    expect(minimumCostAssignment([[null],[.5],[.1]]),[null,null,0]);
    expect(minimumCostAssignment([[],[]]),[null,null]);
  });

  test('NMS is class-aware, stable and confidence-filtered', () {
    final objects = [object(0), object(1, confidence: .8),
      object(1, label: 'B'), object(40, confidence: .1)];
    expect(nonMaximumSuppression(objects).map((o) => o.label), ['A','B']);
    expect(nonMaximumSuppression(objects, classAgnostic: true).length, 1);
  });

  test('ROI restores original pixel coordinates', () async {
    final detector = regionOfInterest((image) async {
      expect(image.width, 30);
      return [VisionObservation(VisionBox(2,3,8,9),'A',.9)];
    }, VisionBox(20,10,50,40));
    final result = await detector(img.Image(width: 100,height: 100));
    expect(result.single.box.left, 22);
    expect(result.single.box.top, 13);
  });

  test('SSD normalized output maps into original frame pixels', () {
    final result = decodeSsdDetections(
      boxes: [[.25,.125,.75,.875],[0,0,1,1]], classes: [1,1], scores: [.9,.1],
      count: 2, frameWidth: 80, frameHeight: 40, labels: ['A'], classIndexOffset: 1);
    expect(result.single.box.left, 10);
    expect(result.single.box.top, 10);
    expect(result.single.box.right, 70);
    expect(result.single.box.bottom, 30);
    expect(result.single.label,'A');
  });

  test('Independent lines count crossings and report elapsed rate', () {
    final start = DateTime.utc(2026,1,1);
    final session = MultiLineCountingSession({
      'line 1': LineCrossingCounter(line: 20, associationStrategy: AssociationStrategy.optimal),
      'line 2': LineCrossingCounter(line: 40),
    }, startedAt: start);
    session.update([object(0)], timestamp: start);
    session.update([object(20)], timestamp: start.add(const Duration(seconds: 1)));
    session.update([object(40)], timestamp: start.add(const Duration(seconds: 2)));
    session.finish(timestamp: start.add(const Duration(minutes: 1)));
    expect(session.counts['line 1']!['A'], 1);
    expect(session.counts['line 2']!['A'], 1);
    expect(session.crossingsPerMinute('line 1'), 1);
    expect(session.history.length, 2);
    expect(jsonDecode(session.encodeJson())['schemaVersion'], 1);
    expect(session.toCsv(), contains('"line 2"'));
    expect(() => session.update([object(50)]), throwsStateError);
  });

  test('Embedding JSON snapshots restore and validate model identity', () async {
    final dir = await Directory.systemTemp.createTemp('vision-test');
    try {
      final file = File('${dir.path}/references.json');
      final index = EmbeddingIndex()..add('A',[1,0])..add('B',[0,1]);
      await EmbeddingSnapshot.save(file,index,modelId:'model-v1');
      final restored = await EmbeddingSnapshot.load(file,modelId:'model-v1');
      expect(restored.match([.99,.01])?.label,'A');
      await expectLater(EmbeddingSnapshot.load(file,modelId:'model-v2'),throwsFormatException);
      expect(() => EmbeddingIndex.fromJson({'A': [[1,0],[1]]}),throwsArgumentError);
    } finally { await dir.delete(recursive: true); }
  });

  test('Model store verifies bytes and rejects corrupt downloads', () async {
    final dir = await Directory.systemTemp.createTemp('model-test');
    try {
      final store = VerifiedModelStore(dir);
      // Header-only fixture: verifies storage, not interpreter compatibility.
      final bytes = [0,0,0,0,84,70,76,51,1];
      final digest = sha256.convert(bytes).toString();
      final file = await store.install(Stream.value(bytes),expectedSha256:digest);
      expect(await file.readAsBytes(),bytes);
      await file.writeAsBytes([1,2,3]);
      await expectLater(store.openVerified(digest),throwsStateError);
      await expectLater(store.install(Stream.value(bytes),
        expectedSha256: '0'*64),throwsStateError);
    } finally { await dir.delete(recursive: true); }
  });

  test('Options retain legacy defaults and preserve opt-in settings', () {
    const defaults = TfliteClassifierOptions();
    expect(defaults.autoQuantization,false);
    expect(defaults.minScoreMargin,0);
    final options = defaults.copyWith(autoQuantization:true,minScoreMargin:.15);
    expect(options.copyWith(topK:1).autoQuantization,true);
    expect(options.copyWith(topK:1).minScoreMargin,.15);
  });
}
