import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:flutter_tflite_image_classification_engine/industrial_vision.dart';

VisionObservation item(int x, {String label='A', double confidence=.99}) =>
  VisionObservation(VisionBox(x,10,x+4,14),label,confidence);

void main() {
  test('separate foreground objects and crop', () async {
    final bg=img.Image(width:40,height:30);
    final frame=img.Image.from(bg);
    for(final x in [3,25]) {
      for(var y=5;y<10;y++) {
        for(var u=x;u<x+5;u++) {
          frame.setPixelRgb(u,y,255,255,255);
        }
      }
    }
    final detector=ReferenceBeltDetector(bg,minArea:10,padding:0);
    expect(detector.detect(bg),isEmpty);
    final boxes=detector.detect(frame);
    expect(boxes.length,2);
    expect(boxes.first.width,5);
    expect(boxes.first.crop(frame).height,5);
    final observations=await classifyBeltFrame(frame,detector,
      (_) async => (label:'A',confidence:.99));
    expect(observations.length,2);
  });
  test('counts a track only once across repeated crossings', () {
    final counter=LineCrossingCounter(line:20,deadBand:1,maxDistance:40);
    expect(counter.update([item(5)]),isEmpty);
    final events=counter.update([item(24)]);
    expect(events.single.label,'A');
    counter.update([item(5)]);
    counter.update([item(24)]);
    expect(counter.total,1);
    expect(counter.counts,{'A':1});
    counter.reset();
    expect(counter.total,0);
  });
  test('no count when first observed after line', () {
    final counter=LineCrossingCounter(line:20);
    counter.update([item(25)]);
    counter.update([item(30)]);
    expect(counter.total,0);
  });
  test('direction and confidence gate', () {
    final counter=LineCrossingCounter(line:20,direction:CountingDirection.negative);
    counter.update([item(30,confidence:.2)]);
    final events=counter.update([item(5,confidence:.2)]);
    expect(events.single.label,'UNKNOWN');
    expect(events.single.direction,CountingDirection.negative);
  });
  test('embedding matching rejects ambiguity and invalid dimensions', () {
    final index=EmbeddingIndex();
    index.add('A',[1,0]);
    index.add('B',[0,1]);
    expect(index.match([1,0])?.label,'A');
    expect(index.match([1,1],minSimilarity:.5),isNull);
    expect(()=>index.match([1,2,3]),throwsArgumentError);
    index.remove('A');
    expect(index.match([1,0]),isNull);
  });
  test('image quality on uniform image', () {
    final im=img.Image(width:10,height:10);
    final metrics=ImageQualityMetrics.measure(im);
    expect(metrics.contrast,0);
    expect(metrics.sharpness,0);
  });
}
