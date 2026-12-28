import 'package:flutter_test/flutter_test.dart';
import 'package:flutter_tflite_image_classification_engine/flutter_tflite_image_classification_engine.dart';

void main() {
  test('prediction preserves label, confidence and serialized values', () {
    const prediction = TflitePrediction(index: 2, label: 'Mango', confidence: 0.875);
    expect(prediction.label, 'Mango');
    expect(prediction.confidencePercent, '87.50%');
    expect(prediction.isAbove(0.8), isTrue);
    expect(prediction.isAbove(0.9), isFalse);
    expect(prediction.toJson()['index'], 2);
  });

  test('NHWC and NCHW image tensor metadata detect dimensions', () {
    final nhwc = ModelInputInfo.fromTensor(
      shape: [1, 224, 224, 3], type: 'float32', layout: InputTensorLayout.nhwc,
    );
    expect(nhwc.width, 224);
    expect(nhwc.height, 224);
    expect(nhwc.channels, 3);
    final nchw = ModelInputInfo.fromTensor(
      shape: [1, 3, 128, 256], type: 'float32', layout: InputTensorLayout.nchw,
    );
    expect(nchw.width, 256);
    expect(nchw.height, 128);
    expect(nchw.channels, 3);
    expect(() => ModelInputInfo.fromTensor(
      shape: [1, 10], type: 'float32', layout: InputTensorLayout.nhwc,
    ), throwsUnsupportedError);
  });
}
