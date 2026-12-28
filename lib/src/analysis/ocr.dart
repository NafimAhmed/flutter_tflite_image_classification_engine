import 'dart:io';
import 'dart:typed_data';

import 'package:google_mlkit_text_recognition/google_mlkit_text_recognition.dart';

/// Allows alternate offline OCR providers (e.g. a Bengali-capable Tesseract
/// adapter) without coupling PDF analysis to one recognizer.
typedef OcrImageReader = Future<String> Function(Uint8List encodedImage);

/// ML Kit Latin OCR on Android/iOS. Bengali script is not supported.
class OcrEngine {
  const OcrEngine({this.maxImageBytes = 20 * 1024 * 1024});

  final int maxImageBytes;

  Future<String> recognizeFile(File image) async {
    if (!Platform.isAndroid && !Platform.isIOS) {
      throw UnsupportedError('ML Kit OCR requires Android or iOS.');
    }
    if (maxImageBytes <= 0 || await image.length() > maxImageBytes) {
      throw const FormatException('Image exceeds configured file size.');
    }
    final recognizer = TextRecognizer(script: TextRecognitionScript.latin);
    try {
      return (await recognizer.processImage(InputImage.fromFilePath(image.path))).text;
    } finally {
      await recognizer.close();
    }
  }

  /// Accepts encoded PNG or JPEG, not raw pixels.
  Future<String> recognizeBytes(Uint8List encodedImage) async {
    if (maxImageBytes <= 0 || encodedImage.length > maxImageBytes) {
      throw const FormatException('Image exceeds configured file size.');
    }
    final png = encodedImage.length >= 8 &&
      encodedImage[0] == 0x89 && encodedImage[1] == 0x50 &&
      encodedImage[2] == 0x4e && encodedImage[3] == 0x47;
    final jpeg = encodedImage.length >= 3 &&
      encodedImage[0] == 0xff && encodedImage[1] == 0xd8 && encodedImage[2] == 0xff;
    if (!png && !jpeg) {
      throw const FormatException('OCR bytes must be a PNG or JPEG image.');
    }
    final dir = await Directory.systemTemp.createTemp('flutter_ai_ocr_');
    try {
      final file = await File('${dir.path}/input.${png ? 'png' : 'jpg'}').writeAsBytes(encodedImage);
      return await recognizeFile(file);
    } finally {
      await dir.delete(recursive: true);
    }
  }
}
