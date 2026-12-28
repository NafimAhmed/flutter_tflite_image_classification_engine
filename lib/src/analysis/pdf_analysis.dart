import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';
import 'dart:ui' as ui;

import 'package:pdfrx/pdfrx.dart' as pdf;

import 'ocr.dart';
import 'table_analysis.dart';

enum PdfTextSource { embeddedText, ocr, unavailable }

class PdfPageText {
  const PdfPageText(this.pageNumber, this.text, this.source);
  final int pageNumber;
  final String text;
  final PdfTextSource source;
}

class PdfAnalysisResult {
  PdfAnalysisResult(Iterable<PdfPageText> pages) : pages = List.unmodifiable(pages);
  final List<PdfPageText> pages;
  String get fullText => pages.map((p) => p.text).join('\n\n');
  List<int> get unreadablePages => pages.where((p) => p.text.trim().isEmpty)
      .map((p) => p.pageNumber).toList();
  int get wordCount => fullText.trim().isEmpty ? 0 : fullText.trim().split(RegExp(r'\s+')).length;

  List<PdfPageText> find(String query) {
    if (query.trim().isEmpty) throw ArgumentError('Query cannot be empty.');
    return pages.where((p) => p.text.toLowerCase().contains(query.trim().toLowerCase())).toList();
  }

  /// Use only for a PDF whose extracted lines contain a real, consistent delimiter.
  /// This is not automatic PDF table reconstruction. Inspect rows before calculating.
  AnalysisTable delimitedTable({required int pageNumber, required Pattern separator}) {
    final page = pages.firstWhere((p) => p.pageNumber == pageNumber);
    final rows = page.text.split(RegExp(r'\r?\n')).where((line) => line.trim().isNotEmpty)
      .map((line) => line.trim().split(separator).map((cell) => cell.trim()).toList()).toList();
    if (rows.isEmpty || rows.first.length < 2 ||
        rows.any((row) => row.length != rows.first.length)) {
      throw const FormatException('Page does not contain a rectangular delimited table.');
    }
    return AnalysisTable(name: 'PDF page $pageNumber', rows: rows);
  }
}

class PdfAnalysisEngine {
  const PdfAnalysisEngine({
    this.ocr,
    this.maxPages = 100,
    this.maxFileBytes = 30 * 1024 * 1024,
    this.renderMaxDimension = 2000,
  });

  /// Set to OcrEngine().recognizeBytes or an alternative image OCR provider.
  final OcrImageReader? ocr;
  final int maxPages, maxFileBytes, renderMaxDimension;

  Future<PdfAnalysisResult> readFile(File file, {bool forceOcr = false}) async {
    if (await file.length() > maxFileBytes) throw const FormatException('PDF too large.');
    return readBytes(await file.readAsBytes(), forceOcr: forceOcr);
  }

  Future<PdfAnalysisResult> readBytes(Uint8List bytes, {bool forceOcr = false}) async {
    if (maxPages <= 0 || maxFileBytes <= 0 ||
        renderMaxDimension < 256 || renderMaxDimension > 4096) {
      throw ArgumentError('Invalid PDF limits.');
    }
    if (bytes.length > maxFileBytes) throw const FormatException('PDF too large.');
    if (forceOcr && ocr == null) throw ArgumentError('forceOcr requires an OCR provider.');
    await pdf.pdfrxFlutterInitialize();
    final document = await pdf.PdfDocument.openData(bytes);
    try {
      if (document.pages.length > maxPages) {
        throw const FormatException('PDF exceeds configured page limit.');
      }
      final result = <PdfPageText>[];
      for (final page in document.pages) {
        var text = forceOcr ? '' : ((await page.loadText())?.fullText.trim() ?? '');
        var source = text.isEmpty ? PdfTextSource.unavailable : PdfTextSource.embeddedText;
        if (text.isEmpty && ocr != null) {
          final scale = renderMaxDimension / math.max(page.width, page.height);
          final rendered = await page.render(
            fullWidth: page.width * scale, fullHeight: page.height * scale,
            backgroundColor: 0xffffffff,
          );
          if (rendered == null) throw StateError('Could not render PDF page ${page.pageNumber}.');
          try {
            final image = await pdf.PdfImageExt(rendered).createImage();
            try {
              final png = await image.toByteData(format: ui.ImageByteFormat.png);
              if (png == null) throw StateError('Could not encode PDF page.');
              text = (await ocr!(png.buffer.asUint8List(png.offsetInBytes, png.lengthInBytes))).trim();
              source = text.isEmpty ? PdfTextSource.unavailable : PdfTextSource.ocr;
            } finally {
              image.dispose();
            }
          } finally {
            rendered.dispose();
          }
        }
        result.add(PdfPageText(page.pageNumber, text, source));
      }
      return PdfAnalysisResult(result);
    } finally {
      await document.dispose();
    }
  }
}
