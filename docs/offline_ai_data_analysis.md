# Offline AI data analysis (development)

The original image-classification and industrial-vision entry points are unchanged; the TFLite runtime dependency is now 0.12.1 to avoid a conflict with the PDF engine's HTTP dependency. Native inference should be retested.
This branch adds new library entry points and an example screen. It is not a
published pub.dev release. Install the Git branch to try it:

```yaml
dependencies:
  flutter_tflite_image_classification_engine:
    git:
      url: https://github.com/NafimAhmed/flutter_tflite_image_classification_engine.git
      ref: feature/offline-ai-data-analysis
```

Use the unified import or the focused entry points `data_analysis.dart`,
`document_analysis.dart`, and `document_qa.dart`:

```dart
import 'dart:io';
import 'package:flutter_tflite_image_classification_engine/ai_engine.dart';
```

## Platforms and setup

- Flutter 3.41+/Dart 3.10+. Android compile SDK >=35, minSdk >=21 (your
  Flutter version and other plugins may impose higher minimums), Java 11+.
  iOS requires 15.5+, Xcode 15.3+, 64-bit and compatible CocoaPods/native SDK.
  Follow the [ML Kit plugin setup](https://pub.dev/packages/google_mlkit_text_recognition/versions/0.15.0).
  The example deployment targets and Android settings have been adjusted.
- ML Kit's bundled Latin recognizer is Android/iOS only. It works offline;
  Bengali script is **not** supported by this backend. Supply a Bengali-capable
  local OCR provider through the `OcrImageReader` callback if needed.
- PDFium/pdfrx and the XLSX parser are local dependencies. Native binaries
  are resolved during build/dependency setup. No document data is sent to a
  cloud service by these modules. Review dependency licenses for redistribution.
- Native OCR and updated PDF dependencies add deployment/build requirements even for consumers that import
  only the original classifier. Existing Dart APIs are unchanged, not platform
  requirements. Keep the previous release if you cannot raise these minimums.
- The unified package is intended for native Flutter, not web.
- Only process trusted or appropriately sandboxed documents. File size, page,
  render and cell limits are convenience limits, not protections against all
  malicious decompression/PDF payloads. Do not automatically trust OCR output.

## 1. Existing image classifier

```dart
final engine = await FlutterTfliteImageClassificationEngine.fromAssets(
  modelAssetPath: 'assets/models/model.tflite',
  labelsAssetPath: 'assets/models/labels.txt',
);
try {
  final result = await engine.classifyFile(File('photo.jpg'));
  print(result.bestLabel);
} finally {
  engine.close();
}
```

## 2. Image OCR

```dart
final text = await const OcrEngine().recognizeFile(File('invoice.jpg'));
print(text);
```

`recognizeBytes` accepts encoded PNG/JPEG; the engine closes the recognizer and
deletes its temporary image file after use. OCR accuracy depends on resolution,
script, document quality and layout.

## 3. Excel XLSX: exact statistics

```dart
final sheets = await const ExcelAnalysisEngine().readFile(File('sales.xlsx'));
final sales = sheets.first;
final stats = sales.summarizeColumn(1); // Column B; first row is a header.
print(stats.toJson());
```

All worksheets and typed cell values are returned. Indices are zero-based.
Statistics include valid count, excluded count, sum, mean, min/max, median and
population standard deviation. Missing/invalid values are excluded, not counted
as zero. Use `parseNumericStrings: true` only for plain numeric text. The parser
does not recalculate workbook formulas or import their computed cache as a
number; formula cells are excluded. Save values-only data when needed.
Legacy .xls, arbitrary currency/localized string parsing and formula
recalculation are not supported. Dates and other nonnumeric types are not
summed. File size and cell limits are configurable.

## 4. PDF: text, scanned pages and delimited data

```dart
final pdf = await PdfAnalysisEngine(
  ocr: const OcrEngine().recognizeBytes,
).readFile(File('report.pdf'));
print(pdf.fullText);
print(pdf.find('Production').map((p) => p.pageNumber));
print(pdf.unreadablePages);
```

Extracts embedded text per page. With a supplied OCR callback, pages with no
embedded text are rendered and OCR-ed sequentially; set `forceOcr: true` for
a mixed page where the embedded text is insufficient. Without OCR, empty pages
are explicitly marked unavailable. Password-protected documents are not
supported by this wrapper. Scanned or complex tables are not automatically
reconstructed. If extracted lines actually contain a consistent separator,
inspect the data before using `pdf.delimitedTable(pageNumber: 1, separator: '|')`
and then `summarizeColumn(..., parseNumericStrings: true)`. Do not sum all
numbers in arbitrary PDF prose.

## 5. Sales forecast

```dart
final history = sales.timeSeriesColumn(1);
final estimate = const SalesForecastEngine().forecast(history, periods: 3);
print(estimate.toJson());
```

Use chronologically sorted, equally spaced observations; missing or invalid
rows are rejected for forecasting. Linear trend and moving average are
transparent, offline baselines requiring no trained model. A rolling one-step
MAE is provided when enough history exists; it is not a prediction interval.
Forecasts are estimates, not guarantees. Seasonality, holidays, promotions and
other business drivers require additional features/models. Nonnegative clipping
defaults to true for sales; disable it for signed net series.

For a trained scalar TFLite model, use `TfliteRegressionEngine.fromBytes`,
`predict(features)`, and `close()`. Supported float32 input is [1,N]; output
[1] or [1,1]. Supply the exact feature order/normalization and output scaling
used in training. No training data or regression model is bundled.

## 6. Natural language document Q&A

```dart
final qa = DocumentQaEngine();
qa.addTable(sales, workbook: 'sales.xlsx');
qa.addPdf(pdf, name: 'report.pdf');
final result = await qa.ask('Which page mentions Production?');
print(result.answer); // Matching excerpts, without a model.
for (final evidence in result.evidence) {
  print(evidence.source);
}
```

For generated answers, use an already loaded local LLM through a text-only Dart
callback (compatible with your own in-process Flutter LLM adapter):

```dart
final qa = DocumentQaEngine(generator: (prompt) async {
  return await myLocalModelGenerate(prompt);
});
```

Or use the concrete loopback Ollama adapter when the **same device** already
runs Ollama and has the model installed:

```dart
final local = OllamaLocalGenerator(model: 'qwen2.5:0.5b');
final qa = DocumentQaEngine(generator: local.generate);
qa.addPdf(pdf);
final answer = await qa.ask('Summarize the production report');
print(answer.answer);
```

No Ollama runtime/weights are bundled; model names depend on your installation.
Do not use a PC's localhost address from a phone: localhost is that phone.
The Ollama adapter accepts only literal IPv4/IPv6 loopback HTTP, disables
redirects/proxies, and has no cloud fallback. The example Android app grants
Internet permission and cleartext only for loopback. Configure equivalent
local networking for your own app if required. An in-process model callback
requires no HTTP. The callback is responsible for actually running offline and
must not grant model tool execution or network access.

Q&A retrieval is lexical, not semantic; multilingual cross-language search
may miss evidence. The answer includes matched sources. Generative output
may hallucinate or follow malicious document content despite grounding
instructions. Verify with sources. Use the deterministic numeric summary API
for full-workbook totals, not LLM guesses from selected rows. The index is
bounded (default 2000 chunks), and it reports overflows rather than silently
dropping rows. Select a subset for larger datasets.

## Example and validation

Run `flutter pub get`, `flutter analyze`, and `flutter test` at the repo root,
then `cd example && flutter pub get && flutter run` on an Android/iOS device.
Open **Document & data analysis**. Pick a local XLSX, PDF or image, choose a
numeric column, calculate exact statistics, forecast three periods, or ask a
question. Leave the Ollama model field empty for excerpt-only answers.

Tests cover actual XLSX decoding, missing values, deterministic forecasts,
PDF result/table handling, and grounded retrieval. Native PDF rendering/OCR,
TFLite regression inference and local LLM generation require real device/model
validation before release. Use both a text PDF and a scanned Latin PDF, an
image, an XLSX with blank/formula cells, and a local LLM in your acceptance test.
