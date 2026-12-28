import 'dart:typed_data';

import 'package:excel_community/excel_community.dart' as xlsx;
import 'package:flutter_test/flutter_test.dart';
import 'package:flutter_tflite_image_classification_engine/ai_engine.dart';

void main() {
  test('numeric stats skip blanks, strings and formulas by default', () {
    final table = AnalysisTable(name: 'Sales', rows: [
      ['Amount'], [10], [20.0], [null], ['30'], ['=SUM(A2:A3)'],
    ]);
    final stats = table.summarizeColumn(0);
    expect(stats.count, 2);
    expect(stats.excluded, 3);
    expect(stats.sum, 30);
    expect(stats.mean, 15);
    expect(stats.median, 15);
    expect(stats.populationStdDev, 5);
    expect(table.summarizeColumn(0, parseNumericStrings: true).sum, 60);
    expect(() => table.timeSeriesColumn(0), throwsFormatException);
    expect(NumericSummary.fromValues([]).mean, isNull);
  });

  test('reads actual XLSX bytes with typed columns', () async {
    final book = xlsx.Excel.createExcel();
    book.appendRow('Sheet1', [xlsx.TextCellValue('Month'), xlsx.TextCellValue('Sales')]);
    book.appendRow('Sheet1', [xlsx.TextCellValue('Jan'), xlsx.IntCellValue(10)]);
    book.appendRow('Sheet1', [xlsx.TextCellValue('Feb'), xlsx.DoubleCellValue(20.5)]);
    final sheets = await const ExcelAnalysisEngine().readBytes(Uint8List.fromList(book.save()!));
    expect(sheets.single.summarizeColumn(1).sum, closeTo(30.5, 1e-8));
  });

  test('linear and moving average forecasts are real calculations', () {
    const engine = SalesForecastEngine();
    final trend = engine.forecast([100, 120, 140, 160], periods: 2);
    expect(trend.predictions, [180, 200]);
    expect(trend.backtestMae, closeTo(0, 1e-8));
    final average = engine.forecast([10, 20, 30], periods: 2,
      method: ForecastMethod.movingAverage, window: 2);
    expect(average.predictions, [25, 27.5]);
    expect(() => engine.forecast([double.nan, 1]), throwsArgumentError);
  });

  test('PDF analysis preserves pages and rejects ambiguous tables', () {
    final pdf = PdfAnalysisResult([
      const PdfPageText(1, 'Item|Qty\nMug|10\nLid|20', PdfTextSource.embeddedText),
      const PdfPageText(2, '', PdfTextSource.unavailable),
    ]);
    expect(pdf.unreadablePages, [2]);
    expect(pdf.find('Mug').single.pageNumber, 1);
    expect(pdf.delimitedTable(pageNumber: 1, separator: '|')
      .summarizeColumn(1, parseNumericStrings: true).sum, 30);
    expect(() => pdf.delimitedTable(pageNumber: 1, separator: ','), throwsFormatException);
  });

  test('Q&A retrieves actual evidence, never calls model for unmatched questions', () async {
    var calls = 0;
    final qa = DocumentQaEngine(generator: (prompt) async {
      calls++;
      expect(prompt, contains('Mug: 12'));
      expect(prompt, contains('page 1'));
      return '12 [1]';
    });
    qa.addText('page 1', 'Mug: 12');
    qa.addText('page 2', 'Lid: 30');
    final answer = await qa.ask('Mug quantity?');
    expect(answer.answer, '12 [1]');
    expect(answer.generated, true);
    expect(answer.evidence.single.source, 'page 1');
    expect((await qa.ask('unicorn')).generated, false);
    expect(calls, 1);
  });

  test('retrieval without model and bounded index', () async {
    final qa = DocumentQaEngine(maxChunks: 1);
    qa.addText('doc', 'Sales 42');
    expect(() => qa.addText('other', 'Sales 43'), throwsStateError);
    final result = await qa.ask('Sales');
    expect(result.generated, false);
    expect(result.answer, contains('Sales 42'));
    expect(qa.indexedChunks, 1);
    expect(() => OllamaLocalGenerator(model: 'qwen',
      endpoint: Uri.parse('http://example.com/api/generate')), throwsArgumentError);
  });
}
