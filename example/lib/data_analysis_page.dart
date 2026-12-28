import 'dart:io';
import 'dart:convert';

import 'package:file_picker/file_picker.dart';
import 'package:flutter/material.dart';
import 'package:flutter_tflite_image_classification_engine/ai_engine.dart';

class DataAnalysisPage extends StatefulWidget {
  const DataAnalysisPage({super.key});

  @override
  State<DataAnalysisPage> createState() => _DataAnalysisPageState();
}

class _DataAnalysisPageState extends State<DataAnalysisPage> {
  final _question = TextEditingController();
  final _model = TextEditingController();
  bool _busy = false;
  String? _error, _fileName, _text, _answer;
  List<AnalysisTable> _tables = [];
  PdfAnalysisResult? _pdf;
  AnalysisTable? _table;
  int? _column;
  NumericSummary? _summary;
  SalesForecast? _forecast;
  List<DocumentEvidence> _evidence = [];
  bool _parseStrings = false;

  @override
  void dispose() {
    _question.dispose();
    _model.dispose();
    super.dispose();
  }

  Future<void> _run(Future<void> Function() action) async {
    if (_busy) return;
    setState(() { _busy = true; _error = null; });
    try {
      await action();
    } catch (error) {
      if (mounted) setState(() { _error = error.toString(); });
    } finally {
      if (mounted) setState(() { _busy = false; });
    }
  }

  Future<void> _pick() => _run(() async {
    final files = await FilePicker.platform.pickFiles(type: FileType.custom,
      allowedExtensions: ['xlsx', 'pdf', 'png', 'jpg', 'jpeg']);
    if (files == null || !mounted) return;
    final selected = files.files.single;
    final path = selected.path;
    if (path == null) throw StateError('File has no local path.');
    final file = File(path);
    final ext = selected.extension?.toLowerCase();
    if (ext == null) throw const FormatException('File extension unavailable.');
    var tables = <AnalysisTable>[];
    PdfAnalysisResult? pdf;
    String? text;
    switch (ext) {
      case 'xlsx':
        tables = await const ExcelAnalysisEngine().readFile(file);
        break;
      case 'pdf':
        pdf = await PdfAnalysisEngine(
          ocr: (Platform.isAndroid || Platform.isIOS) ? const OcrEngine().recognizeBytes : null,
        ).readFile(file);
        text = pdf.fullText;
        break;
      case 'png':
      case 'jpg':
      case 'jpeg':
        text = await const OcrEngine().recognizeFile(file);
        break;
      default:
        throw UnsupportedError('Unsupported file: $ext');
    }
    if (!mounted) return;
    setState(() {
      _fileName = selected.name;
      _tables = tables;
      _pdf = pdf;
      _text = text;
      _table = tables.isEmpty ? null : tables.first;
      _column = null;
      _summary = null;
      _forecast = null;
      _answer = null;
      _evidence = [];
    });
  });

  Future<void> _calculate({bool forecast = false}) => _run(() async {
    final table = _table!;
    final column = _column!;
    final summary = table.summarizeColumn(column, parseNumericStrings: _parseStrings);
    SalesForecast? prediction;
    if (forecast) {
      prediction = const SalesForecastEngine().forecast(
        table.timeSeriesColumn(column, parseNumericStrings: _parseStrings),
      );
    }
    if (mounted) setState(() { _summary = summary; _forecast = prediction; });
  });

  Future<void> _ask() => _run(() async {
    final model = _model.text.trim();
    final qa = DocumentQaEngine(generator: model.isEmpty ? null :
      OllamaLocalGenerator(model: model).generate);
    final fileName = _fileName ?? 'Document';
    final pdf = _pdf;
    if (pdf != null) {
      qa.addPdf(pdf, name: fileName);
    } else if (_text != null) {
      qa.addText(fileName, _text!);
    } else {
      for (final table in _tables) {
        qa.addTable(table, workbook: fileName);
      }
    }
    final result = await qa.ask(_question.text);
    if (mounted) setState(() {
      _answer = result.answer;
      _evidence = result.evidence;
    });
  });

  @override
  Widget build(BuildContext context) {
    final table = _table;
    final column = _column;
    final summary = _summary;
    final forecast = _forecast;
    final pdf = _pdf;
    const encoder = JsonEncoder.withIndent('  ');
    return Scaffold(
      appBar: AppBar(title: const Text('Document & data analysis')),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          FilledButton.icon(onPressed: _busy ? null : _pick,
            icon: const Icon(Icons.upload_file), label: const Text('Open XLSX, PDF or image')),
          if (_busy) const LinearProgressIndicator(),
          if (_error != null) Text(_error!, style: TextStyle(color: Theme.of(context).colorScheme.error)),
          if (_fileName != null) Text(_fileName!, style: Theme.of(context).textTheme.titleMedium),
          if (_text != null) ...[
            if (pdf != null) Text('${pdf.pages.length} pages • ${pdf.wordCount} words • Empty pages: ${pdf.unreadablePages.join(', ')}'),
            const Text('Extracted text (preview)'),
            SelectableText(_text!.length <= 5000 ? _text! : '${_text!.substring(0, 5000)}…'),
          ],
          if (_tables.isNotEmpty) ...[
            DropdownButton<AnalysisTable>(isExpanded: true, value: table,
              items: _tables.map((t) => DropdownMenuItem(value: t, child: Text(t.name))).toList(),
              onChanged: _busy ? null : (value) => setState(() {
                _table = value; _column = null; _summary = null; _forecast = null;
              })),
            if (table != null) ...[
              Text('${table.rows.length} rows • ${table.columnCount} columns'),
              const Text('The first row is treated as headers.'),
              DropdownButton<int>(isExpanded: true, value: column, hint: const Text('Select numeric column'),
                items: List.generate(table.columnCount, (i) =>
                  DropdownMenuItem(value: i, child: Text(
                    table.rows.isEmpty ? 'Column ${i + 1}' : '${i + 1}: ${table.cell(0, i) ?? '(blank)'}',
                  ))),
                onChanged: _busy ? null : (value) => setState(() {
                  _column = value; _summary = null; _forecast = null;
                })),
              CheckboxListTile(value: _parseStrings, title: const Text('Parse plain numeric text'),
                onChanged: _busy ? null : (value) => setState(() {
                  _parseStrings = value ?? false; _summary = null; _forecast = null;
                })),
              FilledButton(onPressed: _busy || column == null ? null : () => _calculate(),
                child: const Text('Calculate statistics')),
              OutlinedButton(onPressed: _busy || column == null ? null : () => _calculate(forecast: true),
                child: const Text('Forecast next 3 periods')),
              const Text('Forecast uses equally spaced, chronological data. Clean gaps and sort first.'),
            ],
          ],
          if (summary != null) SelectableText(encoder.convert(summary.toJson())),
          if (forecast != null) ...[
            const SizedBox(height: 12),
            Text('Linear trend • future estimates', style: Theme.of(context).textTheme.titleMedium),
            ...List.generate(forecast.predictions.length, (i) =>
              ListTile(title: Text('Period +${i + 1}'),
                trailing: Text(forecast.predictions[i].toStringAsFixed(2)))),
            if (forecast.backtestMae != null)
              Text('Rolling backtest MAE: ${forecast.backtestMae!.toStringAsFixed(2)}'),
          ],
          if (_fileName != null) ...[
            const Divider(),
            Text('Ask this document', style: Theme.of(context).textTheme.titleLarge),
            TextField(controller: _model, enabled: !_busy,
              decoration: const InputDecoration(labelText: 'Local Ollama model (optional)',
                helperText: 'Leave empty for source excerpts. Requires server on this device.')),
            TextField(controller: _question, enabled: !_busy,
              decoration: const InputDecoration(labelText: 'Question')),
            FilledButton(onPressed: _busy ? null : _ask, child: const Text('Ask')),
            if (_answer != null) SelectableText(_answer!),
            ..._evidence.map((e) => ExpansionTile(title: Text(e.source), children: [
              Padding(padding: const EdgeInsets.all(12), child: SelectableText(e.text)),
            ])),
          ],
        ],
      ),
    );
  }
}
