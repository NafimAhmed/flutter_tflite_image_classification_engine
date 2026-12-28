import 'dart:io';
import 'dart:typed_data';

import 'package:excel_community/excel_community.dart' as xlsx;
import 'package:flutter/foundation.dart';

import 'table_analysis.dart';

class ExcelAnalysisEngine {
  const ExcelAnalysisEngine({
    this.maxFileBytes = 20 * 1024 * 1024,
    this.maxCells = 250000,
  });

  final int maxFileBytes, maxCells;

  Future<List<AnalysisTable>> readFile(File file) async {
    if (await file.length() > maxFileBytes) {
      throw const FormatException('Workbook exceeds configured file size.');
    }
    return readBytes(await file.readAsBytes());
  }

  Future<List<AnalysisTable>> readBytes(Uint8List bytes) async {
    if (maxFileBytes < 1 || maxCells < 1) {
      throw ArgumentError('Workbook limits must be positive.');
    }
    if (bytes.length > maxFileBytes) {
      throw const FormatException('Workbook exceeds configured file size.');
    }
    return compute(_decodeWorkbook, (bytes, maxCells));
  }
}

List<AnalysisTable> _decodeWorkbook((Uint8List, int) args) {
  final workbook = xlsx.Excel.decodeBytes(args.$1);
  var remaining = args.$2;
  final tables = <AnalysisTable>[];
  for (final entry in workbook.tables.entries) {
    final sheet = entry.value;
    // Check dimensions before materializing rows.
    final cells = sheet.maxRows * sheet.maxColumns;
    if (cells > remaining) {
      throw const FormatException('Workbook exceeds configured cell limit.');
    }
    remaining -= cells;
    tables.add(AnalysisTable(name: entry.key, rows: xlsx.SheetDataExt(sheet).rows.map((row) =>
      row.map((cell) => _cellValue(cell?.value)))));
  }
  return List.unmodifiable(tables);
}

Object? _cellValue(xlsx.CellValue? value) => switch (value) {
  null => null,
  xlsx.IntCellValue() => value.value,
  xlsx.DoubleCellValue() => value.value,
  xlsx.BoolCellValue() => value.value,
  xlsx.TextCellValue() => value.value.toString(),
  xlsx.FormulaCellValue() => '=${value.formula}',
  _ => value.toString(),
};
