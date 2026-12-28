import 'dart:math' as math;

/// Immutable, rectangular or ragged data. Row/column indices are zero-based.
class AnalysisTable {
  AnalysisTable({required this.name, required Iterable<Iterable<Object?>> rows})
    : rows = List.unmodifiable(rows.map((row) => List<Object?>.unmodifiable(row)));

  final String name;
  final List<List<Object?>> rows;

  int get columnCount => rows.fold(0, (n, row) => math.max(n, row.length));
  Object? cell(int row, int column) =>
      column < rows[row].length ? rows[row][column] : null;

  /// Numeric cells only by default. Opt in to parsing plain numeric strings.
  /// Blank, formula, date, Boolean and nonfinite cells are excluded, not zero.
  List<double> numericColumn(int column, {
    int firstDataRow = 1,
    bool parseNumericStrings = false,
  }) {
    _validateColumn(column, firstDataRow);
    final result = <double>[];
    for (var i = firstDataRow; i < rows.length; i++) {
      final v = cell(i, column);
      final number = v is num ? v.toDouble() :
          parseNumericStrings && v is String ? double.tryParse(v.trim()) : null;
      if (number != null && number.isFinite) result.add(number);
    }
    return List.unmodifiable(result);
  }

  void _validateColumn(int column, int firstDataRow) {
    if (columnCount == 0) throw StateError('Table has no columns.');
    RangeError.checkValueInInterval(column, 0, columnCount - 1, 'column');
    RangeError.checkValueInInterval(firstDataRow, 0, rows.length, 'firstDataRow');
  }

  NumericSummary summarizeColumn(int column, {
    int firstDataRow = 1,
    bool parseNumericStrings = false,
  }) {
    final numbers = numericColumn(column,
      firstDataRow: firstDataRow, parseNumericStrings: parseNumericStrings);
    return NumericSummary.fromValues(numbers, excluded: rows.length - firstDataRow - numbers.length);
  }

  /// Preserves row order and rejects gaps instead of compressing a time series.
  List<double> timeSeriesColumn(int column, {
    int firstDataRow = 1,
    bool parseNumericStrings = false,
  }) {
    final values = numericColumn(column, firstDataRow: firstDataRow,
      parseNumericStrings: parseNumericStrings);
    if (values.length != rows.length - firstDataRow) {
      throw const FormatException('Time series contains missing or nonnumeric rows. Clean the series first.');
    }
    return values;
  }
}

class NumericSummary {
  const NumericSummary._(this.count, this.excluded, this.sum, this.mean,
    this.minimum, this.maximum, this.median, this.populationStdDev);

  final int count, excluded;
  final double sum;
  final double? mean, minimum, maximum, median, populationStdDev;

  factory NumericSummary.fromValues(Iterable<num> values, {int excluded = 0}) {
    if (excluded < 0) throw ArgumentError.value(excluded, 'excluded');
    final sorted = <double>[];
    for (final value in values) {
      final n = value.toDouble();
      if (!n.isFinite) {
        excluded++;
      } else {
        sorted.add(n);
      }
    }
    if (sorted.isEmpty) {
      return NumericSummary._(0, excluded, 0, null, null, null, null, null);
    }
    sorted.sort();
    // Welford's method for a numerically stable variance.
    var sum = 0.0, mean = 0.0, m2 = 0.0, count = 0;
    for (final n in sorted) {
      sum += n;
      count++;
      final delta = n - mean;
      mean += delta / count;
      m2 += delta * (n - mean);
    }
    final mid = count ~/ 2;
    final median = count.isOdd ? sorted[mid] : sorted[mid - 1] / 2 + sorted[mid] / 2;
    final stdDev = math.sqrt(math.max(0, m2 / count));
    if (![sum, mean, median, stdDev].every((n) => n.isFinite)) {
      throw const FormatException('Numeric range exceeds double precision.');
    }
    return NumericSummary._(count, excluded, sum, mean, sorted.first, sorted.last,
      median, stdDev);
  }

  Map<String, Object?> toJson() => {
    'count': count, 'excluded': excluded, 'sum': sum, 'mean': mean,
    'min': minimum, 'max': maximum, 'median': median,
    'populationStdDev': populationStdDev,
  };
}
