import 'dart:math' as math;

enum ForecastMethod { linearTrend, movingAverage }

class SalesForecast {
  SalesForecast({required this.method, required Iterable<double> predictions,
    required this.trainingCount, required this.backtestMae})
      : predictions = List.unmodifiable(predictions);

  final ForecastMethod method;
  final List<double> predictions;
  final int trainingCount;
  /// One-step rolling backtest MAE; null if no holdout is possible.
  final double? backtestMae;

  Map<String, Object?> toJson() => {
    'method': method.name, 'predictions': predictions,
    'trainingCount': trainingCount, 'backtestMae': backtestMae,
  };
}

/// Baseline for equally spaced, chronological numeric observations.
/// It is not a seasonal model or a guarantee of future sales.
class SalesForecastEngine {
  const SalesForecastEngine();

  SalesForecast forecast(List<num> history, {
    int periods = 3,
    ForecastMethod method = ForecastMethod.linearTrend,
    int window = 3,
    bool nonNegative = true,
  }) {
    if (periods < 1 || periods > 365 || window < 1 || history.length < 2 ||
        history.length > 100000) {
      throw ArgumentError('Need 2–100000 observations, a positive window and 1–365 future periods.');
    }
    final data = history.map((v) => v.toDouble()).toList();
    if (data.any((v) => !v.isFinite)) throw ArgumentError('History must be finite.');
    final minimum = method == ForecastMethod.linearTrend ? 2 : window;
    if (data.length < minimum) throw ArgumentError('Not enough observations for method.');
    double clip(double value) {
      if (!value.isFinite) throw const FormatException('Forecast exceeds numeric range.');
      return nonNegative ? math.max(0.0, value) : value;
    }
    List<double> predict(List<double> values, int horizon) {
      if (method == ForecastMethod.movingAverage) {
        final rolling = values.sublist(values.length - window);
        final result = <double>[];
        for (var i = 0; i < horizon; i++) {
          final next = clip(rolling.fold(0.0, (a, b) => a + b) / window);
          result.add(next);
          rolling.removeAt(0);
          rolling.add(next);
        }
        return result;
      }
      final center = (values.length - 1) / 2;
      var mean = 0.0;
      for (final value in values) {
        mean += value / values.length;
      }
      var covariance = 0.0, variance = 0.0;
      for (var i = 0; i < values.length; i++) {
        final dx = i - center;
        covariance += dx * (values[i] - mean);
        variance += dx * dx;
      }
      final slope = covariance / variance;
      return List.generate(horizon, (i) => clip(mean + slope * (values.length + i - center)));
    }
    // Evaluate the last at most 20 points, without looking at future values.
    final start = math.max(minimum, data.length - 20);
    var errors = 0.0;
    for (var i = start; i < data.length; i++) {
      errors += (data[i] - predict(data.sublist(0, i), 1).single).abs();
    }
    final mae = start < data.length ? errors / (data.length - start) : null;
    if (mae != null && !mae.isFinite) throw const FormatException('Backtest exceeds numeric range.');
    return SalesForecast(method: method, predictions: predict(data, periods),
      trainingCount: data.length, backtestMae: mae);
  }
}
