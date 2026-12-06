library;

import 'dart:convert';
import 'industrial_vision.dart';

/// Each line has independent track identities. Totals count crossings,
/// not unique physical products across multiple lines.
class MultiLineCountingSession {
  MultiLineCountingSession(Map<String, LineCrossingCounter> lines,
      {DateTime? startedAt})
      : lines = Map.unmodifiable(lines),
        startedAt = (startedAt ?? DateTime.now()).toUtc() {
    if (lines.isEmpty || lines.keys.any((k) => k.trim().isEmpty) ||
        lines.values.toSet().length != lines.length ||
        lines.values.any((counter) => counter.total != 0)) {
      throw ArgumentError('Provide distinct, fresh counters and nonempty line names');
    }
  }

  final Map<String, LineCrossingCounter> lines;
  final DateTime startedAt;
  DateTime? _lastFrame;
  DateTime? _endedAt;
  final List<CountingRecord> _history = [];
  List<CountingRecord> get history => List.unmodifiable(_history);

  /// Supply monotonically increasing timestamps and sequential observations.
  List<CountingRecord> update(List<VisionObservation> observations,
      {DateTime? timestamp}) {
    if (_endedAt != null) throw StateError('Session has ended');
    final at = (timestamp ?? DateTime.now()).toUtc();
    if (at.isBefore(_lastFrame ?? startedAt)) {
      throw ArgumentError('Frame timestamp moved backwards');
    }
    _lastFrame = at;
    final events = <CountingRecord>[];
    for (final entry in lines.entries) {
      for (final crossing in entry.value.update(observations)) {
        events.add(CountingRecord(entry.key, crossing.trackId,
          crossing.label, crossing.direction, at));
      }
    }
    _history.addAll(events);
    return List.unmodifiable(events);
  }

  void finish({DateTime? timestamp}) {
    if (_endedAt != null) return;
    final at = (timestamp ?? DateTime.now()).toUtc();
    if (at.isBefore(_lastFrame ?? startedAt)) {
      throw ArgumentError('End precedes last frame');
    }
    _endedAt = at;
  }

  Map<String, Map<String,int>> get counts =>
      {for (final entry in lines.entries) entry.key: entry.value.counts};

  double? crossingsPerMinute(String line, {DateTime? timestamp}) {
    final counter = lines[line];
    if (counter == null) throw ArgumentError('Unknown line: $line');
    final end = _endedAt ?? (timestamp ?? DateTime.now()).toUtc();
    if (end.isBefore(_lastFrame ?? startedAt)) {
      throw ArgumentError('Rate timestamp precedes last frame');
    }
    final seconds = end.difference(startedAt).inMicroseconds / 1000000;
    return seconds <= 0 ? null : counter.total * 60 / seconds;
  }

  Map<String, Object?> toJson() => {
    'schemaVersion': 1,
    'startedAt': startedAt.toIso8601String(),
    'endedAt': _endedAt?.toIso8601String(),
    'lastFrameAt': _lastFrame?.toIso8601String(),
    'counts': counts,
    'events': _history.map((e) => e.toJson()).toList(),
  };

  String encodeJson() => jsonEncode(toJson());

  String toCsv() {
    // Prefix spreadsheet formula-like fields to reduce CSV formula injection.
    String cell(Object value) {
      var text = value.toString();
      if (RegExp(r'^\s*[=+@-]|^[\t\r\n]').hasMatch(text)) text = "'$text";
      return '"${text.replaceAll('"', '""')}"';
    }
    return <List<Object>>[
      ['timestamp', 'line', 'trackId', 'label', 'direction'],
      for (final e in _history)
        [e.timestamp.toIso8601String(), e.line, e.trackId, e.label, e.direction.name],
    ].map((row) => row.map(cell).join(',')).join('\r\n');
  }
}

class CountingRecord {
  const CountingRecord(this.line, this.trackId, this.label, this.direction, this.timestamp);
  final String line, label;
  final int trackId;
  final CountingDirection direction;
  final DateTime timestamp;

  Map<String, Object> toJson() => {
    'line': line, 'trackId': trackId, 'label': label,
    'direction': direction.name, 'timestamp': timestamp.toIso8601String(),
  };
}
