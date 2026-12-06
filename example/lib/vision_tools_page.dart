import 'dart:typed_data';

import 'package:flutter/material.dart';
import 'package:flutter_tflite_image_classification_engine/industrial_vision.dart';
import 'package:image/image.dart' as img;
import 'package:image_picker/image_picker.dart';

class ImageQualityPage extends StatefulWidget {
  const ImageQualityPage({super.key});
  @override
  State<ImageQualityPage> createState() => _ImageQualityPageState();
}

class _ImageQualityPageState extends State<ImageQualityPage> {
  Uint8List? _preview;
  ImageQualityMetrics? _metrics;
  String? _error;
  bool _busy = false;

  Future<void> _pick(ImageSource source) async {
    setState(() { _busy = true; _error = null; });
    try {
      final file = await ImagePicker().pickImage(source: source, maxWidth: 1280, maxHeight: 1280);
      if (file == null || !mounted) return;
      final bytes = await file.readAsBytes();
      final image = img.decodeImage(bytes);
      if (image == null) throw const FormatException('Unsupported image');
      final upright = img.bakeOrientation(image);
      final metrics = ImageQualityMetrics.measure(upright);
      if (!mounted) return;
      setState(() { _preview = bytes; _metrics = metrics; });
    } catch (e) {
      if (mounted) setState(() => _error = e.toString());
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final metrics = _metrics;
    return Scaffold(appBar: AppBar(title: const Text('Image quality lab')),
      body: SafeArea(child: ListView(padding: const EdgeInsets.all(16), children: [
        Text('Inspect the input, not just the prediction', style: Theme.of(context).textTheme.headlineSmall),
        const SizedBox(height: 8),
        const Text('Brightness, contrast and Laplacian variance help identify capture problems. They are diagnostics, not universal pass/fail thresholds.'),
        const SizedBox(height: 12),
        Card(clipBehavior: Clip.antiAlias, child: SizedBox(height: 250, child:
          _preview == null ? const Center(child: Icon(Icons.image_search, size: 64))
            : Image.memory(_preview!, fit: BoxFit.contain))),
        Wrap(spacing: 8, runSpacing: 8, children: [
          FilledButton.icon(onPressed: _busy ? null : () => _pick(ImageSource.camera),
            icon: const Icon(Icons.camera_alt), label: const Text('Camera')),
          OutlinedButton.icon(onPressed: _busy ? null : () => _pick(ImageSource.gallery),
            icon: const Icon(Icons.photo_library), label: const Text('Gallery')),
        ]),
        if (_busy) const LinearProgressIndicator(),
        if (_error != null) Text(_error!),
        if (metrics != null) ...[
          _MetricCard('Brightness', metrics.brightness, 'Mean luminance (0–255 for 8-bit images)'),
          _MetricCard('Contrast', metrics.contrast, 'Standard deviation of luminance'),
          _MetricCard('Sharpness', metrics.sharpness, 'Laplacian variance; depends on scene and resolution'),
        ],
      ])));
  }
}

class _MetricCard extends StatelessWidget {
  const _MetricCard(this.title, this.value, this.detail);
  final String title, detail;
  final double value;
  @override
  Widget build(BuildContext context) => Card(child: Padding(
    padding: const EdgeInsets.all(16),
    child: Column(crossAxisAlignment: CrossAxisAlignment.start, children: [
      Text(title, style: Theme.of(context).textTheme.titleMedium),
      Text(value.toStringAsFixed(2), style: Theme.of(context).textTheme.headlineMedium),
      Text(detail),
    ]),
  ));
}

class EmbeddingDemoPage extends StatefulWidget {
  const EmbeddingDemoPage({super.key});
  @override
  State<EmbeddingDemoPage> createState() => _EmbeddingDemoPageState();
}

class _EmbeddingDemoPageState extends State<EmbeddingDemoPage> {
  final _index = EmbeddingIndex();
  final _label = TextEditingController(text: 'Item A');
  final _vector = TextEditingController(text: '1, 0, 0');
  final _query = TextEditingController(text: '0.95, 0.1, 0');
  final _labels = <String>{};
  String _message = 'Add reference vectors or load the synthetic example.';

  List<double> _parse(String text) =>
    text.split(',').map((s) => double.parse(s.trim())).toList();

  void _act(VoidCallback action) {
    try { setState(action); }
    catch (e) { setState(() => _message = e.toString()); }
  }

  @override
  void dispose() {
    _label.dispose(); _vector.dispose(); _query.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) => Scaffold(
    appBar: AppBar(title: const Text('Embedding similarity lab')),
    body: SafeArea(child: ListView(padding: const EdgeInsets.all(16), children: [
      Text('Reference vector matching', style: Theme.of(context).textTheme.headlineSmall),
      const SizedBox(height: 8),
      const Text('This demo works with manually supplied or synthetic vectors. Image embedding extraction and persistent storage are not included. Real vectors must come from the same embedding model and preprocessing.'),
      const SizedBox(height: 12),
      OutlinedButton(onPressed: () => _act(() {
        for (final label in _labels) { _index.remove(label); }
        _labels.clear();
        _index.add('Item A', [1,0,0]); _index.add('Item B', [0,1,0]);
        _labels.addAll(['Item A','Item B']);
        _query.text = '0.95, 0.1, 0';
        _message = 'Loaded synthetic references.';
      }), child: const Text('Load synthetic example')),
      const SizedBox(height: 12),
      TextField(controller: _label, decoration: const InputDecoration(labelText: 'Reference label')),
      TextField(controller: _vector, decoration: const InputDecoration(labelText: 'Reference vector (comma-separated)')),
      FilledButton(onPressed: () => _act(() {
        final label = _label.text.trim();
        _index.add(label, _parse(_vector.text)); _labels.add(label);
        _message = 'Reference added: $label';
      }), child: const Text('Register vector')),
      Wrap(spacing: 8, children: [
        for (final label in _labels) InputChip(label: Text(label),
          onDeleted: () => _act(() {
            _index.remove(label); _labels.remove(label);
            _message = 'Removed $label';
          })),
      ]),
      const Divider(),
      TextField(controller: _query, decoration: const InputDecoration(labelText: 'Query vector (comma-separated)')),
      FilledButton.icon(onPressed: () => _act(() {
        final match = _index.match(_parse(_query.text));
        _message = match == null ? 'No confident match (unknown / ambiguous)'
          : '${match.label} • cosine similarity ${match.similarity.toStringAsFixed(4)}';
      }), icon: const Icon(Icons.search), label: const Text('Find matching reference')),
      Card(child: Padding(padding: const EdgeInsets.all(16), child: Text(_message))),
    ])),
  );
}
