import 'dart:async';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter_tflite_image_classification_engine/flutter_tflite_image_classification_engine.dart';
import 'package:flutter_tflite_image_classification_engine/industrial_vision.dart';
import 'package:image/image.dart' as img;
import 'package:image_picker/image_picker.dart';

/// Fixed camera demo: the displayed image is exactly the processed frame.
/// Coordinates therefore need no preview/sensor scaling transformation.
class IndustrialVisionPage extends StatefulWidget {
  const IndustrialVisionPage({super.key, required this.engine, required this.cameras});
  final FlutterTfliteImageClassificationEngine engine;
  final List<CameraDescription> cameras;

  @override
  State<IndustrialVisionPage> createState() => _IndustrialVisionPageState();
}

class _IndustrialVisionPageState extends State<IndustrialVisionPage>
    with WidgetsBindingObserver {
  CameraController? _camera;
  bool _opening = false, _busy = false, _running = false;
  bool _closing = false;
  int _generation = 0;
  img.Image? _frame;
  Uint8List? _preview;
  ReferenceBeltDetector? _detector;
  LineCrossingCounter? _counter;
  List<VisionObservation> _observations = [];
  String? _error;
  String _lastEvent = 'No crossings yet';
  double _lineFraction = .5;
  double _threshold = 35, _confidence = .8;
  CountingAxis _axis = CountingAxis.x;
  CountingDirection _direction = CountingDirection.positive;
  int _latency = 0;
  DateTime _lastFrame = DateTime.fromMillisecondsSinceEpoch(0);
  final _picker = ImagePicker();

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) {
    if (state != AppLifecycleState.resumed && (_camera != null || _opening)) {
      unawaited(_closeCamera());
    }
  }

  Future<void> _openCamera() async {
    if (_opening || _closing || _busy || _camera != null) return;
    if (widget.cameras.isEmpty) {
      setState(() => _error = 'No camera available. Try the gallery workflow.');
      return;
    }
    setState(() {
      _opening = true; _error = null;
      _detector = null; _counter = null; _frame = null;
      _preview = null; _observations = []; _lastEvent = 'Capture an empty reference';
    });
    final generation = ++_generation;
    CameraController? controller;
    try {
      final description = widget.cameras.firstWhere(
        (c) => c.lensDirection == CameraLensDirection.back,
        orElse: () => widget.cameras.first,
      );
      final next = CameraController(description, ResolutionPreset.low,
        enableAudio: false, imageFormatGroup: Platform.isAndroid
          ? ImageFormatGroup.yuv420 : ImageFormatGroup.bgra8888);
      controller = next;
      await next.initialize();
      if (!mounted || generation != _generation) {
        await next.dispose();
        return;
      }
      _camera = next;
      await next.startImageStream((image) {
        final now = DateTime.now();
        if (!mounted || generation != _generation || _busy ||
            now.difference(_lastFrame).inMilliseconds < 100) return;
        _lastFrame = now;
        // Conversion is synchronous, before the camera can reuse plane buffers.
        try {
          final frame = _decodeCamera(image, description.sensorOrientation);
          unawaited(_process(frame, generation));
        } catch (e) {
          if (mounted) setState(() => _error = 'Camera format: $e');
        }
      });
      if (mounted && generation == _generation) setState(() {});
    } catch (e) {
      if (controller != null && generation == _generation) {
        if (identical(_camera, controller)) _camera = null;
        await controller.dispose();
      }
      if (mounted && generation == _generation) {
        setState(() => _error = 'Camera failed: $e');
      }
    } finally {
      if (mounted) setState(() => _opening = false);
    }
  }

  Future<void> _closeCamera() async {
    if (_closing) return;
    _closing = true;
    ++_generation;
    final camera = _camera;
    _camera = null;
    _running = false;
    if (mounted) setState(() {});
    try {
      if (camera != null) {
        if (camera.value.isStreamingImages) await camera.stopImageStream();
        await camera.dispose();
      }
    } catch (e) {
      if (mounted) setState(() => _error = 'Camera stop: $e');
    } finally {
      _closing = false;
      if (mounted) setState(() {});
    }
  }

  static img.Image _decodeCamera(CameraImage frame, int rotation) {
    final w = frame.width, h = frame.height;
    final image = img.Image(width: w, height: h);
    if (frame.format.group == ImageFormatGroup.yuv420 && frame.planes.length == 3) {
      final yPlane = frame.planes[0], uPlane = frame.planes[1], vPlane = frame.planes[2];
      int at(Plane plane, int x, int y) =>
          plane.bytes[y * plane.bytesPerRow + x * (plane.bytesPerPixel ?? 1)];
      int clip(double value) => value.round().clamp(0, 255).toInt();
      for (var y = 0; y < h; y++) {
        for (var x = 0; x < w; x++) {
          final l = at(yPlane, x, y).toDouble();
          final u = at(uPlane, x ~/ 2, y ~/ 2) - 128;
          final v = at(vPlane, x ~/ 2, y ~/ 2) - 128;
          image.setPixelRgb(x, y, clip(l + 1.402 * v),
            clip(l - .344136 * u - .714136 * v), clip(l + 1.772 * u));
        }
      }
    } else if (frame.format.group == ImageFormatGroup.bgra8888 && frame.planes.length == 1) {
      final p = frame.planes.first;
      for (var y = 0; y < h; y++) {
        for (var x = 0; x < w; x++) {
          final i = y * p.bytesPerRow + x * 4;
          image.setPixelRgb(x, y, p.bytes[i+2], p.bytes[i+1], p.bytes[i]);
        }
      }
    } else {
      throw UnsupportedError('Expected three-plane YUV420 or BGRA8888');
    }
    return _small(rotation == 0 ? image : img.copyRotate(image, angle: rotation));
  }

  static img.Image _small(img.Image image) {
    if (math.max(image.width, image.height) <= 480) return image;
    return image.width >= image.height
      ? img.copyResize(image, width: 480)
      : img.copyResize(image, height: 480);
  }

  Future<void> _pickFrame() async {
    if (_busy || _camera != null || _opening || _closing) return;
    final generation = _generation;
    setState(() { _busy = true; _error = null; });
    try {
      final picked = await _picker.pickImage(source: ImageSource.gallery);
      if (picked == null || !mounted || generation != _generation) return;
      final decoded = img.decodeImage(await picked.readAsBytes());
      if (decoded == null) throw FormatException('Cannot decode image');
      if (!mounted || generation != _generation) return;
      _busy = false;
      await _process(_small(img.bakeOrientation(decoded)), generation);
    } catch (e) {
      if (mounted) setState(() => _error = e.toString());
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }

  Future<void> _process(img.Image frame, int generation) async {
    if (_busy || !mounted || generation != _generation) return;
    _busy = true;
    final timer = Stopwatch()..start();
    try {
      var observations = <VisionObservation>[];
      var events = <CrossingEvent>[];
      final detector = _detector;
      final counter = _counter;
      if (_running && detector != null && counter != null) {
        observations = await classifyBeltFrame(frame, detector, (crop) async {
          final result = await widget.engine.classifyBytes(crop);
          if (!result.isSuccess) throw StateError(result.error ?? 'Classification failed');
          final confidence = result.bestConfidence ?? 0.0;
          return (label: result.isUnknown ? 'UNKNOWN' : result.bestLabel ?? 'UNKNOWN',
            confidence: confidence.clamp(0.0, 1.0).toDouble());
        });
        if (!mounted || generation != _generation) return;
        events = counter.update(observations);
      }
      if (!mounted || generation != _generation) return;
      final preview = Uint8List.fromList(img.encodeJpg(frame, quality: 85));
      setState(() {
        _frame = frame;
        _preview = preview;
        _observations = observations;
        _latency = timer.elapsedMilliseconds;
        _error = null;
        if (events.isNotEmpty) {
          _lastEvent = events.map((e) => '#${e.trackId} ${e.label}').join(' • ');
        }
      });
    } catch (e) {
      if (mounted && generation == _generation) {
        setState(() { _running = false; _error = 'Processing stopped: $e'; });
      }
    } finally {
      _busy = false;
      if (mounted && generation == _generation) setState(() {});
    }
  }

  void _reference() {
    final frame = _frame;
    if (frame == null || _busy || _running) return;
    setState(() {
      _detector = ReferenceBeltDetector(frame, threshold: _threshold.round());
      _counter = null;
      _observations = [];
      _lastEvent = 'Reference captured. Ready to start.';
      _error = null;
    });
  }

  void _start() {
    final frame = _frame;
    if (_detector == null || frame == null || _busy) return;
    setState(() {
      // A new session is intentional: do not carry stale identities over a pause.
      _counter = LineCrossingCounter(
        line: _lineFraction * (_axis == CountingAxis.x ? frame.width : frame.height),
        axis: _axis, direction: _direction, minConfidence: _confidence,
        associationStrategy: AssociationStrategy.optimal,
        maxDistance: math.max(frame.width, frame.height) * .25,
      );
      _observations = [];
      _lastEvent = 'No crossings yet';
      _running = true;
      _error = null;
    });
  }

  void _stop() {
    if (_busy) return;
    setState(() { _running = false; _observations = []; });
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    ++_generation;
    final camera = _camera;
    _camera = null;
    if (camera != null) {
      unawaited(camera.dispose().catchError((Object _) {}));
    }
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final frame = _frame;
    final counts = _counter?.counts ?? const <String, int>{};
    final locked = _running || _busy;
    return Scaffold(
      appBar: AppBar(title: const Text('Industrial vision lab')),
      body: SafeArea(child: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          Text('Fixed-camera detection & counting', style: Theme.of(context).textTheme.headlineSmall),
          const SizedBox(height: 6),
          const Text('Keep the camera fixed. Capture an empty belt first. Move separated objects across the yellow line. The bundled classifier recognizes fruit, not arbitrary factory products.'),
          const SizedBox(height: 16),
          Card(clipBehavior: Clip.antiAlias, child: frame == null || _preview == null
            ? const SizedBox(height: 220, child: Center(child: Text('Open camera or load an empty reference image')))
            : AspectRatio(aspectRatio: frame.width / frame.height, child: Stack(
                fit: StackFit.expand, children: [
                  Image.memory(_preview!, fit: BoxFit.fill, gaplessPlayback: true),
                  CustomPaint(painter: _BeltOverlay(frame.width, frame.height,
                    _observations, _lineFraction, _axis)),
                ],
              ))),
          if (_error != null) Padding(padding: const EdgeInsets.all(8),
            child: Text(_error!, style: TextStyle(color: Theme.of(context).colorScheme.error))),
          Wrap(spacing: 8, runSpacing: 8, children: [
            FilledButton.tonalIcon(
              onPressed: _opening || _closing || _busy ? null :
                _camera == null ? _openCamera : _closeCamera,
              icon: Icon(_camera == null ? Icons.videocam : Icons.videocam_off),
              label: Text(_camera == null ? 'Open camera' : 'Close camera')),
            OutlinedButton.icon(
              onPressed: _camera != null || _opening || _closing || _busy ? null : _pickFrame,
              icon: const Icon(Icons.photo_library_outlined), label: const Text('Load frame')),
            FilledButton.tonalIcon(
              onPressed: frame == null || locked ? null : _reference,
              icon: const Icon(Icons.center_focus_strong), label: const Text('Set empty reference')),
            FilledButton.icon(
              onPressed: _busy || _detector == null ? null : _running ? _stop : _start,
              icon: Icon(_running ? Icons.stop : Icons.play_arrow),
              label: Text(_running ? 'Stop' : 'Start new count')),
          ]),
          const SizedBox(height: 12),
          Text('${_detector == null ? "Reference needed" : "Reference ready"} • ${_running ? "Counting" : "Paused"} • ${_latency} ms/frame'),
          Card(child: Padding(padding: const EdgeInsets.all(16), child: Column(
            crossAxisAlignment: CrossAxisAlignment.start, children: [
              Text('Calibration', style: Theme.of(context).textTheme.titleLarge),
              Text('Counting line: ${(_lineFraction * 100).round()}%'),
              Slider(value: _lineFraction, min: .15, max: .85, onChanged: locked ? null :
                (v) => setState(() { _lineFraction = v; _counter = null; })),
              DropdownButtonFormField<CountingAxis>(
                value: _axis, decoration: const InputDecoration(labelText: 'Movement axis'),
                items: const [
                  DropdownMenuItem(value: CountingAxis.x, child: Text('Horizontal')),
                  DropdownMenuItem(value: CountingAxis.y, child: Text('Vertical')),
                ], onChanged: locked ? null : (v) => setState(() { _axis = v!; _counter = null; })),
              DropdownButtonFormField<CountingDirection>(
                value: _direction, decoration: const InputDecoration(labelText: 'Count direction'),
                items: const [
                  DropdownMenuItem(value: CountingDirection.positive, child: Text('Right / down')),
                  DropdownMenuItem(value: CountingDirection.negative, child: Text('Left / up')),
                  DropdownMenuItem(value: CountingDirection.both, child: Text('Both directions')),
                ], onChanged: locked ? null : (v) => setState(() { _direction = v!; _counter = null; })),
              Text('Foreground difference: ${_threshold.round()} (recapture reference after change)'),
              Slider(value: _threshold, min: 10, max: 100, onChanged: locked ? null :
                (v) => setState(() { _threshold = v; _detector = null; _counter = null; })),
              Text('Class confidence: ${(_confidence * 100).round()}%'),
              Slider(value: _confidence, min: .4, max: .99, onChanged: locked ? null :
                (v) => setState(() { _confidence = v; _counter = null; })),
            ],
          ))),
          Card(child: Padding(padding: const EdgeInsets.all(16), child: Column(
            crossAxisAlignment: CrossAxisAlignment.start, children: [
              Text('Total crossings', style: Theme.of(context).textTheme.titleMedium),
              Text('${_counter?.total ?? 0}', style: Theme.of(context).textTheme.displaySmall),
              Text('Last event: $_lastEvent'),
              const Divider(),
              for (final label in {...widget.engine.labels, 'UNKNOWN', ...counts.keys})
                ListTile(dense: true, contentPadding: EdgeInsets.zero,
                  title: Text(label), trailing: Text('${counts[label] ?? 0}')),
              const Text('UNKNOWN is included in total. Counts reset when a new session starts.'),
            ],
          ))),
          const Text('Prototype only: touching objects, shadows, camera motion and dropped frames can cause missed or duplicate counts. Gallery frames must have the same view and dimensions.'),
        ],
      )),
    );
  }
}

class _BeltOverlay extends CustomPainter {
  _BeltOverlay(this.width, this.height, this.objects, this.line, this.axis);
  final int width, height;
  final List<VisionObservation> objects;
  final double line;
  final CountingAxis axis;
  @override
  void paint(Canvas canvas, Size size) {
    final sx = size.width / width, sy = size.height / height;
    final paint = Paint()..color = Colors.amber..strokeWidth = 2;
    if (axis == CountingAxis.x) {
      canvas.drawLine(Offset(size.width * line, 0), Offset(size.width * line, size.height), paint);
    } else {
      canvas.drawLine(Offset(0, size.height * line), Offset(size.width, size.height * line), paint);
    }
    for (final o in objects) {
      final b = o.box;
      final rect = Rect.fromLTRB(b.left * sx, b.top * sy, b.right * sx, b.bottom * sy);
      final color = o.label == 'UNKNOWN' ? Colors.orange : Colors.greenAccent;
      canvas.drawRect(rect, Paint()..color = color..style = PaintingStyle.stroke..strokeWidth = 2);
      final text = TextPainter(text: TextSpan(
        text: '${o.label} ${(o.confidence * 100).round()}%',
        style: const TextStyle(color: Colors.white, fontSize: 11, backgroundColor: Colors.black87)),
        maxLines: 1, ellipsis: '…', textDirection: TextDirection.ltr)
        ..layout(maxWidth: math.max(1.0, size.width - rect.left));
      text.paint(canvas, Offset(rect.left, math.max(0.0, rect.top - text.height)));
    }
  }
  @override
  bool shouldRepaint(covariant _BeltOverlay oldDelegate) => true;
}
