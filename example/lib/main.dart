


import 'dart:async';
import 'dart:io';


import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:flutter_tflite_image_classification_engine/flutter_tflite_image_classification_engine.dart';
import 'package:image_picker/image_picker.dart';

import 'industrial_vision_page.dart';
import 'vision_tools_page.dart';
import 'data_analysis_page.dart';
import 'package:flutter_tflite_image_classification_engine/vision_benchmark.dart';

List<CameraDescription> appCameras = [];

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();

  try {
    appCameras = await availableCameras();
  } catch (_) {
    appCameras = [];
  }

  runApp(const TfliteClassifierExampleApp());
}

class TfliteClassifierExampleApp extends StatelessWidget {
  const TfliteClassifierExampleApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'Offline AI Lab',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        colorSchemeSeed: const Color(0xff087f72),
        useMaterial3: true,
      ),
      home: const ClassifierHomePage(),
    );
  }
}

class ClassifierHomePage extends StatefulWidget {
  const ClassifierHomePage({super.key});

  @override
  State<ClassifierHomePage> createState() => _ClassifierHomePageState();
}

class _ClassifierHomePageState extends State<ClassifierHomePage> {
  FlutterTfliteImageClassificationEngine? _engine;

  bool _isLoading = true;
  String? _error;
  NormalizationType _normalization = NormalizationType.zeroToOne;
  OutputActivation _activation = OutputActivation.none;
  bool _autoQuantization = false;

  @override
  void initState() {
    super.initState();
    _loadEngine();
  }

  Future<void> _loadEngine() async {
    try {
      final engine = await FlutterTfliteImageClassificationEngine.create(
        model: TfliteModel.asset('assets/models/model.tflite'),
        labels: TfliteLabels.asset('assets/models/labels.txt', stripIndexPrefix: true),
        options: TfliteClassifierOptions(
          mode: ClassificationMode.normal,
          topK: 3,
          minConfidence: 0.40,
          threads: 4,
          normalizationType: _normalization,
          channelOrder: ChannelOrder.rgb,
          interpolation: ResizeInterpolation.linear,
          inputLayout: InputTensorLayout.nhwc,
          outputActivation: _activation,
          autoQuantization: _autoQuantization,
          unknownLabel: 'Unknown',
          runPreprocessInIsolate: true,
          realtimeOptions: const RealtimeClassifierOptions(
            frameIntervalMs: 300,
            skipBusyFrames: true,
            emitSkippedFrames: false,
            maxStreamErrors: 5,
          ),
        ),
      );

      if (!mounted) { engine.close(); return; }

      setState(() {
        _engine = engine;
        _isLoading = false;
      });
    } catch (e) {
      if (!mounted) return;

      setState(() {
        _error = e.toString();
        _isLoading = false;
      });
    }
  }

  @override
  void dispose() {
    _engine?.close();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final engine = _engine;

    return Scaffold(
      appBar: AppBar(title: const Text('Offline AI Lab')),
      body: SafeArea(child: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          Card(color: Theme.of(context).colorScheme.primaryContainer,
            child: Padding(padding: const EdgeInsets.all(20), child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Icon(Icons.memory, size: 38),
                const SizedBox(height: 12),
                Text('On-device AI', style: Theme.of(context).textTheme.headlineMedium),
                const Text('Vision • Documents • Data analysis'),
                const SizedBox(height: 12),
                Text(_isLoading ? 'Loading bundled model…' : engine == null
                  ? 'Classifier unavailable' : 'Offline model ready • ${engine.labels.length} classes'),
                if (_isLoading) const LinearProgressIndicator(),
                if (_error != null) Text(_error!),
                if (!_isLoading && engine == null)
                  TextButton(onPressed: () {
                    setState(() { _isLoading = true; _error = null; });
                    _loadEngine();
                  }, child: const Text('Retry model load')),
              ],
            ))),
          const SizedBox(height: 16),
          Card(child: Padding(padding: const EdgeInsets.all(16), child: Column(
            crossAxisAlignment: CrossAxisAlignment.start, children: [
              Text('Model configuration', style: Theme.of(context).textTheme.titleMedium),
              const Text('Match preprocessing and activation to your model. For the Python toolkit export, select raw RGB and no activation.'),
              DropdownButton<NormalizationType>(
                isExpanded: true, value: _normalization,
                items: const [
                  DropdownMenuItem(value: NormalizationType.zeroToOne, child: Text('RGB / 255 (0–1)')),
                  DropdownMenuItem(value: NormalizationType.none, child: Text('Raw RGB (0–255)')),
                  DropdownMenuItem(value: NormalizationType.minusOneToOne, child: Text('RGB normalized to −1…1')),
                ],
                onChanged: _isLoading ? null : (v) { if (v != null) _reload(normalization: v); },
              ),
              SwitchListTile(
                contentPadding: EdgeInsets.zero,
                title: const Text('Automatic tensor quantization'),
                subtitle: const Text('For compatible INT8 / UINT8 models'),
                value: _autoQuantization,
                onChanged: _isLoading ? null : (v) => _reload(autoQuantization: v),
              ),
              DropdownButton<OutputActivation>(
                isExpanded: true, value: _activation,
                items: const [
                  DropdownMenuItem(value: OutputActivation.none, child: Text('No output activation')),
                  DropdownMenuItem(value: OutputActivation.softmax, child: Text('Softmax (logits)')),
                  DropdownMenuItem(value: OutputActivation.sigmoid, child: Text('Sigmoid (independent logits)')),
                ],
                onChanged: _isLoading ? null : (v) { if (v != null) _reload(activation: v); },
              ),
            ],
          ))),
          const SizedBox(height: 16),
          Text('Choose a mode', style: Theme.of(context).textTheme.titleLarge),
          const SizedBox(height: 8),
          _ModeTile(icon: Icons.analytics_outlined, title: 'Document & data analysis',
            subtitle: 'Excel • PDF • OCR • Forecast • Local document Q&A',
            onTap: () => Navigator.of(context).push(MaterialPageRoute<void>(
              builder: (_) => const DataAnalysisPage()))),
          _ModeTile(icon: Icons.image_outlined, title: 'Image classification',
            subtitle: 'Camera or gallery • Top predictions and confidence',
            onTap: engine == null ? null : () => _open('Image classification',
              NormalClassificationPage(engine: engine))),
          _ModeTile(icon: Icons.videocam_outlined, title: 'Realtime classification',
            subtitle: 'Camera stream • Frame-level classification',
            onTap: engine == null ? null : () => _open('Realtime classification',
              RealtimeClassificationPage(engine: engine))),
          _ModeTile(icon: Icons.precision_manufacturing_outlined, title: 'Industrial vision',
            subtitle: 'Fixed-background detection • Directional object counting',
            onTap: engine == null ? null : () => Navigator.of(context).push(
              MaterialPageRoute<void>(builder: (_) => IndustrialVisionPage(
                engine: engine, cameras: appCameras)))),
          _ModeTile(icon: Icons.high_quality_outlined, title: 'Image quality',
            subtitle: 'Brightness, contrast and sharpness diagnostics',
            onTap: () => Navigator.of(context).push(MaterialPageRoute<void>(
              builder: (_) => const ImageQualityPage()))),
          _ModeTile(icon: Icons.speed, title: 'Model benchmark',
            subtitle: 'Warm-up and end-to-end image latency',
            onTap: engine == null ? null : () => Navigator.of(context).push(
              MaterialPageRoute<void>(builder: (_) => _BenchmarkPage(engine: engine)))),
          _ModeTile(icon: Icons.hub_outlined, title: 'Embedding similarity',
            subtitle: 'Register and compare supplied feature vectors',
            onTap: () => Navigator.of(context).push(MaterialPageRoute<void>(
              builder: (_) => const EmbeddingDemoPage()))),
          const SizedBox(height: 12),
          const Text('Demo classifier: fruit categories. Industrial recognition requires a custom trained model and calibrated capture conditions.'),
        ],
      )),
    );
  }

  void _reload({NormalizationType? normalization, OutputActivation? activation, bool? autoQuantization}) {
    _engine?.close();
    setState(() {
      _engine = null;
      _isLoading = true;
      _error = null;
      _normalization = normalization ?? _normalization;
      _activation = activation ?? _activation;
      _autoQuantization = autoQuantization ?? _autoQuantization;
    });
    _loadEngine();
  }

  void _open(String title, Widget page) {
    Navigator.of(context).push(MaterialPageRoute<void>(
      builder: (_) => Scaffold(appBar: AppBar(title: Text(title)), body: page),
    ));
  }
}

class _ModeTile extends StatelessWidget {
  const _ModeTile({required this.icon, required this.title, required this.subtitle, required this.onTap});
  final IconData icon;
  final String title, subtitle;
  final VoidCallback? onTap;
  @override
  Widget build(BuildContext context) => Card(child: ListTile(
    contentPadding: const EdgeInsets.symmetric(horizontal: 16, vertical: 8),
    leading: CircleAvatar(child: Icon(icon)),
    title: Text(title, style: const TextStyle(fontWeight: FontWeight.w600)),
    subtitle: Text(subtitle),
    trailing: const Icon(Icons.chevron_right),
    enabled: onTap != null,
    onTap: onTap,
  ));
}

class NormalClassificationPage extends StatefulWidget {
  const NormalClassificationPage({
    super.key,
    required this.engine,
  });

  final FlutterTfliteImageClassificationEngine engine;

  @override
  State<NormalClassificationPage> createState() =>
      _NormalClassificationPageState();
}

class _NormalClassificationPageState extends State<NormalClassificationPage> {
  final ImagePicker _picker = ImagePicker();

  File? _selectedImage;
  ClassificationResult? _result;

  bool _isProcessing = false;

  Future<void> _pickAndClassify(ImageSource source) async {
    if (_isProcessing) return;

    try {
      final pickedFile = await _picker.pickImage(
        source: source,
        imageQuality: 90,
      );

      if (pickedFile == null || !mounted) return;

      final imageFile = File(pickedFile.path);

      setState(() {
        _selectedImage = imageFile;
        _result = null;
        _isProcessing = true;
      });

      final result = await widget.engine.classifyImage(
        ImageInput.file(imageFile),
      );

      if (!mounted) return;

      setState(() {
        _result = result;
        _isProcessing = false;
      });
    } catch (e) {
      if (!mounted) return;

      setState(() {
        _isProcessing = false;
      });

      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Classification failed: $e')),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    return SafeArea(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          children: [
            Expanded(
              child: Container(
                width: double.infinity,
                clipBehavior: Clip.antiAlias,
                decoration: BoxDecoration(
                  color: Colors.grey.shade100,
                  borderRadius: BorderRadius.circular(16),
                  border: Border.all(color: Colors.grey.shade300),
                ),
                child: _selectedImage == null
                    ? const Center(
                  child: Text(
                    'No image selected',
                    style: TextStyle(fontSize: 18),
                  ),
                )
                    : Image.file(
                  _selectedImage!,
                  fit: BoxFit.contain,
                ),
              ),
            ),
            const SizedBox(height: 16),
            NormalResultCard(result: _result),
            const SizedBox(height: 16),
            if (_isProcessing)
              const Padding(
                padding: EdgeInsets.only(bottom: 16),
                child: CircularProgressIndicator(),
              ),
            Row(
              children: [
                Expanded(
                  child: FilledButton.icon(
                    onPressed: _isProcessing
                        ? null
                        : () => _pickAndClassify(ImageSource.camera),
                    icon: const Icon(Icons.camera_alt),
                    label: const Text('Camera'),
                  ),
                ),
                const SizedBox(width: 12),
                Expanded(
                  child: FilledButton.icon(
                    onPressed: _isProcessing
                        ? null
                        : () => _pickAndClassify(ImageSource.gallery),
                    icon: const Icon(Icons.photo),
                    label: const Text('Gallery'),
                  ),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }
}

class NormalResultCard extends StatelessWidget {
  const NormalResultCard({
    super.key,
    required this.result,
  });

  final ClassificationResult? result;

  @override
  Widget build(BuildContext context) {
    final value = result;

    if (value == null) {
      return const ResultBox(text: 'Select image to classify');
    }

    if (!value.isSuccess) {
      return ResultBox(text: value.error ?? 'Classification failed');
    }

    if (value.isUnknown) {
      return ResultBox(
        text:
        'Unknown\nBest: ${value.bestLabel ?? '-'}\nConfidence: ${value.bestConfidencePercent ?? '0%'}',
      );
    }

    final buffer = StringBuffer();

    buffer.writeln('Best: ${value.bestLabel ?? '-'}');
    buffer.writeln('Confidence: ${value.bestConfidencePercent ?? '0%'}');
    buffer.writeln('Total Time: ${value.totalTimeMs}ms');
    buffer.writeln('');
    buffer.writeln('Top Results:');

    for (final item in value.predictions) {
      buffer.writeln('${item.label}: ${item.confidencePercent}');
    }

    return ResultBox(text: buffer.toString().trim());
  }
}

class RealtimeClassificationPage extends StatefulWidget {
  const RealtimeClassificationPage({
    super.key,
    required this.engine,
  });

  final FlutterTfliteImageClassificationEngine engine;

  @override
  State<RealtimeClassificationPage> createState() =>
      _RealtimeClassificationPageState();
}

class _RealtimeClassificationPageState extends State<RealtimeClassificationPage>
    with AutomaticKeepAliveClientMixin {
  CameraController? _cameraController;

  final StreamController<FrameInput> _frameController =
  StreamController<FrameInput>.broadcast();

  StreamSubscription<ClassificationResult>? _resultSubscription;

  ClassificationResult? _latestResult;

  bool _isCameraReady = false;
  bool _isStreaming = false;
  String? _error;

  DateTime _lastFrameSentTime = DateTime.fromMillisecondsSinceEpoch(0);

  @override
  bool get wantKeepAlive => true;

  @override
  void initState() {
    super.initState();
    _initCamera();
    _listenClassificationStream();
  }

  Future<void> _initCamera() async {
    try {
      if (appCameras.isEmpty) {
        setState(() {
          _error = 'No camera found';
        });
        return;
      }

      final camera = appCameras.firstWhere(
            (item) => item.lensDirection == CameraLensDirection.back,
        orElse: () => appCameras.first,
      );

      final imageFormatGroup = Platform.isAndroid
          ? ImageFormatGroup.yuv420
          : ImageFormatGroup.bgra8888;

      final controller = CameraController(
        camera,
        ResolutionPreset.medium,
        enableAudio: false,
        imageFormatGroup: imageFormatGroup,
      );

      try {
        await controller.initialize();
      } catch (_) {
        await controller.dispose();
        rethrow;
      }

      if (!mounted) { await controller.dispose(); return; }

      setState(() {
        _cameraController = controller;
        _isCameraReady = true;
      });
    } catch (e) {
      if (!mounted) return;

      setState(() {
        _error = 'Camera init failed: $e';
      });
    }
  }

  void _listenClassificationStream() {
    _resultSubscription = widget.engine
        .classifyFrameStream(_frameController.stream)
        .listen(
          (result) {
        if (!mounted) return;
        if (result.isSkipped) return;

        setState(() {
          _latestResult = result;
        });
      },
      onError: (error) {
        if (!mounted) return;

        setState(() {
          _error = error.toString();
        });
      },
    );
  }

  Future<void> _startStream() async {
    final controller = _cameraController;

    if (controller == null || !controller.value.isInitialized) return;
    if (_isStreaming) return;

    setState(() {
      _isStreaming = true;
      _error = null;
      _latestResult = null;
    });

    try {
      await controller.startImageStream((CameraImage image) {
      final now = DateTime.now();

      if (now.difference(_lastFrameSentTime).inMilliseconds < 100) {
        return;
      }

      _lastFrameSentTime = now;

      if (!mounted || _frameController.isClosed) return;

      final frame = _cameraImageToFrameInput(
        image: image,
        sensorOrientation: controller.description.sensorOrientation,
      );

      _frameController.add(frame);
    });
    } catch (e) {
      if (mounted) setState(() { _isStreaming = false; _error = e.toString(); });
    }
  }

  Future<void> _stopStream() async {
    final controller = _cameraController;

    if (controller == null) return;
    if (!_isStreaming) return;

    if (controller.value.isStreamingImages) await controller.stopImageStream();

    if (!mounted) return;

    setState(() {
      _isStreaming = false;
    });
  }

  FrameInput _cameraImageToFrameInput({
    required CameraImage image,
    required int sensorOrientation,
  }) {
    if (image.format.group == ImageFormatGroup.yuv420) {
      return FrameInput.yuv420(
        width: image.width,
        height: image.height,
        rotation: sensorOrientation,
        planes: image.planes.map((plane) {
          return FramePlane(
            bytes: plane.bytes,
            bytesPerRow: plane.bytesPerRow,
            bytesPerPixel: plane.bytesPerPixel ?? 1,
          );
        }).toList(),
      );
    }

    final firstPlane = image.planes.first;

    return FrameInput.bgra8888(
      bytes: firstPlane.bytes,
      width: image.width,
      height: image.height,
      rotation: sensorOrientation,
      bytesPerRow: firstPlane.bytesPerRow,
    );
  }

  @override
  void dispose() {
    _resultSubscription?.cancel();
    _frameController.close();
    _cameraController?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    super.build(context);

    final controller = _cameraController;

    return SafeArea(
      child: Column(
        children: [
          Expanded(
            child: Container(
              width: double.infinity,
              color: Colors.black,
              child: _error != null
                  ? Center(
                child: Padding(
                  padding: const EdgeInsets.all(16),
                  child: Text(
                    _error!,
                    textAlign: TextAlign.center,
                    style: const TextStyle(color: Colors.white),
                  ),
                ),
              )
                  : !_isCameraReady ||
                  controller == null ||
                  !controller.value.isInitialized
                  ? const Center(child: CircularProgressIndicator())
                  : Center(
                // IMPORTANT:
                // CameraPreview and CustomPaint must have the same size.
                // Otherwise the rectangle will be drawn on the full screen
                // instead of the actual camera preview/image area.
                child: AspectRatio(
                  aspectRatio: controller.value.aspectRatio,
                  child: Stack(
                    fit: StackFit.expand,
                    children: [
                      CameraPreview(controller),
                      CustomPaint(
                        painter: ClassificationOverlayPainter(
                          result: _latestResult,
                          isStreaming: _isStreaming,
                        ),
                      ),
                    ],
                  ),
                ),
              ),
            ),
          ),
          Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              children: [
                RealtimeResultCard(result: _latestResult),
                const SizedBox(height: 12),
                SizedBox(
                  width: double.infinity,
                  height: 48,
                  child: FilledButton.icon(
                    onPressed: !_isCameraReady
                        ? null
                        : _isStreaming
                        ? _stopStream
                        : _startStream,
                    icon: Icon(_isStreaming ? Icons.stop : Icons.play_arrow),
                    label: Text(
                      _isStreaming ? 'Stop Realtime' : 'Start Realtime',
                    ),
                  ),
                ),
              ],
            ),
          ),
        ],
      ),
    );
  }
}

class RealtimeResultCard extends StatelessWidget {
  const RealtimeResultCard({
    super.key,
    required this.result,
  });

  final ClassificationResult? result;

  @override
  Widget build(BuildContext context) {
    final value = result;

    if (value == null) {
      return const ResultBox(text: 'Realtime result will show here');
    }

    if (!value.isSuccess) {
      return ResultBox(text: value.error ?? 'Classification failed');
    }

    if (value.isUnknown) {
      return ResultBox(
        text:
        'Unknown • ${value.bestLabel ?? '-'} • ${value.bestConfidencePercent ?? '0%'}',
      );
    }

    return ResultBox(
      text:
      '${value.bestLabel ?? 'Unknown'}  •  ${value.bestConfidencePercent ?? '0%'}  •  ${value.totalTimeMs}ms',
    );
  }
}

class ClassificationOverlayPainter extends CustomPainter {
  ClassificationOverlayPainter({
    required this.result,
    required this.isStreaming,
  });

  final ClassificationResult? result;
  final bool isStreaming;

  @override
  void paint(Canvas canvas, Size size) {
    if (!isStreaming) return;

    final value = result;

    if (value == null ||
        !value.isSuccess ||
        value.isUnknown ||
        value.bestLabel == null) {
      return;
    }

    // Image classification model does not return real bounding boxes.
    // This rectangle represents the classification region/preview overlay.
    final rect = Rect.fromLTWH(
      size.width * 0.10,
      size.height * 0.18,
      size.width * 0.80,
      size.height * 0.52,
    );

    final borderPaint = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = 4
      ..color = Colors.greenAccent;

    final labelBackgroundPaint = Paint()
      ..style = PaintingStyle.fill
      ..color = Colors.black.withOpacity(0.70);

    canvas.drawRect(rect, borderPaint);

    final labelText =
        '${value.bestLabel ?? 'Unknown'}  ${value.bestConfidencePercent ?? '0%'}';

    final textPainter = TextPainter(
      text: TextSpan(
        text: labelText,
        style: const TextStyle(
          color: Colors.white,
          fontSize: 16,
          fontWeight: FontWeight.bold,
        ),
      ),
      textDirection: TextDirection.ltr,
      maxLines: 1,
    );

    textPainter.layout(maxWidth: size.width * 0.80);

    final labelTop = rect.top - 38 < 0 ? rect.top + 8 : rect.top - 38;

    final labelRect = Rect.fromLTWH(
      rect.left,
      labelTop,
      textPainter.width + 20,
      32,
    );

    canvas.drawRRect(
      RRect.fromRectAndRadius(labelRect, const Radius.circular(6)),
      labelBackgroundPaint,
    );

    textPainter.paint(
      canvas,
      Offset(labelRect.left + 10, labelRect.top + 6),
    );
  }

  @override
  bool shouldRepaint(covariant ClassificationOverlayPainter oldDelegate) {
    return oldDelegate.result != result ||
        oldDelegate.isStreaming != isStreaming;
  }
}

class ResultBox extends StatelessWidget {
  const ResultBox({
    super.key,
    required this.text,
  });

  final String text;

  @override
  Widget build(BuildContext context) {
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.all(14),
      decoration: BoxDecoration(
        color: Colors.green.withOpacity(0.08),
        borderRadius: BorderRadius.circular(12),
        border: Border.all(
          color: Colors.green.withOpacity(0.25),
        ),
      ),
      child: Text(
        text,
        textAlign: TextAlign.center,
        style: const TextStyle(
          fontSize: 16,
          fontWeight: FontWeight.w600,
        ),
      ),
    );
  }
}


class _BenchmarkPage extends StatefulWidget {
  const _BenchmarkPage({required this.engine});
  final FlutterTfliteImageClassificationEngine engine;
  @override
  State<_BenchmarkPage> createState() => _BenchmarkPageState();
}

class _BenchmarkPageState extends State<_BenchmarkPage> {
  bool _busy = false;
  VisionBenchmarkResult? _result;
  String? _error;
  Future<void> _run() async {
    if (_busy) return;
    setState(() { _busy = true; _result = null; _error = null; });
    try {
      final image = await ImagePicker().pickImage(source: ImageSource.gallery);
      if (image == null || !mounted) return;
      final result = await benchmarkClassifier(widget.engine, await image.readAsBytes());
      if (mounted) setState(() => _result = result);
    } catch (e) {
      if (mounted) setState(() => _error = e.toString());
    } finally {
      if (mounted) setState(() => _busy = false);
    }
  }
  @override
  Widget build(BuildContext context) {
    final r = _result;
    return PopScope(canPop: !_busy, child: Scaffold(
      appBar: AppBar(title: const Text('Model benchmark')),
      body: SafeArea(child: ListView(padding: const EdgeInsets.all(16), children: [
        const Text('Select a representative image. The same image is classified 3 warm-up times and 20 measured times. Results include preprocessing; not live camera FPS.'),
        const SizedBox(height: 16),
        FilledButton.icon(onPressed: _busy ? null : _run,
          icon: const Icon(Icons.speed), label: const Text('Select image and benchmark')),
        if (_busy) const Padding(padding: EdgeInsets.all(16), child: LinearProgressIndicator()),
        if (_error != null) Text(_error!),
        if (r != null) ...[
          for (final e in {'Mean':r.meanMs,'Median (p50)':r.p50Ms,'p95':r.p95Ms,'Minimum':r.minMs,'Maximum':r.maxMs}.entries)
            Card(child: ListTile(title: Text(e.key), trailing: Text('${e.value.toStringAsFixed(2)} ms'))),
          Text('Sequential images/s: ${r.sequentialImagesPerSecond?.toStringAsFixed(2) ?? "N/A"}'),
        ],
      ])),
    ));
  }
}
