/// Optional native-file storage; callers choose an app-private directory.
library;

import 'dart:convert';
import 'dart:io';
import 'package:crypto/crypto.dart';
import 'industrial_vision.dart';

/// Immutable, content-addressed model artifacts. Keep the currently validated
/// version ID in your application state; rollback by loading a previous ID.
/// A digest authenticates bytes only if obtained from a trusted source.
class VerifiedModelStore {
  VerifiedModelStore(this.directory, {this.maxBytes = 128 * 1024 * 1024}) {
    if (maxBytes <= 0) throw ArgumentError('Invalid size limit');
  }
  final Directory directory;
  final int maxBytes;
  static final _digest = RegExp(r'^[0-9a-f]{64}$');

  File _file(String digest) {
    if (!_digest.hasMatch(digest)) throw ArgumentError('Expected lowercase SHA-256');
    return File('${directory.path}${Platform.pathSeparator}$digest.tflite');
  }

  Future<File> openVerified(String digest) async {
    final file = _file(digest);
    if (await file.length() > maxBytes) throw StateError('Model exceeds size limit');
    if ((await sha256.bind(file.openRead()).first).toString() != digest) {
      throw StateError('Model SHA-256 mismatch');
    }
    return file;
  }

  Future<File> install(Stream<List<int>> bytes, {required String expectedSha256}) async {
    final target = _file(expectedSha256);
    await directory.create(recursive: true);
    if (await target.exists()) return openVerified(expectedSha256);
    final staging = await directory.createTemp('model-stage-');
    final temp = File('${staging.path}${Platform.pathSeparator}model');
    try {
      final sink = temp.openWrite();
      var count = 0;
      try {
        await for (final chunk in bytes) {
          count += chunk.length;
          if (count > maxBytes) throw StateError('Model exceeds size limit');
          sink.add(chunk);
          await sink.flush();
        }
      } finally {
        await sink.close();
      }
      if (count < 8 || (await sha256.bind(temp.openRead()).first).toString() != expectedSha256) {
        throw StateError('Model SHA-256 mismatch or invalid size');
      }
      // The TFL3 file identifier is only a format sanity check, not validation.
      final handle = await temp.open();
      try {
        final header = await handle.read(8);
        if (ascii.decode(header.sublist(4, 8), allowInvalid: true) != 'TFL3') {
          throw FormatException('Not a TFLite FlatBuffer');
        }
      } finally {
        await handle.close();
      }
      if (await target.exists()) {
        return await openVerified(expectedSha256);
      }
      await temp.rename(target.path);
      return await openVerified(expectedSha256);
    } finally {
      await staging.delete(recursive: true);
    }
  }

  /// HTTPS only, no redirects, bounded bytes and idle timeout.
  /// An expected digest must be obtained separately from a trusted manifest.
  Future<File> download(Uri url, {required String expectedSha256,
      Duration timeout = const Duration(seconds: 30)}) async {
    if (url.scheme != 'https' || url.host.isEmpty || url.userInfo.isNotEmpty ||
        timeout <= Duration.zero) {
      throw ArgumentError('Expected HTTPS URL without credentials and positive timeout');
    }
    _file(expectedSha256);
    final client = HttpClient()..connectionTimeout = timeout;
    try {
      final request = await client.getUrl(url).timeout(timeout);
      request.followRedirects = false;
      final response = await request.close().timeout(timeout);
      if (response.statusCode != 200) throw HttpException('HTTP ${response.statusCode}', uri: url);
      if (response.contentLength > maxBytes) throw StateError('Model exceeds size limit');
      return await install(response.timeout(timeout), expectedSha256: expectedSha256);
    } finally {
      client.close(force: true);
    }
  }
}

/// Save/restore references alongside the embedding model/preprocessing ID.
/// The caller owns file permissions, backups and concurrent-write exclusion.
class EmbeddingSnapshot {
  static Future<void> save(File file, EmbeddingIndex index,
      {required String modelId}) async {
    if (modelId.trim().isEmpty) throw ArgumentError('modelId required');
    await file.parent.create(recursive: true);
    final stage = await file.parent.createTemp('embeddings-');
    try {
      final tmp = File('${stage.path}${Platform.pathSeparator}snapshot.json');
      await tmp.writeAsString(jsonEncode({
        'schemaVersion': 1, 'modelId': modelId, 'vectors': index.toJson(),
      }), flush: true);
      await tmp.rename(file.path);
    } finally {
      await stage.delete(recursive: true);
    }
  }

  static Future<EmbeddingIndex> load(File file, {required String modelId,
      int maxBytes = 32 * 1024 * 1024}) async {
    if (maxBytes <= 0 || await file.length() > maxBytes) {
      throw StateError('Embedding snapshot exceeds size limit');
    }
    final data = jsonDecode(await file.readAsString());
    if (data is! Map<String, dynamic> || data['schemaVersion'] != 1 ||
        data['modelId'] != modelId || data['vectors'] is! Map<String, dynamic>) {
      throw FormatException('Incompatible embedding snapshot');
    }
    return EmbeddingIndex.fromJson(data['vectors'] as Map<String, dynamic>);
  }
}
