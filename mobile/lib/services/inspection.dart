import 'dart:convert';
import 'dart:io';
import 'package:path_provider/path_provider.dart';
import 'dart:math' as math;
import 'package:crypto/crypto.dart';
import 'package:flutter/services.dart';
import 'package:image/image.dart' as img;
import '../core/constants.dart';
import 'tflite_classifier_service.dart';

enum Decision { more, intact, kernel, damage, review, retake }

class Policy {
  final double temperature, flag, veto, confidence;
  final int minimum;
  const Policy(
      this.temperature, this.flag, this.veto, this.confidence, this.minimum);
  factory Policy.parse(Map<String, dynamic> data) {
    final p = Policy(
        (data['temperature'] as num).toDouble(),
        (data['flag'] as num).toDouble(),
        (data['veto'] as num).toDouble(),
        (data['confidence'] as num).toDouble(),
        data['minimum'] as int);
    if (!(p.temperature > 0 &&
        p.flag > p.veto &&
        p.veto >= 0 &&
        p.flag <= 1 &&
        p.minimum >= 2 &&
        p.minimum <= 10 &&
        p.confidence >= .5 &&
        p.confidence <= 1)) {
      throw const FormatException('Invalid policy');
    }
    return p;
  }
  List<double> calibrate(List<double> raw) {
    final p = raw
        .map((v) => math.pow(v.clamp(1e-8, 1), 1 / temperature).toDouble())
        .toList();
    final sum = p.reduce((a, b) => a + b);
    return p.map((v) => v / sum).toList();
  }

  Decision decide(List<List<double>> views) {
    if (views.isEmpty) return Decision.more;
    final mean = average(views);
    final top = winner(mean);
    final peak = views.map((v) => v[2]).reduce(math.max);
    if (peak >= flag) return Decision.damage;
    if (views.length >= minimum &&
        views.where((v) => winner(v) == top).length / views.length >= .8 &&
        mean[top] >= confidence) {
      if (top == 2) return Decision.damage;
      if (peak <= veto) return top == 0 ? Decision.intact : Decision.kernel;
    }
    return views.length >= 10 ? Decision.review : Decision.more;
  }
}

int winner(List<double> p) => p.indexOf(p.reduce(math.max));
List<double> average(List<List<double>> p) =>
    List.generate(3, (i) => p.fold<double>(0, (s, v) => s + v[i]) / p.length);

String? qualityIssue(Uint8List bytes) {
  final original = img.decodeImage(bytes);
  if (original == null) return 'invalid';
  final im = img.copyResize(original, width: 96, height: 96);
  var sum = 0.0, edges = 0.0;
  for (int y = 1; y < 96; y++) {
    for (int x = 1; x < 96; x++) {
      final l = im.getPixel(x, y).luminance;
      sum += l;
      edges += (l - im.getPixel(x - 1, y).luminance).abs() +
          (l - im.getPixel(x, y - 1).luminance).abs();
    }
  }
  final mean = sum / 9025;
  if (mean < 30 || mean > 240) return 'light';
  if (edges / 18050 < 2.5) return 'detail';
  return null;
}

class InspectionEngine {
  final TFLiteClassifierService classifier;
  final Policy policy;
  final String version;
  InspectionEngine(this.classifier, this.policy, this.version);
  static Future<InspectionEngine> load() async {
    const model = 'assets/nut_quality_model.tflite';
    const labels = 'assets/nut_quality_labels.txt';
    final data = jsonDecode(await rootBundle.loadString('assets/policy.json'))
        as Map<String, dynamic>;
    final bytes = await rootBundle.load(model);
    final digest = sha256.convert(Uint8List.sublistView(bytes)).toString();
    final actual =
        const LineSplitter().convert(await rootBundle.loadString(labels));
    if (digest != data['model_sha256'] ||
        actual.join('|') != AppConstants.nutQualityLabels.join('|') ||
        actual.join('|') != (data['labels'] as List).join('|')) {
      throw StateError('Model or label mismatch');
    }
    final rule = Policy.parse(data);
    final net = await TFLiteClassifierService.tryCreate(
        modelAsset: model, labelsAsset: labels);
    if (net == null) throw StateError('Model unavailable');
    return InspectionEngine(net, rule, digest.substring(0, 10));
  }

  Future<List<double>> score(String path) async {
    final r = await classifier.classifyImage(path);
    return policy.calibrate(
        [for (final k in AppConstants.nutQualityLabels) r.probabilities[k]!]);
  }

  Future<Map<String, dynamic>> benchmark() async {
    final folder = await getTemporaryDirectory();
    final times = <int>[];
    final samples = <String, List<double>>{};
    for (final key in AppConstants.nutQualityLabels) {
      final file = File('${folder.path}/probe_$key.jpg');
      final data = await rootBundle.load('assets/demo_images/$key.jpg');
      await file.writeAsBytes(Uint8List.sublistView(data));
      for (int i = 0; i < 12; i++) {
        final sw = Stopwatch()..start();
        final p = await score(file.path);
        sw.stop();
        if (i >= 2) times.add(sw.elapsedMicroseconds);
        samples[key] = p;
      }
    }
    times.sort();
    return {
      'version': version,
      'n': times.length,
      'p50_ms': (times[14] + times[15]) / 2000,
      'p95_ms': times[28] / 1000,
      'scores': samples
    };
  }

  void close() => classifier.close();
}
