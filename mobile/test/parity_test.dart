import 'dart:convert';
import 'dart:io';
import 'package:flutter_test/flutter_test.dart';
import 'package:agrolens_samegrelo/services/inspection.dart';
import 'package:agrolens_samegrelo/services/image_preprocessor.dart';
import 'package:image/image.dart' as img;

void main() {
  test('Python and Dart match policy and temperature fixtures', () {
    final data =
        jsonDecode(File('test/fixtures/inspection.json').readAsStringSync());
    final policy =
        Policy.parse(jsonDecode(File('assets/policy.json').readAsStringSync()));
    for (final row in data['sequences']) {
      final views = [for (final p in row['views']) List<double>.from(p)];
      final expected = [
        Decision.intact,
        Decision.kernel,
        Decision.damage,
        Decision.review,
        Decision.more
      ][(row['decision'] as int) < 0 ? 4 : row['decision']];
      expect(policy.decide(views), expected);
    }
    for (final r in data['samples']) {
      final calibrated = policy.calibrate(List<double>.from(r['raw']));
      for (int i = 0; i < 3; i++) {
        expect(calibrated[i], closeTo(r['calibrated'][i], 1e-7));
      }
    }
  });
  test('pixel-centred nearest neighbour sampling of non-square RGB input',
      () async {
    final im = img.Image(width: 7, height: 5);
    for (int y = 0; y < 5; y++) {
      for (int x = 0; x < 7; x++) {
        final i = (y * 7 + x) * 3;
        im.setPixelRgb(x, y, i, i + 1, i + 2);
      }
    }
    final dir = await Directory.systemTemp.createTemp('agrolens');
    addTearDown(() => dir.delete(recursive: true));
    final f = File('${dir.path}/probe.png');
    await f.writeAsBytes(img.encodePng(im));
    final x = await ImagePreprocessor().process(f.path);
    expect(x.sublist((32 * 224 + 41) * 3, (32 * 224 + 41) * 3 + 3), [3, 4, 5]);
  });
}
