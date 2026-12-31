import 'package:flutter_test/flutter_test.dart';
import 'package:agrolens_samegrelo/services/inspection.dart';
import 'package:image/image.dart' as img;

void main() {
  const policy = Policy(1, .9, .2, .75, 3);
  const clean = [.96, .02, .02],
      defect = [.03, .02, .95],
      ambiguous = [.48, .04, .48];
  test('one clear angle cannot certify the shell', () {
    expect(policy.decide([clean]), Decision.more);
    expect(policy.decide([clean, clean, clean]), Decision.intact);
    expect(policy.decide([clean, defect]), Decision.damage);
    expect(policy.decide(List.filled(10, ambiguous)), Decision.review);
    expect(
        policy.decide([clean, ambiguous, clean, clean, clean]), Decision.more);
  });
  test('temperature recalibration preserves ordering', () {
    final p = const Policy(2, .9, .2, .75, 3).calibrate(clean);
    expect(p.first, lessThan(clean.first));
    expect(p.reduce((a, b) => a + b), closeTo(1, 1e-9));
    expect(winner(p), 0);
  });
  test('rejects low light and blank images', () {
    final im = img.Image(width: 100, height: 100);
    expect(qualityIssue(img.encodePng(im)), 'light');
    img.fill(im, color: img.ColorRgb8(100, 100, 100));
    expect(qualityIssue(img.encodePng(im)), 'detail');
  });
}
