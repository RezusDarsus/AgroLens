import 'dart:math' as math;
import 'package:flutter/material.dart';

/// A branch of Corylus with paired, ribbed shells and toothed leaves.
class Specimen extends CustomPainter {
  const Specimen();
  @override
  void paint(Canvas c, Size s) {
    c.save();
    c.scale(s.width / 240, s.height / 190);
    void stroke(Path p, Color color, double width) => c.drawPath(
        p,
        Paint()
          ..color = color
          ..style = PaintingStyle.stroke
          ..strokeWidth = width
          ..strokeCap = StrokeCap.round);
    void leaf(double x, double y, double angle, double scale, Color green) {
      c.save();
      c.translate(x, y);
      c.rotate(angle);
      c.scale(scale, scale);
      final shape = Path()..moveTo(0, 0);
      for (final sign in [-1, 1]) {
        for (int i = 0; i <= 60; i++) {
          final t = sign < 0 ? i / 60 : 1 - i / 60;
          final w = 34 *
              math.pow(math.sin(t * math.pi), .72) *
              (1.32 - .74 * t) *
              (i.isOdd ? 1 : .92);
          shape.lineTo(sign * w, -t * 110);
        }
      }
      c.drawPath(shape..close(), Paint()..color = green);
      stroke(
          Path()
            ..moveTo(0, 2)
            ..lineTo(0, -106),
          const Color(0xffd5ee96),
          1.6);
      for (int i = 0; i < 6; i++) {
        final y = -9.0 - i * 13;
        for (final j in [-1, 1]) {
          stroke(
              Path()
                ..moveTo(0, y)
                ..quadraticBezierTo(
                    j * 14.0, y - 7, j * (28.0 - i * 2.3), y - 24),
              const Color(0x99d5ee96),
              1);
        }
      }
      c.restore();
    }

    stroke(
        Path()
          ..moveTo(254, 0)
          ..quadraticBezierTo(201, 42, 122, 100)
          ..lineTo(47, 134),
        const Color(0xffb9cd78),
        5);
    leaf(138, 83, -1.22, 1.18, const Color(0xff87b66f));
    leaf(137, 80, -.38, .82, const Color(0xff479370));
    leaf(157, 72, 1.27, .90, const Color(0xff9bc863));
    leaf(175, 74, 2.17, .84, const Color(0xff468967));
    void nut(double x, double y, double rot, double size) {
      c.save();
      c.translate(x, y);
      c.rotate(rot);
      c.scale(size, size);
      final shell = Path()
        ..moveTo(0, -51)
        ..cubicTo(-6, -35, -46, -30, -41, 11)
        ..cubicTo(-38, 54, 39, 54, 41, 10)
        ..cubicTo(45, -25, 11, -35, 0, -51);
      c.drawPath(
          shell,
          Paint()
            ..shader = const LinearGradient(colors: [
              Color(0xff87441d),
              Color(0xffffc673),
              Color(0xffd48538),
              Color(0xff884019)
            ], stops: [
              0,
              .32,
              .67,
              1
            ]).createShader(const Rect.fromLTWH(-41, -46, 82, 89)));
      for (int i = -6; i <= 6; i++) {
        stroke(
            Path()
              ..moveTo(i * .8, -40 + i.abs() * 1.0)
              ..quadraticBezierTo(i * 9.7, -16, i * 4.6, 30),
            const Color(0x70ffe3a1),
            i.isEven ? 1.4 : .7);
      }
      c.drawPath(
          Path()
            ..moveTo(-36, 21)
            ..quadraticBezierTo(0, 6, 36, 21)
            ..cubicTo(24, 47, -24, 47, -36, 21),
          Paint()..color = const Color(0xffe9bb7c));
      for (int i = 0; i < 29; i++) {
        c.drawCircle(Offset(math.sin(i * 4) * 23, 26 + math.cos(i * 5) * 6), 1,
            Paint()..color = const Color(0xffc99660));
      }
      c.restore();
    }

    nut(151, 117, .42, .92);
    nut(91, 126, -.42, 1.13);
    c.restore();
  }

  @override
  bool shouldRepaint(Specimen oldDelegate) => false;
}
