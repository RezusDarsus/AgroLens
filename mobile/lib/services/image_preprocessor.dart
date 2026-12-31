import 'dart:io';
import 'dart:typed_data';
import 'package:flutter/foundation.dart' show compute;
import 'package:image/image.dart' as img;

// Keep JPEG decoding and buffer allocation off the UI isolate.
Float32List prepareRgb(Uint8List bytes) {
  final decoded = img.decodeImage(bytes);
  if (decoded == null) {
    throw const FormatException('Unsupported or damaged image.');
  }
  final im = img
      .bakeOrientation(decoded)
      .convert(format: img.Format.uint8, numChannels: 3);
  final buffer = Float32List(224 * 224 * 3);
  var offset = 0;
  for (var y = 0; y < 224; y++) {
    for (var x = 0; x < 224; x++) {
      final pixel = im.getPixel(((x + .5) * im.width / 224).floor(),
          ((y + .5) * im.height / 224).floor());
      buffer[offset++] = pixel.r.toDouble();
      buffer[offset++] = pixel.g.toDouble();
      buffer[offset++] = pixel.b.toDouble();
    }
  }
  return buffer;
}

class ImagePreprocessor {
  Future<Float32List> process(String path) async =>
      compute(prepareRgb, await File(path).readAsBytes());
}
