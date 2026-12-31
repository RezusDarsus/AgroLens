import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:shared_preferences/shared_preferences.dart';
import 'package:agrolens_samegrelo/app.dart';

void main() {
  testWidgets(
      'real inspection is primary and history and locale are accessible',
      (tester) async {
    SharedPreferences.setMockInitialValues({});
    await tester.binding.setSurfaceSize(const Size(360, 740));
    addTearDown(() => tester.binding.setSurfaceSize(null));
    await tester.pumpWidget(const AgroLensApp());
    await tester.pump(const Duration(milliseconds: 100));
    expect(find.text('Start inspection'), findsOneWidget);
    expect(find.text('Take / Choose Photo'), findsNothing);
    await tester.tap(find.text('History'));
    await tester.pump(const Duration(milliseconds: 500));
    expect(find.text('Save an inspection to see it here.'), findsOneWidget);
    await tester.tap(find.text('Settings'));
    await tester.pump(const Duration(milliseconds: 500));
    await tester.tap(find.byType(Switch));
    await tester.pump(const Duration(milliseconds: 500));
    expect(find.text('შემოწმება'), findsOneWidget);
  });
}
