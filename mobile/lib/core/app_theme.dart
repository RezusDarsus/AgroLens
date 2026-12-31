import 'package:flutter/material.dart';

class AppTheme {
  static const green = Color(0xff103f36);
  static const cream = Color(0xfff6f8f4);
  static const lime = Color(0xffdbf58d);
  static const muted = Color(0xff526964);
  static ThemeData get light {
    final colors = ColorScheme.fromSeed(seedColor: green, surface: cream)
        .copyWith(
            primary: green,
            onSurface: green,
            secondaryContainer: lime,
            onSecondaryContainer: green);
    return ThemeData(
        useMaterial3: true,
        colorScheme: colors,
        scaffoldBackgroundColor: cream,
        appBarTheme: const AppBarTheme(
            backgroundColor: cream,
            foregroundColor: green,
            centerTitle: false,
            scrolledUnderElevation: 0),
        dividerTheme:
            const DividerThemeData(color: Color(0xffd6dfd7), space: 1),
        navigationBarTheme: const NavigationBarThemeData(
            backgroundColor: Colors.white, indicatorColor: lime, height: 74),
        filledButtonTheme: FilledButtonThemeData(
            style: FilledButton.styleFrom(
                minimumSize: const Size(84, 56),
                backgroundColor: green,
                foregroundColor: Colors.white,
                shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(16)),
                textStyle: const TextStyle(
                    fontSize: 16, fontWeight: FontWeight.w700))));
  }
}
