import 'package:example/vision_tools_page.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  testWidgets('quality page opens without a native camera or model', (tester) async {
    await tester.pumpWidget(const MaterialApp(home: ImageQualityPage()));
    expect(find.text('Image quality lab'), findsOneWidget);
    expect(find.text('Camera'), findsOneWidget);
    expect(find.text('Gallery'), findsOneWidget);
  });

  testWidgets('synthetic reference vectors produce a real similarity match', (tester) async {
    tester.view.devicePixelRatio = 1;
    tester.view.physicalSize = const Size(900, 1200);
    addTearDown(tester.view.resetPhysicalSize);
    addTearDown(tester.view.resetDevicePixelRatio);
    await tester.pumpWidget(const MaterialApp(home: EmbeddingDemoPage()));
    await tester.tap(find.text('Load synthetic example'));
    await tester.pumpAndSettle();
    expect(find.text('Loaded synthetic references.'), findsOneWidget);
    await tester.ensureVisible(find.text('Find matching reference'));
    await tester.tap(find.text('Find matching reference'));
    await tester.pumpAndSettle();
    expect(find.textContaining('Item A • cosine similarity'), findsOneWidget);
  });
}
