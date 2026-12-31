import 'dart:io';
import 'dart:typed_data';
import 'package:crypto/crypto.dart';
import 'package:flutter/foundation.dart' show compute;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:image_picker/image_picker.dart';
import 'package:path_provider/path_provider.dart';
import '../core/constants.dart';
import '../core/app_theme.dart';
import '../models/diagnosis_result.dart';
import '../services/history_service.dart';
import '../services/inspection.dart';
import 'home_screen.dart';

class MultiViewScreen extends StatefulWidget {
  final InspectionEngine engine;
  final Translate t;
  final bool quick;
  final int? sample;
  const MultiViewScreen(
      {super.key,
      required this.engine,
      required this.t,
      required this.quick,
      this.sample});
  @override
  State<MultiViewScreen> createState() => _MultiViewScreenState();
}

class _MultiViewScreenState extends State<MultiViewScreen> {
  final List<({String path, String hash, List<double> scores})> views = [];
  bool busy = false, saved = false, walkthrough = false;
  String? problem;
  Translate get t => widget.t;
  List<List<double>> get scores => views.map((v) => v.scores).toList();
  Decision get decision =>
      widget.quick ? Decision.review : widget.engine.policy.decide(scores);
  @override
  void initState() {
    super.initState();
    if (widget.sample != null) load(null);
  }

  Future<void> load(ImageSource? source) async {
    if (busy || views.length >= 10) return;
    setState(() {
      busy = true;
      problem = null;
    });
    try {
      final List<XFile> files = [];
      if (source == null) {
        final name = walkthrough
            ? 'angle_${views.length}.jpg'
            : '${AppConstants.nutQualityLabels[widget.sample!]}.jpg';
        final data = await rootBundle.load('assets/demo_images/$name');
        final f =
            File('${(await getTemporaryDirectory()).path}/agrolens_$name');
        await f.writeAsBytes(Uint8List.sublistView(data));
        files.add(XFile(f.path));
      } else if (!widget.quick && source == ImageSource.gallery) {
        files.addAll(await ImagePicker()
            .pickMultiImage(maxWidth: 1600, maxHeight: 1600));
      } else {
        final file = await ImagePicker()
            .pickImage(source: source, maxWidth: 1600, maxHeight: 1600);
        if (file != null) files.add(file);
      }
      for (final file in files) {
        if (!mounted ||
            views.length == 10 ||
            (!widget.quick && decision != Decision.more)) {
          break;
        }
        final bytes = await file.readAsBytes();
        final id = sha256.convert(bytes).toString();
        if (views.any((v) => v.hash == id)) {
          problem = t('Duplicate skipped. Turn the nut and try again.',
              'იგივე ფოტო გამოტოვებულია. მოატრიალეთ თხილი.');
          continue;
        }
        final issue = await compute(qualityIssue, bytes);
        if (issue != null) {
          problem = issue == 'light'
              ? t('Retake in even daylight.', 'გადაიღეთ თანაბარ განათებაში.')
              : t('Retake a sharp close-up with the nut centered.',
                  'გადაიღეთ მკაფიო ფოტო ახლოდან. თხილი მოაქციეთ ცენტრში.');
          continue;
        }
        if (!mounted) return;
        final p = await widget.engine.score(file.path);
        if (!mounted) return;
        setState(() {
          if (widget.quick) views.clear();
          views.add((path: file.path, hash: id, scores: p));
          saved = false;
        });
      }
    } catch (e) {
      debugPrint('Capture failed: $e');
      problem = t('Could not read the photo. Try a different JPG or PNG.',
          'ფოტო ვერ გაიხსნა. სცადეთ სხვა JPG ან PNG.');
    } finally {
      if (mounted) setState(() => busy = false);
    }
  }

  void discard(int i) => setState(() {
        views.removeAt(i);
        problem = null;
        saved = false;
      });
  int displayed(List<double> mean) =>
      decision == Decision.damage ? 2 : winner(mean);
  Future<void> save() async {
    if (saved || busy || views.isEmpty) return;
    setState(() => busy = true);
    final mean = average(scores);
    final i = displayed(mean);
    final name = AppConstants.nutQualityLabels[i];
    final manual = widget.quick ||
        decision == Decision.review ||
        decision == Decision.damage;
    try {
      await HistoryService().save(DiagnosisResult(
          crop: 'Hazelnut',
          predictedClass: name,
          displayName: AppConstants.displayName(name),
          confidence: mean[i],
          severityLevel: 'unrated',
          severityScore: 0,
          recommendationKa: '',
          createdAt: DateTime.now(),
          resultState: manual ? 'manual_review_required' : 'confident',
          viewCount: views.length,
          agreement:
              '${scores.where((p) => winner(p) == i).length}/${views.length}',
          modelVersion: widget.engine.version));
      saved = true;
    } catch (_) {
      problem = t('Could not save locally.', 'ჩანაწერი ვერ შეინახა.');
    } finally {
      if (mounted) setState(() => busy = false);
    }
  }

  Widget result() {
    final mean = average(scores);
    final i = displayed(mean);
    final state = decision;
    final label = state == Decision.more
        ? t('Another angle needed', 'საჭიროა სხვა კუთხე')
        : state == Decision.review && !widget.quick
            ? t('Inspect by hand', 'შეამოწმეთ ხელით')
            : state == Decision.damage
                ? t('Possible damage', 'შესაძლო დაზიანება')
                : nutName(t, i);
    final advice = widget.quick
        ? t('One side only. Turn the nut and check for hidden cracks before sorting.',
            'ჩანს მხოლოდ ერთი მხარე. დახარისხებამდე მოატრიალეთ თხილი და შეამოწმეთ ბზარები.')
        : switch (state) {
            Decision.more => t(
                'Rotate the same nut. Show a different part of the shell.',
                'მოატრიალეთ იგივე თხილი და აჩვენეთ ნაჭუჭის სხვა ნაწილი.'),
            Decision.damage => t(
                'A view suggests damage. Set the nut aside for manual inspection.',
                'ერთ ხედში ჩანს დაზიანების ნიშნები. ცალკე გადადეთ და ხელით შეამოწმეთ.'),
            Decision.review => t(
                'The views do not support a clear result. Check the nut by hand.',
                'შედეგი გაურკვეველია. თხილი ხელით შეამოწმეთ.'),
            Decision.kernel => t(
                'Check the kernel separately. The model cannot assess freshness.',
                'გული ცალკე შეამოწმეთ. მოდელი ვერ აფასებს სიახლეს.'),
            _ => t(
                'No clear surface damage detected. Internal defects may be hidden.',
                'ზედაპირზე დაზიანება არ ჩანს. შიდა დეფექტი შესაძლოა შეუმჩნეველი იყოს.')
          };
    return Column(crossAxisAlignment: CrossAxisAlignment.stretch, children: [
      Text(label, style: heading),
      const SizedBox(height: 8),
      Text(advice, style: copy),
      const SizedBox(height: 20),
      Text(
          widget.quick
              ? t('Model scores', 'მოდელის ქულები')
              : t('Mean scores across views', 'ხედების საშუალო ქულები'),
          style: title),
      for (int j = 0; j < 3; j++) ...[
        const SizedBox(height: 10),
        Row(children: [
          Expanded(child: Text(nutName(t, j))),
          Text('${(mean[j] * 100).toStringAsFixed(1)}%')
        ]),
        const SizedBox(height: 5),
        LinearProgressIndicator(
            value: mean[j],
            minHeight: 7,
            borderRadius: BorderRadius.circular(12),
            color: j == 2 ? const Color(0xffb35218) : AppTheme.green,
            backgroundColor: const Color(0xffe1e8e1))
      ],
      const SizedBox(height: 14),
      if (!widget.quick)
        Text(
            '${t("Peak damage score", "დაზიანების უმაღლესი ქულა")}  ${(scores.map((e) => e[2]).reduce((a, b) => a > b ? a : b) * 100).round()}%',
            style: copy),
      if (state != Decision.more && widget.sample == null && !walkthrough) ...[
        const SizedBox(height: 16),
        FilledButton.icon(
            onPressed: saved || busy ? null : save,
            icon: Icon(saved ? Icons.check : Icons.bookmark_border),
            label: Text(saved
                ? t('Saved', 'შენახულია')
                : t('Save inspection', 'შედეგის შენახვა')))
      ],
      if (widget.sample != null)
        Padding(
            padding: const EdgeInsets.only(top: 14),
            child: Text(
                '${t("Dataset label", "მონაცემთა ეტიკეტი")} · ${nutName(t, widget.sample!)}',
                style: copy)),
      if (state != Decision.more)
        TextButton(
            onPressed: busy ? null : () => Navigator.pop(context),
            child: Text(t('Done', 'დასრულება')))
    ]);
  }

  @override
  Widget build(BuildContext context) {
    final canAdd =
        widget.sample == null && (widget.quick || decision == Decision.more);
    return Scaffold(
        appBar: AppBar(
            title: Text(widget.sample != null
                ? t('Sample preview', 'ნიმუში')
                : widget.quick
                    ? t('Single photo', 'ერთი ფოტო')
                    : t('Guided inspection', 'შემოწმება'))),
        body: SafeArea(
            child: Center(
                child: ConstrainedBox(
                    constraints: const BoxConstraints(maxWidth: 560),
                    child: ListView(
                        padding: const EdgeInsets.fromLTRB(20, 8, 20, 24),
                        children: [
                          if (views.isEmpty) ...[
                            const SizedBox(height: 16),
                            Container(
                                height: 220,
                                decoration: BoxDecoration(
                                    color: const Color(0xffe4eddf),
                                    borderRadius: BorderRadius.circular(26)),
                                child: const Center(
                                    child: Icon(Icons.center_focus_strong,
                                        size: 105, color: AppTheme.green))),
                            const SizedBox(height: 24),
                            Text(t('One nut, up close', 'ერთი თხილი ახლოდან'),
                                style: heading),
                            const SizedBox(height: 10),
                            Text(
                                t('Use a plain background and soft daylight. Fill the frame with one hazelnut. Other objects may be misclassified.',
                                    'გამოიყენეთ სადა ფონი და ბუნებრივი შუქი. კადრი შეავსეთ ერთი თხილით. სხვა საგნებზე შედეგი არასანდოა.'),
                                style: copy),
                            if (!widget.quick)
                              Padding(
                                  padding: const EdgeInsets.only(top: 12),
                                  child: Text(
                                      t('Use up to 10 angles. Inspection stops when the model reaches a decision.',
                                          'გადაიღეთ მაქსიმუმ 10 კუთხიდან. გადაწყვეტილების მიღებისას შემოწმება შეწყდება.'),
                                      style: copy))
                          ],
                          if (views.isNotEmpty) ...[
                            ClipRRect(
                                borderRadius: BorderRadius.circular(22),
                                child: Image.file(File(views.last.path),
                                    height: 195,
                                    fit: BoxFit.contain,
                                    cacheWidth: 560)),
                            if (!widget.quick) ...[
                              const SizedBox(height: 12),
                              Text(
                                  '${views.length} / 10  ${t("views", "ხედი")}',
                                  style: title),
                              Wrap(spacing: 7, runSpacing: 6, children: [
                                for (int j = 0; j < views.length; j++)
                                  IconButton(
                                      tooltip: t('Remove angle', 'ხედის წაშლა'),
                                      padding: EdgeInsets.zero,
                                      onPressed: busy || walkthrough
                                          ? null
                                          : () => discard(j),
                                      icon: Stack(children: [
                                        ClipRRect(
                                            borderRadius:
                                                BorderRadius.circular(10),
                                            child: Image.file(
                                                File(views[j].path),
                                                width: 54,
                                                height: 54,
                                                fit: BoxFit.cover,
                                                cacheWidth: 108)),
                                        const Positioned(
                                            right: 0,
                                            child: CircleAvatar(
                                                radius: 9,
                                                backgroundColor: AppTheme.green,
                                                child: Icon(Icons.close,
                                                    color: Colors.white,
                                                    size: 13)))
                                      ]))
                              ])
                            ],
                            const SizedBox(height: 16)
                          ],
                          if (busy)
                            const Padding(
                                padding: EdgeInsets.only(top: 12),
                                child: LinearProgressIndicator()),
                          if (problem != null)
                            Padding(
                                padding:
                                    const EdgeInsets.symmetric(vertical: 12),
                                child: Text(problem!,
                                    style: const TextStyle(
                                        color: Color(0xff953918)))),
                          if (walkthrough)
                            Padding(
                                padding:
                                    const EdgeInsets.symmetric(vertical: 10),
                                child: Text(
                                    t('Held-out sample · Nut 105 · Güneş V2',
                                        'საცდელი ნიმუში · თხილი 105 · Güneş V2'),
                                    style: copy)),
                          if (canAdd && walkthrough)
                            FilledButton.icon(
                                onPressed: busy ? null : () => load(null),
                                icon: const Icon(Icons.rotate_90_degrees_ccw),
                                label: Text(
                                    t('Show next angle', 'შემდეგი კუთხე'))),
                          if (canAdd && !walkthrough) ...[
                            const SizedBox(height: 18),
                            Row(children: [
                              Expanded(
                                  child: FilledButton.icon(
                                      onPressed: busy
                                          ? null
                                          : () => load(ImageSource.camera),
                                      icon:
                                          const Icon(Icons.camera_alt_outlined),
                                      label: Text(t('Camera', 'კამერა')))),
                              const SizedBox(width: 10),
                              Expanded(
                                  child: OutlinedButton.icon(
                                      style: OutlinedButton.styleFrom(
                                          minimumSize: const Size(80, 56)),
                                      onPressed: busy
                                          ? null
                                          : () => load(ImageSource.gallery),
                                      icon: const Icon(Icons.photo_outlined),
                                      label: Text(t('Gallery', 'გალერეა'))))
                            ]),
                            const SizedBox(height: 18)
                          ],
                          if (!widget.quick &&
                              views.isEmpty &&
                              !busy &&
                              !walkthrough)
                            TextButton.icon(
                                onPressed: () {
                                  walkthrough = true;
                                  load(null);
                                },
                                icon: const Icon(Icons.play_circle_outline),
                                label: Text(
                                    t('Try a guided sample', 'სცადეთ ნიმუში'))),
                          if (!busy && views.isNotEmpty) result(),
                          if (problem != null && widget.sample != null)
                            TextButton(
                                onPressed: busy ? null : () => load(null),
                                child: Text(t('Retry', 'ხელახლა')))
                        ])))));
  }
}
