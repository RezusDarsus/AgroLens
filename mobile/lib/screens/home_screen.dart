import 'dart:convert';
import 'package:flutter/material.dart';
import 'package:shared_preferences/shared_preferences.dart';
import '../core/app_theme.dart';
import '../core/constants.dart';
import '../services/inspection.dart';
import '../services/history_service.dart';
import '../models/diagnosis_result.dart';
import '../widgets/specimen.dart';
import 'multi_view_screen.dart';

typedef Translate = String Function(String en, String ka);
String nutName(Translate t, int i) => [
      t('Intact shell', 'მთელი ნაჭუჭი'),
      t('Kernel', 'გული'),
      t('Visible damage', 'ხილული დაზიანება')
    ][i];
const heading = TextStyle(
    fontSize: 29,
    height: 1.12,
    fontWeight: FontWeight.w800,
    letterSpacing: -.7,
    color: AppTheme.green);
const copy = TextStyle(fontSize: 15, height: 1.46, color: AppTheme.muted);
const title =
    TextStyle(fontSize: 19, fontWeight: FontWeight.bold, color: AppTheme.green);

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});
  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  int tab = 0;
  bool timing = false;
  String? latency;
  Future<void> benchmark() async {
    if (timing || engine == null) return;
    setState(() {
      timing = true;
      latency = null;
    });
    try {
      final result = await engine!.benchmark();
      debugPrint('AGROLENS_QA ${jsonEncode(result)}');
      latency =
          '30 ×   p50  ${result["p50_ms"]} ms    p95  ${result["p95_ms"]} ms';
    } catch (_) {
      latency = t('Measurement unavailable', 'გაზომვა მიუწვდომელია');
    } finally {
      if (mounted) setState(() => timing = false);
    }
  }

  bool ka = false, loading = true;
  InspectionEngine? engine;
  List<DiagnosisResult> records = [];
  String t(String en, String ge) => ka ? ge : en;
  @override
  void initState() {
    super.initState();
    load();
    history();
  }

  Future<void> history() async {
    final prefs = await SharedPreferences.getInstance();
    final items = await HistoryService().load();
    if (mounted) {
      setState(() {
        ka = prefs.getBool('georgian') ?? false;
        records = items
            .where(
                (r) => AppConstants.nutQualityLabels.contains(r.predictedClass))
            .toList();
      });
    }
  }

  Future<void> load() async {
    setState(() => loading = true);
    try {
      final net = await InspectionEngine.load();
      if (!mounted) {
        net.close();
        return;
      }
      engine = net;
      if (const bool.fromEnvironment('AGROLENS_BENCHMARK')) {
        final result = await net.benchmark();
        debugPrint('AGROLENS_QA ${jsonEncode(result)}');
      }
    } catch (e) {
      debugPrint('Inspection unavailable: $e');
    } finally {
      if (mounted) setState(() => loading = false);
    }
  }

  @override
  void dispose() {
    engine?.close();
    super.dispose();
  }

  Future<void> inspect({bool quick = false, int? sample}) async {
    if (engine == null) return;
    await Navigator.push(
        context,
        MaterialPageRoute(
            builder: (_) => MultiViewScreen(
                engine: engine!, t: t, quick: quick, sample: sample)));
    if (mounted) history();
  }

  Future<void> language() async {
    setState(() => ka = !ka);
    final prefs = await SharedPreferences.getInstance();
    await prefs.setBool('georgian', ka);
  }

  Future<void> clear() async {
    final yes = await showDialog<bool>(
        context: context,
        builder: (c) => AlertDialog(
                title: Text(t('Clear inspection history?',
                    'წავშალოთ შემოწმებების ისტორია?')),
                content: Text(t(
                    'This clears all local records, including older demos.',
                    'ყველა ადგილობრივი ჩანაწერი წაიშლება, მათ შორის ძველი დემოები.')),
                actions: [
                  TextButton(
                      onPressed: () => Navigator.pop(c, false),
                      child: Text(t('Cancel', 'გაუქმება'))),
                  TextButton(
                      onPressed: () => Navigator.pop(c, true),
                      child: Text(t('Clear', 'წაშლა')))
                ]));
    if (yes == true) {
      await HistoryService().clear();
      await history();
    }
  }

  Widget log(DiagnosisResult r) {
    final i = AppConstants.nutQualityLabels.indexOf(r.predictedClass);
    final manual = r.resultState != 'confident';
    final date = r.createdAt.toLocal().toString().substring(0, 16);
    final name = nutName(t, i);
    return ListTile(
        contentPadding: EdgeInsets.zero,
        leading: Icon(manual
            ? Icons.visibility_outlined
            : i == 2
                ? Icons.warning_amber_rounded
                : Icons.check_circle_outline),
        title: Text(name, style: const TextStyle(fontWeight: FontWeight.w600)),
        subtitle: Text([
          date,
          '${r.viewCount} ${t("views", "ხედი")}',
          if (manual) t('Review', 'შეამოწმეთ')
        ].join(' · ')),
        trailing: Text('${(r.confidence * 100).round()}%', style: title),
        onTap: () => showModalBottomSheet<void>(
            context: context,
            builder: (_) => SafeArea(
                child: Padding(
                    padding: const EdgeInsets.all(26),
                    child: Column(
                        mainAxisSize: MainAxisSize.min,
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(name, style: heading),
                          Text(date, style: copy),
                          const SizedBox(height: 16),
                          Text(
                              manual
                                  ? t('Manual inspection recommended',
                                      'საჭიროა ხელით შემოწმება')
                                  : t('Visual estimate only',
                                      'მხოლოდ ვიზუალური შეფასება'),
                              style: title),
                          Text(
                              '${t("Views", "ხედები")}  ${r.viewCount}   ·   ${t("Mean score", "საშუალო ქულა")}  ${(r.confidence * 100).toStringAsFixed(1)}%',
                              style: copy),
                          if (r.agreement != null)
                            Text(
                                '${t("Agreement", "თანხვედრა")}  ${r.agreement!.split(" ").first}',
                                style: copy),
                          if (r.modelVersion != null)
                            Text('MobileNetV2 · ${r.modelVersion}', style: copy)
                        ])))));
  }

  List<Widget> home() => [
        Row(children: [
          const Icon(Icons.eco_rounded, size: 31),
          const SizedBox(width: 7),
          const Expanded(
              child: FittedBox(
                  fit: BoxFit.scaleDown,
                  alignment: Alignment.centerLeft,
                  child: Text('AgroLens',
                      style: TextStyle(
                          fontSize: 25,
                          fontWeight: FontWeight.w800,
                          letterSpacing: -.9)))),
          TextButton.icon(
              onPressed: language,
              icon: const Icon(Icons.language, size: 19),
              label: Text(ka ? 'EN' : 'KA'))
        ]),
        const SizedBox(height: 16),
        DecoratedBox(
            decoration: BoxDecoration(
                color: AppTheme.green, borderRadius: BorderRadius.circular(28)),
            child: ClipRRect(
                borderRadius: BorderRadius.circular(28),
                child: Stack(children: [
                  const Positioned(
                      top: 0,
                      right: -13,
                      width: 180,
                      height: 145,
                      child: CustomPaint(painter: Specimen())),
                  Padding(
                      padding: const EdgeInsets.all(22),
                      child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            const SizedBox(height: 2),
                            const Text('Samegrelo',
                                style: TextStyle(
                                    color: AppTheme.lime,
                                    fontSize: 15,
                                    fontWeight: FontWeight.w600)),
                            const SizedBox(height: 78),
                            Text(t('Inspect a hazelnut', 'თხილის შემოწმება'),
                                style: heading.copyWith(
                                    color: Colors.white, fontSize: 27)),
                            const SizedBox(height: 8),
                            Text(
                                t('Turn one nut between photos. We’ll ask for another angle when needed.',
                                    'ყოველი ფოტოს შემდეგ მოატრიალეთ იგივე თხილი. საჭიროებისას სხვა კუთხეს მოგთხოვთ.'),
                                style: copy.copyWith(
                                    color: const Color(0xffd4e8dc))),
                            const SizedBox(height: 20),
                            SizedBox(
                                width: double.infinity,
                                child: FilledButton.icon(
                                    style: FilledButton.styleFrom(
                                        backgroundColor: AppTheme.lime,
                                        foregroundColor: AppTheme.green,
                                        disabledBackgroundColor: Colors.white24,
                                        disabledForegroundColor: Colors.white),
                                    onPressed:
                                        engine == null ? null : () => inspect(),
                                    icon: const Icon(Icons.center_focus_strong),
                                    label: Text(t('Start inspection',
                                        'შემოწმების დაწყება')))),
                          ]))
                ]))),
        const SizedBox(height: 12),
        Row(children: [
          Icon(
              engine == null ? Icons.info_outline : Icons.offline_bolt_outlined,
              size: 18,
              color: AppTheme.muted),
          const SizedBox(width: 6),
          Expanded(
              child: Text(
                  loading
                      ? t('Checking model…', 'მოდელის შემოწმება…')
                      : engine == null
                          ? t('Model unavailable. Use the Android app.',
                              'მოდელი მიუწვდომელია. გამოიყენეთ Android.')
                          : t('Ready offline · Photos stay on this device',
                              'მუშაობს ინტერნეტის გარეშე · ფოტოები რჩება მოწყობილობაზე'),
                  style: copy.copyWith(fontSize: 13))),
          if (!loading && engine == null)
            TextButton(onPressed: load, child: Text(t('Retry', 'ხელახლა')))
        ]),
        const SizedBox(height: 10),
        ListTile(
            contentPadding: EdgeInsets.zero,
            leading: const Icon(Icons.photo_camera_outlined),
            title: Text(t('Single photo', 'ერთი ფოტო'), style: title),
            subtitle: Text(
                t('Quick preview of one side', 'ერთი მხარის სწრაფი შეფასება')),
            trailing: const Icon(Icons.chevron_right),
            enabled: engine != null,
            onTap: () => inspect(quick: true)),
        const Divider(),
        const SizedBox(height: 20),
        Text(t('Try a sample', 'სცადეთ ნიმუში'), style: title),
        const SizedBox(height: 12),
        Row(crossAxisAlignment: CrossAxisAlignment.start, children: [
          for (int i = 0; i < 3; i++)
            Expanded(
                child: Padding(
                    padding: EdgeInsets.only(right: i == 2 ? 0 : 9),
                    child: InkWell(
                        onTap: engine == null
                            ? null
                            : () => inspect(quick: true, sample: i),
                        child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              ClipRRect(
                                  borderRadius: BorderRadius.circular(15),
                                  child: AspectRatio(
                                      aspectRatio: 1.25,
                                      child: Image.asset(
                                          'assets/demo_images/${AppConstants.nutQualityLabels[i]}.jpg',
                                          fit: BoxFit.cover))),
                              const SizedBox(height: 5),
                              Text(nutName(t, i),
                                  style: const TextStyle(
                                      fontSize: 13,
                                      fontWeight: FontWeight.w600))
                            ]))))
        ]),
        if (records.isNotEmpty) ...[
          const SizedBox(height: 20),
          Text(t('Last inspection', 'ბოლო შემოწმება'), style: title),
          log(records.first)
        ]
      ];
  List<Widget> details() => [
        Text(t('Research notes', 'კვლევის შესახებ'), style: heading),
        const SizedBox(height: 20),
        Text(t('What the model sees', 'რას ამოიცნობს მოდელი'), style: title),
        Text(
            t('MobileNetV2 estimates visible shell condition or identifies a kernel. It cannot assess internal defects, food safety or plant diseases. Unrelated objects can receive high scores.',
                'MobileNetV2 აფასებს ნაჭუჭის ხილულ მდგომარეობას ან ამოიცნობს გულს. ვერ აფასებს შიდა დეფექტებს, სურსათის უვნებლობას ან მცენარის დაავადებებს. სხვა საგანმაც შეიძლება მაღალი ქულა მიიღოს.'),
            style: copy),
        const SizedBox(height: 20),
        Text(t('Controlled evaluation', 'კონტროლირებული შეფასება'),
            style: title),
        Text(
            t('Güneş, Hazelnuts V2 · 1,577 nuts. All ten views of each nut stayed together. Ten-view averaging with the Float32 export classified 234 of 238 test nuts correctly using the Python reference decoder. It missed 4 of 78 damaged nuts.',
                'Güneş, Hazelnuts V2 · 1 577 თხილი. ერთი თხილის ათივე ფოტო ერთ ჯგუფში დარჩა. ათი ხედით Float32 მოდელმა Python-ში 238-დან 234 სწორად ამოიცნო. 78 დაზიანებულიდან 4 გამორჩა.'),
            style: copy),
        const SizedBox(height: 20),
        Text(t('Guided inspection', 'შემოწმების წესი'), style: title),
        Text(
            t('In a simulation with 100 view orders per nut, 4.47 photos were used on average and 8.4% of inspections needed review.',
                'თითო თხილზე ხედების 100 მიმდევრობის სიმულაციაში საშუალოდ 4.47 ფოტო გახდა საჭირო. 8.4% ხელით შემოწმებას საჭიროებდა.'),
            style: copy),
        Text(
            t('This experimental rule can flag damage early. An intact result needs several distinct angles. Scores describe the model’s estimates. Field performance in Georgia is unverified.',
                'ექსპერიმენტულ წესს დაზიანების ადრე დაფიქსირება შეუძლია. მთელი ნაჭუჭის დასადასტურებლად რამდენიმე კუთხეა საჭირო. ქულა მოდელის შეფასებაა. საქართველოში საველე სიზუსტე ჯერ არ შემოწმებულა.'),
            style: copy),
        const SizedBox(height: 20),
        Text(t('Model on this device', 'მოდელი მოწყობილობაზე'), style: title),
        SelectableText(
            'MobileNetV2 · TFLite · 224 × 224\nSHA-256  ${engine?.version ?? "—"}',
            style: copy),
        const SizedBox(height: 16),
        const Text(
            'Engin Güneş (2022) · CC BY 4.0\ndoi.org/10.17632/dvvx6kst3f.2',
            style: copy),
        const SizedBox(height: 16),
        Text(
            t('Plant health is an archived demonstration. No plant diagnosis is available.',
                'მცენარის ჯანმრთელობის დემო არქივშია. მცენარის დიაგნოზი მიუწვდომელია.'),
            style: copy)
      ];
  @override
  Widget build(BuildContext context) {
    final names = [
      t('Inspect', 'შემოწმება'),
      t('History', 'ისტორია'),
      t('Research', 'კვლევა'),
      t('Settings', 'პარამეტრები')
    ];
    final icons = [
      Icons.center_focus_strong,
      Icons.history,
      Icons.science_outlined,
      Icons.tune
    ];
    return Scaffold(
        body: SafeArea(
            child: Align(
                alignment: Alignment.topCenter,
                child: ConstrainedBox(
                    constraints: const BoxConstraints(maxWidth: 560),
                    child: ListView(
                        key: ValueKey(tab),
                        padding: const EdgeInsets.fromLTRB(20, 20, 20, 26),
                        children: switch (tab) {
                          0 => home(),
                          1 => [
                              Text(names[1], style: heading),
                              const SizedBox(height: 14),
                              Text(
                                  records.isEmpty
                                      ? t('Save an inspection to see it here.',
                                          'შეინახეთ შემოწმება ისტორიის სანახავად.')
                                      : '${records.length} ${t("saved", "შენახული")} · ${records.where((r) => r.resultState != "confident").length} ${t("for review", "გადასამოწმებელი")}',
                                  style: copy),
                              for (final r in records) ...[
                                log(r),
                                const Divider()
                              ]
                            ],
                          2 => details(),
                          _ => [
                              Text(names[3], style: heading),
                              const SizedBox(height: 20),
                              SwitchListTile(
                                  title: const Text('ქართული'),
                                  subtitle: const Text('English / ქართული'),
                                  value: ka,
                                  onChanged: (_) => language()),
                              const Divider(),
                              const SizedBox(height: 20),
                              Text(t('Offline benchmark', 'სიჩქარის ტესტი'),
                                  style: title),
                              Text(
                                  t('Time 30 analyses using the bundled photos. Includes local file reading, decoding and scoring.',
                                      '30 ანალიზი ჩაშენებული ფოტოებით. დრო მოიცავს წაკითხვას, დეკოდირებასა და შეფასებას.'),
                                  style: copy),
                              if (timing) const LinearProgressIndicator(),
                              if (latency != null) Text(latency!, style: copy),
                              TextButton.icon(
                                  onPressed: engine == null || timing
                                      ? null
                                      : benchmark,
                                  icon: const Icon(Icons.timer_outlined),
                                  label: Text(
                                      t('Measure speed', 'სიჩქარის გაზომვა'))),
                              const SizedBox(height: 16),
                              Text(t('Privacy', 'კონფიდენციალურობა'),
                                  style: title),
                              Text(
                                  t('Up to 100 inspection summaries are saved locally. AgroLens does not upload your photos.',
                                      'მოწყობილობაზე ინახება 100-მდე შეჯამება. AgroLens არ ატვირთავს თქვენს ფოტოებს.'),
                                  style: copy),
                              TextButton.icon(
                                  onPressed: clear,
                                  icon: const Icon(Icons.delete_outline),
                                  label: Text(
                                      t('Clear history', 'ისტორიის წაშლა')))
                            ]
                        })))),
        bottomNavigationBar: NavigationBar(
            selectedIndex: tab,
            onDestinationSelected: (v) => setState(() => tab = v),
            destinations: [
              for (int i = 0; i < 4; i++)
                NavigationDestination(icon: Icon(icons[i]), label: names[i])
            ]));
  }
}
