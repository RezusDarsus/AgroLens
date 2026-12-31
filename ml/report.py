"""Render the five-page research brief from the published, verified tables."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from publish_results import DEST, verify
from quality import ROOT, read_csv
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

DOC = ROOT / "docs"
STEM = "nut_quality_model_float32"
BASE = DEST / "study" / STEM
pine = "#103F36"
gray = "#405752"
orange = "#b44a19"
lime = "#def29f"


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def pct(x):
    return f"{100 * x:.2f}%"


def ci(x):
    return " to ".join(pct(v) for v in x)


def plot():
    rows = read_csv(BASE / "views.csv")
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, key, heading in zip(
        axs,
        ["accuracy", "false_accept"],
        ["Correct classifications (%)", "Damaged nuts called intact (%)"],
    ):
        ax.set_title(heading, loc="left", pad=12, color=pine, fontweight="bold")
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", alpha=0.24)
        ax.set_xlabel("Views per nut")
        ax.set_xticks(range(1, 11))
        for method, label, c in [
            ("mean", "Mean", pine),
            ("vote", "Vote", "#487bb0"),
            ("max_damage", "Peak damage", orange),
            ("noisy_or", "Noisy-OR", "#866294"),
        ]:
            r = [v for v in rows if v["method"] == method]
            ax.plot(
                range(1, 11),
                [float(v[key]) * 100 for v in r],
                marker="o",
                ms=4,
                lw=2,
                color=c,
                label=label,
            )
    fig.legend(
        *axs[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False
    )
    fig.subplots_adjust(wspace=0.24, bottom=0.23, top=0.86, left=0.055, right=0.975)
    fig.savefig(DOC / "view-budget.png", dpi=170)
    plt.close(fig)


def main():
    verify()
    plot()
    for tag, file in [("regular", "DejaVuSans"), ("bold", "DejaVuSans-Bold")]:
        pdfmetrics.registerFont(
            TTFont(
                tag, str(Path(matplotlib.get_data_path()) / "fonts/ttf" / f"{file}.ttf")
            )
        )
    r = load(BASE / "report.json")
    a = r["adaptive"]
    b = r["ten_views"]
    s = load(BASE / "sensitivity.json")
    cv = Canvas(str(DOC / "AgroLens-study.pdf"), pagesize=A4)
    cv.setTitle("AgroLens • How many views are enough?")
    cv.setAuthor("AgroLens Samegrelo")
    W, H = A4

    def text(x, y, v, size=10, font="regular", color=pine):
        cv.setFillColor(HexColor(color))
        cv.setFont(font, size)
        cv.drawString(x, H - y, v)

    def page(n, section, heading, sub):
        if n > 1:
            cv.showPage()
        cv.setFillColor(HexColor(pine))
        cv.rect(0, H - 8, W, 8, fill=1, stroke=0)
        text(42, 41, "AgroLens  /  Samegrelo", 12, "bold")
        text(365, 41, section, 10, "regular", gray)
        text(42, 93, heading, 23, "bold")
        text(42, 120, sub, 10, "regular", gray)
        text(42, 812, "github.com/RezusDarsus/AgroLens", 9, "regular", gray)
        cv.linkURL("https://github.com/RezusDarsus/AgroLens", (40, 20, 270, 45))
        text(498, 812, f"{n}  /  5", 10, "bold")

    def para(y, v, size=10.2):
        for line in simpleSplit(v, "regular", size, 505):
            text(42, y, line, size, "regular", gray)
            y += size * 1.5
        return y

    def title(y, v):
        text(42, y, v, 13, "bold")

    def table(y, cols, widths, rows):
        for j, row in enumerate([cols, *rows]):
            cv.setFillColor(
                HexColor(pine if not j else "#eef4ee" if j % 2 else "#f9faf8")
            )
            cv.rect(42, H - y - 8, 510, 26, stroke=0, fill=1)
            x = 50
            for item, width in zip(row, widths):
                f = "bold" if not j or x == 50 else "regular"
                if pdfmetrics.stringWidth(item, f, 9) > width - 5:
                    raise ValueError(("Cell overflow", item, width))
                text(x, y, item, 9, f, "#ffffff" if not j else pine)
                x += width
            y += 26

    page(
        1,
        "01   /   Research question",
        "How many views are enough?",
        "An exploratory study of sequential, offline hazelnut inspection",
    )
    para(
        166,
        "Can a phone request fewer photographs while reducing the chance that a visibly damaged hazelnut is called intact? An early damage flag and a more cautious intact decision create an explicit trade-off between capture effort and human review.",
        11,
    )
    for j, (num, label) in enumerate(
        [
            (f"{a['mean_views']:.2f}", "views per nut"),
            (pct(a["review_rate"]), "manual review"),
            (pct(a["false_accept"]), "damage escapes"),
        ]
    ):
        x = 42 + j * 173
        cv.setFillColor(HexColor(lime if j == 0 else "#e7efeb"))
        cv.roundRect(x, H - 326, 163, 80, 8, fill=1, stroke=0)
        text(x + 12, 283, num, 21, "bold")
        text(x + 12, 306, label, 9)
    title(365, "What changes when the model can defer?")
    table(
        402,
        ["Float32 policy", "Views", "Correct¹", "Escapes²", "Review"],
        [180, 62, 94, 88, 86],
        [
            [
                "Mean of ten views",
                "10",
                pct(b["accuracy"]),
                pct(b["false_accept"]),
                "0%",
            ],
            [
                "Sequential rule",
                f"{a['mean_views']:.2f}",
                pct(a["accuracy"]),
                pct(a["false_accept"]),
                pct(a["review_rate"]),
            ],
        ],
    )
    para(
        488,
        "¹ Correct decisions divided by all inspections. Deferrals count as unresolved. ² Damaged nuts accepted as intact divided by all damaged nuts. Results for the sequential rule average 100 simulated orders per nut. Each nut has equal weight.",
        9,
    )
    title(566, "Interpretation")
    para(
        593,
        f"The sequential rule used {100 * (1 - a['mean_views'] / 10):.1f}% fewer photographs on average. It also deferred difficult cases. Accuracy among automatically decided cases was {pct(a['selective_accuracy'])}, a conditional figure that excludes the manual workload. The fixed rule made more correct decisions without assistance.",
    )
    title(693, "Scope")
    para(
        718,
        "The benchmark covers controlled photographs of 238 test objects. It cannot establish reliability on Georgian phone photographs, industrial sorting lines, hidden defects or food safety. The simulated savings exclude retakes and camera movement.",
    )
    page(
        2,
        "02   /   Methods",
        "One nut is one observation",
        "Grouped evaluation with fixed, validation-selected decision rules",
    )
    title(165, "Public data and the unit of analysis")
    para(
        190,
        "Güneş (2022) provides 15,770 RGB images of 1,577 hazelnuts from ten angles each. The audit decoded every image, checked SHA-256 duplicates and reproduced the archived group split. No physical ID crossed partitions.",
    )
    table(
        274,
        ["Split", "Intact", "Kernel", "Damaged", "Total nuts", "Images"],
        [110, 75, 75, 90, 83, 77],
        [
            ["Training", "374", "366", "363", "1,103", "11,030"],
            ["Validation", "80", "78", "78", "236", "2,360"],
            ["Test", "81", "79", "78", "238", "2,380"],
        ],
    )
    title(402, "Model and decision rule")
    para(
        428,
        "The original model uses MobileNetV2 transfer learning and a three-way softmax. We use the archived Float32 TFLite model, with 224 × 224 RGB pixels and normalization inside the graph. Temperature scaling minimizes validation cross-entropy. A 36-rule validation grid penalizes damage escapes, false flags, reviews, capture cost and errors.",
    )
    para(
        533,
        "A calibrated damage score of at least 0.90 flags a nut immediately. Otherwise, after at least five views, the leading class needs a mean score of 0.75 and 80% agreement. Intact or kernel decisions also require every damage score to stay at or below 0.25. Unresolved cases go to manual review at ten views.",
    )
    title(642, "Paired analysis")
    para(
        669,
        f"For each fixed budget we enumerate every subset of the ten views. We resample nuts rather than photographs in 3,000 paired bootstrap draws. The 95% interval for mean capture effort is {a['view_interval'][0]:.2f}–{a['view_interval'][1]:.2f} views. The interval for the change in escape rate is {ci(a['paired_escape_delta_ci'])} in absolute units. Only 78 damaged nuts underpin this estimate. The test set has been examined before, so the comparisons are exploratory.",
    )
    page(
        3,
        "03   /   Results",
        "The cost of a missed defect",
        "Fixed-budget policies use the same images and physical test objects",
    )
    cv.drawImage(str(DOC / "view-budget.png"), 32, H - 350, 530, 212, mask="auto")
    rows = [v for v in read_csv(BASE / "views.csv") if v["views"] == "10"]
    names = [
        "Mean probabilities",
        "Majority with mean tie-break",
        "Geometric mean",
        "Confidence weighting",
        "Maximum damage",
        "Noisy-OR",
    ]
    table(
        385,
        ["Ten-view rule", "Correct", "Damage recall", "Escapes", "False flags"],
        [181, 75, 98, 74, 82],
        [
            [
                name,
                *[
                    pct(float(v[k]))
                    for k in ["accuracy", "damage_recall", "false_accept", "false_flag"]
                ],
            ]
            for name, v in zip(names, rows)
        ],
    )
    para(
        590,
        "A false flag is an intact nut labeled damaged. Damage-sensitive rules use a 0.5 threshold and otherwise pick the leading non-damage class. Noisy-OR combines scores as one minus the product of non-damage scores. Correlated views can amplify weak evidence.",
    )
    title(678, "Does the order matter?")
    para(
        705,
        f"The recorded sequence required {s['recorded']['mean_views']:.2f} views with {pct(s['recorded']['review_rate'])} deferred. Reversing it required {s['reversed']['mean_views']:.2f} views with {pct(s['reversed']['review_rate'])} deferred. Neither sequence represents a validated user capture protocol.",
    )
    page(
        4,
        "04   /   Engineering",
        "Conversion and model selection",
        "Every variant used the same 2,380 held-out images and 238 test objects",
    )
    par = load(DEST / "parity/report.json")
    rows = []
    for key, label in [
        (STEM, "Float32"),
        ("nut_quality_model_dynamic_range", "Dynamic range"),
        ("nut_quality_model_int8", "Legacy INT8"),
        ("balanced_int8", "Fresh INT8"),
    ]:
        v = load(DEST / "study" / key / "report.json")
        bench = v["benchmark"]
        rows.append(
            [
                label,
                f"{bench['bytes'] / 1048576:.2f}",
                pct(bench["image_accuracy"]),
                pct(v["ten_views"]["accuracy"]),
                str(par["variants"][key + "_test"]["image"]["matches"]),
                f"{bench['invoke']['median_ms']:.1f}",
            ]
        )
    table(
        166,
        ["Model", "MiB", "Image", "Nut", "Matches", "p50 ms"],
        [134, 55, 75, 80, 82, 84],
        rows,
    )
    para(
        318,
        "Matches count equal top labels versus the folded Keras inference graph recovered from Float32. The original checkpoint is unavailable. Invoke times on a shared Windows CPU with two threads exclude image loading and are illustrative only. Fresh INT8 uses 300 different training nuts, 100 per class, and a rebuilt graph. More than one factor changed.",
        9.6,
    )
    title(416, "Frozen-feature comparison")
    rows = []
    for key, label in [
        ("mobilenet_v2", "MobileNetV2"),
        ("mobilenet_v3_large", "MobileNetV3-L"),
        ("efficientnet_b0", "EfficientNet-B0"),
    ]:
        v = load(DEST / "probes" / key / "report.json")["stats"]
        rows.append(
            [
                label,
                *[
                    f"{v[k]['mean'] * 100:.2f} ± {v[k]['sd'] * 100:.2f}"
                    for k in ["image_accuracy", "nut_accuracy", "damage_recall"]
                ],
            ]
        )
    table(
        450,
        ["Backbone", "Image (%)", "Nut (%)", "Damage recall (%)"],
        [139, 119, 116, 136],
        rows,
    )
    para(
        580,
        "Frozen ImageNet features with linear heads, 12 epochs, AdamW, validation loss selection and seeds 7, 42 and 2026. Values show mean ± sample SD across heads. Nut scores average ten views. These probes use a different training recipe from the deployed classifier. Strong results warrant a new capture domain before any model switch.",
    )
    title(683, "A negative calibration result")
    para(
        708,
        f"Temperature {r['policy']['temperature']:.3f} changed test image ECE from {pct(r['raw']['ece'])} to {pct(r['calibrated']['ece'])} using ten equal-width bins. Brier score moved from {r['raw']['brier']:.4f} to {r['calibrated']['brier']:.4f}. The validation-selected transform did not improve either test measure. Scores should not be interpreted as guarantees.",
    )
    page(
        5,
        "05   /   Failure analysis",
        "What the camera can miss",
        "Two damaged nuts from the first recorded view of each object",
    )
    cv.drawImage(
        str(DEST / "explain/attribution.png"), 57, H - 498, 480, 357, mask="auto"
    )
    e = load(DEST / "explain/report.json")
    para(
        520,
        "Highest-confidence correct and erroneous damaged examples among first views. Grad-CAM uses the exact gradient of the winning logit through global average pooling. Red occlusion cells indicate a score decrease after replacing the patch with gray. Neither map identifies a verified lesion.",
        9.7,
    )
    para(
        607,
        f"Keeping only an eight-pixel rim reduced accuracy from {pct(e['original_accuracy'])} to {pct(e['border_accuracy'])} on 238 first views. The rim may contain shell pixels and masking changes the input distribution. Field collection should vary phone, lot, lighting and background within each class.",
    )
    title(699, "Sources and reproduction")
    para(
        721,
        "Güneş, Hazelnuts V2 (2022), doi.org/10.17632/dvvx6kst3f.2, CC BY 4.0. Images annotated for this report. Sandler et al., MobileNetV2 (CVPR 2018). Guo et al., On Calibration of Modern Neural Networks (ICML 2017). Selvaraju et al., Grad-CAM (ICCV 2017). See the repository for per-object outputs, code and the prospective field protocol.",
        8.9,
    )
    cv.save()


if __name__ == "__main__":
    main()
