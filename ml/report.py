"""Plot the view-budget comparison from verified study results."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from publish_results import DEST, verify
from quality import ROOT, read_csv
DOC = ROOT / "docs"
STEM = "nut_quality_model_float32"
BASE = DEST / "study" / STEM
pine = "#103F36"
orange = "#b44a19"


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


if __name__ == "__main__":
    verify()
    plot()
