import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = {
    "lora2_t499_s231": {"label": "LoRA 2 (λ=0, t≤499)", "color": "#257de0", "marker": "o"},
    "lora3_t499_w15_s231": {"label": "LoRA 3 1/5 cons. (λ=0.2, t≤499)", "color": "#f47230", "marker": "s"},
    "lora3_maskonly_s231": {"label": "LoRA 3 mask-only cons. (λ=0.2, t≤499)", "color": "#2a9d5c", "marker": "D"},
}
PANELS = [
    ("solv_boxerr", "Solvable-63 box error rate (%) ↓", "{:.2f}%", "Box error rate (any char wrong)", (52, 86)),
    ("solv_cer", "Solvable-63 mean CER ↓", "{:.4f}", "Mean character error rate", (0.40, 0.65)),
    ("solv_disag", "Solvable-63 seed OCR disagreement (%) ↓", "{:.2f}%", "OCR disagreement across 10 seeds", (30, 54)),
    ("lpips", "Whole-patch LPIPS ↓", "{:.4f}", "Perceptual distance to HR", (0.38, 0.50)),
]
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"
REF = "#8a8a8a"
SELECTED_STEP = 1600


def style_axes(ax, steps, ylabel, ylim):
    ax.set_xticks(steps)
    ax.set_xlabel("Optimizer step (×4 minibatches)", color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT, fontsize=10)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=MUTED, labelsize=8.5)


def ref_line(ax, y, text, style):
    ax.axhline(y, color=REF, linewidth=1.2, linestyle=style, zorder=1)
    ax.annotate(
        text, xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(4, 0),
        textcoords="offset points", va="center", ha="left", fontsize=8, color=MUTED,
    )


def plot(data, out):
    steps = [0] + data["steps"]
    base = data["references"]["Base DoSSR"]
    bic = data["references"]["Bicubic x4"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.6), constrained_layout=True)
    for ax, (key, ylabel, fmt, title, ylim) in zip(axes.flat, PANELS):
        ax.axvline(SELECTED_STEP, color="#cfcfcf", linewidth=6, alpha=0.45, zorder=0)
        for run, spec in RUNS.items():
            ys = [base[key]] + data["runs"][run][key]
            ax.plot(
                steps, ys, color=spec["color"], linewidth=2, marker=spec["marker"],
                markersize=6.5, markeredgecolor="white", markeredgewidth=1.3,
                label=spec["label"], zorder=3,
            )
        ref_line(ax, base[key], "Base DoSSR\n" + fmt.format(base[key]), "--")
        if bic[key] is not None and ylim[0] <= bic[key] <= ylim[1]:
            ref_line(ax, bic[key], "Bicubic ×4\n" + fmt.format(bic[key]), ":")
        best = min(data["runs"][r][key][data["steps"].index(SELECTED_STEP)] for r in RUNS)
        ax.annotate(
            f"st{SELECTED_STEP} (selected)\nbest {fmt.format(best)}", xy=(SELECTED_STEP, ylim[1]),
            xytext=(0, -4), textcoords="offset points", ha="center", va="top",
            fontsize=8, color=MUTED,
        )
        style_axes(ax, steps, ylabel, ylim)
        ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    h, lab = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="outside upper center", ncol=3, frameon=False, fontsize=9.5)
    fig.suptitle(
        "Phase 3, Real-CE internal val (30 patches, 63 HR-solvable boxes × 10 seeds 42..51), training seed 231 — step 0 = Base DoSSR (LoRA B=0 at init)",
        fontsize=10, color=MUTED, y=-0.01, va="top",
    )
    fig.savefig(out, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--curves-json", default="results/phase3/phase3_val_curves_s231.json")
    p.add_argument("--out", default="docs/figures/phase3_val_curves.png")
    a = p.parse_args()
    data = json.loads(Path(a.curves_json).read_text(encoding="utf-8"))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    plot(data, out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
