import argparse
import csv
import json
from pathlib import Path

SUMMARY_KEYS = {
    "psnr_y": "psnr_y_mean",
    "ssim_y": "ssim_y_mean",
    "lpips": "lpips_mean",
    "pair_px": "pairwise_seed_px_mean_abs_diff",
    "pair_lpips": "pairwise_seed_lpips_mean",
}
COST_KEYS = [
    "max_steps", "seed", "lambda_cons", "cons_active_ratio",
    "peak_vram_allocated_gib", "peak_vram_reserved_gib",
    "mean_step_time_sec", "p95_step_time_sec",
]


def whole_patch_rows(results_dir):
    rows = []
    for path in sorted(results_dir.glob("metrics_*_val_summary.csv")):
        label = path.name[len("metrics_"):-len("_val_summary.csv")]
        with path.open(newline="", encoding="utf-8") as f:
            mean = next(r for r in csv.DictReader(f) if r["image_stem"] == "ALL_IMAGES_MEAN")
        rows.append({"label": label, **{k: round(float(mean[v]), 4) for k, v in SUMMARY_KEYS.items()}})
    return rows


def cost_rows(results_dir):
    rows = []
    for path in sorted(results_dir.glob("phase3_*.json")):
        for m in json.loads(path.read_text(encoding="utf-8"))["methods"]:
            cost = m.get("training_cost")
            if not cost:
                continue
            row = {"label": m["label"], "source": path.name, **{k: cost[k] for k in COST_KEYS}}
            row["train_wall_hr"] = round(cost["mean_step_time_sec"] * cost["max_steps"] / 3600.0, 2)
            rows.append(row)
    return rows


def write_csv(rows, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out} ({len(rows)} rows)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", required=True)
    p.add_argument("--out-dir", default="results/phase3")
    a = p.parse_args()
    src = Path(a.results_dir)
    out = Path(a.out_dir)
    write_csv(whole_patch_rows(src), out / "phase3_val_whole_patch_means.csv")
    write_csv(cost_rows(src), out / "phase3_training_cost.csv")


if __name__ == "__main__":
    main()
