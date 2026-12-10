#!/usr/bin/env python3
"""Compute paired differences and scene-clustered 95% bootstrap confidence intervals.

Compares two methods (Method B minus Method A) across:
- OCR metrics from text_eval_per_box_seed.csv (Box Error Rate, Mean CER, Seed Disagreement)
  over all boxes, optional HR-solvable boxes (--hr-ocr), and diagnostic categories
  (numeric_or_date, latin_only, border_touching, cjk_signage).
- Optional whole-patch image metrics from compute_metrics.py summary CSVs
  (PSNR_Y, SSIM_Y, LPIPS, pair_px, pair_lpips).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import random
import re
from typing import Any


PATCH_SUFFIX_RE = re.compile(r"_patch\d+$", re.IGNORECASE)
ROLE_SUFFIX_RE = re.compile(r"_(?:LR|HR|lr|hr|x[24]|13mm|26mm|52mm)$", re.IGNORECASE)
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
DIGIT_RE = re.compile(r"[0-9]")
LATIN_RE = re.compile(r"[A-Za-z]")


def extract_scene_key(filename_or_stem: str) -> str:
    """Cluster patches/focal pairs by parent scene identifier."""
    stem = Path(filename_or_stem).stem
    while True:
        updated = PATCH_SUFFIX_RE.sub("", stem)
        updated = ROLE_SUFFIX_RE.sub("", updated)
        if updated == stem or not updated:
            break
        stem = updated
    return stem


def classify_box_categories(
    *,
    x: float,
    y: float,
    w: float,
    h: float,
    transcript: str,
    patch_size: int = 512,
    border_margin: int = 16,
) -> list[str]:
    """Classify box into non-exclusive diagnostic slices."""
    cats: list[str] = []
    if DIGIT_RE.search(transcript):
        cats.append("numeric_or_date")
    has_cjk = bool(CJK_RE.search(transcript))
    has_latin = bool(LATIN_RE.search(transcript))
    if has_latin and not has_cjk:
        cats.append("latin_only")
    if has_cjk:
        cats.append("cjk_signage")
    if (
        x <= border_margin
        or y <= border_margin
        or (x + w) >= (patch_size - border_margin)
        or (y + h) >= (patch_size - border_margin)
    ):
        cats.append("border_touching")
    return cats


def _pairwise_disagreement(preds: list[str]) -> float:
    n = len(preds)
    if n < 2:
        return 0.0
    total = n * (n - 1) // 2
    dis = 0
    for i in range(n):
        for j in range(i + 1, n):
            if preds[i] != preds[j]:
                dis += 1
    return dis / float(total)


def _mean(vals: list[float]) -> float:
    return sum(vals) / float(len(vals)) if vals else 0.0


def load_hr_solvable_keys(hr_csv: Path) -> set[tuple[str, int]]:
    """Return (image, box_id) pairs where HR OCR matches transcript exactly."""
    solvable: set[tuple[str, int]] = set()
    with hr_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if float(row["wrong_char"]) == 0.0:
                solvable.add((row["image"].strip(), int(row["box_id"])))
    return solvable


def load_per_box_eval(
    per_box_seed_csv: Path,
    *,
    patch_size: int = 512,
    border_margin: int = 16,
) -> dict[tuple[str, int], dict[str, Any]]:
    """Load per-box metrics aggregated across seeds from text_eval_per_box_seed.csv or per_box."""
    grouped: dict[tuple[str, int], list[dict[str, str]]] = {}
    with per_box_seed_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = (row["image"].strip(), int(row["box_id"]))
            grouped.setdefault(key, []).append(row)

    out: dict[tuple[str, int], dict[str, Any]] = {}
    for key, rows in grouped.items():
        if "seed" in rows[0]:
            rows = sorted(rows, key=lambda r: int(r["seed"]))
        preds = [r.get("ocr_norm", "") for r in rows]
        wrs = [float(r["wrong_char"]) for r in rows]
        cers = [float(r["cer"]) for r in rows]
        r0 = rows[0]
        x = float(r0.get("x", 0.0))
        y = float(r0.get("y", 0.0))
        w = float(r0.get("w", 0.0))
        h = float(r0.get("h", 0.0))
        gt = r0.get("gt_transcript", r0.get("gt_norm", ""))
        cats = classify_box_categories(
            x=x,
            y=y,
            w=w,
            h=h,
            transcript=gt,
            patch_size=patch_size,
            border_margin=border_margin,
        )
        out[key] = {
            "scene_key": extract_scene_key(key[0]),
            "box_err": _mean(wrs),
            "cer": _mean(cers),
            "seed_disag": _pairwise_disagreement(preds) if len(preds) >= 2 else 0.0,
            "all10_correct": 1.0 if (wrs and all(w == 0.0 for w in wrs)) else 0.0,
            "all10_same_wrong": 1.0 if (preds and len(set(preds)) == 1 and all(w > 0.0 for w in wrs)) else 0.0,
            "empty_ocr": _mean([1.0 if p.strip() == "" else 0.0 for p in preds]),
            "categories": cats,
        }
    return out


def load_image_metrics(metrics_summary_csv: Path) -> dict[str, dict[str, float]]:
    """Load per-image summary rows from compute_metrics.py output CSV."""
    rows_by_stem: dict[str, dict[str, float]] = {}
    with metrics_summary_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            stem = row.get("image_stem", "").strip()
            if not stem or stem == "ALL_IMAGES_MEAN":
                continue
            rows_by_stem[stem] = {
                "scene_key": extract_scene_key(stem),
                "psnr_y": float(row["psnr_y_mean"]),
                "ssim_y": float(row["ssim_y_mean"]),
                "lpips": float(row["lpips_mean"]),
                "pair_px": float(row.get("pairwise_seed_px_mean_abs_diff", 0.0)),
                "pair_lpips": float(row.get("pairwise_seed_lpips_mean", 0.0)),
            }
    return rows_by_stem


def bootstrap_paired_ci(
    clusters: list[tuple[list[float], list[float]]],
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired (B - A) point estimate and scene-clustered 95% bootstrap CI."""
    all_a = [v for a_list, _ in clusters for v in a_list]
    all_b = [v for _, b_list in clusters for v in b_list]
    n_units = len(all_a)
    n_scenes = len(clusters)
    if n_units == 0 or n_scenes == 0:
        return {
            "n_units": 0,
            "n_scenes": 0,
            "mean_a": None,
            "mean_b": None,
            "delta_b_minus_a": None,
            "ci95_low": None,
            "ci95_high": None,
        }

    mean_a = _mean(all_a)
    mean_b = _mean(all_b)
    point_delta = mean_b - mean_a

    # Precompute sum and count per scene for O(S) resampling per bootstrap draw
    scene_sums = [(sum(b_list) - sum(a_list), len(a_list)) for a_list, b_list in clusters]
    rng = random.Random(seed)
    boot_deltas: list[float] = []
    for _ in range(n_bootstrap):
        diff_sum = 0.0
        cnt_sum = 0
        for _s in range(n_scenes):
            d_s, c_s = scene_sums[rng.randrange(n_scenes)]
            diff_sum += d_s
            cnt_sum += c_s
        boot_deltas.append(diff_sum / float(cnt_sum))
    boot_deltas.sort()
    lo_idx = max(0, min(len(boot_deltas) - 1, math.floor(0.025 * (len(boot_deltas) - 1))))
    hi_idx = max(0, min(len(boot_deltas) - 1, math.ceil(0.975 * (len(boot_deltas) - 1))))

    return {
        "n_units": n_units,
        "n_scenes": n_scenes,
        "mean_a": round(mean_a, 6),
        "mean_b": round(mean_b, 6),
        "delta_b_minus_a": round(point_delta, 6),
        "ci95_low": round(boot_deltas[lo_idx], 6),
        "ci95_high": round(boot_deltas[hi_idx], 6),
    }


def _group_box_clusters(
    boxes_a: dict[tuple[str, int], dict[str, Any]],
    boxes_b: dict[tuple[str, int], dict[str, Any]],
    keys: list[tuple[str, int]],
    metric_name: str,
) -> list[tuple[list[float], list[float]]]:
    by_scene: dict[str, tuple[list[float], list[float]]] = {}
    for k in keys:
        scene = boxes_a[k]["scene_key"]
        a_list, b_list = by_scene.setdefault(scene, ([], []))
        a_list.append(boxes_a[k][metric_name])
        b_list.append(boxes_b[k][metric_name])
    return [by_scene[s] for s in sorted(by_scene)]


def _group_image_clusters(
    imgs_a: dict[str, dict[str, float]],
    imgs_b: dict[str, dict[str, float]],
    stems: list[str],
    metric_name: str,
) -> list[tuple[list[float], list[float]]]:
    by_scene: dict[str, tuple[list[float], list[float]]] = {}
    for s in stems:
        scene = imgs_a[s]["scene_key"]
        a_list, b_list = by_scene.setdefault(scene, ([], []))
        a_list.append(imgs_a[s][metric_name])
        b_list.append(imgs_b[s][metric_name])
    return [by_scene[sc] for sc in sorted(by_scene)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Scene-clustered paired 95% bootstrap CIs (B - A).")
    parser.add_argument("--method-a-ocr", "--ocr-a", dest="method_a_ocr", type=Path, required=True, help="Baseline/reference text_eval_per_box_seed.csv")
    parser.add_argument("--method-b-ocr", "--ocr-b", dest="method_b_ocr", type=Path, required=True, help="Comparison/proposed text_eval_per_box_seed.csv")
    parser.add_argument("--method-a-name", "--label-a", dest="method_a_name", type=str, default="Method A")
    parser.add_argument("--method-b-name", "--label-b", dest="method_b_name", type=str, default="Method B")
    parser.add_argument("--hr-ocr", type=Path, default=None, help="Optional HR text_eval_per_box.csv to define HR-solvable slice")
    parser.add_argument("--method-a-metrics", "--metrics-a", dest="method_a_metrics", type=Path, default=None, help="Optional compute_metrics summary CSV for Method A")
    parser.add_argument("--method-b-metrics", "--metrics-b", dest="method_b_metrics", type=Path, default=None, help="Optional compute_metrics summary CSV for Method B")
    parser.add_argument("--patch-size", type=int, default=512)
    parser.add_argument("--border-margin", type=int, default=16)
    parser.add_argument("--n-bootstrap", "--n-boot", dest="n_bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    boxes_a = load_per_box_eval(args.method_a_ocr.expanduser(), patch_size=args.patch_size, border_margin=args.border_margin)
    boxes_b = load_per_box_eval(args.method_b_ocr.expanduser(), patch_size=args.patch_size, border_margin=args.border_margin)
    common_keys = sorted(set(boxes_a.keys()) & set(boxes_b.keys()))
    if not common_keys:
        raise ValueError("No overlapping (image, box_id) entries between Method A and Method B OCR CSVs.")

    cohorts: dict[str, list[tuple[str, int]]] = {"all": common_keys}
    if args.hr_ocr is not None and args.hr_ocr.expanduser().is_file():
        solv_set = load_hr_solvable_keys(args.hr_ocr.expanduser())
        cohorts["hr_solvable"] = [k for k in common_keys if k in solv_set]
    for cat in ("numeric_or_date", "latin_only", "border_touching", "cjk_signage"):
        cohorts[cat] = [k for k in common_keys if cat in boxes_a[k]["categories"]]

    ocr_results: dict[str, dict[str, Any]] = {}
    for cohort_name, keys in cohorts.items():
        if not keys:
            continue
        ocr_results[cohort_name] = {
            metric: bootstrap_paired_ci(
                _group_box_clusters(boxes_a, boxes_b, keys, metric),
                n_bootstrap=args.n_bootstrap,
                seed=args.seed,
            )
            for metric in (
                "box_err",
                "cer",
                "seed_disag",
                "all10_correct",
                "all10_same_wrong",
                "empty_ocr",
            )
        }

    image_results: dict[str, Any] = {}
    if args.method_a_metrics is not None and args.method_b_metrics is not None:
        imgs_a = load_image_metrics(args.method_a_metrics.expanduser())
        imgs_b = load_image_metrics(args.method_b_metrics.expanduser())
        common_stems = sorted(set(imgs_a.keys()) & set(imgs_b.keys()))
        if common_stems:
            for metric in ("psnr_y", "ssim_y", "lpips", "pair_px", "pair_lpips"):
                image_results[metric] = bootstrap_paired_ci(
                    _group_image_clusters(imgs_a, imgs_b, common_stems, metric),
                    n_bootstrap=args.n_bootstrap,
                    seed=args.seed,
                )

    payload = {
        "method_a_name": args.method_a_name,
        "method_b_name": args.method_b_name,
        "n_bootstrap": args.n_bootstrap,
        "seed": args.seed,
        "ocr_cohorts": ocr_results,
        "whole_image_metrics": image_results,
    }

    print(f"=== Paired Comparison ({args.method_b_name} minus {args.method_a_name}, {args.n_bootstrap} scene-bootstrap CIs) ===")
    print("| Cohort / Metric | Units (Scenes) | Mean A | Mean B | Delta (B - A) | 95% Scene CI |")
    print("|---|---:|---:|---:|---:|---:|")
    for cohort_name, metrics_map in ocr_results.items():
        for metric_name, res in metrics_map.items():
            if res["n_units"] == 0:
                continue
            print(
                f"| `{cohort_name}` / `{metric_name}` | {res['n_units']} ({res['n_scenes']}) | "
                f"{res['mean_a']:.4f} | {res['mean_b']:.4f} | {res['delta_b_minus_a']:+.4f} | "
                f"[{res['ci95_low']:+.4f}, {res['ci95_high']:+.4f}] |"
            )
    for metric_name, res in image_results.items():
        if res["n_units"] == 0:
            continue
        print(
            f"| `whole_image` / `{metric_name}` | {res['n_units']} ({res['n_scenes']}) | "
            f"{res['mean_a']:.4f} | {res['mean_b']:.4f} | {res['delta_b_minus_a']:+.4f} | "
            f"[{res['ci95_low']:+.4f}, {res['ci95_high']:+.4f}] |"
        )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote paired CI summary to {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
