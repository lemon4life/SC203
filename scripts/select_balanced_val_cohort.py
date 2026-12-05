#!/usr/bin/env python3
"""Select a balanced, leak-free internal validation cohort from RealCE/train val scenes."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.compute_paired_ci import CJK_RE, DIGIT_RE, LATIN_RE, extract_scene_key  # noqa: E402
from scripts.split_realce_by_scene import BOXES_CSV_FIELDS  # noqa: E402

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _is_truthy_readable(value: Any) -> bool:
    if value is None:
        return True
    s = str(value).strip().lower()
    return s in {"", "1", "true", "yes"}


def _index_images_by_name_and_stem(directory: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    if not directory.is_dir():
        raise FileNotFoundError(f"Patch directory not found: {directory}")
    for path in sorted(directory.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            index[path.name] = path
            index.setdefault(path.stem, path)
    return index


def select_balanced_val_cohort(
    *,
    splits_manifest: Path,
    val_boxes_csv: Path,
    patch_lr_dir: Path,
    patch_hr_dir: Path,
    output_dir: Path,
    max_latin: int = 30,
    max_cjk: int = 30,
    seed: int = 42,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build a balanced (Latin/numeric + CJK) internal validation cohort with zero train leakage."""
    manifest_data = json.loads(splits_manifest.expanduser().read_text(encoding="utf-8"))
    train_scenes = {str(s) for s in manifest_data.get("train_scenes", [])}
    val_scenes = {str(s) for s in manifest_data.get("val_scenes", [])}
    if not val_scenes:
        raise ValueError(f"splits_manifest has empty val_scenes: {splits_manifest}")
    overlap = train_scenes & val_scenes
    if overlap:
        raise ValueError(f"Train/val scene overlap detected in {splits_manifest}: {sorted(overlap)[:5]}")

    lr_index = _index_images_by_name_and_stem(patch_lr_dir.expanduser())
    hr_index = _index_images_by_name_and_stem(patch_hr_dir.expanduser())

    grouped_rows: dict[str, list[dict[str, Any]]] = {}
    with val_boxes_csv.expanduser().open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            image_name = str(row.get("image", "")).strip()
            if not image_name:
                continue
            grouped_rows.setdefault(image_name, []).append(row)

    # Evaluate every patch present in val_boxes_csv whose LR and HR PNGs exist
    candidates_by_scene: dict[str, list[dict[str, Any]]] = {}
    rng = random.Random(seed)
    for image_name in sorted(grouped_rows.keys()):
        lr_path = lr_index.get(image_name) or lr_index.get(Path(image_name).stem)
        hr_path = hr_index.get(image_name) or hr_index.get(Path(image_name).stem)
        if lr_path is None or hr_path is None:
            continue
        scene_key = extract_scene_key(image_name)
        if scene_key in train_scenes:
            raise ValueError(f"Leakage detected: {image_name} belongs to train scene {scene_key}")
        if scene_key not in val_scenes:
            raise ValueError(f"Patch {image_name} (scene {scene_key}) is not in val_scenes")

        rows = grouped_rows[image_name]
        readable_rows = [r for r in rows if _is_truthy_readable(r.get("readable", "1"))]
        if not readable_rows:
            continue
        cjk_n = 0
        latin_num_n = 0
        for r in readable_rows:
            txt = str(r.get("transcript", ""))
            has_cjk = bool(CJK_RE.search(txt))
            has_lat_or_num = bool(LATIN_RE.search(txt) or DIGIT_RE.search(txt))
            if has_cjk:
                cjk_n += 1
            elif has_lat_or_num:
                latin_num_n += 1
        candidates_by_scene.setdefault(scene_key, []).append(
            {
                "image": hr_path.name,
                "scene_key": scene_key,
                "lr_path": lr_path,
                "hr_path": hr_path,
                "rows": rows,
                "readable_count": len(readable_rows),
                "cjk_count": cjk_n,
                "latin_num_count": latin_num_n,
                "tie": rng.random(),
            }
        )

    # Pick at most one best patch per internal val scene
    best_per_scene: list[dict[str, Any]] = []
    for scene_key in sorted(candidates_by_scene.keys()):
        patches = candidates_by_scene[scene_key]
        patches.sort(
            key=lambda p: (p["readable_count"], p["latin_num_count"] + p["cjk_count"], -p["tie"]),
            reverse=True,
        )
        best_per_scene.append(patches[0])

    # Latin/numeric bucket: prefer pure non-CJK scenes first, then Latin-dominant scenes
    latin_pure = [
        p for p in best_per_scene if p["latin_num_count"] > 0 and p["cjk_count"] == 0
    ]
    latin_dom = [
        p for p in best_per_scene if p["latin_num_count"] > p["cjk_count"] and p["cjk_count"] > 0
    ]
    latin_pure.sort(key=lambda p: (p["latin_num_count"], p["readable_count"], p["image"]), reverse=True)
    latin_dom.sort(key=lambda p: (p["latin_num_count"], p["readable_count"], p["image"]), reverse=True)
    latin_selected: list[dict[str, Any]] = []
    selected_scenes: set[str] = set()
    for p in latin_pure + latin_dom:
        if len(latin_selected) >= max_latin:
            break
        latin_selected.append(p)
        selected_scenes.add(p["scene_key"])

    # CJK bucket from remaining internal val scenes
    cjk_pool = [
        p for p in best_per_scene if p["scene_key"] not in selected_scenes and p["cjk_count"] > 0
    ]
    cjk_pool.sort(key=lambda p: (p["cjk_count"], p["readable_count"], p["image"]), reverse=True)
    cjk_selected: list[dict[str, Any]] = []
    for p in cjk_pool:
        if len(cjk_selected) >= max_cjk:
            break
        cjk_selected.append(p)
        selected_scenes.add(p["scene_key"])

    selected = latin_selected + cjk_selected
    target_total = max_latin + max_cjk
    if len(selected) < target_total:
        leftover = [p for p in best_per_scene if p["scene_key"] not in selected_scenes]
        leftover.sort(key=lambda p: (p["readable_count"], p["image"]), reverse=True)
        for p in leftover:
            if len(selected) >= target_total:
                break
            selected.append(p)
            selected_scenes.add(p["scene_key"])

    selected.sort(key=lambda p: p["image"])
    out_root = output_dir.expanduser()
    if out_root.exists() and overwrite:
        shutil.rmtree(out_root)
    lr_out = out_root / "lr"
    hr_out = out_root / "hr"
    lr_out.mkdir(parents=True, exist_ok=True)
    hr_out.mkdir(parents=True, exist_ok=True)

    out_boxes: list[dict[str, Any]] = []
    total_cjk_boxes = 0
    total_latin_num_boxes = 0
    total_readable = 0
    for p in selected:
        shutil.copy2(p["lr_path"], lr_out / p["lr_path"].name)
        shutil.copy2(p["hr_path"], hr_out / p["hr_path"].name)
        total_cjk_boxes += p["cjk_count"]
        total_latin_num_boxes += p["latin_num_count"]
        total_readable += p["readable_count"]
        for r in p["rows"]:
            row_copy = {k: r.get(k, "") for k in BOXES_CSV_FIELDS}
            row_copy["image"] = p["hr_path"].name
            out_boxes.append(row_copy)

    boxes_out_path = out_root / "val_boxes.csv"
    with boxes_out_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=BOXES_CSV_FIELDS)
        writer.writeheader()
        writer.writerows(out_boxes)

    summary = {
        "seed": int(seed),
        "splits_manifest": str(splits_manifest),
        "train_val_scene_overlap_count": len(overlap),
        "num_selected_patches": len(selected),
        "num_unique_scenes": len({p["scene_key"] for p in selected}),
        "latin_bucket_patches": len(latin_selected),
        "cjk_bucket_patches": len(cjk_selected),
        "total_readable_boxes": total_readable,
        "cjk_readable_boxes": total_cjk_boxes,
        "latin_or_num_readable_boxes": total_latin_num_boxes,
        "selected_scenes": [p["scene_key"] for p in selected],
        "selected_images": [p["image"] for p in selected],
        "lr_dir": str(lr_out),
        "hr_dir": str(hr_out),
        "val_boxes_csv": str(boxes_out_path),
    }
    manifest_out = out_root / "balanced_val_cohort_manifest.json"
    manifest_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_self_test() -> int:
    """Verify leak-free scene filtering, script balancing, and deterministic outputs."""
    from PIL import Image

    with tempfile.TemporaryDirectory(prefix="sc203-bal-val-") as tmpdir:
        tmp = Path(tmpdir)
        splits = {
            "train_scenes": ["scene_train_0", "scene_train_1"],
            "val_scenes": [f"scene_val_{i}" for i in range(6)],
        }
        splits_path = tmp / "splits.json"
        splits_path.write_text(json.dumps(splits), encoding="utf-8")

        lr_dir = tmp / "patches" / "lr"
        hr_dir = tmp / "patches" / "hr"
        lr_dir.mkdir(parents=True)
        hr_dir.mkdir(parents=True)

        box_rows: list[dict[str, Any]] = []
        # 3 Latin-only val scenes, 3 CJK-only val scenes (2 patches each to verify 1-per-scene dedup)
        for i in range(6):
            for p_idx in range(2):
                name = f"scene_val_{i}_patch{p_idx}.png"
                Image.new("RGB", (32, 32), (10, 20, 30)).save(lr_dir / name)
                Image.new("RGB", (128, 128), (40, 50, 60)).save(hr_dir / name)
                text = f"SALE{i}99" if i < 3 else f"商店{i}"
                box_rows.append(
                    {
                        "image": name,
                        "box_id": 0,
                        "x": 10,
                        "y": 10,
                        "w": 40,
                        "h": 20,
                        "transcript": text,
                        "readable": 1,
                    }
                )

        boxes_csv = tmp / "val_boxes.csv"
        with boxes_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=BOXES_CSV_FIELDS)
            w.writeheader()
            w.writerows(box_rows)

        out_dir = tmp / "balanced_out"
        res = select_balanced_val_cohort(
            splits_manifest=splits_path,
            val_boxes_csv=boxes_csv,
            patch_lr_dir=lr_dir,
            patch_hr_dir=hr_dir,
            output_dir=out_dir,
            max_latin=2,
            max_cjk=2,
            seed=42,
        )
        assert res["train_val_scene_overlap_count"] == 0
        assert res["num_selected_patches"] == 4
        assert res["num_unique_scenes"] == 4
        assert res["latin_bucket_patches"] == 2
        assert res["cjk_bucket_patches"] == 2
        assert all(s.startswith("scene_val_") for s in res["selected_scenes"])
        assert len(list((out_dir / "lr").glob("*.png"))) == 4
        assert len(list((out_dir / "hr").glob("*.png"))) == 4

        # Verify strict train-leakage rejection
        leak_rows = box_rows + [
            {
                "image": "scene_train_0_patch0.png",
                "box_id": 0,
                "x": 5,
                "y": 5,
                "w": 10,
                "h": 10,
                "transcript": "LEAK",
                "readable": 1,
            }
        ]
        Image.new("RGB", (32, 32)).save(lr_dir / "scene_train_0_patch0.png")
        Image.new("RGB", (128, 128)).save(hr_dir / "scene_train_0_patch0.png")
        leak_csv = tmp / "leak_boxes.csv"
        with leak_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=BOXES_CSV_FIELDS)
            w.writeheader()
            w.writerows(leak_rows)
        try:
            select_balanced_val_cohort(
                splits_manifest=splits_path,
                val_boxes_csv=leak_csv,
                patch_lr_dir=lr_dir,
                patch_hr_dir=hr_dir,
                output_dir=tmp / "leak_out",
                max_latin=2,
                max_cjk=2,
            )
            raise AssertionError("Expected leakage ValueError was not raised")
        except ValueError as err:
            assert "Leakage" in str(err)

    print("[PASS] select_balanced_val_cohort.py --self-test (zero leakage, 1-per-scene, script balance)")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits-manifest", type=Path, default=Path("data/realce_splits_manifest.json"))
    parser.add_argument("--val-boxes-csv", type=Path, default=Path("data/realce_val_boxes.csv"))
    parser.add_argument("--patch-lr-dir", type=Path, default=None)
    parser.add_argument("--patch-hr-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--max-latin", type=int, default=30)
    parser.add_argument("--max-cjk", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return run_self_test()
    if not (args.patch_lr_dir and args.patch_hr_dir and args.output_dir):
        raise ValueError("--patch-lr-dir, --patch-hr-dir, and --output-dir are required")
    summary = select_balanced_val_cohort(
        splits_manifest=args.splits_manifest,
        val_boxes_csv=args.val_boxes_csv,
        patch_lr_dir=args.patch_lr_dir,
        patch_hr_dir=args.patch_hr_dir,
        output_dir=args.output_dir,
        max_latin=args.max_latin,
        max_cjk=args.max_cjk,
        seed=args.seed,
        overwrite=args.overwrite,
    )
    print(json.dumps({k: v for k, v in summary.items() if k not in ("selected_scenes", "selected_images")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
