#!/usr/bin/env python3
"""Build anonymized A/B image cards and blinding key for the SC203 human user study.

Generates 16 mobile-friendly PNG cards without running any GPU model:
- Part 1 (Q01-Q10): Single-seed (seed=42) legibility comparisons:
    * 4 RealCE/val:   base_dossr vs lora3_s0p75
    * 2 RealSRVal:    base_dossr vs lora3_s0p75
    * 2 RealCE/val:   ccsr_v2    vs lora3_s0p75
    * 2 RealSRVal:    ccsr_v2    vs lora3_s0p75
- Part 2 (Q11-Q16): Multi-seed stability strips across seeds (42, 46, 48):
    * 2 RealCE/val:   base_dossr vs lora3_s0p75
    * 1 RealSRVal:    base_dossr vs lora3_s0p75
    * 3 RealSRVal:    ccsr_v2    vs lora3_s1p00

Model identities and transcripts are omitted from cards (`cards/q01.png`..`cards/q16.png`)
and stored strictly in `blind_key.csv` for post-collection unblinding.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import csv
from pathlib import Path
import random
import re
import tempfile
from typing import Any

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
DIGIT_RE = re.compile(r"[0-9]")
LATIN_RE = re.compile(r"[A-Za-z]")
PATCH_SUFFIX_RE = re.compile(r"_patch\d+$", re.IGNORECASE)
ROLE_SUFFIX_RE = re.compile(r"_(?:LR|HR|lr|hr|x[24]|13mm|26mm|52mm)$", re.IGNORECASE)

PART2_SEEDS = (42, 46, 48)
PART1_SEED = 42


@dataclass(frozen=True)
class CandidateBox:
    suite: str
    image_name: str
    stem: str
    scene_key: str
    box_id: int
    x: int
    y: int
    w: int
    h: int
    transcript: str
    category: str
    hr_unsolvable: bool


@dataclass(frozen=True)
class QuestionSpec:
    qid: str
    part: str
    suite: str
    baseline: str
    candidate: str
    seeds: tuple[int, ...]
    box: CandidateBox
    flipped: bool

    @property
    def method_a(self) -> str:
        return self.candidate if self.flipped else self.baseline

    @property
    def method_b(self) -> str:
        return self.baseline if self.flipped else self.candidate


def _extract_scene_key(filename_or_stem: str) -> str:
    stem = Path(filename_or_stem).stem
    while True:
        updated = PATCH_SUFFIX_RE.sub("", stem)
        updated = ROLE_SUFFIX_RE.sub("", updated)
        if updated == stem or not updated:
            break
        stem = updated
    return stem


def _categorize_box(box_id: int, x: int, y: int, w: int, h: int, transcript: str, img_size: int = 512) -> str:
    _ = box_id
    if x <= 4 or y <= 4 or (x + w) >= (img_size - 4) or (y + h) >= (img_size - 4):
        return "border_touching"
    if DIGIT_RE.search(transcript):
        return "numeric_or_date"
    if LATIN_RE.search(transcript) and not CJK_RE.search(transcript):
        return "latin_only"
    if CJK_RE.search(transcript):
        return "cjk_signage"
    return "other"


def _load_hr_unsolvable(hr_csv: Path | None) -> set[tuple[str, int]]:
    unsolvable: set[tuple[str, int]] = set()
    if hr_csv is None or not hr_csv.is_file():
        return unsolvable
    with hr_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            stem = Path(row.get("image_stem") or row.get("image") or "").stem
            box_id_raw = row.get("box_id")
            if not stem or not box_id_raw:
                continue
            try:
                cer = float(row.get("cer", "0"))
                if cer > 0.0:
                    unsolvable.add((stem, int(float(box_id_raw))))
            except ValueError:
                continue
    return unsolvable


def _resolve_seed_image(study_root: Path, seed: int, stem: str) -> Path | None:
    seed_dir = study_root / f"seed_{seed}"
    for cand in (seed_dir / f"{stem}_0.png", seed_dir / f"{stem}.png"):
        if cand.is_file():
            return cand
    return None


def _resolve_lr_image(lr_dir: Path | None, stem: str) -> Path | None:
    if lr_dir is None or not lr_dir.is_dir():
        return None
    for ext in (".png", ".jpg", ".jpeg", ".bmp", ".webp"):
        cand = lr_dir / f"{stem}{ext}"
        if cand.is_file():
            return cand
    return None


def load_candidate_boxes(
    *,
    suite: str,
    boxes_csv: Path,
    hr_csv: Path | None,
    method_dirs: dict[str, Path],
    required_methods: tuple[str, ...],
    required_seeds: tuple[int, ...],
    min_w: int = 28,
    min_h: int = 16,
) -> list[CandidateBox]:
    if not boxes_csv.is_file():
        raise FileNotFoundError(f"Boxes CSV not found for {suite}: {boxes_csv}")
    unsolvable_keys = _load_hr_unsolvable(hr_csv)
    candidates: list[CandidateBox] = []
    with boxes_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            readable = (row.get("readable") or "yes").strip().lower()
            if readable not in ("yes", "true", "1"):
                continue
            image_name = (row.get("image") or row.get("image_stem") or "").strip()
            if not image_name:
                continue
            stem = Path(image_name).stem
            box_id = int(float(row["box_id"]))
            x = int(float(row["x"]))
            y = int(float(row["y"]))
            w = int(float(row["w"]))
            h = int(float(row["h"]))
            transcript = (row.get("transcript") or "").strip()
            if w < min_w or h < min_h or not transcript:
                continue

            all_present = True
            for m_name in required_methods:
                m_root = method_dirs[m_name]
                if not all(_resolve_seed_image(m_root, sd, stem) is not None for sd in required_seeds):
                    all_present = False
                    break
            if not all_present:
                continue

            cat = _categorize_box(box_id, x, y, w, h, transcript)
            candidates.append(
                CandidateBox(
                    suite=suite,
                    image_name=image_name,
                    stem=stem,
                    scene_key=_extract_scene_key(stem),
                    box_id=box_id,
                    x=x,
                    y=y,
                    w=w,
                    h=h,
                    transcript=transcript,
                    category=cat,
                    hr_unsolvable=(stem, box_id) in unsolvable_keys,
                )
            )
    return candidates


def _pick_stratified(
    pool: list[CandidateBox],
    n: int,
    *,
    rng: random.Random,
    used_scenes: set[str],
    used_boxes: set[tuple[str, str, int]],
    prefer_unsolvable: int = 0,
) -> list[CandidateBox]:
    fresh_pool = [b for b in pool if (b.suite, b.stem, b.box_id) not in used_boxes]
    if len(fresh_pool) < n:
        raise RuntimeError(f"Not enough boxes in pool ({len(fresh_pool)} < {n})")

    shuffled = list(fresh_pool)
    rng.shuffle(shuffled)

    chosen: list[CandidateBox] = []
    chosen_scenes: set[str] = set()

    def _take(item: CandidateBox) -> None:
        chosen.append(item)
        chosen_scenes.add(item.scene_key)
        used_scenes.add(item.scene_key)
        used_boxes.add((item.suite, item.stem, item.box_id))

    if prefer_unsolvable > 0:
        for b in shuffled:
            if len(chosen) >= prefer_unsolvable:
                break
            if b.hr_unsolvable and b.scene_key not in used_scenes:
                _take(b)

    target_cats = ("latin_only", "numeric_or_date", "border_touching", "cjk_signage")
    for cat in target_cats:
        if len(chosen) >= n:
            break
        for b in shuffled:
            if (b.suite, b.stem, b.box_id) in used_boxes or b.scene_key in used_scenes:
                continue
            if b.category == cat:
                _take(b)
                break

    for b in shuffled:
        if len(chosen) >= n:
            break
        if (b.suite, b.stem, b.box_id) not in used_boxes and b.scene_key not in used_scenes:
            _take(b)

    for b in shuffled:
        if len(chosen) >= n:
            break
        if (b.suite, b.stem, b.box_id) not in used_boxes and b.scene_key not in chosen_scenes:
            _take(b)

    for b in shuffled:
        if len(chosen) >= n:
            break
        if (b.suite, b.stem, b.box_id) not in used_boxes:
            _take(b)

    return chosen


def _crop_panel(path: Path, box: CandidateBox, *, target_h: int = 160, max_w: int = 380, pad: int = 16) -> Any:
    from PIL import Image

    resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
    bicubic = getattr(getattr(Image, "Resampling", Image), "BICUBIC")
    with Image.open(path) as raw:
        im = raw.convert("RGB")
        if im.size != (512, 512):
            im = im.resize((512, 512), resample=bicubic)
        left = max(0, box.x - pad)
        top = max(0, box.y - pad)
        right = min(im.width, box.x + box.w + pad)
        bottom = min(im.height, box.y + box.h + pad)
        crop = im.crop((left, top, right, bottom))
        cw, ch = crop.size
        scale = min(target_h / max(1, ch), max_w / max(1, cw))
        nw = max(48, int(round(cw * scale)))
        nh = max(32, int(round(ch * scale)))
        return crop.resize((nw, nh), resample=resample)


def _load_font(size: int) -> Any:
    from PIL import ImageFont

    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def render_question_card(
    spec: QuestionSpec,
    *,
    method_dirs: dict[str, dict[str, Path]],
    lr_dirs: dict[str, Path | None],
    out_path: Path,
) -> None:
    from PIL import Image, ImageDraw

    font_title = _load_font(18)
    font_label = _load_font(16)
    font_sub = _load_font(13)

    suite_lr = lr_dirs.get(spec.suite)
    lr_path = _resolve_lr_image(suite_lr, spec.box.stem)
    margin = 18
    gap = 16
    header_h = 54
    label_h = 28

    if spec.part == "legibility":
        seed = spec.seeds[0]
        p_a = _resolve_seed_image(method_dirs[spec.suite][spec.method_a], seed, spec.box.stem)
        p_b = _resolve_seed_image(method_dirs[spec.suite][spec.method_b], seed, spec.box.stem)
        assert p_a is not None and p_b is not None

        panels: list[tuple[str, Any]] = []
        if lr_path is not None:
            panels.append(("Input LR (4x)", _crop_panel(lr_path, spec.box, target_h=170, max_w=300)))
        panels.append(("Option A", _crop_panel(p_a, spec.box, target_h=170, max_w=340)))
        panels.append(("Option B", _crop_panel(p_b, spec.box, target_h=170, max_w=340)))

        panel_w = max(im.width for _, im in panels)
        panel_h = max(im.height for _, im in panels)
        canvas_w = margin * 2 + len(panels) * panel_w + (len(panels) - 1) * gap
        canvas_h = header_h + label_h + panel_h + margin * 2

        canvas = Image.new("RGB", (canvas_w, canvas_h), (248, 250, 252))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, canvas_w, header_h], fill=(24, 58, 104))
        draw.text((margin, 10), f"{spec.qid}  |  Single-Run Text Legibility", fill=(255, 255, 255), font=font_title)
        draw.text((margin, 32), "Compare Option A vs. Option B for clear, distortion-free letters/digits.", fill=(219, 234, 254), font=font_sub)

        for idx, (lbl, im) in enumerate(panels):
            px = margin + idx * (panel_w + gap)
            ly = header_h + 10
            draw.text((px, ly), lbl, fill=(30, 41, 59), font=font_label)
            draw.rectangle([px - 1, ly + label_h - 1, px + im.width + 1, ly + label_h + im.height + 1], outline=(180, 192, 208), width=1)
            canvas.paste(im, (px, ly + label_h))
    else:
        rows_imgs: list[tuple[str, list[Any]]] = []
        for lbl, m_name in (("Row A (3 random runs)", spec.method_a), ("Row B (3 random runs)", spec.method_b)):
            imgs = []
            for sd in spec.seeds:
                p = _resolve_seed_image(method_dirs[spec.suite][m_name], sd, spec.box.stem)
                assert p is not None
                imgs.append(_crop_panel(p, spec.box, target_h=125, max_w=270))
            rows_imgs.append((lbl, imgs))

        lr_im = _crop_panel(lr_path, spec.box, target_h=125, max_w=240) if lr_path is not None else None
        cell_w = max(im.width for _, row in rows_imgs for im in row)
        cell_h = max(im.height for _, row in rows_imgs for im in row)
        n_cols = len(spec.seeds) + (1 if lr_im is not None else 0)
        canvas_w = margin * 2 + n_cols * cell_w + (n_cols - 1) * gap
        row_block_h = label_h + cell_h + 14
        canvas_h = header_h + 10 + 2 * row_block_h + margin

        canvas = Image.new("RGB", (canvas_w, canvas_h), (248, 250, 252))
        draw = ImageDraw.Draw(canvas)
        draw.rectangle([0, 0, canvas_w, header_h], fill=(24, 58, 104))
        draw.text((margin, 10), f"{spec.qid}  |  Consistency Across 3 Random Runs", fill=(255, 255, 255), font=font_title)
        draw.text((margin, 32), "Which row keeps the exact characters more consistent across the 3 runs while staying readable?", fill=(219, 234, 254), font=font_sub)

        for r_idx, (lbl, imgs) in enumerate(rows_imgs):
            ry = header_h + 10 + r_idx * row_block_h
            draw.text((margin, ry), lbl, fill=(30, 41, 59), font=font_label)
            col_offset = 0
            if lr_im is not None:
                if r_idx == 0:
                    draw.text((margin, ry + label_h - 18), "LR (4x)", fill=(100, 116, 139), font=font_sub)
                    canvas.paste(lr_im, (margin, ry + label_h))
                col_offset = 1
            for c_idx, im in enumerate(imgs):
                px = margin + (c_idx + col_offset) * (cell_w + gap)
                py = ry + label_h
                draw.rectangle([px - 1, py - 1, px + im.width + 1, py + im.height + 1], outline=(180, 192, 208), width=1)
                canvas.paste(im, (px, py))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")


def build_study(
    *,
    drive_base: Path,
    realsr_boxes_csv: Path,
    realsr_lr_dir: Path | None,
    realce_boxes_csv: Path | None,
    realce_lr_dir: Path | None,
    output_dir: Path,
    seed: int = 42,
) -> list[QuestionSpec]:
    outputs_root = drive_base / "outputs"
    method_dirs: dict[str, dict[str, Path]] = {
        "realce_val": {
            "base_dossr": outputs_root / "heldout-realce-val-base_dossr-10seed",
            "lora3_s0p75": outputs_root / "p4-heldout-realce_val-p4_lora3_s231_scale0p75-10seed",
            "lora3_s1p00": outputs_root / "heldout-realce-val-lora3_proposed_s231-10seed",
            "ccsr_v2": outputs_root / "p4-ccsr-realce-val",
        },
        "realsrval": {
            "base_dossr": outputs_root / "heldout-realsrval-base_dossr-10seed",
            "lora3_s0p75": outputs_root / "p4-heldout-realsrval-p4_lora3_s231_scale0p75-10seed",
            "lora3_s1p00": outputs_root / "heldout-realsrval-lora3_proposed_s231-10seed",
            "ccsr_v2": outputs_root / "p4-ccsr-realsrval",
        },
    }

    if realce_boxes_csv is None:
        for cand in (
            drive_base / "results_phase3_heldout" / "realce_val" / "realce_official_val_boxes.csv",
            drive_base / "results_phase4_ccsr" / "realce_val" / "realce_official_val_boxes.csv",
        ):
            if cand.is_file():
                realce_boxes_csv = cand
                break
    if realce_boxes_csv is None:
        raise FileNotFoundError("Could not locate realce_official_val_boxes.csv under --drive-base")

    realce_hr_csv = drive_base / "results_phase3_heldout" / "realce_val" / "ocr_references" / "text_eval_hr_ceiling_per_box.csv"
    realsr_hr_csv = drive_base / "results_phase3_heldout" / "realsrval" / "ocr_references" / "text_eval_hr_ceiling_per_box.csv"

    realce_p1_base = load_candidate_boxes(
        suite="realce_val",
        boxes_csv=realce_boxes_csv,
        hr_csv=realce_hr_csv,
        method_dirs=method_dirs["realce_val"],
        required_methods=("base_dossr", "lora3_s0p75"),
        required_seeds=(PART1_SEED,),
    )
    realce_p1_ccsr = load_candidate_boxes(
        suite="realce_val",
        boxes_csv=realce_boxes_csv,
        hr_csv=realce_hr_csv,
        method_dirs=method_dirs["realce_val"],
        required_methods=("ccsr_v2", "lora3_s0p75"),
        required_seeds=(PART1_SEED,),
    )
    realsr_p1_base = load_candidate_boxes(
        suite="realsrval",
        boxes_csv=realsr_boxes_csv,
        hr_csv=realsr_hr_csv,
        method_dirs=method_dirs["realsrval"],
        required_methods=("base_dossr", "lora3_s0p75"),
        required_seeds=(PART1_SEED,),
    )
    realsr_p1_ccsr = load_candidate_boxes(
        suite="realsrval",
        boxes_csv=realsr_boxes_csv,
        hr_csv=realsr_hr_csv,
        method_dirs=method_dirs["realsrval"],
        required_methods=("ccsr_v2", "lora3_s0p75"),
        required_seeds=(PART1_SEED,),
    )

    realce_p2_base = load_candidate_boxes(
        suite="realce_val",
        boxes_csv=realce_boxes_csv,
        hr_csv=realce_hr_csv,
        method_dirs=method_dirs["realce_val"],
        required_methods=("base_dossr", "lora3_s0p75"),
        required_seeds=PART2_SEEDS,
    )
    realsr_p2_base = load_candidate_boxes(
        suite="realsrval",
        boxes_csv=realsr_boxes_csv,
        hr_csv=realsr_hr_csv,
        method_dirs=method_dirs["realsrval"],
        required_methods=("base_dossr", "lora3_s0p75"),
        required_seeds=PART2_SEEDS,
    )
    realsr_p2_ccsr = load_candidate_boxes(
        suite="realsrval",
        boxes_csv=realsr_boxes_csv,
        hr_csv=realsr_hr_csv,
        method_dirs=method_dirs["realsrval"],
        required_methods=("ccsr_v2", "lora3_s1p00"),
        required_seeds=PART2_SEEDS,
    )

    rng = random.Random(seed)
    used_scenes: set[str] = set()
    used_boxes: set[tuple[str, str, int]] = set()

    plan_blocks: list[tuple[str, str, str, str, tuple[int, ...], list[CandidateBox]]] = [
        ("legibility", "realce_val", "base_dossr", "lora3_s0p75", (PART1_SEED,), _pick_stratified(realce_p1_base, 4, rng=rng, used_scenes=used_scenes, used_boxes=used_boxes, prefer_unsolvable=1)),
        ("legibility", "realsrval", "base_dossr", "lora3_s0p75", (PART1_SEED,), _pick_stratified(realsr_p1_base, 2, rng=rng, used_scenes=used_scenes, used_boxes=used_boxes, prefer_unsolvable=1)),
        ("legibility", "realce_val", "ccsr_v2", "lora3_s0p75", (PART1_SEED,), _pick_stratified(realce_p1_ccsr, 2, rng=rng, used_scenes=used_scenes, used_boxes=used_boxes)),
        ("legibility", "realsrval", "ccsr_v2", "lora3_s0p75", (PART1_SEED,), _pick_stratified(realsr_p1_ccsr, 2, rng=rng, used_scenes=used_scenes, used_boxes=used_boxes)),
        ("stability", "realce_val", "base_dossr", "lora3_s0p75", PART2_SEEDS, _pick_stratified(realce_p2_base, 2, rng=rng, used_scenes=used_scenes, used_boxes=used_boxes)),
        ("stability", "realsrval", "base_dossr", "lora3_s0p75", PART2_SEEDS, _pick_stratified(realsr_p2_base, 1, rng=rng, used_scenes=used_scenes, used_boxes=used_boxes)),
        ("stability", "realsrval", "ccsr_v2", "lora3_s1p00", PART2_SEEDS, _pick_stratified(realsr_p2_ccsr, 3, rng=rng, used_scenes=used_scenes, used_boxes=used_boxes)),
    ]

    specs: list[QuestionSpec] = []
    q_idx = 1
    for part, suite, baseline, candidate, seeds, boxes in plan_blocks:
        for box in boxes:
            specs.append(
                QuestionSpec(
                    qid=f"Q{q_idx:02d}",
                    part=part,
                    suite=suite,
                    baseline=baseline,
                    candidate=candidate,
                    seeds=seeds,
                    box=box,
                    flipped=(rng.random() < 0.5),
                )
            )
            q_idx += 1

    cards_dir = output_dir / "cards"
    lr_dirs = {"realce_val": realce_lr_dir, "realsrval": realsr_lr_dir}
    for sp in specs:
        render_question_card(
            sp,
            method_dirs=method_dirs,
            lr_dirs=lr_dirs,
            out_path=cards_dir / f"{sp.qid.lower()}.png",
        )

    key_path = output_dir / "blind_key.csv"
    key_path.parent.mkdir(parents=True, exist_ok=True)
    with key_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "qid",
                "part",
                "suite",
                "comparison_group",
                "canonical_baseline",
                "canonical_candidate",
                "method_a",
                "method_b",
                "flipped",
                "seeds",
                "stem",
                "scene_key",
                "box_id",
                "category",
                "hr_unsolvable",
                "transcript",
            ],
        )
        writer.writeheader()
        for sp in specs:
            writer.writerow(
                {
                    "qid": sp.qid,
                    "part": sp.part,
                    "suite": sp.suite,
                    "comparison_group": f"{sp.part}: {sp.candidate} vs {sp.baseline}",
                    "canonical_baseline": sp.baseline,
                    "canonical_candidate": sp.candidate,
                    "method_a": sp.method_a,
                    "method_b": sp.method_b,
                    "flipped": int(sp.flipped),
                    "seeds": ",".join(str(s) for s in sp.seeds),
                    "stem": sp.box.stem,
                    "scene_key": sp.box.scene_key,
                    "box_id": sp.box.box_id,
                    "category": sp.box.category,
                    "hr_unsolvable": int(sp.box.hr_unsolvable),
                    "transcript": sp.box.transcript,
                }
            )

    form_lines = [
        "# Google Form Setup Guide (16 Blind Questions)",
        "",
        "Keep `blind_key.csv` out of Google Forms and do NOT rename `q01.png`..`q16.png`.",
        "",
        "## Screening Question (Required, Before Q01)",
        "- **Question:** `Are you an author of this SC203 project?`",
        "- **Options:** `No` / `Yes` (respondents answering `Yes` are excluded automatically during analysis).",
        "",
        "## Part 1 — Single-Run Text Legibility (`Q01`–`Q10`)",
        "- **Prompt for each question:** `Which restoration shows clearer, more readable and distortion-free text?`",
        "- **Options (identical for Q01–Q10):** `Option A` | `About the same (Tie)` | `Option B`",
        "",
    ]
    for sp in specs:
        if sp.part == "legibility":
            form_lines.append(f"- Upload `cards/{sp.qid.lower()}.png` as **`{sp.qid}`**")
    form_lines.extend(
        [
            "",
            "## Part 2 — Cross-Seed Consistency (`Q11`–`Q16`)",
            "- **Prompt for each question:** `Which row keeps the letters/digits more consistent across the 3 runs while staying readable?`",
            "- **Options (identical for Q11–Q16):** `Row A` | `About the same (Tie)` | `Row B`",
            "",
        ]
    )
    for sp in specs:
        if sp.part == "stability":
            form_lines.append(f"- Upload `cards/{sp.qid.lower()}.png` as **`{sp.qid}`**")
    (output_dir / "form_questions.md").write_text("\n".join(form_lines) + "\n", encoding="utf-8")
    return specs


def run_dry_run() -> int:
    from PIL import Image, ImageDraw

    with tempfile.TemporaryDirectory(prefix="sc203-user-study-dry-") as td:
        tmp = Path(td)
        drive_base = tmp / "drive"
        realsr_lr = tmp / "realsr_lr"
        realsr_lr.mkdir(parents=True)
        realce_boxes = drive_base / "results_phase3_heldout" / "realce_val" / "realce_official_val_boxes.csv"
        realce_boxes.parent.mkdir(parents=True, exist_ok=True)
        realsr_boxes = tmp / "realsr_boxes.csv"

        suites = {
            "realce_val": (realce_boxes, [f"sceneR{i}_patch001.png" for i in range(10)], ("base_dossr", "lora3_s0p75", "lora3_s1p00", "ccsr_v2"), "heldout-realce-val"),
            "realsrval": (realsr_boxes, [f"Canon_{i:03d}_LR4.png" for i in range(10)], ("base_dossr", "lora3_s0p75", "lora3_s1p00", "ccsr_v2"), "heldout-realsrval"),
        }
        method_folder_map = {
            ("realce_val", "base_dossr"): "heldout-realce-val-base_dossr-10seed",
            ("realce_val", "lora3_s0p75"): "p4-heldout-realce_val-p4_lora3_s231_scale0p75-10seed",
            ("realce_val", "lora3_s1p00"): "heldout-realce-val-lora3_proposed_s231-10seed",
            ("realce_val", "ccsr_v2"): "p4-ccsr-realce-val",
            ("realsrval", "base_dossr"): "heldout-realsrval-base_dossr-10seed",
            ("realsrval", "lora3_s0p75"): "p4-heldout-realsrval-p4_lora3_s231_scale0p75-10seed",
            ("realsrval", "lora3_s1p00"): "heldout-realsrval-lora3_proposed_s231-10seed",
            ("realsrval", "ccsr_v2"): "p4-ccsr-realsrval",
        }

        for suite, (b_csv, img_names, methods, _) in suites.items():
            rows = []
            for idx, name in enumerate(img_names):
                stem = Path(name).stem
                transcript = ["eduroam", "2026-12", "SALE", "OPEN"][idx % 4]
                rows.append({"image": name, "box_id": 1, "x": 60, "y": 60, "w": 160, "h": 44, "transcript": transcript, "readable": "yes"})
                if suite == "realsrval":
                    im_lr = Image.new("RGB", (128, 128), (200, 200, 200))
                    im_lr.save(realsr_lr / name)
                for m_name in methods:
                    for sd in PART2_SEEDS:
                        out_dir = drive_base / "outputs" / method_folder_map[(suite, m_name)] / f"seed_{sd}"
                        out_dir.mkdir(parents=True, exist_ok=True)
                        fname = f"{stem}.png" if m_name == "ccsr_v2" else f"{stem}_0.png"
                        im = Image.new("RGB", (512, 512), (240, 240, 240))
                        ImageDraw.Draw(im).text((70, 72), f"{m_name[:5]} {transcript}", fill=(20, 20, 20))
                        im.save(out_dir / fname)
            with b_csv.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["image", "box_id", "x", "y", "w", "h", "transcript", "readable"])
                writer.writeheader()
                writer.writerows(rows)

        out_dir = tmp / "user_study_out"
        specs = build_study(
            drive_base=drive_base,
            realsr_boxes_csv=realsr_boxes,
            realsr_lr_dir=realsr_lr,
            realce_boxes_csv=realce_boxes,
            realce_lr_dir=None,
            output_dir=out_dir,
            seed=42,
        )
        assert len(specs) == 16, len(specs)
        assert len(list((out_dir / "cards").glob("q*.png"))) == 16
        assert (out_dir / "blind_key.csv").is_file()
        assert (out_dir / "form_questions.md").is_file()
    print("[PASS] build_blind_user_study.py --dry-run (16 cards + blind_key.csv + form_questions.md)")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drive-base", type=Path, default=Path("/content/drive/MyDrive/lemmepass"))
    parser.add_argument("--realsr-boxes", type=Path, default=Path("data/text_boxes_realsr.csv"))
    parser.add_argument("--realsr-lr-dir", type=Path, default=None)
    parser.add_argument("--realce-boxes", type=Path, default=None)
    parser.add_argument("--realce-lr-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("results/user_study"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        return run_dry_run()

    realsr_lr = args.realsr_lr_dir
    if realsr_lr is None:
        cand = args.drive_base / "data" / "StableSR_testsets" / "StableSR_testsets" / "RealSRVal_crop128" / "test_LR"
        if cand.is_dir():
            realsr_lr = cand

    specs = build_study(
        drive_base=args.drive_base.expanduser(),
        realsr_boxes_csv=args.realsr_boxes.expanduser(),
        realsr_lr_dir=realsr_lr.expanduser() if realsr_lr is not None else None,
        realce_boxes_csv=args.realce_boxes.expanduser() if args.realce_boxes is not None else None,
        realce_lr_dir=args.realce_lr_dir.expanduser() if args.realce_lr_dir is not None else None,
        output_dir=args.output_dir.expanduser(),
        seed=args.seed,
    )
    print(f"Generated {len(specs)} blind cards under {args.output_dir / 'cards'}")
    print(f"Keep {args.output_dir / 'blind_key.csv'} private until survey closes.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
