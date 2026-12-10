#!/usr/bin/env python3
"""Analyze cross-seed OCR stability failure modes and paired scene-clustered CIs.

Computes per-method rates (over all boxes and optional HR-solvable subset) for:
- box_err: box error rate across seeds
- cer: mean character error rate across seeds
- seed_disag: pairwise cross-seed OCR disagreement
- all10_correct: fraction of boxes where ALL seeds predict exact GT (zero error)
- all10_same_wrong: fraction of boxes where ALL seeds predict the exact same wrong string
- empty_ocr: fraction of (box, seed) predictions returning an empty string ""

Also computes paired differences (Method B minus Method A) with 95% scene-clustered
bootstrap CIs via scripts/compute_paired_ci.py helpers.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.compute_paired_ci import (  # noqa: E402
    _group_box_clusters,
    _mean,
    bootstrap_paired_ci,
    load_hr_solvable_keys,
    load_per_box_eval,
)

STABILITY_METRICS = (
    "box_err",
    "cer",
    "seed_disag",
    "all10_correct",
    "all10_same_wrong",
    "empty_ocr",
)


def parse_method_spec(spec: str) -> tuple[str, Path]:
    if "=" not in spec:
        raise ValueError(f"Expected LABEL=PATH for --method, got: {spec!r}")
    label, path_str = spec.split("=", 1)
    label = label.strip()
    if not label:
        raise ValueError(f"Empty label in --method {spec!r}")
    return label, Path(path_str.strip()).expanduser()


def parse_pair_spec(spec: str) -> tuple[str, str]:
    if ":" not in spec:
        raise ValueError(f"Expected LABEL_A:LABEL_B for --pair, got: {spec!r}")
    label_a, label_b = spec.split(":", 1)
    label_a, label_b = label_a.strip(), label_b.strip()
    if not label_a or not label_b:
        raise ValueError(f"Empty label in --pair {spec!r}")
    return label_a, label_b


def summarize_method(
    boxes: dict[tuple[str, int], dict[str, Any]],
    keys: list[tuple[str, int]],
) -> dict[str, Any]:
    if not keys:
        return {"n_boxes": 0, "n_scenes": 0}
    scenes = {boxes[k]["scene_key"] for k in keys}
    out: dict[str, Any] = {"n_boxes": len(keys), "n_scenes": len(scenes)}
    for m in STABILITY_METRICS:
        out[m] = round(_mean([boxes[k][m] for k in keys]), 6)
    return out


def analyze_methods(
    methods: list[tuple[str, Path]],
    *,
    hr_ocr: Path | None = None,
    pairs: list[tuple[str, str]] | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    loaded: dict[str, dict[tuple[str, int], dict[str, Any]]] = {}
    ordered_labels: list[str] = []
    for label, csv_path in methods:
        if not csv_path.is_file():
            raise FileNotFoundError(f"Missing OCR CSV for {label}: {csv_path}")
        loaded[label] = load_per_box_eval(csv_path)
        ordered_labels.append(label)

    common_keys = sorted(set.intersection(*(set(loaded[lbl].keys()) for lbl in ordered_labels)))
    if not common_keys:
        raise ValueError("No overlapping (image, box_id) entries across provided methods.")

    cohorts: dict[str, list[tuple[str, int]]] = {"all": common_keys}
    if hr_ocr is not None and hr_ocr.is_file():
        solv_keys = load_hr_solvable_keys(hr_ocr)
        cohorts["hr_solvable"] = [k for k in common_keys if k in solv_keys]

    method_summaries: dict[str, dict[str, Any]] = {}
    for cohort_name, keys in cohorts.items():
        if not keys:
            continue
        method_summaries[cohort_name] = {
            lbl: summarize_method(loaded[lbl], keys) for lbl in ordered_labels
        }

    pair_cis: list[dict[str, Any]] = []
    for label_a, label_b in pairs or []:
        if label_a not in loaded or label_b not in loaded:
            missing = [x for x in (label_a, label_b) if x not in loaded]
            raise KeyError(f"--pair references unknown method label(s): {missing}")
        entry: dict[str, Any] = {
            "method_a": label_a,
            "method_b": label_b,
            "cohorts": {},
        }
        for cohort_name, keys in cohorts.items():
            if not keys:
                continue
            entry["cohorts"][cohort_name] = {
                m: bootstrap_paired_ci(
                    _group_box_clusters(loaded[label_a], loaded[label_b], keys, m),
                    n_bootstrap=n_bootstrap,
                    seed=seed,
                )
                for m in STABILITY_METRICS
            }
        pair_cis.append(entry)

    return {
        "n_bootstrap": n_bootstrap,
        "seed": seed,
        "methods": ordered_labels,
        "summaries": method_summaries,
        "paired_cis": pair_cis,
    }


def format_markdown(payload: dict[str, Any]) -> str:
    lines: list[str] = []
    for cohort_name, by_method in payload["summaries"].items():
        first = next(iter(by_method.values()))
        lines.append(
            f"### Cohort `{cohort_name}` (boxes={first['n_boxes']}, scenes={first['n_scenes']})"
        )
        lines.append("")
        lines.append(
            "| Method | BoxErr | CER | Disag | All-Seed Correct | All-Seed Same Wrong | Empty OCR |"
        )
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for lbl in payload["methods"]:
            s = by_method[lbl]
            lines.append(
                f"| `{lbl}` | {s['box_err']*100:.2f}% | {s['cer']:.4f} | {s['seed_disag']*100:.2f}% | "
                f"{s['all10_correct']*100:.2f}% | {s['all10_same_wrong']*100:.2f}% | {s['empty_ocr']*100:.2f}% |"
            )
        lines.append("")

    if payload["paired_cis"]:
        lines.append("### Paired Differences & Scene-Clustered 95% Bootstrap CIs (`B - A`)")
        lines.append("")
        lines.append("| Comparison (`B - A`) | Cohort | Metric | Mean A | Mean B | Delta | 95% Scene CI |")
        lines.append("| :--- | :--- | :--- | :---: | :---: | :---: | :---: |")
        for p in payload["paired_cis"]:
            comp = f"`{p['method_b']}` - `{p['method_a']}`"
            for cohort_name, m_map in p["cohorts"].items():
                for metric in STABILITY_METRICS:
                    r = m_map[metric]
                    lines.append(
                        f"| {comp} | `{cohort_name}` | `{metric}` | "
                        f"{r['mean_a']:.4f} | {r['mean_b']:.4f} | {r['delta_b_minus_a']:+.4f} | "
                        f"[{r['ci95_low']:+.4f}, {r['ci95_high']:+.4f}] |"
                    )
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def run_self_test() -> None:
    """Verify exact stability-mode calculations and scene-clustered bootstrap CIs."""
    fields = ["image", "stem", "box_id", "seed", "x", "y", "w", "h", "gt_transcript", "ocr_norm", "wrong_char", "cer"]
    with tempfile.TemporaryDirectory(prefix="sc203-stab-test-") as tmp:
        tmp_dir = Path(tmp)
        hr_csv = tmp_dir / "hr.csv"
        a_csv = tmp_dir / "a.csv"
        b_csv = tmp_dir / "b.csv"

        # 4 boxes across 2 scenes (s1: boxes 1,2; s2: boxes 3,4), 10 seeds each.
        # HR-solvable: boxes 1, 2, 3 (box 4 is HR unsolvable).
        with hr_csv.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["image", "box_id", "wrong_char"])
            w.writeheader()
            w.writerow({"image": "scene1_patch000.png", "box_id": 1, "wrong_char": 0})
            w.writerow({"image": "scene1_patch000.png", "box_id": 2, "wrong_char": 0})
            w.writerow({"image": "scene2_patch000.png", "box_id": 3, "wrong_char": 0})
            w.writerow({"image": "scene2_patch000.png", "box_id": 4, "wrong_char": 1})

        def write_method(path: Path, box_preds: dict[tuple[str, int], list[tuple[str, int, float]]]) -> None:
            with path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields)
                w.writeheader()
                for (img, bid), seq in box_preds.items():
                    for idx, (pred, wc, cer) in enumerate(seq):
                        w.writerow(
                            {
                                "image": img,
                                "stem": Path(img).stem,
                                "box_id": bid,
                                "seed": 42 + idx,
                                "x": 20,
                                "y": 20,
                                "w": 40,
                                "h": 20,
                                "gt_transcript": "TEST",
                                "ocr_norm": pred,
                                "wrong_char": wc,
                                "cer": cer,
                            }
                        )

        # Method A:
        # box 1 (solv): all 10 correct ("test")
        # box 2 (solv): all 10 same wrong ("best")
        # box 3 (solv): 5 empty (""), 5 wrong ("tost") -> empty_ocr = 0.5, not same_wrong, not all_correct
        # box 4 (unsolv): all 10 empty ("") -> empty_ocr = 1.0, same_wrong = 1.0
        a_preds = {
            ("scene1_patch000.png", 1): [("test", 0, 0.0)] * 10,
            ("scene1_patch000.png", 2): [("best", 1, 0.25)] * 10,
            ("scene2_patch000.png", 3): [("", 1, 1.0)] * 5 + [("tost", 1, 0.25)] * 5,
            ("scene2_patch000.png", 4): [("", 1, 1.0)] * 10,
        }
        # Method B: improves box 2 to all-10 correct ("test") and removes empty predictions on box 3
        b_preds = {
            ("scene1_patch000.png", 1): [("test", 0, 0.0)] * 10,
            ("scene1_patch000.png", 2): [("test", 0, 0.0)] * 10,
            ("scene2_patch000.png", 3): [("test", 0, 0.0)] * 5 + [("tost", 1, 0.25)] * 5,
            ("scene2_patch000.png", 4): [("", 1, 1.0)] * 10,
        }
        write_method(a_csv, a_preds)
        write_method(b_csv, b_preds)

        res = analyze_methods(
            [("A", a_csv), ("B", b_csv)],
            hr_ocr=hr_csv,
            pairs=[("A", "B")],
            n_bootstrap=200,
            seed=42,
        )
        s_a_solv = res["summaries"]["hr_solvable"]["A"]
        assert abs(s_a_solv["all10_correct"] - (1.0 / 3.0)) < 1e-5, s_a_solv
        assert abs(s_a_solv["all10_same_wrong"] - (1.0 / 3.0)) < 1e-5, s_a_solv
        assert abs(s_a_solv["empty_ocr"] - (0.5 / 3.0)) < 1e-5, s_a_solv

        s_a_all = res["summaries"]["all"]["A"]
        assert abs(s_a_all["all10_same_wrong"] - 0.5) < 1e-5, s_a_all
        assert abs(s_a_all["empty_ocr"] - (1.5 / 4.0)) < 1e-5, s_a_all

        s_b_solv = res["summaries"]["hr_solvable"]["B"]
        assert abs(s_b_solv["all10_correct"] - (2.0 / 3.0)) < 1e-5, s_b_solv
        assert abs(s_b_solv["all10_same_wrong"] - 0.0) < 1e-5, s_b_solv
        assert abs(s_b_solv["empty_ocr"] - 0.0) < 1e-5, s_b_solv

        ci_delta = res["paired_cis"][0]["cohorts"]["hr_solvable"]["all10_correct"]["delta_b_minus_a"]
        assert abs(ci_delta - (1.0 / 3.0)) < 1e-5, ci_delta
        md = format_markdown(res)
        assert "All-Seed Correct" in md and "All-Seed Same Wrong" in md
    print("[PASS] analyze_ocr_stability_modes.py --self-test")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze cross-seed OCR stability modes and paired CIs.")
    parser.add_argument("--method", action="append", default=[], help="Method LABEL=text_eval_per_box_seed.csv")
    parser.add_argument("--pair", action="append", default=[], help="Optional paired CI spec LABEL_A:LABEL_B")
    parser.add_argument("--hr-ocr", type=Path, default=None, help="Optional HR ceiling per-box CSV")
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--output-md", type=Path, default=None)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0
    if not args.method:
        parser.error("Provide at least one --method LABEL=CSV or pass --self-test.")

    methods = [parse_method_spec(s) for s in args.method]
    pairs = [parse_pair_spec(s) for s in args.pair]
    payload = analyze_methods(
        methods,
        hr_ocr=args.hr_ocr.expanduser() if args.hr_ocr else None,
        pairs=pairs,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    md = format_markdown(payload)
    print(md)

    if args.output_json is not None:
        p = args.output_json.expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.output_md is not None:
        p = args.output_md.expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
