# context.md: read this first

You are joining Team 1 (`LEMMEPASS`) in SC203 Scientific Methods (Class 25A02). This file tells you what the project is, what is done, what is not, and what to do next. Facts below come from our real logs (Oct 29 – Dec 1, 2026), direct source inspection of `external/DOSSR`, verified team evaluation CSVs in `data/` and `results/`, Colab GPU LoRA pilot logs (`results/lora_pilot_summary.json`), and the Phase 2 mentor report (`docs/lora_phase2_mentor_report.md`, `results/phase2/phase2_2000step_curves_s231.json`). Anything not confirmed is marked **NOT TESTED** or **PENDING**. Do not guess it. Ask the user.

## 1. Project, Deadlines & Mentor Direction (Nov – Dec 2026)

- **Topic 3:** Seed-robust real-world super-resolution with text-region consistency.
- **Base model:** DoSSR (public code and pretrained checkpoint).
- **Updated Research Question (Nov 2026 Mentor Direction):**
  - *"Does adding a loss during LoRA training help DoSSR restore text correctly more consistently when the seed changes?"*
  - Prompt/instruction injection (InstructIR) remains **deferred** until the text-region consistency loss is validated.
- **Dr. Thuận's Protocol & Directives:**
  - **LoRA Training Data & Leak-Free Split:** Train LoRA on the **`train` split of `Real-CE x4`**; partition `val` by original image or scene **before** cutting patches (holding official `RealCE/val` out untouched); select checkpoint and loss weights on `val`, then evaluate on official `RealCE/val` and check cross-dataset transfer on `RealSRVal`.
  - **Controlled LoRA Comparison (`LoRA 2` vs. `LoRA 3`):** Compare **LoRA 2** (increased text-region loss weight) against **LoRA 3** (same text-region weight + cross-noise consistency loss over $K=2$ noise draws) using identical data, initial checkpoint, empty prompt `""`, step budget, and fixed validation across the **same 10 seeds (`42..51`) and 5 inference steps**. Report $\Delta$ text error rate, $\Delta$ CER, $\Delta$ cross-seed disagreement, whole-image LPIPS, peak VRAM, and `s/step`.
  - **Baseline Audit for Assignment 5:** Report separately on all `193` labeled boxes and the `136` boxes where `test_HR` OCR matches the human transcript; state the exact formula for `32.83%` cross-seed disagreement; trace why earlier `seed 42` `eduroam` (`Canon_001`) figures differed.
- **Milestones & Deadlines:**
  - **Group Assignment 4 (`SOTA's Limitations`):** Submitted (`docs/A4_sota_limitations.tex`).
  - **Group Assignment 5 (`Baseline`):** Submitted (`docs/A5_baseline.tex`, `25125002_25125042_25125060_25125033.pdf`).
  - **Phase 2 Mentor Update (`Real-CE Sweep, t<=499 & 2,000-Step Study`):** Completed & Merged (`docs/lora_phase2_mentor_report.md`, `docs/project_update.tex`).

## 2. Confirmed Team Roster (4 Members), Branches & PR Rule

- **Merge & Status Rule:** **Members 2, 3, and 4 must NOT edit `context.md` directly.** Members report progress in the team chat, and Member 1 (via the agent) updates `context.md` and merges teammate branches into `feat/baseline-runner` / `main`.

| Member | Full Name (`Student ID`) | Role | Branch | Owned Files & Deliverables | Hardware |
|---|---|---|---|---|---|
| **Member 1 (User)** | **Hoàng Nguyên Anh (`25125002`)** | Team, GPU & Pipeline Lead | `feat/baseline-runner` / `main` | `src/run_dossr.py`, `src/dossr_inference_compat.py`, `src/attention_compat.py`, `src/lora_text_loss.py`, `scripts/run_seed_study.py`, `scripts/check_study_outputs.py`, `scripts/merge_text_boxes.py`, `scripts/check_realce_feasibility.py`, `scripts/split_realce_by_scene.py`, `scripts/run_lora_trial.py`, `scripts/analyze_realce_lora_sweep.py`, `configs/*`, `notebooks/01`–`04`, `context.md` | Colab Pro GPU (`NVIDIA L4`) + local Mac |
| **Member 2** | **Huỳnh Trần Gia Hân (`25125042`)** | Text Labeling (`1–50`), Text Eval & Qualitative Audit Lead | `feat/text-labels-canon`, `feat/m2-category-breakdown` (merged) | `data/text_boxes_realsr_canon.csv`, `results/text_eval_canon_*.csv`, `scripts/analyze_text_eval_a5.py`, `results/text_eval_a5_cohort_breakdown.csv`, `results/text_eval_a5_summary.json`, `scripts/make_text_contact_sheets.py`, `docs/m2_phase2_category_and_wtl_tables.md`, `docs/m2_phase2_qualitative_audit.md`, `docs/figures/01_*.png`–`06_*.png` | CPU laptop / Free Colab |
| **Member 3** | **Hồ Quang Minh (`25125060`)** | Text Labeling (`51–100`), OCR Calibration, Math & LoRA Lead | `feat/text-labels-nikon`, `fix/ocr-rec-only`, `feat/lora-loss`, `feat/m3-math-curves` (merged) | `data/text_boxes_realsr_nikon.csv`, `scripts/ocr_check_hr.py`, `scripts/text_eval.py`, `results/text_eval_nikon_*.csv`, `docs/lora_feasibility_and_loss_design.md`, `docs/m3_phase2_math_timestep_curves.md`, `scripts/plot_phase2_curves.py`, `docs/figures/phase2_curve*.png`, `configs/lora*.yaml` | CPU laptop / Free Colab |
| **Member 4** | **Nguyễn Phan Minh Nhật (`25125033`)** | Report (`A4`/`A5`/Phase 2), Whole-Image Metrics & Visualization Lead | `feat/report-figures`, `feat/tv4-report-text-eval`, `docs/phase2-mentor-report` (merged) | `docs/A4_sota_limitations.tex`, `docs/A5_baseline.tex`, `docs/lora_phase2_mentor_report.md`, `docs/project_update.tex`, `docs/related_methods_ccsr_pnfs_tadisr.md`, `scripts/compute_metrics.py`, `scripts/plot_eduroam_figure.py`, `scripts/plot_eduroam_10seeds.py` | CPU laptop / Free Colab GPU (`--device cuda`) |

## 3. Task Status & Dependency Table

> **Rule:** Only Member 1 / the agent updates this table. GPU notebooks stay `NOT TESTED` until Colab execution logs are returned.

| Task | Description | Owner | Status | Blocked By |
|---|---|---|---|---|
| **B.5 & B.5-Label** | Contact sheet generator, validator, merger (`data/text_boxes_realsr.csv`: `100` images, `25` text-positive [`10` Canon + `15` Nikon], `193` `readable=yes` boxes [`50` Canon + `143` Nikon], `0` errors) | Member 1, 2, 3 | **Done (`VERIFIED`)** | None |
| **B.6-OCR & Eval** | `scripts/ocr_check_hr.py` + unified 10-seed `scripts/text_eval.py` (`--rec-only --rotate-vertical`) across `1,930` box-seed crops, `HR_CEILING`, `BICUBIC_X4_FLOOR`, and `default` vs `empty` prompts | Member 2 & Member 3 | **Done (`VERIFIED` in `results/text_eval_*.csv`)** | None |
| **A.1–A.4-Run & B.8** | 100-image $\times$ 10-seed $\times$ 2-prompt study (`2,000` `512x512` PNGs on Drive, all 20 manifests `fp16` + `SDPA OFF`) & `eduroam` figures (`plot_eduroam_figure.py`, `plot_eduroam_10seeds.py`) | Member 1 & Member 4 | **Done (`VERIFIED` on `131e636` / `334808a`)** | None |
| **B.7** | Whole-image DoSSR 10-seed metrics (`results/metrics_10seed_*.csv`) | Member 4 | **Done (`VERIFIED` in `7564c85`)** | None |
| **Phase A — A5 Cohort & Metrics** | `scripts/analyze_text_eval_a5.py` (`193` vs `136` solvable vs `57` unsolvable cohorts + `seed 42` audit), `scripts/compute_metrics.py --bicubic-lr-dir` (`100`-image `RealSRVal` Bicubic $\times 4$ floor in `results/metrics_realsr_bicubic_x4_summary.csv`), and `docs/A5_baseline.tex` | Member 1, 2, 4 | **Done (`VERIFIED` & Submitted)** | None |
| **Phase A & B — Real-CE Split & LoRA 2/3 Pilot** | `scripts/split_realce_by_scene.py` (`0` scene overlap), `src/lora_text_loss.py` (`6/6` CPU tests), `notebooks/03_lora_pilot_colab.ipynb` (`400`-step `lambda=0.5` pilot + 10-seed val + `--rec-only` OCR re-score & 5 crop grids) | Member 1 & Member 3 | **Done (`VERIFIED` in `results/lora_pilot_summary.json`, `results/pilot_lora2_vs_lora3_reconly/`)** | None |
| **D-Report (`A4` & `A5`)** | `docs/A4_sota_limitations.tex` (submitted), `docs/A5_baseline.tex` (submitted Tue `17/11`), `docs/fact_sheet_for_report.md` (`VERIFIED`), `docs/related_methods_ccsr_pnfs_tadisr.md` | Member 4 & All | **Done (`VERIFIED` & Submitted)** | None |
| **Phase 2 — LoRA Sweep (`lambda=0.1, 0.2`), `t<=499` Gating & 2,000-Step Study** | `notebooks/04_lora_sweep_and_2000step_colab.ipynb` (`CELL 01–06`, `seed=231`), FP32 live `ControlLDM` grad check, `945`-pair provenance (`516/129` + `300` untouched `RealCE/val`), `Base DoSSR` & `Bicubic` val baselines, 4-category W/T/L tables, 6 visual grids, 2 curves, `docs/lora_phase2_mentor_report.md`, & `docs/project_update.tex` | All 4 Members | **Done (`VERIFIED` in `results/phase2/phase2_2000step_curves_s231.json`, `docs/lora_phase2_mentor_report.md`, `docs/project_update.tex`)** | None |
| **Phase 3 (Stages 0–2) — `t<=499` Gate A, `--cons-mask-only` Gate B, `LoRA 1`, `seed=777`, CI Script & Draft Report/Slides** | `src/lora_text_loss.py` (`cons_mask_only`), `scripts/run_lora_trial.py` (`--sample-t-max`), `scripts/compute_paired_ci.py`, `notebooks/05_phase3_t499_and_maskonly_colab.ipynb` (`CELL 01–06` L4 verified), `notebooks/06_phase3_final_heldout_eval_colab.ipynb` (locked), `docs/fact_sheet_phase3_val.md`, `docs/final_report.tex`, `docs/final_presentation.tex` | All 4 Members | **Done (`VERIFIED` in `docs/fact_sheet_phase3_val.md`)** | None (ready for held-out `RealCE/val` + `RealSRVal_crop128`) |
| **Phase 3 (Stages 3–4) — Locked One-Shot Held-Out Benchmark & Final Submission** | `notebooks/06_phase3_final_heldout_eval_colab.ipynb` (`RealCE/val` 300 pairs + `RealSRVal_crop128` 100 pairs + 95% scene CIs), optional CCSR/TADiSR check, final Table 1 / curves / same-seed visual grids | All 4 Members | **READY TO RUN** | Execute Notebook `06` on Colab L4 |

## 4. Repo & Key Files

```bash
git clone https://github.com/lemon4life/SC203
cd SC203
git checkout main   # synced with feat/baseline-runner
```

| Path | What it is |
|---|---|
| `docs/fact_sheet_for_report.md` & `docs/fact_sheet_phase3_val.md` | **Master verified fact sheets:** `fact_sheet_for_report.md` (A4, A5 & Phase 2) and `fact_sheet_phase3_val.md` (Notebook 05 Phase-3 Gate A `t<=499`, Gate B `--cons-mask-only`, `LoRA 1`, `seed=777`, category tables, & locked Drive checkpoint paths). |
| `docs/final_report.tex`, `docs/final_presentation.tex` & `docs/team_plan_phase3_final_report.md` | Pre-built final paper + 14-slide 16:9 Beamer presentation (populated with Phase-3 internal val ablations; Table 1 awaits held-out run) and 4-member Phase-3 task plan. |
| `docs/A5_baseline.tex` | Assignment 5 (`Baseline`) LaTeX report (`4` pages; submitted Tue `17/11/2026`). |
| `docs/lora_phase2_mentor_report.md` & `docs/project_update.tex` | Current Phase 2 mentor update report (Markdown + LaTeX): 945-pair split provenance, FP32 gradient & `trunc_12` schedule audits, $\lambda_{\text{cons}} \in \{0.1, 0.2\}$ sweep, $t \le 499$ gating, 2,000-step trajectories, 4-category W/T/L breakdown, 6 crop grids, and 2 curve plots. |
| `docs/team_plan_phase2_lora_sweep_2000step.md` & `docs/plans/README.md` | Phase 2 team coordination plan and index of current (`08_...`) and completed historical plans (`docs/plans/completed/00..07`). |
| `data/text_boxes_realsr.csv` | Merged 100-image RealSR ground-truth text box dataset (`276` rows, `100` images, `25` text-positive images, `193` `readable=yes` boxes). Splits: `data/text_boxes_realsr_canon.csv` (`50` boxes), `data/text_boxes_realsr_nikon.csv` (`143` boxes). |
| `data/realce_splits_manifest.json` & `docs/phase2_train_val_scene_pair_ids.csv` | Populated scene-level `Real-CE x4` `train`/`val` split manifest (`516` train / `129` val scenes from `645` official `RealCE/train` pairs, `0` scene overlap; `300` `RealCE/val` pairs untouched). Validation boxes in `data/realce_val_boxes.csv`. |
| `results/text_eval_*.csv` & `results/text_eval_a5_*` | Complete RealSR 10-seed text evaluation CSVs, `results/text_eval_a5_cohort_breakdown.csv`, and `results/text_eval_a5_summary.json`. |
| `results/metrics_10seed_*.csv` & `results/metrics_realsr_bicubic_x4_summary.csv` | Whole-image RealSR 10-seed `PSNR`, `SSIM`, `LPIPS`, pairwise seed spread for `default`/`empty` prompts, and deterministic `Bicubic x4` floor (`100` images). |
| `results/phase2/phase2_2000step_curves_s231.json` & `results/realce_val_split_and_category_audit.json` | Verified Phase 2 2,000-step JSON summary, `Real-CE` category/split audit, and supporting plots in `docs/figures/`. |
| `scripts/analyze_text_eval_a5.py`, `scripts/analyze_realce_lora_sweep.py`, `scripts/text_eval.py`, `scripts/ocr_check_hr.py`, `scripts/plot_phase2_curves.py`, `scripts/compute_paired_ci.py` | Standardized RapidOCR text evaluators (`--rec-only --rotate-vertical`), A5 cohort analyzer, sweep analyzer, curve plotter, and paired scene-clustered 95% bootstrap CI script. |
| `scripts/compute_metrics.py`, `scripts/split_realce_by_scene.py`, `scripts/check_realce_feasibility.py` | Full-reference PSNR/SSIM/LPIPS evaluator, `Real-CE x4` feasibility auditor, and leak-free scene-level splitter + aligned patch extractor. |
| `src/lora_text_loss.py`, `scripts/run_lora_trial.py`, `configs/lora*.yaml`, `configs/base_dossr_realce_val.yaml` | LoRA 1/2/3 training loss (with `--cons-mask-only`, `--sample-t-max`, & FP32 gradient audit), trial runner, Base DoSSR val config, and Phase 2/3 YAML configs. |
| `notebooks/01_dossr_baseline.ipynb`–`06_phase3_final_heldout_eval_colab.ipynb` | Colab notebooks: `01`–`04` (`VERIFIED` baselines & Phase 2), `05` (`VERIFIED` Phase-3 `t<=499` & Mask-Only training/val), `06` (`LOCKED` one-shot held-out `RealCE/val` + `RealSRVal` + CIs). |

## 5. Summary of Verified Findings (`CELL 01`–`18`, A5 Audit, & Phase 2 Study)

1. **Colab GPU (`CELL 17` / `04`):** `NVIDIA L4` (`22.5 GiB`), PyTorch `2.11.0+cu130`, Python `3.13.16`.
2. **RealSR Dataset & Text Box Ground Truth (`CELL 04` + `data/text_boxes_realsr.csv`):**
   - `100` paired `test_LR` (`128x128`) and `test_HR` (`512x512`) images; **`25 / 100` images** contain human-readable text (`10` Canon + `15` Nikon), totaling **`193` `readable=yes` word boxes** (`50` Canon + `143` Nikon).
3. **1-Image `test_LR` (`128x128 -> 512x512`) FP16 Profile (`CELL 08`–`09`):**
   - `SDPA ON`: `7.32 GiB` allocated (`8.29 GiB` reserved), `1.75 s/img`.
   - `SDPA OFF` (`--disable-sdpa`): `7.32 GiB` allocated (`8.28 GiB` reserved), `1.92 s/img`.
4. **Full RealSR 10-Seed $\times$ 2-Prompt Study & `Bicubic x4` Floor (`CELL 16`–`18`, `2,000` PNGs `VERIFIED`):**
   - `Bicubic x4` `PSNR_RGB = 25.4776 dB`, `SSIM_RGB = 0.7189`, `PSNR_Y = 27.1128 dB`, `SSIM_Y = 0.7561`, `LPIPS = 0.4563`.
   - `default` (`"clean, high-resolution, 8k"`): `PSNR_RGB = 22.6353±0.5961 dB`, `SSIM_RGB = 0.6406±0.0182`, `PSNR_Y = 24.1610±0.6170 dB`, `SSIM_Y = 0.6820±0.0179`, `LPIPS = 0.3382±0.0191`.
   - `empty` (`""`): `PSNR_RGB = 22.6998±0.6079 dB`, `SSIM_RGB = 0.6431±0.0184`, `PSNR_Y = 24.2262±0.6295 dB`, `SSIM_Y = 0.6845±0.0181`, `LPIPS = 0.3352±0.0191`.
5. **RealSR 10-Seed Text Restoration & Seed-Instability Cohort Breakdown (`results/text_eval_a5_cohort_breakdown.csv`):**
   - **All `193` Labeled Boxes (`25` images):** `HR_CEILING = 70.5%` (`136/193`, `CER = 0.1648`); `BICUBIC_X4_FLOOR = 20.2%` (`39/193`, `Wrong-Char = 79.79%`, `CER = 0.7423`); DoSSR 10-seed (`default`, `1,930` box-seeds) = `24.0%` (`463/1930`), **`Wrong-Char = 76.01%`**, **`CER = 0.7127`**, **`Disagreement = 32.83%`** (`3.15` distinct readings / 10 seeds).
   - **`136` OCR-Solvable Subset (`20` images, where `HR CER = 0`):** `HR_CEILING = 100.0%`; `BICUBIC_X4_FLOOR = 28.7%` (`Wrong-Char = 71.32%`, `CER = 0.6626`); DoSSR 10-seed = `33.7%` (`458/1360`), **`Wrong-Char = 66.32%`**, **`CER = 0.6186`**, **`Disagreement = 34.05%`** (`3.22` distinct readings).
   - **`57` HR-Unsolvable Subset (`20` images):** `HR_CEILING = 0.0%` (`CER = 0.5579`); DoSSR 10-seed = `0.9%` (`5/570`), **`Wrong-Char = 99.12%`**, **`CER = 0.9370`**, **`Disagreement = 29.90%`** (`2.98` distinct readings).
   - **Paired Prompt Comparison (`empty - default`, `1,930` pairs):** $\Delta\text{Wrong-Char} = -0.16\%$, $\Delta\text{CER} = +0.0001$.
6. **Eduroam (`Canon_001`) `seed 42` Provenance (`VERIFIED`):** Earlier figures differed because `inference.py` seeds once per folder while `os.walk()` traverses unsorted (1-image vs. 100-image RNG draw), and OCR uses word box `(320,38,192,46)` while figures use full sign crop `(310,5,202,85)`. All canonical figures use `seed-study-100img`.
7. **Controlled LoRA 2 vs. LoRA 3 Pilot on `Real-CE x4` (`VERIFIED` Nov 15–16, `results/lora_pilot_summary.json`):**
   - `400` steps (`alpha_text=5.0`, `lambda_cons=0.0` vs `0.5`, empty prompt `""`, $K=2$, `1,659,904` trainable params, `0` scene overlap), `30` val patches (`154` boxes) $\times$ `10` seeds (`42..51`, `5` steps):
   - LoRA 2 `4.67 s/step` (`8.04 GiB`); LoRA 3 `5.38 s/step` (`8.04 GiB`, `0.00 GiB` extra VRAM). `PSNR_Y +0.5848 dB`, `SSIM_Y +0.0300`, `LPIPS +0.0480`, `pair_px -57.50%`, `pair_lpips -64.06%`. With `--rec-only --rotate-vertical --upscale 2`: image-mean `wrong_char -0.0262`, `CER -0.0264`, `-0.0619` error rate (`-0.0340` CER) on `63` HR-solvable boxes, `seed_disagree -13.82%`, though `lambda_cons=0.5` across all $t$ softened thin strokes.
8. **Phase 2 LoRA Sweep (`lambda=0.1, 0.2`), `t<=499` Gating & 2,000-Step Study (`VERIFIED`, `docs/lora_phase2_mentor_report.md`, `results/phase2/phase2_2000step_curves_s231.json`):**
   - **Dataset Provenance:** `945` total `Real-CE x4` pairs = `645` official `RealCE/train` (scene-split into `516` internal-train / `129` internal-val scenes, `0` overlap) + `300` official `RealCE/val` pairs left untouched for final testing. Internal val uses `30` patches (`154` boxes, `63` HR-solvable) $\times$ `10` seeds (`42..51`).
   - **FP32 Gradient & Schedule Audit:** Live `ControlLDM` `--verify-fp32-grad` (`1,659,904` params across `256` tensors) confirmed two-pass backward matches joint backward (`loss_abs_diff = 9.54e-08`, `max_abs_grad_diff = 1.93e-07`, `rel_L2 = 2.08e-05`). `trunc_12` has $1-\eta_t \equiv 0$ for $t \in [500, 999]$ and `SpacedSampler` 5-step inference evaluates strictly at $t \in \{499, 399, 299, 200, 100\}$.
   - **Gated Config (`lambda_cons=0.2`, `cons_t_max=499`):** Active on `50.88%` (`814/1,600`) of 400-step minibatches (`49.35%` / `3,948/8,000` in 2,000 steps), cutting step time by `6.1%` (`5.4357 -> 5.1045 s/step`) at the same `8.04 GiB` allocated / `8.52 GiB` reserved VRAM.
   - **2,000-Step Trajectory (`seed=231`, checkpoints at `400..2000`):** `LoRA 3` beats `LoRA 2` on Solvable-63 BoxErr and CER at every checkpoint. Best LoRA checkpoint is **`lora3_s231_st1600`**: `Solv-63 BoxErr = 74.13%`, `CER = 0.5488`, `Disag = 46.98%`, `PSNR_Y = 17.7842 dB`, `SSIM_Y = 0.6652`, `LPIPS = 0.4252`, `pair_px = 6.816` (vs. `LoRA 2 step 1,600`: `77.46%` / `0.5759` / `50.26%` / `17.5143` / `0.6424` / `0.4091` / `9.790`).
   - **Comparison vs. Untrained Baselines:** `Base DoSSR` (step 0) still achieves lower OCR error on this 30-patch internal val split (`Solv-63 BoxErr = 69.21%`, `CER = 0.4887`, `Disag = 36.90%`, `LPIPS = 0.3928`, `pair_px = 7.486`), and `Bicubic x4` gets `55.56%` BoxErr (`0.4184` CER) with worse `LPIPS = 0.5888`. Mild degradation at step `2,000` (`76.03%` BoxErr) indicates slight overfitting; `seed=777` was deferred (~7 L4 hours used for `seed=231`).
9. **Phase 3 Gate A (`t<=499`), Gate B (`--cons-mask-only`), `LoRA 1` & `seed=777` (`VERIFIED`, `notebooks/05_*`, `docs/fact_sheet_phase3_val.md`):**
   - **Gate A (`t <= 499` for both `L_rec` and `L_cons`, `seed=231`, `st1600`):** Sampling `t ~ U[0, 499]` cuts `LoRA 2` Solv-63 BoxErr by `-6.98 pp` (`77.46% -> 70.48%`, CER `0.5759 -> 0.5056`, LPIPS `0.4091 -> 0.3995`). Adding `1/5` consistency (`lambda=0.2`) improves `LoRA 3 1/5` to `68.57%` Solv-63 BoxErr (`0.4928` CER, `0.4188` LPIPS).
   - **Gate B (`400`-step `--cons-mask-only` `[LOSS SCALE]` & `lambda=0.2` lock):** Mean `M_lat` active frac `18.56%`; $\lambda \mathcal{L}_{\text{cons}} / \mathcal{L}_{\text{rec}}$ = `2.2%`, `4.2%`, `8.9%` for $\lambda \in \{0.1, 0.2, 0.5\}$ (vs `7.2%` for `1/5` at `0.2`). Selected `lambda=0.2` (`0.4208` LPIPS vs `0.4502` at `0.5`).
   - **Full `2,000`-step Mask-Only (`seed=231`, `st1600`, OVERALL VAL WINNER):** `Solv-63 BoxErr = 68.25%` (`-0.96 pp` vs `Base DoSSR 69.21%`, `-2.23 pp` vs `LoRA 2 70.48%`, `-0.32 pp` vs `1/5 68.57%`), `All-154 BoxErr = 86.30%` (beats Base `86.36%`), `Solv CER = 0.4873` (beats Base `0.4887`), `LPIPS = 0.4072` (`-0.0116` sharper than `1/5`). Largest Solv gains: `border_touching` `75.2%` (`-4.1 pp` vs Base), `cjk_signage` `72.6%` (`-2.8 pp`), `numeric_or_date` `70.0%` (beating Base `72.1%` & Bicubic `70.8%`).
   - **`LoRA 1` & 2nd Seed `seed=777`:** `LoRA 1 st1600` reaches `70.95%` Solv BoxErr (`0.5088` CER, `0.4010` LPIPS), giving a strictly monotonic `seed=231` progression (`70.95% -> 70.48% -> 68.57% -> 68.25%`). Under constant `lr=1e-4` (no cosine decay), late overshoot happened earlier for `seed=777` (`st1600`: `79.68%`, LPIPS `0.4663`) than `seed=231` (`st2000`: `76.67%`, LPIPS `0.4582`), so validation locked `st1200` (`73.17%` Solv BoxErr, `0.4240` LPIPS) for `seed=777`.

## 6. Immediate Next Steps

1. **Run Final One-Shot Held-Out Benchmark (`notebooks/06_phase3_final_heldout_eval_colab.ipynb`):** Execute locked checkpoints (`base_dossr`, `lora1`, `lora2`, `lora3_proposed_s231`, `lora3_proposed_s777`) **once** on untouched `RealCE/val` (`300` pairs) and `RealSRVal_crop128` (`100` pairs) with `compute_paired_ci.py` 95% scene-clustered CIs.
2. **Optional Non-DoSSR Baseline (`M2-1`, 4h time-box):** Check CCSR/TADiSR if Colab budget permits.
3. **Final Paper & Presentation (`docs/final_report.tex` & `docs/final_presentation.tex`):** Backfill held-out Table 1, updated Phase-3 curves, same-seed visual grids, and evidence-scoped final conclusion.
