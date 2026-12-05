# Phase 3 & Final Report Team Task Plan (`LEMMEPASS`)

**Project:** SC203 Scientific Methods (Class 25A02) — Team 1 (`LEMMEPASS`)  
**Scope:** Mentor Dr. Thuận's Dec 1, 2026 Finalization Directives (Text-Mask-Only Consistency, `t <= 499` Rec+Cons Gating, `LoRA 1` Baseline, CCSR/TADiSR Check, 2nd Training Seed, Final Eval on Held-Out `RealCE/val` & `RealSRVal_crop128`, Scene-Clustered 95% CIs, & Overleaf Final Report)  
**Target Branch:** `feat/baseline-runner` (synced with `main`)  
**Overleaf Sharing Milestone:** Draft skeleton + 3 table shells + pipeline diagram shared with Dr. Thuận right after Stage 0/1 (**Target: Day 2–3**)  
**Status:** **STAGE 0–4 VERIFIED (Dec 5, 2026) — FINAL SUBMISSION READY (EMAILS PENDING)**

> **Live Execution Status (`2026-12-05`):**
> - **DONE / VERIFIED (Stages 0–4):**
>   - `M1-1` (`cons_mask_only` + `sample_t_max` + FP32 checks), `M1-2` (`Gate A` in Notebook `05` `CELL 03`), `M1-3` (`Gate B` $\lambda=0.2$ & `2,000`-step mask-only in `CELL 04–05`; `68.25%` Solv-63 BoxErr beating `Base DoSSR 69.21%`), `M1-4` (`LoRA 1` `70.95%` + `seed=777` `st1200` `73.17%` in `CELL 06`).
>   - `M1-5`, `M2-2`, & `M3-4`: Held-out one-shot `RealCE/val` 300 pairs + `RealSRVal_crop128` 100 pairs + `2,000`-resample 95% scene-clustered CIs executed via [`notebooks/06_phase3_final_heldout_eval_colab.ipynb`](../notebooks/06_phase3_final_heldout_eval_colab.ipynb) & [`scripts/compute_paired_ci.py`](../scripts/compute_paired_ci.py); Phase-3 validation curves ([`phase3_curve1_ocr_boxerr_cer.png`](figures/phase3_curve1_ocr_boxerr_cer.png), [`phase3_curve2_disag_lpips_pairpx.png`](figures/phase3_curve2_disag_lpips_pairpx.png)) plus all `results/phase3/phase3_val_whole_patch_means.csv` & `results/phase3/phase3_training_cost.csv` extracted & backfilled (`70b9e98`).
>   - `M2-3` / `M2-4`: All 5 held-out same-image `seed=42` crop strips (`docs/figures/phase_3/01`–`05`) generated (`6b3fd12`) and wired into reports & slides.
>   - `M4-1`–`M4-4` & `M3-3`: Springer LNCS final report ([`docs/final_report_lncs/main.tex`](final_report_lncs/main.tex) / [`main.pdf`](final_report_lncs/main.pdf)), companion [`docs/final_report.tex`](final_report.tex), and 19-slide 20-minute [`docs/final_presentation.tex`](final_presentation.tex) all complete with zero placeholder metrics/tables. Fact sheets: [`docs/fact_sheet_phase3_val.md`](fact_sheet_phase3_val.md) & [`docs/fact_sheet_phase3_heldout.md`](fact_sheet_phase3_heldout.md).
> - **REMAINING:** Fill real student & mentor emails in [`docs/final_report_lncs/main.tex`](final_report_lncs/main.tex) lines 25–26 prior to final PDF export & submission.

---

## 1. Workload Balance & Role Ownership (`~9.5–10.0h` Active Time per Member)

Training/eval GPU jobs mostly run unattended on Colab L4 (managed via staged notebooks), while **active human work** (coding, debugging, verification, analysis, statistics, plotting, and writing) is balanced evenly across all 4 members. If M1's Colab L4 quota runs low during **Stage 4 (Held-Out Inference)**, another member runs one of the held-out inference configs (`Bicubic`/`Base DoSSR`/`LoRA 1` or `RealSRVal_crop128`) using M1's locked Drive checkpoint.

| Member | ID | Primary Role in Phase 3 | Active Human Time | Colab L4 GPU Wall Time | Core Deliverables |
| :--- | :---: | :--- | :---: | :---: | :--- |
| **M1 — Hoàng Nguyên Anh** | `25125002` | **Loss Engineering & Main GPU Training Runner** | **~10.0h** *(active)* | **~14–16h** *(mostly unattended Colab)* | Implement `cons_mask_only` + `t <= 499` sampling for `L_rec` + loss component logging (`M1-1`), run `t <= 499` LoRA2/3 runs (`M1-2`), 400-step `lambda` calibration + 2,000-step mask-only run (`M1-3`), `LoRA 1` + `seed=777` (`M1-4`), and final `LoRA 2/3` held-out `RealCE/val` inference (`M1-5`). |
| **M2 — Huỳnh Trần Gia Hân** | `25125042` | **Non-DoSSR Baseline, Visual Crops & Optional User Study** | **~9.5h** | **~3–5h** *(T4/L4)* | Check & run 1 external baseline (**CCSR** or **TADiSR**, time-boxed to 4h; `M2-1`), run held-out `RealSRVal_crop128` eval (`M2-2`), generate final same-image/same-seed success & failure crop grids + category breakdowns (`M2-3`), write visual analysis prose (`M2-4`). *Optional P2: blind User Study (`M2-OPT`).* |
| **M3 — Hồ Quang Minh** | `25125060` | **Stats/CI Tooling, Ablations, Curves & Pipeline Diagram** | **~10.0h** | **~2–3h** *(optional `Base DoSSR` held-out eval help)* | Build paired scene-clustered 95% bootstrap CI script (`M3-1`), draft train-vs-inference pipeline diagram + verify mask-only FP32 gradient equivalence & loss magnitude audit (`M3-2`), build 3-question Ablation Table (`M3-3`), regenerate final validation curves + final held-out `PSNR/SSIM/LPIPS/pair_px` summary (`M3-4`). |
| **M4 — Nguyễn Phan Minh Nhật** | `25125033` | **Overleaf Final Report Architect, Tables & Held-Out Prep** | **~10.0h** | **0h** *(or optional held-out eval help)* | Convert [project_update.tex](project_update.tex) into Overleaf final report skeleton with 3 table shells, formal equations, & train/inference input separation (`M4-1`), draft Method + Experimental Setup + Compute Table (`M4-2`), run `Bicubic`/`Base DoSSR` held-out prep & verify all numbers (`M4-3`), finalize Conclusion scoped to exact evidence & Overleaf polish (`M4-4`). |

---

## 2. Dependency Graph & Critical Path

```mermaid
flowchart LR
    M1_1["M1-1: Mask-only cons + rec_t_max + unit/FP32 tests<br/>(Day 1, 3.0h)"] --> M1_2["M1-2: Gate t<=499 LoRA2/3 runs<br/>(Day 2, +5.5h GPU)"]
    M3_1["M3-1: Scene-clustered 95% CI script<br/>(Day 1-2, 3.0h)"] --> M3_3["M3-3: 3-Question Ablation Table<br/>(Day 4-5, 2.5h)"]
    M2_1["M2-1: External baseline CCSR/TADiSR check & run<br/>(Day 1-2, 4.0h, time-boxed)"] --> M4_3["M4-3: Populate Main Results & CI Tables<br/>(Day 6, 2.5h)"]
    M4_1["M4-1: Overleaf Skeleton + 3 Table Shells<br/>(Day 1-2, 3.0h)"] --> SHARE["Share Overleaf Link w/ Dr. Thuan<br/>(Day 2-3)"]

    M1_2 -->|"Gate A: verify t<=499 vs full-t"| M1_3["M1-3: Mask-only lambda sweep (400st)<br/>+ full 2000st run (Day 3, +5.5h GPU)"]
    M1_3 -->|"Gate B: lock best config & step on 30 val patches"| M1_4["M1-4: LoRA 1 (alpha=1) + Seed 777<br/>(Day 4, +5.5h GPU)"]
    M1_4 -->|"FREEZE CHECKPOINT BEFORE HELD-OUT TEST"| M1_5["M1-5 & M2-2: Run ONCE on RealCE/val (300)<br/>+ RealSRVal_crop128 (100) (Day 5)"]

    M1_3 --> M3_3
    M1_3 --> M3_2["M3-2: Pipeline Diagram + Loss-Scale & FP32 Audit<br/>(Day 2-3, 3.0h)"]
    M1_5 --> M2_3["M2-3: Final Same-Seed Crops + Category Breakdown<br/>(Day 6, 3.0h)"]
    M1_5 --> M3_4["M3-4: Final Curves + Paired CIs on RealCE/val & RealSRVal<br/>(Day 6, 2.5h)"]
    M2_2["M2-2: RealSRVal_crop128 Transfer Eval<br/>(Day 5-6, 2.5h)"] --> M3_4

    M3_2 --> M4_2["M4-2: Method, Mask/Infer Inputs & Compute Table<br/>(Day 3-4, 2.5h)"]
    M2_3 --> M2_4["M2-4: Qualitative & Category Prose<br/>(Day 6-7, 1.5h)"]
    M3_3 --> M4_3
    M3_4 --> M4_3
    M2_4 --> M4_4["M4-4 + All: Evidence-Scoped Conclusion & Final Proofread<br/>(Day 7, 2.0h)"]
    M4_3 --> M4_4
```

> **Critical Path (~6–7 days):** `M1-1` $\to$ `M1-2` $\to$ *(Gate A)* $\to$ `M1-3` $\to$ *(Gate B + Freeze Config)* $\to$ `M1-4` $\to$ `M1-5` / `M2-2` $\to$ `M3-4` / `M2-3` $\to$ `M4-3` $\to$ `M4-4`.  
> **Parallel Tracks starting Day 1 (zero blocking on GPU):** `M2-1`, `M3-1`, `M3-2` (diagram draft), and `M4-1` all begin immediately on Day 1. Overleaf link can be shared with Dr. Thuận by Day 2–3!

---

## 3. Detailed Task List, Time Estimates & Dependencies

### Stage 0 — Code Prep, Stats Tooling & Overleaf Skeleton (Days 1–2, Parallel)

| Task | Owner | Active Time | GPU Time | Depends On | Deliverable & Acceptance Criteria |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`M1-1`** | **M1** | **3.0h** | ~5m *(L4 FP32 check)* | None | Update [`src/lora_text_loss.py`](../src/lora_text_loss.py) & [`scripts/run_lora_trial.py`](../scripts/run_lora_trial.py): (1) add `--rec-t-max 499` / `--sample-t-max 499` so `t` is sampled uniformly from `[0, 499]` (full 2,000 updates do real gradient steps); (2) add `--cons-mask-only` computing $\frac{\sum M_{\text{lat}} \odot |\hat{x}_0^{(a)} - \hat{x}_0^{(b)}|}{\sum M_{\text{lat}} \cdot C + \epsilon}$ with empty-mask zero guard; (3) log unweighted raw `loss_rec`, raw `loss_cons`, and `lambda * loss_cons` per step; (4) add `configs/lora1_*.yaml` (`alpha_text=1.0, lambda_cons=0.0`); (5) pass CPU unit tests + live FP32 2-pass gradient check. |
| **`M4-1`** | **M4** | **3.0h** | 0h | None | Create Overleaf-ready Final Report draft (from [`docs/project_update.tex`](project_update.tex)) with: (1) full abstract/intro/problem statement focused on **text-mask cross-noise consistency**; (2) exact equations for `L_rec`, mask-only `L_cons`, mask construction, and two-pass backward; (3) explicit paragraph separating **training inputs** (LR + HR + HR text box mask) vs. **inference inputs** (LR only, no mask); (4) **3 empty table shells** (Main Results, 3-Question Ablation, Compute Cost) + placeholders for pipeline diagram, curves, & crops. **Goal: Share Overleaf link with Dr. Thuận on Day 2–3.** |
| **`M3-1`** | **M3** | **3.0h** | 0h | None | Write `scripts/compute_paired_ci.py` `[NEW]` reading two checkpoints' per-box/per-image CSVs, clustering by parent `scene_key`, and computing paired differences ($\Delta$ BoxErr, $\Delta$ CER, $\Delta$ Seed Disag, $\Delta$ LPIPS, $\Delta$ PSNR/SSIM) with **1,000–2,000-resample scene-level 95% bootstrap CIs** across `All`, `HR-solvable`, `numeric_or_date`, `latin_only`, and `cjk_signage`. Unit-tested on existing Phase-2 `lora3_s231_st1600` vs. `lora2_s231_st1600` & `Base DoSSR` CSVs. |
| **`M2-1`** | **M2** | **4.0h** *(strict time-box)* | ~1–2h *(T4/L4)* | None | Test external non-DoSSR baseline feasibility (**CCSR** first, fallback **TADiSR**). If runnable cleanly in Colab within 4h, stage script/notebook & evaluate on the `30` internal val patches (`All-154`, `Solv-63`, LPIPS, PSNR/SSIM) + prep for held-out `RealCE/val`. If dependency/checkpoint blockers exceed 4h, document blocker clearly and close `M2-1` *(mentor approved fallback: DoSSR baselines + LoRA variants only)*. |

### Stage 1 — Timestep Domain Verification (`t <= 499` for `L_rec`, Days 2–3)

| Task | Owner | Active Time | GPU Time | Depends On | Deliverable & Acceptance Criteria |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`M1-2`** | **M1** | **2.0h** | **~5.5h** *(L4)* | `M1-1` | Run **Gate A** on Colab L4 (`seed=231`, identical init, `lr=1e-4`, `grad_accum=4`, `alpha_text=5.0`, **2,000 steps** each, `t ~ U[0, 499]`): (a) `LoRA 2 (t <= 499)` (`~2.5h` + evals); (b) `LoRA 3 (1/5 weighted cons, lambda=0.2, t <= 499)` (`~2.7h` + evals). Evaluate checkpoints `400..2000` on 30 internal val patches (`10` seeds `42..51`), archive JSON/CSVs, and compare directly vs. Phase-2 `t in [0, 999]` pair to select the winning timestep regime (`t <= 499` vs. full-`t`). |
| **`M3-2`** | **M3** | **3.0h** | 0h | `M1-1`, `M1-2` *(loss table)* | (1) Build vector/high-res **Training vs. Inference Pipeline Diagram** (showing two noise draws $\epsilon_a, \epsilon_b$, HR text mask `M_lat` inside `L_cons`, two-pass gradient flow, and mask-free `SpacedSampler` inference); (2) record the FP32 live `ControlLDM` check for `--cons-mask-only`; (3) tabulate raw `loss_rec` vs. `loss_cons` scale difference comparing `1/5` weighted consistency vs. `mask-only` consistency. |

### Stage 2 — Mask-Only Consistency, Calibration & Ablation Runs (Days 3–4)

| Task | Owner | Active Time | GPU Time | Depends On | Deliverable & Acceptance Criteria |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`M1-3`** | **M1** | **2.0h** | **~5.5h** *(L4)* | `M1-2` *(Gate A)* | On winning timestep regime from `M1-2`: (1) run **3 short 400-step runs** sweeping `--cons-mask-only` `lambda_cons` (calibrated from `M3-2` raw loss scale, e.g., `lambda` values matching `10%–50%` of `L_rec` magnitude) and evaluate on 30 internal val patches; (2) pick optimal `lambda_cons` (**Gate B**) and run **full 2,000-step `--cons-mask-only`** (`seed=231`, eval `st0400..st2000`). Lock final checkpoint (`step` + `lambda` + `t` regime). |
| **`M4-2`** | **M4** | **2.5h** | 0h | `M3-2`, `M1-3` | Fill in Overleaf report's Method section (`mask-only` formula, two-pass grad check, train vs. inference inputs diagram/text) and **Table 3 (Compute Cost)** covering all runs (`s/step`, active `t` share, VRAM, wall time). |
| **`M1-4`** | **M1** | **1.5h** | **~5.5h** *(L4)* | `M1-3` *(Gate B)* | Run two required comparison/robustness checks under locked config (`~2.5–2.7h` each): (1) **`LoRA 1`** (`alpha_text=1.0, lambda_cons=0.0`, original unweighted DoSSR loss, `seed=231`, 2,000 steps + val eval); (2) **Independent 2nd training seed (`seed=777`)** on the winning full proposed `LoRA 3` config (`2,000` steps or up to locked optimal step budget + 10-seed val eval). |
| **`M3-3`** | **M3** | **2.0h** | 0h | `M1-2`, `M1-3`, `M1-4` | Compile **Table 2 (3-Question Ablation Study)** + paired 95% CIs answering Dr. Thuận's exact questions on 30 val patches: (1) $\Delta$ from timestep gating (`full-t` vs. `t <= 499`), (2) $\Delta$ from adding `1/5` consistency (`LoRA 2` vs. `LoRA 3 1/5`), (3) $\Delta$ from restricting consistency to text mask (`LoRA 3 1/5` vs. `LoRA 3 mask-only`). |

### Stage 3 — Final Locked Held-Out Benchmark (**Run ONCE**, Days 5–6)

> **CRITICAL RULE:** Lock checkpoint choice, `lambda_cons`, timestep range, and OCR settings **before** touching `RealCE/val` (`300` pairs) or `RealSRVal_crop128` (`100` images). Run held-out inference **once** on the finalized list of models (`Bicubic x4`, `Base DoSSR`, `LoRA 1`, `LoRA 2`, `LoRA 3 Proposed [s231 + s777]`, plus `CCSR` if `M2-1` succeeded).
> *Quota note:* `300` images $\times 10$ seeds $= 3{,}000$ images per diffusion model. If L4 quota is tight on M1's account, split `Base DoSSR` / `LoRA 1` / `CCSR` held-out inference onto M2/M3/M4 Colab accounts using the exact same notebook & locked Drive checkpoints.

| Task | Owner | Active Time | GPU Time | Depends On | Deliverable & Acceptance Criteria |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`M1-5`** | **M1** | **1.5h** | **~3–5h** *(L4, splittable)* | `M1-4` | Run locked final models (`LoRA 2`, `LoRA 3 s231`, `LoRA 3 s777`, `LoRA 1`) once on **`RealCE/val` (`300` pairs, `10` seeds `42..51`)**; extract RapidOCR `--rec-only --rotate-vertical --upscale 2` & image metrics CSVs and archive to Drive `results_phase3/`. |
| **`M2-2`** | **M2** | **2.5h** | **~1.5–2h** *(L4/T4)* | `M1-4`, `M2-1` | Run **`Bicubic`, `Base DoSSR`, `LoRA 1`, `LoRA 2`, `LoRA 3`** (and `CCSR` if ready) on held-out **`RealSRVal_crop128` (`100` images, `10` seeds)** + run `CCSR` on `RealCE/val` (`300` pairs) if `M2-1` succeeded. Export standardized OCR + whole-image CSVs. |
| **`M4-3`** *(prep)* | **M4** | *(merged into M4-3 below — run `Bicubic`/`Base DoSSR` `RealCE/val` eval in Stage 3 if M1 needs GPU help)* | 0–2h | `M1-4` | Ensure `Bicubic x4` and `Base DoSSR` have complete `300`-pair `RealCE/val` (`All` + `HR-solvable` + category) baseline CSVs matching `M1-5`'s exact manifest/protocol. |

### Stage 4 — Final Statistics, Figures, Tables & Overleaf Polish (Days 6–7)

| Task | Owner | Active Time | GPU Time | Depends On | Deliverable & Acceptance Criteria |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`M3-4`** | **M3** | **2.0h** | 0h | `M1-5`, `M2-2` | (1) Regenerate **Validation Trajectory Curves** comparing `LoRA 2` vs `LoRA 3 (1/5)` vs `LoRA 3 (mask-only)` under the final timestep regime (`docs/figures/phase3_val_curves.png`); (2) run `scripts/compute_paired_ci.py` on **held-out `RealCE/val` (300 pairs)** and **`RealSRVal_crop128` (100 images)** reporting BoxErr (`All` + `HR-solvable`), CER, seed disag, LPIPS, PSNR/SSIM, and scene-clustered 95% CIs (including `seed=231` vs `seed=777` summary). |
| **`M2-3`** | **M2** | **3.0h** | 0h | `M1-5`, `M2-2` | (1) Generate category breakdowns (`numeric_or_date`, `latin_only`, `border_touching`, `cjk_signage`) on held-out `RealCE/val`; (2) produce **same-image, same-seed** side-by-side crop grids showing clear success & failure cases across `HR`, `Bicubic`, `Base DoSSR`, `LoRA 1`, `LoRA 2`, and `LoRA 3 Proposed` (plus `CCSR` if available). |
| **`M2-4`** | **M2** | **1.5h** | 0h | `M2-3` | Write Section on **Category & Visual Crop Analysis** (successes, regressions on thin slashes/edges, comparison with `Base DoSSR` & `Bicubic`) directly into Overleaf / LaTeX source. |
| **`M4-3`** | **M4** | **2.5h** | 0h | `M3-4`, `M2-3`, `M2-1` | Populate **Table 1 (Main Results on `RealCE/val` 300 pairs + `RealSRVal_crop128`)** with `Bicubic`, `Base DoSSR`, `LoRA 1`, `LoRA 2`, `LoRA 3 Proposed` (+ `CCSR`), including BoxErr (`All` / `HR-solvable`), CER, seed disagreement, LPIPS, PSNR/SSIM, and paired 95% CIs. Cross-check 100% of numbers against raw CSVs. |
| **`M4-4`** | **M4** *(+ All review)* | **2.0h** | 0h | `M4-3`, `M2-4`, `M3-3` | Draft Results summary, Discussion, Limitations, & **Evidence-Scoped Conclusion** (explicitly matching Dr. Thuận's rule: claim gain over `Base DoSSR` only if held-out `RealCE/val` supports it; otherwise scope claims accurately to `LoRA 2` / `LoRA 1`). Full team final compile & Overleaf proofread. |

### Optional P2 Task — User Study *(Explicitly Skippable per Dr. Thuận)*

| Task | Owner | Active Time | Depends On | Scope & Strict Rules (Only Run If Stages 0–4 Finish Ahead of Schedule) |
| :--- | :---: | :---: | :---: | :--- |
| **`M2-OPT`** | **M2** *(+ team helps distribute)* | **~3–4h** | `M1-5` | Design a blinded, randomized Google Form covering e.g. `20–30` cropped boxes (`Base DoSSR`, `LoRA 2`, `LoRA 3` vs. `Bicubic`/other) using **Latin-square / within-subject rotation** so each participant sees **only one** rendering per box ID, matches the text language (Latin/numeric vs. CJK), **transcribes the text**, and **rates 1–5 legibility**. Report human exact accuracy, human CER, and mean legibility score. *Skip completely if schedule is tight.* |

---

## 4. Non-Negotiable Technical & Experimental Rules

1. **Full-Budget `t <= 499` Sampling (`M1-1`):** Sample $t \sim \text{Uniform}\{0, \dots, 499\}$ directly rather than zeroing loss on $t \ge 500$, so `LoRA 2 (t <= 499)` and `LoRA 3 (t <= 499)` both receive all $2{,}000 \times 4 = 8{,}000$ effective gradient updates (fair comparison with Phase-2 `t in [0, 999]` runs).
2. **Mask-Only `L_cons` Normalization (`M1-1`):** Compute $\mathcal{L}_{\text{cons}}$ strictly over latent coordinates where $M_{\text{lat}} = 1$, dividing by $\max(\sum M_{\text{lat}} \cdot C, 1)$. Because Phase-2 `1/5` consistency divided by all $64 \times 64 \times 4$ elements while mask-only divides by masked elements, expect $\mathcal{L}_{\text{cons}}$ magnitude to change noticeably — **`M1-3` must re-tune `lambda_cons` on val using logged magnitudes (`M3-2`) before running 2,000 steps**.
3. **Strict Validation-Before-Test Lock:** Zero hyperparameter tuning, zero checkpoint selection, and zero prompt changes after looking at `RealCE/val` (`300` pairs) or `RealSRVal_crop128` (`100` images).
4. **Statistical Reporting:** Every paired comparison reports **difference + scene-clustered 95% bootstrap CI**, alongside single-seed (`231`) vs. second-seed (`777`) stability.
5. **Honest Conclusions:** Never overclaim improvements over `Base DoSSR` or `Bicubic` unless verified by held-out metrics; frame benefits accurately (`Base DoSSR` comparison vs. `LoRA 2` / `LoRA 1` controlled comparison).

---

## 5. Pre-Built Overleaf Final Report Structure Checklist (`M4-1`)

Share the Overleaf link with Dr. Thuận right after Stage 0/1 with all structural elements in place:
- **Method Details:**
  - Formal equations (`x_rect(t)`, `x_t`, `x0_hat`, `L_rec`, mask-only `L_cons`), binary HR mask pooling (`M_HR` $\to$ `M_lat`), two-pass backward chain rule.
  - Explicit subsection/box contrasting **Training Inputs** (LR + HR + HR text boxes $\to$ `M_lat`) vs. **Inference Inputs** (LR + `""` empty prompt only; **no mask needed at test time**).
- **3 Pre-Built Tables:**
  - **Table 1 (Main Held-Out Results):** `Bicubic x4`, `Base DoSSR`, `LoRA 1` (original loss), `LoRA 2` (text-weighted `L_rec`), `LoRA 3` (Proposed, `seed=231` & `seed=777` summary), + external `CCSR`/`TADiSR` (if `M2-1` succeeds) on `RealCE/val` (`300` pairs) & `RealSRVal_crop128` (`All` + `HR-solvable` + categories, with BoxErr as primary metric + CER, Disag, LPIPS, PSNR/SSIM, & 95% CIs).
  - **Table 2 (Ablation Study on 30-patch Val):** Step-by-step deltas isolating (i) `L_rec` `t <= 499` gating, (ii) adding consistency, and (iii) switching consistency to text-mask-only.
  - **Table 3 (Compute Cost & FP32 Audit):** `s/step`, active `t` share, VRAM (`+0.00 GiB`), wall time, + FP32 two-pass vs. joint backward parity.
- **3 Figure Types:**
  - **Figure 1:** Training vs. inference architecture diagram (`M3-2`).
  - **Figure 2:** Validation trajectory curves across steps `0..2000` (`M3-4`).
  - **Figure 3+:** Same-image / same-seed visual crop grids showing representative successes & failures (`M2-3`).

---

## 6. Suggested Execution Timeline (7-Day Sprint)

* **Day 1:** All 4 kick off in parallel — `M1-1` (code + FP32 checks), `M4-1` (Overleaf skeleton), `M3-1` (CI script), `M2-1` (CCSR check starts).
* **Day 2:** `M1-2` starts L4 `t <= 499` runs; `M2-1` wraps up CCSR within 4h budget; `M3-2` starts pipeline diagram; **`M4-1` Overleaf link shared with Dr. Thuận**.
* **Day 3:** Gate A decision (`t <= 499` vs. full-`t`) $\to$ `M1-3` runs 400-step `lambda` sweep + starts 2,000-step mask-only run; `M3-2` finishes diagram + loss-scale table.
* **Day 4:** Gate B checkpoint lock $\to$ `M1-4` runs `LoRA 1` + `seed=777`; `M4-2` finishes Method + Compute table; `M3-3` prepares ablation structure.
* **Day 5:** `M1-4` finishes $\to$ **Stage 3 Held-Out Benchmark (`RealCE/val` 300 pairs + `RealSRVal_crop128`)** launches (`M1-5` + `M2-2`, splitting `Base`/`LoRA 1` across team GPUs if needed).
* **Day 6:** `M3-4` computes final curves + paired CIs; `M2-3` builds same-seed crop grids + category tables; `M4-3` populates Table 1 & Table 2 on Overleaf.
* **Day 7:** `M2-4` finishes qualitative prose; `M4-4` writes evidence-scoped Conclusion & Limitations; **all 4 members proofread Overleaf & compile final submission PDF.**
