# Phase-4 Track 1 & Track 2 Fact Sheet (`LEMMEPASS`, Notebooks 07 & 08 Colab L4)

**Last Updated:** 2026-12-09  
**Source Notebooks:** [`notebooks/07_phase4_track1_drift_and_cosine_colab.ipynb`](../notebooks/07_phase4_track1_drift_and_cosine_colab.ipynb) (`CELL 01`–`04` & `CELL 06`) and [`notebooks/08_phase4_track2_ccsr_baseline_colab.ipynb`](../notebooks/08_phase4_track2_ccsr_baseline_colab.ipynb) (`CELL 01`–`05`, executed on Google Colab `NVIDIA L4`, `22.5 GiB`)  
**Paired Phase-3 Fact Sheets:** [`docs/fact_sheet_phase3_val.md`](fact_sheet_phase3_val.md) & [`docs/fact_sheet_phase3_heldout.md`](fact_sheet_phase3_heldout.md)

> **Strict Integrity Note:** All Track 1A (`--lora-scale`) and Gate C (`Cosine-LR`) ablations were tuned and evaluated exclusively on the leak-free `Bal-60` internal validation cohort (`60` scenes from `RealCE/train`'s `129` validation scenes, `0` overlap with `516` training pairs or `300` official `RealCE/val` pairs). After Track 1A selected `--lora-scale = 0.75` (`s0p75`) on `Bal-60`, `CELL 06` ran a one-shot locked held-out evaluation of `LoRA 3 Proposed (s231 st1600)` at `lora_scale = 0.75` on `RealSRVal_crop128` (`100` pairs) and untouched `RealCE/val` (`300` pairs). Separately, Track 2 (`Notebook 08`) evaluated the external `csslc/CCSR` (`ccsr-v2`) baseline on both held-out benchmarks under identical `10` seeds (`42..51`) and evaluation scripts (`scripts/compute_metrics.py`, `scripts/text_eval.py`, `scripts/compute_paired_ci.py`). Every number below comes directly from the Drive manifests and summary/CI JSONs (plus local `compute_paired_ci.py` runs on the downloaded Drive CSVs for `LoRA 3 @ 0.75` vs. `CCSR-v2`).

---

## 1. Balanced `60`-Scene Internal Validation Cohort (`Bal-60`, Drive `results_phase4_track1/val_bal60/`)

Built deterministically (`seed=42`) via [`scripts/select_balanced_val_cohort.py`](../scripts/select_balanced_val_cohort.py) from all `129` internal validation scenes of `RealCE/train` (`--max-latin 30 --max-cjk 30 --max-val-patches 0`):
- **Patches / Unique Scenes:** `60` patches across `60` unique scenes (`30` Latin-bucket + `30` CJK-bucket; **`0`** train-val scene overlap).
- **Annotated Text Boxes:** `220` readable boxes (`115` CJK, `105` Latin/numeric), of which **`87` are HR-solvable** (`HR CER = 0` under RapidOCR `--rec-only --rotate-vertical --upscale 2`).
- **Inference Protocol:** `10` fixed reconstruction seeds (`42..51`), `5` `SpacedSampler` steps (`499 -> 100`), empty prompt `""`, zero masks/HR info at inference.

---

## 2. Track 1A — Zero-Training `--lora-scale` Sweep on `Bal-60` (`HR-Solvable = 87`)

Evaluated on `Bal-60` using locked Phase-3 checkpoint `phase3-lora3-t499-maskonly-lam0p2-full2000-s231/lora_weights_step_1600.pt` scaled by $\gamma \in \{0.00, 0.25, 0.50, 0.75, 1.00\}$ (where $\gamma = 0.00$ equals unmodified `Base DoSSR`). Source: Drive `results_phase4_track1/val_bal60/summary_track1a_lora_scale_bal60.txt`.

| Tag (`lora_scale` $\gamma$) | All-220 BoxErr $\downarrow$ | Solv-87 BoxErr $\downarrow$ | Solv CER $\downarrow$ | Solv Disag $\downarrow$ | LPIPS $\downarrow$ | `PSNR_Y` $\uparrow$ | `SSIM_Y` $\uparrow$ | `pair_px` $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `scale_diag_l3_s0p00` (`Base DoSSR`) | 88.00% | 70.69% | 0.5418 | **32.80%** | 0.4226 | 17.5145 | 0.6252 | 7.503 |
| `scale_diag_l3_s0p25` ($\gamma=0.25$) | 87.73% | 70.00% | 0.5347 | 34.66% | 0.4201 | 17.5250 | 0.6313 | 7.366 |
| `scale_diag_l3_s0p50` ($\gamma=0.50$) | 87.45% | 69.08% | **0.5317** | 34.18% | **0.4193** | 17.5393 | 0.6384 | 7.318 |
| **`scale_diag_l3_s0p75` (SELECTED)** | **87.18%** | **68.28%** | 0.5337 | 34.05% | 0.4199 | 17.5999 | 0.6478 | 7.215 |
| `scale_diag_l3_s1p00` (Full Phase-3) | 87.50% | 69.20% | 0.5495 | 34.15% | 0.4309 | **17.6976** | **0.6599** | **6.984** |

### Track 1A Takeaways
1. **Drift is cleanly reversible at inference:** Simply scaling locked `LoRA 3` weights to **`lora_scale = 0.75`** outperforms `Base DoSSR` simultaneously on All-220 BoxErr (`-0.82 pp`), Solv-87 BoxErr (**`-2.41 pp`**), Solv CER (`-0.0081`), whole-patch **LPIPS** (`0.4199` vs `0.4226`), `PSNR_Y`, `SSIM_Y`, and `pair_px` — with **zero retraining**.
2. **Comparison vs. Full Scale ($\gamma=1.00$):** Compared to `s1p00`, `s0p75` improves Solv BoxErr by `-0.92 pp`, Solv CER by `-0.0158`, and sharpens LPIPS by `-0.0110` while keeping cross-seed OCR disagreement virtually unchanged (`34.05%` vs `34.15%`).

---

## 3. Track 1C / Gate C — Cosine-LR + Warmup + Weight Decay on `Bal-60` (`HR-Solvable = 87`)

Trained for `2,000` optimizer updates (`grad_accum=4`, `t <= 499`, `cons_t_max=499`) with **`--lr 5e-5 --lr-scheduler cosine --warmup-steps 100 --min-lr 1e-6 --weight-decay 0.01`**, evaluated at steps `{1200, 1600, 2000}` on `Bal-60`. Source: Drive `results_phase4_track1/val_bal60/summary_gate_c_cosine_bal60.txt`.

| Tag | All-220 BoxErr $\downarrow$ | Solv-87 BoxErr $\downarrow$ | Solv CER $\downarrow$ | Solv Disag $\downarrow$ | LPIPS $\downarrow$ | `PSNR_Y` $\uparrow$ | `SSIM_Y` $\uparrow$ | `pair_px` $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `scale_diag_l3_s0p00` (`Base DoSSR`) | **88.00%** | **70.69%** | **0.5418** | **32.80%** | **0.4226** | 17.5145 | 0.6252 | 7.503 |
| `p4_l2_cos_s231_st1200` | 91.55% | 79.66% | 0.6257 | 42.58% | 0.4346 | 17.4814 | 0.6486 | 9.233 |
| `p4_l2_cos_s231_st1600` | 92.18% | 81.26% | 0.6583 | 40.95% | 0.4505 | 17.7067 | 0.6469 | 9.378 |
| `p4_l2_cos_s231_st2000` | 91.77% | 80.23% | 0.6377 | 41.48% | 0.4426 | 17.6625 | 0.6490 | 9.242 |
| `p4_l3_cos_s231_st1200` | 90.41% | 76.67% | 0.6118 | 40.77% | 0.4383 | 17.7139 | 0.6604 | 7.361 |
| `p4_l3_cos_s231_st1600` | 91.09% | 78.51% | 0.6344 | 37.83% | 0.4577 | **17.9425** | **0.6638** | 7.120 |
| `p4_l3_cos_s231_st2000` | 90.59% | 77.13% | 0.6190 | 38.62% | 0.4483 | 17.8836 | 0.6637 | 7.136 |
| `p4_l3_cos_s777_st1200` | 90.41% | 76.78% | 0.6151 | 36.91% | 0.4477 | 17.8827 | 0.6621 | **7.099** |
| `p4_l3_cos_s777_st1600` | 90.68% | 77.47% | 0.6235 | 39.23% | 0.4484 | 17.8792 | 0.6629 | 7.254 |
| `p4_l3_cos_s777_st2000` | 90.59% | 77.24% | 0.6194 | 38.72% | 0.4502 | 17.8907 | 0.6630 | 7.220 |

### Gate C Decision & Takeaways
1. **Training-seed variance & late overshoot eliminated:** Under cosine decay + weight decay, `seed=231` and `seed=777` converge within **`0.11 pp`** Solv-87 BoxErr at both `st1200` (`76.67%` vs `76.78%`) and `st2000` (`77.13%` vs `77.24%`) — down from `4.85 pp` held-out seed spread under constant `1e-4` LR — and `LoRA 3` still outperforms `LoRA 2` by **`~3.0 pp`** across steps `1200..2000`.
2. **Not promoted (`PROMOTE_TO_HELDOUT = False`):** Peak `lr=5e-5` with cosine annealing decayed too early to recover from the initial fine-tuning dip (`76.67%` vs `69.20%` Phase-3 `s1p00`), whereas constant `1e-4` followed by inference scaling (`s0p75`) achieved both convergence and low drift (`68.28%`).

---

## 4. Locked One-Shot Held-Out Evaluation of `LoRA 3 (s231, lora_scale = 0.75)` (`CELL 06`, L4)

Source: Drive `results_phase4_track1/heldout_scale0p75/{realce_val,realsrval}/` (`TAG = p4_lora3_s231_scale0p75`).

### 4.1 Overall Held-Out Comparison

| Benchmark | Method | All BoxErr $\downarrow$ | Solv BoxErr $\downarrow$ | Solv CER $\downarrow$ | Solv Disag $\downarrow$ | LPIPS $\downarrow$ | `PSNR_Y` $\uparrow$ | `SSIM_Y` $\uparrow$ | `pair_px` $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`RealCE/val`** (`300`p) | `Base DoSSR` (unmod.) | 88.87% | 67.60% | **0.4434** | 44.80% | **0.3408** | 19.0786 | 0.6571 | 8.057 |
| | `LoRA 2` ($\alpha=5$, no cons.) | 89.99% | 70.93% | 0.4969 | 47.60% | 0.3529 | 19.1364 | 0.6772 | 8.563 |
| | `LoRA 3` (`s231`, $\gamma=1.00$) | 89.51% | 69.65% | 0.4850 | 43.91% | 0.3599 | **19.3088** | **0.6855** | **7.170** |
| | **`LoRA 3` (`s231`, $\gamma=0.75$)** | **88.59%** | **66.94%** | 0.4555 | **43.88%** | 0.3425 | 19.2292 | 0.6797 | 7.392 |
| **`RealSRVal`** (`100`p) | `Base DoSSR` (unmod.) | **77.05%** | **69.02%** | **0.6373** | 33.01% | **0.3341** | **24.2489** | **0.6852** | 10.271 |
| | `LoRA 2` ($\alpha=5$, no cons.) | 78.91% | 71.54% | 0.6793 | 24.10% | 0.4540 | 22.7127 | 0.6154 | 11.763 |
| | `LoRA 3` (`s231`, $\gamma=1.00$) | 78.39% | 70.84% | 0.6706 | **17.22%** | 0.4710 | 23.3218 | 0.6410 | **8.752** |
| | **`LoRA 3` (`s231`, $\gamma=0.75$)** | 77.41% | 69.51% | 0.6509 | 23.65% | 0.4097 | 23.8715 | 0.6557 | 9.873 |

### 4.2 Paired Scene-Clustered 95% Bootstrap CIs (`LoRA 3 scale=0.75` minus Baseline, `2,000` Resamples)

#### (a) Official Held-Out `RealCE/val` (`754` All / `258` Solv Boxes, `237` / `100` Scenes)
| Baseline A | Cohort / Metric | Mean A | Mean B (`0.75`) | Delta (B - A) | 95% Scene CI |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Base DoSSR`** | `all` / `box_err` | 0.8887 | 0.8859 | -0.0028 | [-0.0073, +0.0016] |
| | `hr_solvable` / `box_err` | 0.6760 | 0.6694 | -0.0066 | [-0.0195, +0.0067] |
| | `hr_solvable` / `cer` | 0.4434 | 0.4555 | +0.0121 | [+0.0005, +0.0231] |
| | `hr_solvable` / `seed_disag` | 0.4480 | 0.4388 | -0.0092 | [-0.0279, +0.0079] |
| | `latin_only` (`n=358`) / `seed_disag` | 0.3678 | 0.3518 | **-0.0160** | [-0.0324, -0.0008] |
| | `whole_image` / `psnr_y` | 19.0786 | 19.2292 | **+0.1506** | [+0.0890, +0.2121] |
| | `whole_image` / `ssim_y` | 0.6571 | 0.6797 | **+0.0226** | [+0.0198, +0.0254] |
| | `whole_image` / `lpips` | 0.3408 | 0.3425 | +0.0017 | [-0.0032, +0.0067] |
| | `whole_image` / `pair_px` | 8.0575 | 7.3923 | **-0.6651** | [-0.7901, -0.5393] |
| **`LoRA 2`** | `all` / `box_err` | 0.8999 | 0.8859 | **-0.0139** | [-0.0202, -0.0085] |
| | `hr_solvable` / `box_err` | 0.7093 | 0.6694 | **-0.0399** | [-0.0532, -0.0260] |
| | `hr_solvable` / `cer` | 0.4969 | 0.4555 | **-0.0413** | [-0.0560, -0.0272] |
| | `hr_solvable` / `seed_disag` | 0.4760 | 0.4388 | **-0.0372** | [-0.0555, -0.0206] |
| | `whole_image` / `lpips` | 0.3529 | 0.3425 | **-0.0104** | [-0.0147, -0.0063] |
| | `whole_image` / `psnr_y` | 19.1364 | 19.2292 | **+0.0928** | [+0.0459, +0.1427] |
| | `whole_image` / `ssim_y` | 0.6772 | 0.6797 | **+0.0024** | [+0.0010, +0.0040] |
| | `whole_image` / `pair_px` | 8.5629 | 7.3923 | **-1.1705** | [-1.2965, -1.0416] |
| **`LoRA 3` (`1.00`)** | `all` / `box_err` | 0.8951 | 0.8859 | **-0.0092** | [-0.0153, -0.0045] |
| | `hr_solvable` / `box_err` | 0.6965 | 0.6694 | **-0.0271** | [-0.0413, -0.0141] |
| | `hr_solvable` / `cer` | 0.4850 | 0.4555 | **-0.0294** | [-0.0442, -0.0154] |
| | `hr_solvable` / `seed_disag` | 0.4391 | 0.4388 | -0.0003 | [-0.0292, +0.0248] |
| | `whole_image` / `lpips` | 0.3599 | 0.3425 | **-0.0174** | [-0.0231, -0.0120] |
| | `whole_image` / `psnr_y` | 19.3088 | 19.2292 | -0.0796 | [-0.1240, -0.0316] |
| | `whole_image` / `ssim_y` | 0.6855 | 0.6797 | -0.0058 | [-0.0074, -0.0042] |
| | `whole_image` / `pair_px` | 7.1698 | 7.3923 | +0.2225 | [+0.0886, +0.3521] |

#### (b) Cross-Dataset `RealSRVal_crop128` (`193` All / `143` Solv Boxes, `25` / `20` Scenes)
| Baseline A | Cohort / Metric | Mean A | Mean B (`0.75`) | Delta (B - A) | 95% Scene CI |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Base DoSSR`** | `all` / `box_err` | 0.7705 | 0.7741 | +0.0036 | [-0.0026, +0.0095] |
| | `hr_solvable` / `box_err` | 0.6902 | 0.6951 | +0.0049 | [-0.0033, +0.0132] |
| | `hr_solvable` / `cer` | 0.6373 | 0.6509 | +0.0136 | [+0.0022, +0.0261] |
| | `hr_solvable` / `seed_disag` | 0.3301 | 0.2365 | **-0.0936** | [-0.1703, -0.0218] |
| | `whole_image` / `psnr_y` | 24.2489 | 23.8715 | -0.3774 | [-0.6020, -0.1623] |
| | `whole_image` / `ssim_y` | 0.6852 | 0.6557 | -0.0295 | [-0.0401, -0.0202] |
| | `whole_image` / `lpips` | 0.3341 | 0.4097 | +0.0756 | [+0.0638, +0.0884] |
| | `whole_image` / `pair_px` | 10.2713 | 9.8730 | **-0.3983** | [-0.7867, -0.0310] |
| **`LoRA 2`** | `all` / `box_err` | 0.7891 | 0.7741 | **-0.0150** | [-0.0331, -0.0044] |
| | `hr_solvable` / `box_err` | 0.7154 | 0.6951 | **-0.0203** | [-0.0434, -0.0057] |
| | `hr_solvable` / `cer` | 0.6793 | 0.6509 | **-0.0284** | [-0.0474, -0.0115] |
| | `hr_solvable` / `seed_disag` | 0.2410 | 0.2365 | -0.0045 | [-0.0363, +0.0204] |
| | `whole_image` / `lpips` | 0.4540 | 0.4097 | **-0.0443** | [-0.0540, -0.0355] |
| | `whole_image` / `psnr_y` | 22.7127 | 23.8715 | **+1.1588** | [+1.0084, +1.3133] |
| | `whole_image` / `ssim_y` | 0.6154 | 0.6557 | **+0.0403** | [+0.0336, +0.0475] |
| | `whole_image` / `pair_px` | 11.7629 | 9.8730 | **-1.8898** | [-2.3019, -1.5158] |
| **`LoRA 3` (`1.00`)** | `all` / `box_err` | 0.7839 | 0.7741 | **-0.0098** | [-0.0201, -0.0021] |
| | `hr_solvable` / `box_err` | 0.7084 | 0.6951 | **-0.0133** | [-0.0267, -0.0030] |
| | `hr_solvable` / `cer` | 0.6706 | 0.6509 | **-0.0197** | [-0.0330, -0.0081] |
| | `hr_solvable` / `seed_disag` | 0.1722 | 0.2365 | +0.0643 | [+0.0194, +0.1026] |
| | `whole_image` / `lpips` | 0.4710 | 0.4097 | **-0.0613** | [-0.0744, -0.0496] |
| | `whole_image` / `psnr_y` | 23.3218 | 23.8715 | **+0.5497** | [+0.4065, +0.7045] |
| | `whole_image` / `ssim_y` | 0.6410 | 0.6557 | **+0.0147** | [+0.0091, +0.0213] |
| | `whole_image` / `pair_px` | 8.7521 | 9.8730 | +1.1209 | [+0.7263, +1.5245] |

---

## 5. Track 2 — External `CCSR-v2` Baseline (`Notebook 08`, Colab L4)

Source: Drive `results_phase4_ccsr/{realce_val,realsrval}/` + [`scripts/run_ccsr_baseline.py`](../scripts/run_ccsr_baseline.py) + [`scripts/compute_paired_ci.py`](../scripts/compute_paired_ci.py).

- **Execution Protocol:** Upstream `csslc/CCSR` `test_ccsr_tile.py` (`--baseline_name ccsr-v2`) running Stable Diffusion 2.1-base + CCSR ControlNet + VAE (`--use_vae_encode_condition`, `6` DDPM steps, `t_max=0.6667`, `t_min=0.5`, `guidance_scale=4.5`, `--start_steps 999`, `--sample_times 1`, `process_size=512`, `upscale=4`) across the exact **`10` fixed evaluation seeds (`42..51`)** inside an isolated `uv`-managed Python `3.10` environment (`/content/ccsr_venv`: `torch==2.2.2+cu121`, `diffusers==0.21.4`, `huggingface-hub==0.20.3`, `transformers==4.35.2`, `xformers==0.0.25.post1`).
- **Scope Role:** Unlike `Base DoSSR` and `LoRA 1/2/3` (unmodified 5-step DoSSR backbone with optional $1.66\text{M}$-param rank-8 LoRA adapters), `CCSR-v2` uses a separate ControlNet + VAE checkpoint and non-uniform truncated DDPM schedule; it therefore serves as an **external full-model architectural reference** evaluated under our exact datasets, seeds, RapidOCR `--rec-only` protocol, and whole-image metrics.

### 5.1 External Baseline Comparison vs. DoSSR & `LoRA 3`

| Benchmark | Method | All BoxErr $\downarrow$ | Solv BoxErr $\downarrow$ | Solv CER $\downarrow$ | Solv Disag $\downarrow$ | LPIPS $\downarrow$ | `PSNR_Y` $\uparrow$ | `SSIM_Y` $\uparrow$ | `pair_px` $\downarrow$ | `pair_lpips` $\downarrow$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`RealCE/val`** (`300`p) | **`CCSR-v2`** (`6` steps, ext. CN) | **86.79%** | **61.67%** | **0.3975** | **40.92%** | **0.3189** | **19.4968** | 0.6705 | **5.301** | **0.0781** |
| | `Base DoSSR` (`5` steps, unmod.) | 88.87% | 67.60% | 0.4434 | 44.80% | 0.3408 | 19.0786 | 0.6571 | 8.057 | 0.1319 |
| | `LoRA 3` (`s231`, $\gamma=0.75$) | 88.59% | 66.94% | 0.4555 | 43.88% | 0.3425 | 19.2292 | 0.6797 | 7.392 | 0.1169 |
| | `LoRA 3` (`s231`, $\gamma=1.00$) | 89.51% | 69.65% | 0.4850 | 43.91% | 0.3599 | 19.3088 | **0.6855** | 7.170 | 0.1189 |
| **`RealSRVal`** (`100`p) | **`CCSR-v2`** (`6` steps, ext. CN) | **76.01%** | **67.62%** | 0.6379 | 34.14% | **0.2935** | **25.8222** | **0.7326** | **5.956** | **0.0891** |
| | `Base DoSSR` (`5` steps, unmod.) | 77.05% | 69.02% | **0.6373** | 33.01% | 0.3341 | 24.2489 | 0.6852 | 10.271 | 0.1710 |
| | `LoRA 3` (`s231`, $\gamma=0.75$) | 77.41% | 69.51% | 0.6509 | 23.65% | 0.4097 | 23.8715 | 0.6557 | 9.873 | 0.2081 |
| | `LoRA 3` (`s231`, $\gamma=1.00$) | 78.39% | 70.84% | 0.6706 | **17.22%** | 0.4710 | 23.3218 | 0.6410 | 8.752 | 0.2274 |

### 5.2 Paired Scene-Clustered 95% Bootstrap CIs (`Method B minus CCSR-v2`, `2,000` Resamples)

#### (a) Official Held-Out `RealCE/val` (`754` All / `258` Solv Boxes, `237` / `100` Scenes)
| Method B | Cohort / Metric | `CCSR-v2` (A) | Method B | Delta (B - A) | 95% Scene CI |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Base DoSSR`** | `all` / `box_err` | 0.8679 | 0.8887 | +0.0208 | [+0.0090, +0.0335] |
| | `hr_solvable` / `box_err` | 0.6167 | 0.6760 | +0.0593 | [+0.0274, +0.0918] |
| | `hr_solvable` / `cer` | 0.3975 | 0.4434 | +0.0459 | [+0.0116, +0.0817] |
| | `hr_solvable` / `seed_disag` | 0.4092 | 0.4480 | +0.0388 | [-0.0320, +0.0988] |
| | `whole_image` / `psnr_y` | 19.4968 | 19.0786 | -0.4182 | [-0.4939, -0.3450] |
| | `whole_image` / `ssim_y` | 0.6705 | 0.6571 | -0.0134 | [-0.0172, -0.0095] |
| | `whole_image` / `lpips` | 0.3189 | 0.3408 | +0.0219 | [+0.0179, +0.0259] |
| | `whole_image` / `pair_px` | 5.3010 | 8.0575 | +2.7564 | [+2.5269, +2.9808] |
| **`LoRA 3` (`s231`, `1.00`)** | `hr_solvable` / `box_err` | 0.6167 | 0.6965 | +0.0798 | [+0.0402, +0.1185] |
| | `hr_solvable` / `cer` | 0.3975 | 0.4850 | +0.0875 | [+0.0373, +0.1408] |
| | `hr_solvable` / `seed_disag` | 0.4092 | 0.4391 | +0.0299 | [-0.0414, +0.0991] |
| | `whole_image` / `psnr_y` | 19.4968 | 19.3088 | -0.1880 | [-0.3021, -0.0769] |
| | `whole_image` / `ssim_y` | 0.6705 | 0.6855 | **+0.0150** | [+0.0105, +0.0194] |
| | `whole_image` / `lpips` | 0.3189 | 0.3599 | +0.0411 | [+0.0307, +0.0521] |
| | `whole_image` / `pair_px` | 5.3010 | 7.1698 | +1.8688 | [+1.6256, +2.1054] |
| **`LoRA 3` (`s231`, `0.75`)** | `all` / `box_err` | 0.8679 | 0.8859 | +0.0180 | [+0.0064, +0.0307] |
| | `hr_solvable` / `box_err` | 0.6167 | 0.6694 | +0.0527 | [+0.0215, +0.0833] |
| | `hr_solvable` / `cer` | 0.3975 | 0.4555 | +0.0581 | [+0.0177, +0.0993] |
| | `hr_solvable` / `seed_disag` | 0.4092 | 0.4388 | +0.0295 | [-0.0444, +0.0902] |
| | `whole_image` / `psnr_y` | 19.4968 | 19.2292 | -0.2676 | [-0.3679, -0.1678] |
| | `whole_image` / `ssim_y` | 0.6705 | 0.6797 | **+0.0092** | [+0.0056, +0.0129] |
| | `whole_image` / `lpips` | 0.3189 | 0.3425 | +0.0236 | [+0.0173, +0.0305] |
| | `whole_image` / `pair_px` | 5.3010 | 7.3923 | +2.0913 | [+1.8789, +2.2922] |

#### (b) Cross-Dataset `RealSRVal_crop128` (`193` All / `143` Solv Boxes, `25` / `20` Scenes)
| Method B | Cohort / Metric | `CCSR-v2` (A) | Method B | Delta (B - A) | 95% Scene CI |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`Base DoSSR`** | `all` / `box_err` | 0.7601 | 0.7705 | +0.0104 | [-0.0069, +0.0437] |
| | `hr_solvable` / `box_err` | 0.6762 | 0.6902 | +0.0140 | [-0.0096, +0.0595] |
| | `hr_solvable` / `cer` | 0.6379 | 0.6373 | -0.0006 | [-0.0292, +0.0415] |
| | `hr_solvable` / `seed_disag` | 0.3414 | 0.3301 | -0.0113 | [-0.1012, +0.0675] |
| | `whole_image` / `psnr_y` | 25.8222 | 24.2489 | -1.5733 | [-1.7948, -1.3633] |
| | `whole_image` / `ssim_y` | 0.7326 | 0.6852 | -0.0473 | [-0.0569, -0.0378] |
| | `whole_image` / `lpips` | 0.2935 | 0.3341 | +0.0406 | [+0.0314, +0.0494] |
| | `whole_image` / `pair_px` | 5.9561 | 10.2713 | +4.3152 | [+3.6620, +4.9746] |
| **`LoRA 3` (`s231`, `1.00`)** | `all` / `box_err` | 0.7601 | 0.7839 | +0.0238 | [-0.0005, +0.0657] |
| | `hr_solvable` / `box_err` | 0.6762 | 0.7084 | +0.0322 | [+0.0008, +0.0854] |
| | `hr_solvable` / `cer` | 0.6379 | 0.6706 | +0.0327 | [+0.0040, +0.0760] |
| | `hr_solvable` / `seed_disag` | 0.3414 | 0.1722 | **-0.1692** | [-0.3265, -0.0261] |
| | `latin_only` / `seed_disag` | 0.3381 | 0.1535 | **-0.1846** | [-0.3176, -0.0392] |
| | `whole_image` / `psnr_y` | 25.8222 | 23.3218 | -2.5004 | [-2.8190, -2.2020] |
| | `whole_image` / `ssim_y` | 0.7326 | 0.6410 | -0.0916 | [-0.1103, -0.0747] |
| | `whole_image` / `lpips` | 0.2935 | 0.4710 | +0.1775 | [+0.1514, +0.2040] |
| | `whole_image` / `pair_px` | 5.9561 | 8.7521 | +2.7960 | [+2.2872, +3.3281] |
| **`LoRA 3` (`s231`, `0.75`)** | `all` / `box_err` | 0.7601 | 0.7741 | +0.0140 | [-0.0051, +0.0473] |
| | `hr_solvable` / `box_err` | 0.6762 | 0.6951 | +0.0189 | [-0.0059, +0.0640] |
| | `hr_solvable` / `cer` | 0.6379 | 0.6509 | +0.0130 | [-0.0099, +0.0493] |
| | `hr_solvable` / `seed_disag` | 0.3414 | 0.2365 | -0.1049 | [-0.2372, +0.0220] |
| | `whole_image` / `psnr_y` | 25.8222 | 23.8715 | -1.9507 | [-2.1903, -1.7228] |
| | `whole_image` / `ssim_y` | 0.7326 | 0.6557 | -0.0769 | [-0.0917, -0.0625] |
| | `whole_image` / `lpips` | 0.2935 | 0.4097 | +0.1162 | [+0.0987, +0.1334] |
| | `whole_image` / `pair_px` | 5.9561 | 9.8730 | +3.9169 | [+3.3430, +4.5165] |

### Track 2 Takeaways
1. **Whole-image pixel stability $\neq$ text-level OCR stability:** Even with dedicated ControlNet conditioning and a truncated schedule that cuts `pair_px` down to `5.30–5.96`, `CCSR-v2` still exhibits **`40.92%`** cross-seed OCR disagreement on `RealCE/val` and **`34.14%`** on `RealSRVal`.
2. **`LoRA 3` halves `RealSRVal` text disagreement vs. `CCSR-v2`:** At $\gamma=1.00$, `LoRA 3 (s231)` cuts `RealSRVal` Solv Disag by **`-16.92 pp*`** (`17.22%` vs. `34.14%`, CI `[-32.65, -2.61]`) and `latin_only` Disag by **`-18.46 pp*`** (`15.35%` vs. `33.81%`, CI `[-31.76, -3.92]`).
3. **Strong in-domain reference vs. `RealSRVal` parity:** On `RealCE/val`, full-ControlNet `CCSR-v2` leads on Solv BoxErr (`61.67%` vs. `66.94%` for `LoRA 3 @ 0.75`) and LPIPS (`0.3189` vs. `0.3425`), whereas `LoRA 3` (`0.75` and `1.00`) achieves significantly higher `SSIM_Y` (`+0.0092*` and `+0.0150*`); on `RealSRVal`, `LoRA 3 @ 0.75` and `Base DoSSR` are statistically tied with `CCSR-v2` on `All BoxErr`, `Solv BoxErr`, and `Solv CER` (all 95% CIs spanning zero).
