# Phase-5 Mentor-Checklist Fact Sheet (`LEMMEPASS`, Notebook 09)

**Last Updated:** 2026-12-12  
**Source Notebook:** [`notebooks/09_phase5_mentor_matched_scale0p75_and_s777_colab.ipynb`](../../notebooks/09_phase5_mentor_matched_scale0p75_and_s777_colab.ipynb)  
**Paired Fact Sheets:** [`fact_sheet_phase3_val.md`](fact_sheet_phase3_val.md), [`fact_sheet_phase3_heldout.md`](fact_sheet_phase3_heldout.md), [`fact_sheet_phase4.md`](fact_sheet_phase4.md)

> **Scope & Integrity:** Answers every item from Mr. Thuận's 2026-12-10 final-report checklist:
> 1. Unmistakable leak-free `lora_scale = 0.75` selection provenance (`Bal-60` internal cohort, `0` held-out overlap).
> 2. Independent training seed `seed=777` trained for `LoRA 2` (`t <= 499`, constant `lr=1e-4`, `2,000` steps) + Val-30 selection (`st1200`).
> 3. Matched-scale `lora_scale = 0.75` held-out evaluation across **all** controlled LoRA baselines (`LoRA 1/2/3 s231` and `LoRA 2/3 s777`) on `RealCE/val` (`300` pairs) and `RealSRVal_crop128` (`100` pairs).
> 4. Complete `CCSR-v2` L4 speed (`0.6155` / `0.7053 s/img`) and peak VRAM (`3.87 / 4.25 GiB`).
> 5. Cross-seed OCR failure-mode breakdown (`All10Correct`, `All10SameWrong`, `EmptyOCR`) + scene-clustered 95% paired bootstrap CIs across all 11 held-out configurations.

---

## 1. `LoRA 2 (seed=777)` Training Cost & Val-30 Selection

- **Training Config:** `variant=lora2` ($\alpha_{\text{text}}=5.0$, $\lambda_{\text{cons}}=0$), `seed=777`, `sample_t_min=0`, `sample_t_max=499` (`100%` of `8,000` minibatches in `[0, 499]`), `lr=1e-4` constant, FP16, `bs=1`, `grad_accum=4`, `2,000` steps (`NVIDIA L4`).
- **Training Cost (`phase5-lora2-t499-full2000-s777/lora_run_manifest.json`):** `peak_vram_allocated = 8.0396 GiB`, `peak_vram_reserved = 8.5176 GiB`, `mean = 4.7141 s/step`, `p95 = 4.7426 s/step`, wall time `2.62 hr`.
- **Internal Val-30 (`Solv-63`) Checkpoint Selection:**
  - `st0800`: `78.73%` Solv BoxErr / `0.5944` CER / `0.4312` LPIPS
  - **`st1200` (SELECTED):** **`75.40%`** Solv BoxErr / **`0.5683`** CER / `47.27%` Disag / **`0.4097`** LPIPS
  - `st1600`: `82.06%` Solv BoxErr / `0.6468` CER / `0.4477` LPIPS *(late overshoot)*
  - `st2000`: `77.14%` Solv BoxErr / `0.5821` CER / `0.4141` LPIPS
- **Matched `s777` Val Comparison (`st1200`, scale `1.00`):** `LoRA 3 Mask (s777 st1200)` achieved `73.17%` Solv-63 BoxErr vs. `LoRA 2 (s777 st1200)` `75.40%` (`-2.23 pp`).

---

## 2. `CCSR-v2` Complete Compute & Timing Audit (`NVIDIA L4`)

Source: Drive `results_phase5_mentor/ccsr_vram_and_timing_probe.json` (`p4-ccsr-realsrval` & `p4-ccsr-realce-val`, `6` DDPM steps, `xformers 0.0.25.post1`).
- **Peak GPU VRAM (`5`-image L4 probe):** **`3.8682 GiB` allocated / `4.2520 GiB` reserved** (vs. `7.32 / 8.28 GiB` for 5-step DoSSR with SDPA disabled).
- **Mean Inference Latency (`10`-seed Drive manifests):**
  - `RealCE/val` (`300 × 10` images): **`0.6155 s/img`** (`1,846.61 s` total)
  - `RealSRVal_crop128` (`100 × 10` images): **`0.7053 s/img`** (`705.31 s` total)

---

## 3. Matched `lora_scale = 0.75` Held-Out Results (`10` Seeds `42..51`)

### 3.1 Official Held-Out `RealCE/val` (`300` pairs, `237` / `100` scenes; `754` All / `258` Solv boxes)

| Method (`lora_scale`) | All BoxErr | Solv BoxErr | Solv CER | Solv Disag | All10 OK | All10 SameW | Empty OCR | LPIPS | `PSNR_Y` | `SSIM_Y` | `pair_px` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base DoSSR` (`0.00`) | 88.87% | 67.60% | **0.4434** | 44.80% | **19.38%** | 18.60% | **28.84%** | **0.3408** | 19.0786 | 0.6571 | 8.057 |
| `CCSR-v2` (ext. 6st) | 86.79% | 61.67% | 0.3975 | 40.92% | 26.36% | 12.02% | 24.07% | 0.3189 | 19.4968 | 0.6705 | 5.301 |
| `LoRA 1 (s231, 1.00)` | 90.15% | 71.40% | 0.5009 | 46.89% | 15.50% | 19.38% | 33.18% | 0.3566 | 19.1517 | 0.6796 | 8.410 |
| `LoRA 2 (s231, 1.00)` | 89.99% | 70.93% | 0.4969 | 47.60% | 15.89% | 18.22% | 32.29% | 0.3529 | 19.1364 | 0.6772 | 8.563 |
| `LoRA 3 (s231, 1.00)` | 89.51% | 69.65% | 0.4850 | 43.91% | 16.28% | 18.99% | 33.80% | 0.3599 | 19.3088 | **0.6855** | **7.170** |
| `LoRA 3 (s777, 1.00)` | 91.26% | 74.50% | 0.5409 | 45.49% | 13.18% | 22.48% | 36.55% | 0.3835 | **19.4648** | 0.6829 | 7.400 |
| `LoRA 1 (s231, 0.75)` | 89.10% | 68.37% | 0.4705 | 46.55% | 16.67% | 17.83% | 30.35% | 0.3420 | 19.1168 | 0.6743 | 8.337 |
| `LoRA 2 (s231, 0.75)` | 89.19% | 68.60% | 0.4681 | 47.13% | 16.28% | **16.28%** | 29.84% | 0.3433 | 19.0822 | 0.6713 | 8.498 |
| **`LoRA 3 (s231, 0.75)`** | **88.59%** | **66.94%** | 0.4555 | **43.88%** | 17.05% | 19.38% | 30.85% | 0.3425 | 19.2292 | 0.6797 | 7.392 |
| `LoRA 2 (s777, 0.75)` | 89.88% | 70.66% | 0.4942 | 47.98% | 14.73% | **16.28%** | 31.32% | 0.3511 | 19.1853 | 0.6682 | 9.072 |
| **`LoRA 3 (s777, 0.75)`** | 89.32% | 69.03% | 0.4830 | 46.74% | 17.44% | 17.83% | 30.78% | 0.3507 | 19.3974 | 0.6787 | 7.702 |

### 3.2 Cross-Dataset `RealSRVal_crop128` (`100` images, `25` / `20` scenes; `193` All / `143` Solv boxes)

| Method (`lora_scale`) | All BoxErr | Solv BoxErr | Solv CER | Solv Disag | All10 OK | All10 SameW | Empty OCR | LPIPS | `PSNR_Y` | `SSIM_Y` | `pair_px` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Base DoSSR` (`0.00`) | **77.05%** | **69.02%** | **0.6373** | 33.01% | **27.27%** | **16.08%** | **46.22%** | **0.3341** | **24.2489** | **0.6852** | 10.271 |
| `CCSR-v2` (ext. 6st) | 76.01% | 67.62% | 0.6379 | 34.14% | 28.67% | 10.49% | 45.03% | 0.2935 | 25.8222 | 0.7326 | 5.956 |
| `LoRA 1 (s231, 1.00)` | 78.65% | 71.19% | 0.6737 | 22.98% | 24.48% | 35.66% | 55.87% | 0.4452 | 22.8546 | 0.6257 | 11.654 |
| `LoRA 2 (s231, 1.00)` | 78.91% | 71.54% | 0.6793 | 24.10% | 24.48% | 33.57% | 55.73% | 0.4540 | 22.7127 | 0.6154 | 11.763 |
| `LoRA 3 (s231, 1.00)` | 78.39% | 70.84% | 0.6706 | **17.22%** | 25.87% | 45.45% | 58.39% | 0.4710 | 23.3218 | 0.6410 | **8.752** |
| `LoRA 3 (s777, 1.00)` | 80.05% | 73.15% | 0.7060 | 18.24% | 22.38% | 46.15% | 60.84% | 0.4926 | 22.7753 | 0.6182 | 8.954 |
| `LoRA 1 (s231, 0.75)` | 77.41% | 69.51% | 0.6536 | 26.22% | **27.27%** | 27.97% | 51.75% | 0.3967 | 23.4555 | 0.6456 | 11.593 |
| `LoRA 2 (s231, 0.75)` | 77.56% | 69.72% | 0.6543 | 29.11% | 25.87% | 23.78% | 50.42% | 0.4081 | 23.2701 | 0.6333 | 11.948 |
| **`LoRA 3 (s231, 0.75)`** | 77.41% | 69.51% | 0.6509 | 23.65% | **27.27%** | 32.17% | 52.87% | 0.4097 | 23.8715 | 0.6557 | 9.873 |
| `LoRA 2 (s777, 0.75)` | 78.76% | 71.33% | 0.6739 | 29.60% | 24.48% | 22.38% | 51.19% | 0.4157 | 22.9623 | 0.6171 | 12.709 |
| **`LoRA 3 (s777, 0.75)`** | 78.13% | 70.49% | 0.6728 | 25.10% | 26.57% | 29.37% | 53.50% | 0.4206 | 23.6248 | 0.6415 | 10.213 |

---

## 4. Key Matched-Scale Paired 95% Scene-Clustered Bootstrap CIs (`2,000` Resamples, `HR-Solvable` + Whole-Patch)

### 4.1 `RealCE/val` (`258` Solv boxes / `100` scenes; `300` images / `237` scenes)
- **`LoRA 3 (s231, 0.75) - LoRA 2 (s231, 0.75)`:**
  - Solv BoxErr **`-1.67 pp*`** `[-2.44, -0.95]` | Solv CER **`-0.0125*`** `[-0.0185, -0.0074]` | Solv Disag **`-3.26 pp*`** `[-4.42, -2.03]`
  - All10 OK `+0.78 pp` `[+0.00, +1.98]` | All10 SameW `+3.10 pp` `[+0.00, +6.84]` | Empty `+1.01 pp` `[-0.19, +2.08]`
  - LPIPS `-0.0008` `[-0.0024, +0.0008]` *(tied)* | `PSNR_Y` **`+0.1470*`** `[+0.1257, +0.1680]` | `SSIM_Y` **`+0.0083*`** `[+0.0074, +0.0093]` | `pair_px` **`-1.1062*`** `[-1.1851, -1.0305]`
- **`LoRA 3 (s231, 0.75) - LoRA 1 (s231, 0.75)`:**
  - Solv BoxErr **`-1.43 pp*`** `[-2.11, -0.80]` | Solv CER **`-0.0150*`** `[-0.0206, -0.0104]` | Solv Disag **`-2.68 pp*`** `[-4.01, -1.59]`
  - LPIPS `+0.0005` `[-0.0014, +0.0021]` *(tied)* | `PSNR_Y` **`+0.1124*`** `[+0.0923, +0.1321]` | `SSIM_Y` **`+0.0054*`** `[+0.0046, +0.0062]` | `pair_px` **`-0.9445*`** `[-1.0116, -0.8789]`
- **`LoRA 3 (s777, 0.75) - LoRA 2 (s777, 0.75)` (2nd Independent Training Seed):**
  - Solv BoxErr **`-1.63 pp*`** `[-2.52, -0.86]` | Solv CER **`-0.0112*`** `[-0.0191, -0.0036]` | Solv Disag **`-1.23 pp*`** `[-2.44, -0.02]`
  - All10 OK **`+2.71 pp*`** `[+0.76, +5.42]` | All10 SameW `+1.55 pp` `[-1.41, +4.94]` | Empty `-0.54 pp` `[-1.26, +0.24]`
  - LPIPS `-0.0003` `[-0.0021, +0.0016]` *(tied)* | `PSNR_Y` **`+0.2121*`** `[+0.1857, +0.2392]` | `SSIM_Y` **`+0.0105*`** `[+0.0093, +0.0117]` | `pair_px` **`-1.3704*`** `[-1.4770, -1.2694]`
- **`LoRA 3 (s231, 0.75) - Base DoSSR`:**
  - Solv BoxErr `-0.66 pp` `[-1.95, +0.67]` | Solv CER `+0.0121*` `[+0.0005, +0.0231]` | Solv Disag `-0.92 pp` `[-2.79, +0.79]`
  - All10 OK `-2.33 pp` `[-5.67, +0.65]` | All10 SameW `+0.78 pp` `[-1.23, +3.23]` | Empty **`+2.02 pp*`** `[+1.01, +3.08]`

### 4.2 `RealSRVal_crop128` (`143` Solv boxes / `20` scenes; `100` images / `25` scenes)
- **`LoRA 3 (s231, 0.75) - LoRA 2 (s231, 0.75)`:**
  - Solv BoxErr `-0.21 pp` `[-0.81, +0.14]` | Solv CER `-0.0034` `[-0.0078, +0.0008]` | Solv Disag **`-5.45 pp*`** `[-8.81, -1.39]`
  - All10 OK `+1.40 pp` `[+0.00, +3.57]` | All10 SameW **`+8.39 pp*`** `[+1.57, +18.52]` | Empty `+2.45 pp` `[-0.18, +4.63]`
  - LPIPS `+0.0016` `[-0.0028, +0.0064]` *(tied)* | `PSNR_Y` **`+0.6014*`** `[+0.5306, +0.6741]` | `SSIM_Y` **`+0.0225*`** `[+0.0197, +0.0253]` | `pair_px` **`-2.0747*`** `[-2.3547, -1.8159]`
- **`LoRA 3 (s231, 0.75) - LoRA 1 (s231, 0.75)`:**
  - Solv BoxErr `0.00 pp` `[-0.49, +0.42]` | Solv CER `-0.0027` `[-0.0083, +0.0024]` | Solv Disag **`-2.56 pp*`** `[-4.89, -0.19]`
  - LPIPS `+0.0130*` `[+0.0087, +0.0175]` | `PSNR_Y` **`+0.4159*`** `[+0.3408, +0.4854]` | `SSIM_Y` **`+0.0101*`** `[+0.0079, +0.0123]` | `pair_px` **`-1.7201*`** `[-1.9638, -1.4914]`
- **`LoRA 3 (s777, 0.75) - LoRA 2 (s777, 0.75)` (2nd Independent Training Seed):**
  - Solv BoxErr **`-0.84 pp*`** `[-2.02, -0.17]` | Solv CER `-0.0011` `[-0.0129, +0.0053]` | Solv Disag **`-4.51 pp*`** `[-7.19, -1.72]`
  - All10 OK `+2.10 pp` `[+0.00, +6.06]` | All10 SameW `+6.99 pp` `[+0.00, +14.29]` | Empty `+2.31 pp` `[-0.09, +4.13]`
  - LPIPS `+0.0049` `[+0.0000, +0.0103]` *(tied)* | `PSNR_Y` **`+0.6625*`** `[+0.5925, +0.7389]` | `SSIM_Y` **`+0.0244*`** `[+0.0215, +0.0272]` | `pair_px` **`-2.4960*`** `[-2.8524, -2.1512]`
- **`LoRA 3 (s231, 0.75) - Base DoSSR`:**
  - Solv BoxErr `+0.49 pp` `[-0.33, +1.32]` | Solv CER `+0.0136*` `[+0.0022, +0.0261]` | Solv Disag **`-9.36 pp*`** `[-17.03, -2.18]`
  - All10 OK `0.00 pp` `[-2.11, +2.16]` | All10 SameW **`+16.08 pp*`** `[+5.95, +28.14]` | Empty **`+6.64 pp*`** `[+2.07, +11.64]`
