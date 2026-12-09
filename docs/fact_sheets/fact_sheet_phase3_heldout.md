# Phase-3 Held-Out Benchmark Fact Sheet (`LEMMEPASS`, Notebook 06 Colab L4)

**Last Updated:** 2026-12-03  
**Source Notebook:** [`notebooks/06_phase3_final_heldout_eval_colab.ipynb`](../notebooks/06_phase3_final_heldout_eval_colab.ipynb) (`CELL 01`–`05`, one-shot locked evaluation on Google Colab `NVIDIA L4`)  
**Paired Validation Fact Sheet:** [`docs/fact_sheet_phase3_val.md`](fact_sheet_phase3_val.md)

> **Strict Integrity Note:** All hyperparameters, $\lambda_{\text{cons}} = 0.2$, $t \le 499$, and checkpoint selections (`st1600` for `seed=231`, `st1200` for `seed=777`) were frozen on the 30-patch internal validation split **before** running Notebook 06. Every number below is copied verbatim from `CELL 05` stdout outputs.

---

## 1. Held-Out Datasets, Protocol & Locked Checkpoints

- **Suite 1 — Official Held-Out `RealCE/val`:** `300` distinct scenes/patches (`754` all annotated text boxes across `237` text-positive scenes; **`258` HR-solvable boxes** across `100` scenes). Note: only `14` total (`0` HR-solvable) `cjk_signage` boxes appear in this held-out patch extraction, while `215` of the `258` HR-solvable boxes are `latin_only` (`83.3%`).
- **Suite 2 — Cross-Dataset Transfer `RealSRVal_crop128`:** `100` paired LR (`128x128`) / HR (`512x512`) images (`193` all annotated text boxes across `25` text-positive scenes; **`143` HR-solvable boxes** across `20` scenes under RapidOCR `--rec-only --rotate-vertical --upscale 2`; `0` `cjk_signage` boxes).
- **Inference & Statistical Protocol:** `10` fixed reconstruction seeds (`42..51`), `5` `SpacedSampler` steps (`499 -> 100`), empty prompt `""`, zero masks/HR info at test time, RapidOCR `--rec-only --rotate-vertical --upscale 2`, and `2,000`-resample scene-clustered paired 95% bootstrap confidence intervals (`scripts/compute_paired_ci.py`). Note: `Disag` in the overview tables reports `hr_solvable` cross-seed disagreement (`seed_disag`); `all` cohort `seed_disag` is also listed in the paired CI tables below.
- **Locked Checkpoints (`OUT_BASE = /content/drive/MyDrive/lemmepass/outputs`):**
  - `base_dossr`: `None` (unmodified `dossr_default.ckpt`)
  - `lora1`: `phase3-lora1-t499-st1600-s231/lora_weights_final.pt` (`alpha_text=1, lambda=0, t<=499, s231, st1600`)
  - `lora2`: `phase3-lora2-t499-full2000-s231/lora_weights_step_1600.pt` (`alpha_text=5, lambda=0, t<=499, s231, st1600`)
  - `lora3_proposed_s231`: `phase3-lora3-t499-maskonly-lam0p2-full2000-s231/lora_weights_step_1600.pt` (`alpha_text=5, mask-only lambda=0.2, t<=499, s231, st1600`)
  - `lora3_proposed_s777`: `phase3-lora3-maskonly-t499-lam0p2-st1600-s777/lora_weights_step_1200.pt` (`alpha_text=5, mask-only lambda=0.2, t<=499, s777, st1200`)

---

## 2. Official Held-Out `RealCE/val` (`300` Pairs, `754` All / `258` HR-Solvable Boxes)

### 2.1 Overall Held-Out Table
| Method | All BoxErr | Solv BoxErr | Solv CER | Solv Disag | LPIPS | `PSNR_Y` | `SSIM_Y` | `pair_px` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hr_ceiling` | 65.78% | 0.00% | 0.0000 | 0.00% | --- | --- | --- | --- |
| `bicubic_x4` | 87.00% | 62.02% | 0.4308 | 0.00% | 0.5381 | 20.2079 | 0.6755 | 0.000 |
| `base_dossr` | **88.87%** | **67.60%** | **0.4434** | 44.80% | **0.3408** | 19.0786 | 0.6571 | 8.057 |
| `lora1` | 90.15% | 71.40% | 0.5009 | 46.89% | 0.3566 | 19.1517 | 0.6796 | 8.410 |
| `lora2` | 89.99% | 70.93% | 0.4969 | 47.60% | 0.3529 | 19.1364 | 0.6772 | 8.563 |
| `lora3_proposed_s231` | 89.51% | 69.65% | 0.4850 | **43.91%** | 0.3599 | 19.3088 | **0.6855** | **7.170** |
| `lora3_proposed_s777` | 91.26% | 74.50% | 0.5409 | 45.49% | 0.3835 | **19.4648** | 0.6829 | 7.400 |

### 2.2 Solvable-258 Category Breakdown (`RealCE/val`, `BoxErr / Mean CER`)
| Method | `numeric_or_date` (`n=73`) | `latin_only` (`n=215`) | `border_touching` (`n=73`) | `cjk_signage` (`n=0` solv / `14` all) |
| :--- | :---: | :---: | :---: | :---: |
| `hr_ceiling` | 0.00% / 0.0000 | 0.00% / 0.0000 | 0.00% / 0.0000 | --- / --- |
| `bicubic_x4` | 68.49% / 0.5746 | 62.79% / 0.4286 | 54.79% / 0.3633 | --- / --- |
| `base_dossr` | **68.36% / 0.5758** | **69.53% / 0.4438** | **60.82% / 0.3520** | --- / --- |
| `lora1` | 74.11% / 0.6242 | 72.23% / 0.4985 | 61.92% / 0.3898 | --- / --- |
| `lora2` | 73.97% / 0.6208 | 71.67% / 0.4946 | 61.64% / 0.3908 | --- / --- |
| `lora3_proposed_s231` | 72.88% / 0.6107 | 70.47% / 0.4835 | 61.23% / 0.3793 | --- / --- |
| `lora3_proposed_s777` | 77.26% / 0.6532 | 75.02% / 0.5373 | 66.30% / 0.4202 | --- / --- |

### 2.3 Paired Scene-Clustered 95% Bootstrap CIs on `RealCE/val` (`B - A`, `2,000` Resamples)

#### (a) `LoRA3_Proposed_s231` minus `LoRA2`
| Cohort / Metric | Units (Scenes) | Mean A | Mean B | Delta (B - A) | 95% Scene CI |
|---|---:|---:|---:|---:|---:|
| `all` / `box_err` | 754 (237) | 0.8999 | 0.8951 | -0.0048 | [-0.0083, -0.0011] |
| `all` / `cer` | 754 (237) | 0.7832 | 0.7773 | -0.0059 | [-0.0091, -0.0030] |
| `all` / `seed_disag` | 754 (237) | 0.3121 | 0.2968 | -0.0154 | [-0.0280, -0.0043] |
| `hr_solvable` / `box_err` | 258 (100) | 0.7093 | 0.6965 | -0.0128 | [-0.0228, -0.0033] |
| `hr_solvable` / `cer` | 258 (100) | 0.4969 | 0.4850 | -0.0119 | [-0.0200, -0.0048] |
| `hr_solvable` / `seed_disag` | 258 (100) | 0.4760 | 0.4391 | -0.0369 | [-0.0603, -0.0151] |
| `numeric_or_date` / `box_err` | 208 (94) | 0.9062 | 0.9014 | -0.0048 | [-0.0106, +0.0010] |
| `numeric_or_date` / `cer` | 208 (94) | 0.7430 | 0.7341 | -0.0089 | [-0.0166, -0.0031] |
| `numeric_or_date` / `seed_disag` | 208 (94) | 0.2937 | 0.2831 | -0.0106 | [-0.0265, +0.0042] |
| `latin_only` / `box_err` | 358 (134) | 0.8299 | 0.8223 | -0.0075 | [-0.0139, -0.0012] |
| `latin_only` / `cer` | 358 (134) | 0.6639 | 0.6562 | -0.0076 | [-0.0127, -0.0025] |
| `latin_only` / `seed_disag` | 358 (134) | 0.3736 | 0.3421 | -0.0315 | [-0.0507, -0.0143] |
| `border_touching` / `box_err` | 316 (185) | 0.9114 | 0.9104 | -0.0009 | [-0.0041, +0.0019] |
| `border_touching` / `cer` | 316 (185) | 0.7971 | 0.7925 | -0.0045 | [-0.0074, -0.0019] |
| `border_touching` / `seed_disag` | 316 (185) | 0.2905 | 0.2794 | -0.0111 | [-0.0223, -0.0003] |
| `cjk_signage` / `box_err` | 14 (13) | 1.0000 | 1.0000 | +0.0000 | [+0.0000, +0.0000] |
| `cjk_signage` / `cer` | 14 (13) | 0.9233 | 0.9107 | -0.0126 | [-0.0357, +0.0000] |
| `cjk_signage` / `seed_disag` | 14 (13) | 0.3937 | 0.3587 | -0.0349 | [-0.0855, +0.0000] |
| `whole_image` / `psnr_y` | 300 (300) | 19.1364 | 19.3088 | +0.1724 | [+0.1481, +0.1976] |
| `whole_image` / `ssim_y` | 300 (300) | 0.6772 | 0.6855 | +0.0082 | [+0.0072, +0.0093] |
| `whole_image` / `lpips` | 300 (300) | 0.3529 | 0.3599 | +0.0070 | [+0.0047, +0.0097] |
| `whole_image` / `pair_px` | 300 (300) | 8.5629 | 7.1698 | -1.3930 | [-1.5126, -1.2846] |
| `whole_image` / `pair_lpips` | 300 (300) | 0.1503 | 0.1189 | -0.0314 | [-0.0355, -0.0272] |

#### (b) `LoRA3_Proposed_s231` minus `Base_DoSSR`
| Cohort / Metric | Units (Scenes) | Mean A | Mean B | Delta (B - A) | 95% Scene CI |
|---|---:|---:|---:|---:|---:|
| `all` / `box_err` | 754 (237) | 0.8887 | 0.8951 | +0.0064 | [-0.0011, +0.0145] |
| `all` / `cer` | 754 (237) | 0.7606 | 0.7773 | +0.0167 | [+0.0075, +0.0288] |
| `all` / `seed_disag` | 754 (237) | 0.3113 | 0.2968 | -0.0146 | [-0.0279, +0.0001] |
| `hr_solvable` / `box_err` | 258 (100) | 0.6760 | 0.6965 | +0.0205 | [+0.0004, +0.0424] |
| `hr_solvable` / `cer` | 258 (100) | 0.4434 | 0.4850 | +0.0416 | [+0.0183, +0.0655] |
| `hr_solvable` / `seed_disag` | 258 (100) | 0.4480 | 0.4391 | -0.0089 | [-0.0382, +0.0266] |
| `numeric_or_date` / `box_err` | 208 (94) | 0.8875 | 0.9014 | +0.0139 | [-0.0004, +0.0324] |
| `numeric_or_date` / `cer` | 208 (94) | 0.7215 | 0.7341 | +0.0126 | [-0.0024, +0.0331] |
| `numeric_or_date` / `seed_disag` | 208 (94) | 0.2835 | 0.2831 | -0.0004 | [-0.0206, +0.0210] |
| `latin_only` / `box_err` | 358 (134) | 0.8170 | 0.8223 | +0.0053 | [-0.0080, +0.0192] |
| `latin_only` / `cer` | 358 (134) | 0.6278 | 0.6562 | +0.0285 | [+0.0125, +0.0475] |
| `latin_only` / `seed_disag` | 358 (134) | 0.3678 | 0.3421 | -0.0256 | [-0.0487, -0.0013] |
| `border_touching` / `box_err` | 316 (185) | 0.9095 | 0.9104 | +0.0009 | [-0.0040, +0.0064] |
| `border_touching` / `cer` | 316 (185) | 0.7847 | 0.7925 | +0.0079 | [+0.0007, +0.0152] |
| `border_touching` / `seed_disag` | 316 (185) | 0.3001 | 0.2794 | -0.0207 | [-0.0382, -0.0029] |
| `cjk_signage` / `box_err` | 14 (13) | 1.0000 | 1.0000 | +0.0000 | [+0.0000, +0.0000] |
| `cjk_signage` / `cer` | 14 (13) | 0.9066 | 0.9107 | +0.0040 | [+0.0000, +0.0121] |
| `cjk_signage` / `seed_disag` | 14 (13) | 0.3349 | 0.3587 | +0.0238 | [-0.0079, +0.0650] |
| `whole_image` / `psnr_y` | 300 (300) | 19.0786 | 19.3088 | +0.2302 | [+0.1407, +0.3173] |
| `whole_image` / `ssim_y` | 300 (300) | 0.6571 | 0.6855 | +0.0284 | [+0.0244, +0.0321] |
| `whole_image` / `lpips` | 300 (300) | 0.3408 | 0.3599 | +0.0191 | [+0.0100, +0.0290] |
| `whole_image` / `pair_px` | 300 (300) | 8.0575 | 7.1698 | -0.8876 | [-1.0989, -0.6796] |
| `whole_image` / `pair_lpips` | 300 (300) | 0.1319 | 0.1189 | -0.0130 | [-0.0183, -0.0072] |

#### (c) `LoRA3_Proposed_s231` minus `LoRA1`
| Cohort / Metric | Units (Scenes) | Mean A | Mean B | Delta (B - A) | 95% Scene CI |
|---|---:|---:|---:|---:|---:|
| `all` / `box_err` | 754 (237) | 0.9015 | 0.8951 | -0.0064 | [-0.0099, -0.0032] |
| `all` / `cer` | 754 (237) | 0.7845 | 0.7773 | -0.0072 | [-0.0101, -0.0045] |
| `all` / `seed_disag` | 754 (237) | 0.3084 | 0.2968 | -0.0116 | [-0.0211, -0.0025] |
| `hr_solvable` / `box_err` | 258 (100) | 0.7140 | 0.6965 | -0.0174 | [-0.0269, -0.0092] |
| `hr_solvable` / `cer` | 258 (100) | 0.5009 | 0.4850 | -0.0160 | [-0.0242, -0.0087] |
| `hr_solvable` / `seed_disag` | 258 (100) | 0.4689 | 0.4391 | -0.0298 | [-0.0469, -0.0120] |
| `numeric_or_date` / `box_err` | 208 (94) | 0.9067 | 0.9014 | -0.0053 | [-0.0104, -0.0000] |
| `numeric_or_date` / `cer` | 208 (94) | 0.7443 | 0.7341 | -0.0102 | [-0.0169, -0.0037] |
| `numeric_or_date` / `seed_disag` | 208 (94) | 0.2936 | 0.2831 | -0.0105 | [-0.0258, +0.0050] |
| `latin_only` / `box_err` | 358 (134) | 0.8332 | 0.8223 | -0.0109 | [-0.0172, -0.0051] |
| `latin_only` / `cer` | 358 (134) | 0.6662 | 0.6562 | -0.0099 | [-0.0149, -0.0052] |
| `latin_only` / `seed_disag` | 358 (134) | 0.3671 | 0.3421 | -0.0250 | [-0.0375, -0.0112] |
| `border_touching` / `box_err` | 316 (185) | 0.9120 | 0.9104 | -0.0016 | [-0.0051, +0.0016] |
| `border_touching` / `cer` | 316 (185) | 0.7981 | 0.7925 | -0.0056 | [-0.0089, -0.0025] |
| `border_touching` / `seed_disag` | 316 (185) | 0.2884 | 0.2794 | -0.0090 | [-0.0239, +0.0046] |
| `cjk_signage` / `box_err` | 14 (13) | 1.0000 | 1.0000 | +0.0000 | [+0.0000, +0.0000] |
| `cjk_signage` / `cer` | 14 (13) | 0.9302 | 0.9107 | -0.0196 | [-0.0529, +0.0000] |
| `cjk_signage` / `seed_disag` | 14 (13) | 0.3889 | 0.3587 | -0.0302 | [-0.1248, +0.0701] |
| `whole_image` / `psnr_y` | 300 (300) | 19.1517 | 19.3088 | +0.1571 | [+0.1259, +0.1875] |
| `whole_image` / `ssim_y` | 300 (300) | 0.6796 | 0.6855 | +0.0059 | [+0.0049, +0.0070] |
| `whole_image` / `lpips` | 300 (300) | 0.3566 | 0.3599 | +0.0033 | [-0.0008, +0.0070] |
| `whole_image` / `pair_px` | 300 (300) | 8.4104 | 7.1698 | -1.2406 | [-1.3556, -1.1246] |
| `whole_image` / `pair_lpips` | 300 (300) | 0.1462 | 0.1189 | -0.0272 | [-0.0306, -0.0238] |

#### (d) `LoRA3_s777` minus `LoRA3_s231`
| Cohort / Metric | Units (Scenes) | Mean A | Mean B | Delta (B - A) | 95% Scene CI |
|---|---:|---:|---:|---:|---:|
| `all` / `box_err` | 754 (237) | 0.8951 | 0.9126 | +0.0175 | [+0.0114, +0.0243] |
| `all` / `cer` | 754 (237) | 0.7773 | 0.8015 | +0.0242 | [+0.0157, +0.0347] |
| `all` / `seed_disag` | 754 (237) | 0.2968 | 0.3114 | +0.0146 | [+0.0001, +0.0296] |
| `hr_solvable` / `box_err` | 258 (100) | 0.6965 | 0.7450 | +0.0485 | [+0.0343, +0.0631] |
| `hr_solvable` / `cer` | 258 (100) | 0.4850 | 0.5409 | +0.0559 | [+0.0354, +0.0752] |
| `hr_solvable` / `seed_disag` | 258 (100) | 0.4391 | 0.4549 | +0.0158 | [-0.0108, +0.0462] |
| `whole_image` / `psnr_y` | 300 (300) | 19.3088 | 19.4648 | +0.1560 | [+0.0861, +0.2237] |
| `whole_image` / `ssim_y` | 300 (300) | 0.6855 | 0.6829 | -0.0025 | [-0.0047, -0.0006] |
| `whole_image` / `lpips` | 300 (300) | 0.3599 | 0.3835 | +0.0235 | [+0.0181, +0.0295] |
| `whole_image` / `pair_px` | 300 (300) | 7.1698 | 7.3996 | +0.2297 | [+0.1243, +0.3313] |
| `whole_image` / `pair_lpips` | 300 (300) | 0.1189 | 0.1480 | +0.0291 | [+0.0253, +0.0332] |

---

## 3. Cross-Dataset Held-Out `RealSRVal_crop128` (`100` Images, `193` All / `143` HR-Solvable Boxes)

### 3.1 Overall Cross-Dataset Table
| Method | All BoxErr | Solv BoxErr | Solv CER | Solv Disag | LPIPS | `PSNR_Y` | `SSIM_Y` | `pair_px` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `hr_ceiling` | 25.91% | 0.00% | 0.0000 | 0.00% | --- | --- | --- | --- |
| `bicubic_x4` | 76.17% | 68.53% | 0.6611 | 0.00% | 0.4563 | 27.1128 | 0.7560 | 0.000 |
| `base_dossr` | **77.05%** | **69.02%** | **0.6373** | 33.01% | **0.3341** | **24.2489** | **0.6852** | 10.271 |
| `lora1` | 78.65% | 71.19% | 0.6737 | 22.98% | 0.4452 | 22.8546 | 0.6257 | 11.654 |
| `lora2` | 78.91% | 71.54% | 0.6793 | 24.10% | 0.4540 | 22.7127 | 0.6154 | 11.763 |
| `lora3_proposed_s231` | 78.39% | 70.84% | 0.6706 | **17.22%** | 0.4710 | 23.3218 | 0.6410 | **8.752** |
| `lora3_proposed_s777` | 80.05% | 73.15% | 0.7060 | 18.24% | 0.4926 | 22.7753 | 0.6182 | 8.954 |

### 3.2 Solvable-143 Category Breakdown (`RealSRVal_crop128`, `BoxErr / Mean CER`)
| Method | `numeric_or_date` (`n=44`) | `latin_only` (`n=121`) | `border_touching` (`n=41`) | `cjk_signage` (`n=0`) |
| :--- | :---: | :---: | :---: | :---: |
| `hr_ceiling` | 0.00% / 0.0000 | 0.00% / 0.0000 | 0.00% / 0.0000 | --- / --- |
| `bicubic_x4` | 79.55% / 0.7955 | 70.25% / 0.6738 | 46.34% / 0.4339 | --- / --- |
| `base_dossr` | **77.95% / 0.7472** | **71.40% / 0.6635** | **45.37% / 0.4088** | --- / --- |
| `lora1` | 81.14% / 0.7941 | 72.81% / 0.6921 | 49.76% / 0.4559 | --- / --- |
| `lora2` | 81.36% / 0.7994 | 73.14% / 0.6965 | 50.73% / 0.4647 | --- / --- |
| `lora3_proposed_s231` | 81.14% / 0.7875 | 72.40% / 0.6891 | 50.00% / 0.4681 | --- / --- |
| `lora3_proposed_s777` | 83.86% / 0.8195 | 74.13% / 0.7202 | 52.68% / 0.4833 | --- / --- |

### 3.3 Paired Scene-Clustered 95% Bootstrap CIs on `RealSRVal_crop128` (`B - A`, `2,000` Resamples)

#### (a) `LoRA3_Proposed_s231` minus `LoRA2`
| Cohort / Metric | Units (Scenes) | Mean A | Mean B | Delta (B - A) | 95% Scene CI |
|---|---:|---:|---:|---:|---:|
| `all` / `box_err` | 193 (25) | 0.7891 | 0.7839 | -0.0052 | [-0.0155, +0.0010] |
| `all` / `cer` | 193 (25) | 0.7513 | 0.7444 | -0.0069 | [-0.0181, +0.0020] |
| `all` / `seed_disag` | 193 (25) | 0.2202 | 0.1523 | -0.0678 | [-0.1029, -0.0395] |
| `hr_solvable` / `box_err` | 143 (20) | 0.7154 | 0.7084 | -0.0070 | [-0.0207, +0.0013] |
| `hr_solvable` / `cer` | 143 (20) | 0.6793 | 0.6706 | -0.0087 | [-0.0215, +0.0019] |
| `hr_solvable` / `seed_disag` | 143 (20) | 0.2410 | 0.1722 | -0.0688 | [-0.1111, -0.0347] |
| `whole_image` / `psnr_y` | 100 (100) | 22.7127 | 23.3218 | +0.6091 | [+0.5407, +0.6789] |
| `whole_image` / `ssim_y` | 100 (100) | 0.6154 | 0.6410 | +0.0255 | [+0.0223, +0.0289] |
| `whole_image` / `lpips` | 100 (100) | 0.4540 | 0.4710 | +0.0170 | [+0.0097, +0.0252] |
| `whole_image` / `pair_px` | 100 (100) | 11.7629 | 8.7521 | -3.0108 | [-3.5197, -2.5383] |
| `whole_image` / `pair_lpips` | 100 (100) | 0.2847 | 0.2274 | -0.0573 | [-0.0656, -0.0498] |

#### (b) `LoRA3_Proposed_s231` minus `Base_DoSSR`
| Cohort / Metric | Units (Scenes) | Mean A | Mean B | Delta (B - A) | 95% Scene CI |
|---|---:|---:|---:|---:|---:|
| `all` / `box_err` | 193 (25) | 0.7705 | 0.7839 | +0.0135 | [+0.0018, +0.0262] |
| `all` / `cer` | 193 (25) | 0.7153 | 0.7444 | +0.0291 | [+0.0127, +0.0464] |
| `all` / `seed_disag` | 193 (25) | 0.2981 | 0.1523 | -0.1458 | [-0.2374, -0.0588] |
| `hr_solvable` / `box_err` | 143 (20) | 0.6902 | 0.7084 | +0.0182 | [+0.0029, +0.0358] |
| `hr_solvable` / `cer` | 143 (20) | 0.6373 | 0.6706 | +0.0333 | [+0.0161, +0.0505] |
| `hr_solvable` / `seed_disag` | 143 (20) | 0.3301 | 0.1722 | -0.1579 | [-0.2681, -0.0569] |
| `whole_image` / `psnr_y` | 100 (100) | 24.2489 | 23.3218 | -0.9271 | [-1.2710, -0.6231] |
| `whole_image` / `ssim_y` | 100 (100) | 0.6852 | 0.6410 | -0.0442 | [-0.0595, -0.0307] |
| `whole_image` / `lpips` | 100 (100) | 0.3341 | 0.4710 | +0.1369 | [+0.1155, +0.1600] |
| `whole_image` / `pair_px` | 100 (100) | 10.2713 | 8.7521 | -1.5192 | [-2.1943, -0.8496] |
| `whole_image` / `pair_lpips` | 100 (100) | 0.1710 | 0.2274 | +0.0564 | [+0.0413, +0.0711] |

#### (c) `LoRA3_Proposed_s231` minus `LoRA1`
| Cohort / Metric | Units (Scenes) | Mean A | Mean B | Delta (B - A) | 95% Scene CI |
|---|---:|---:|---:|---:|---:|
| `all` / `box_err` | 193 (25) | 0.7865 | 0.7839 | -0.0026 | [-0.0117, +0.0036] |
| `all` / `cer` | 193 (25) | 0.7485 | 0.7444 | -0.0042 | [-0.0160, +0.0059] |
| `all` / `seed_disag` | 193 (25) | 0.2090 | 0.1523 | -0.0566 | [-0.1021, -0.0166] |
| `hr_solvable` / `box_err` | 143 (20) | 0.7119 | 0.7084 | -0.0035 | [-0.0161, +0.0046] |
| `hr_solvable` / `cer` | 143 (20) | 0.6737 | 0.6706 | -0.0031 | [-0.0144, +0.0078] |
| `hr_solvable` / `seed_disag` | 143 (20) | 0.2298 | 0.1722 | -0.0577 | [-0.1142, -0.0105] |
| `whole_image` / `psnr_y` | 100 (100) | 22.8546 | 23.3218 | +0.4672 | [+0.3822, +0.5570] |
| `whole_image` / `ssim_y` | 100 (100) | 0.6257 | 0.6410 | +0.0153 | [+0.0120, +0.0187] |
| `whole_image` / `lpips` | 100 (100) | 0.4452 | 0.4710 | +0.0258 | [+0.0173, +0.0347] |
| `whole_image` / `pair_px` | 100 (100) | 11.6541 | 8.7521 | -2.9020 | [-3.3860, -2.4537] |
| `whole_image` / `pair_lpips` | 100 (100) | 0.2731 | 0.2274 | -0.0457 | [-0.0523, -0.0391] |

#### (d) `LoRA3_s777` minus `LoRA3_s231`
| Cohort / Metric | Units (Scenes) | Mean A | Mean B | Delta (B - A) | 95% Scene CI |
|---|---:|---:|---:|---:|---:|
| `all` / `box_err` | 193 (25) | 0.7839 | 0.8005 | +0.0166 | [+0.0011, +0.0491] |
| `all` / `cer` | 193 (25) | 0.7444 | 0.7742 | +0.0298 | [+0.0033, +0.0732] |
| `all` / `seed_disag` | 193 (25) | 0.1523 | 0.1724 | +0.0200 | [-0.0008, +0.0522] |
| `hr_solvable` / `box_err` | 143 (20) | 0.7084 | 0.7315 | +0.0231 | [+0.0020, +0.0656] |
| `hr_solvable` / `cer` | 143 (20) | 0.6706 | 0.7060 | +0.0353 | [+0.0023, +0.0867] |
| `hr_solvable` / `seed_disag` | 143 (20) | 0.1722 | 0.1824 | +0.0103 | [-0.0121, +0.0437] |
| `whole_image` / `psnr_y` | 100 (100) | 23.3218 | 22.7753 | -0.5465 | [-0.6880, -0.4078] |
| `whole_image` / `ssim_y` | 100 (100) | 0.6410 | 0.6182 | -0.0227 | [-0.0285, -0.0175] |
| `whole_image` / `lpips` | 100 (100) | 0.4710 | 0.4926 | +0.0216 | [+0.0115, +0.0315] |
| `whole_image` / `pair_px` | 100 (100) | 8.7521 | 8.9541 | +0.2020 | [-0.0423, +0.4608] |
| `whole_image` / `pair_lpips` | 100 (100) | 0.2274 | 0.2577 | +0.0303 | [+0.0227, +0.0384] |

---

## 4. Evidence-Scoped Scientific Conclusions

1. **Controlled LoRA Hypothesis Confirmed (`LoRA 3` significantly beats `LoRA 2` & `LoRA 1`):** On held-out `RealCE/val` (`300` pairs), `LoRA 3 Proposed (s231)` achieves statistically significant improvements ($95\%$ scene-clustered CIs strictly below zero) over both matched-weight `LoRA 2` and unweighted `LoRA 1` on **All-754 BoxErr** (`-0.48 pp` CI `[-0.83, -0.11]` vs `LoRA 2`; `-0.64 pp` CI `[-0.99, -0.32]` vs `LoRA 1`), **Solv-258 BoxErr** (`-1.28 pp` `[-2.28, -0.33]` vs `LoRA 2`; `-1.74 pp` `[-2.69, -0.92]` vs `LoRA 1`), **Solv CER** (`-0.0119` / `-0.0160`), **Solv Seed Disagreement** (`-3.69 pp` `[-6.03, -1.51]` vs `LoRA 2`; `-2.98 pp` `[-4.69, -1.20]` vs `LoRA 1`), **`PSNR_Y`** (`+0.1724` / `+0.1571 dB`), **`SSIM_Y`** (`+0.0082` / `+0.0059`), and **`pair_px`** (`-1.393` / `-1.241`), while incurring only $+0.0070$ LPIPS vs `LoRA 2`.
2. **Honest Scope vs. Unmodified `Base DoSSR`:** While `LoRA 3 Proposed (s231)` significantly cuts cross-seed variation compared to `Base DoSSR` (`RealCE/val` `pair_px -0.888` `[-1.099, -0.680]`, `pair_lpips -0.0130`, `latin_only` `seed_disag -2.56 pp`, `border_touching` `seed_disag -2.07 pp`; `RealSRVal` `Solv Disag -15.79 pp` `[-26.81, -5.69]`) and lifts `RealCE/val` `PSNR_Y` (`+0.2302 dB`) and `SSIM_Y` (`+0.0284`), **`Base DoSSR` retains lower held-out BoxErr and LPIPS** (`RealCE/val` Solv BoxErr `67.60%` vs `69.65%`, `+2.05 pp` CI `[+0.04, +4.24]`; `RealCE/val` LPIPS `0.3408` vs `0.3599`; `RealSRVal` Solv BoxErr `69.02%` vs `70.84%`, LPIPS `0.3341` vs `0.4710`).
3. **Why Fine-Tuning Regresses vs. `Base DoSSR`:** Even unweighted HR reconstruction (`LoRA 1`: `71.40%` on `RealCE/val`, `+3.80 pp` vs `Base DoSSR`) and text-weighted reconstruction (`LoRA 2`: `70.93%`, `+3.33 pp`) drift away from pretrained DoSSR's sharp prior on `516` constant-LR patches; adding mask-only consistency recovers roughly **46%** of `LoRA 1`'s gap (`71.40% -> 69.65%` vs `67.60%`) and **38%** of `LoRA 2`'s gap (`70.93% -> 69.65%`).
4. **Domain, Script & Training-Seed Variance:** Internal validation had dense `cjk_signage` (`35/63` solvable boxes, where consistency excelled) whereas `RealCE/val` had `0` HR-solvable CJK boxes (`215/258` Latin). On cross-dataset `RealSRVal_crop128`, all Real-CE-tuned LoRAs trade LPIPS (`0.445`–`0.493` vs `0.3341`) while cutting `seed_disag` nearly in half (`17.22%` vs `33.01%`). Finally, `seed=777` trails `seed=231` by `+4.85 pp` Solv BoxErr (`[+3.43, +6.31]`) on `RealCE/val` and `+2.31 pp` on `RealSRVal`.
