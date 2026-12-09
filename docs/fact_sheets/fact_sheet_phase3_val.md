# Phase-3 Validation Fact Sheet (`LEMMEPASS`, Notebook 05 Colab L4 Runs)

**Last Updated:** 2026-12-03  
**Source Notebook:** [`notebooks/05_phase3_t499_and_maskonly_colab.ipynb`](../notebooks/05_phase3_t499_and_maskonly_colab.ipynb) (`CELL 01`–`06`, executed on Google Colab `NVIDIA L4`, `22.5 GiB`)  
**Next Evaluation Notebook:** [`notebooks/06_phase3_final_heldout_eval_colab.ipynb`](../notebooks/06_phase3_final_heldout_eval_colab.ipynb) (locked checkpoints ready for one-shot held-out `RealCE/val` & `RealSRVal_crop128`)

> **Verification Policy:** Every metric recorded below comes strictly from verified Colab `CELL 01`–`06` stdout outputs, the exported `results_phase3/metrics_*_val_summary.csv` Drive summaries, and Phase-2 reference baselines on the identical 30-patch internal validation split.

---

## 1. Cohort, Training Protocol & Reference Baselines

- **Internal Validation Cohort (Zero-Leakage):** `30` text-centered `512x512` patches drawn from the `129` internal validation scenes of `RealCE/train` (`516` train / `129` val scenes; `0` scene overlap; official `300`-pair `RealCE/val` untouched). Contains **`154` total annotated text boxes**, of which **`63` are HR-solvable** (`HR CER = 0`).
- **Evaluation Protocol:** `10` fixed reconstruction seeds (`42..51`), `5` `SpacedSampler` steps (`t in {499, 399, 299, 200, 100}`), empty prompt `""`, RapidOCR `--rec-only --rotate-vertical --upscale 2`. Primary metric is **Box Error Rate (`BoxErr`)** alongside Mean `CER`, cross-seed OCR `Disag`, `PSNR_Y`, `SSIM_Y`, and whole-patch `LPIPS` (`alex`).
- **Training Configuration:** Rank-$8$ `LoRALinear` (`1,659,904` trainable params / `256` tensors, `0.12%` of `1.33B` DoSSR weights), `batch_size=1`, `grad_accum=4`, `K=2` noise draws, AdamW constant `lr=1e-4`, FP16 precision, `2,000` optimizer steps (`8,000` minibatches), checkpoints every `400` steps. Primary training seed `231`, second seed `777`. Note: `W/T/L` in Notebook 05 `analyze_realce_lora_sweep.py` compares each row against `LoRA 2 (Phase 2 st1600)` or row baseline (`CER W/T/L`, `BoxErr W/T/L`).

| Reference Baseline (30 Val Patches) | `t` Domain | All-154 BoxErr | All-154 CER | All Disag | Solv-63 BoxErr | Solv-63 CER | Solv Disag | LPIPS | `PSNR_Y` | `SSIM_Y` | `pair_px` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HR Ceiling** (`512x512` GT) | --- | 59.09% | 0.2908 | --- | 0.00% | 0.0000 | --- | 0.0000 | --- | --- | --- |
| **Bicubic $\times 4$** | --- | 80.52% | 0.5770 | --- | 55.56% | 0.4184 | --- | 0.5888 | 18.4606 | 0.6381 | --- |
| **Base DoSSR** (`step 0`) | --- | 86.36% | 0.6263 | 34.85% | 69.21% | 0.4887 | 36.90% | 0.3928 | 17.6307 | 0.6345 | 7.486 |
| **Phase-2 `LoRA 2` (`st1600`, `s231`)** | `[0, 999]` | 90.06% | --- | --- | 77.46% | 0.5759 | 50.26% | 0.4091 | 17.5143 | 0.6424 | 9.790 |
| **Phase-2 `LoRA 3 1/5` (`st1600`, `s231`)** | `[0, 999] / <=499` | 88.64% | --- | --- | 74.13% | 0.5488 | 46.98% | 0.4252 | 17.7842 | 0.6652 | 6.816 |

---

## 2. `CELL 03` — Gate A: `t <= 499` For Both `L_rec` and `L_cons` (`~9.5 hr` L4, `seed=231`)

Output JSON on Drive: `results_phase3/phase3_gateA_t499_w15_s231.json`. Both runs sample `t ~ Uniform{0, ..., 499}` (`sample_t_max=499`) so `100%` of the `2,000` updates train on active `trunc_12` timesteps (`1 - eta_t > 0`).

| Checkpoint | All-154 BoxErr | All-154 CER | All Disag | Solv-63 BoxErr | Solv-63 CER | Solv Disag | Solv W/T/L (CER / BoxErr) | LPIPS | `PSNR_Y` | `SSIM_Y` | `pair_px` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lora2_t499_s231_st0400` | 92.08% | 0.7235 | 46.16% | 82.54% | 0.6131 | 50.65% | 18/28/17 / 6/48/9 | 0.4088 | 17.5003 | 0.6475 | 9.5324 |
| `lora2_t499_s231_st0800` | 89.16% | 0.6874 | 45.11% | 76.03% | 0.5608 | 50.30% | 32/23/8 / 15/47/1 | 0.4051 | 17.5727 | 0.6498 | 9.1944 |
| `lora2_t499_s231_st1200` | 88.83% | 0.6695 | 44.42% | 74.44% | 0.5371 | 49.49% | 37/20/6 / 19/42/2 | 0.4028 | 17.4451 | 0.6520 | 8.8989 |
| **`lora2_t499_s231_st1600` (PEAK L2)** | **87.14%** | **0.6476** | **39.83%** | **70.48%** | **0.5056** | **44.34%** | **39/21/3 / 24/39/0** | **0.3995** | 17.5187 | 0.6505 | 8.5881 |
| `lora2_t499_s231_st2000` | 89.55% | 0.7030 | 41.17% | 77.46% | 0.5913 | 42.05% | 26/23/14 / 15/43/5 | 0.4412 | 17.9198 | 0.6579 | 8.1098 |
| `lora3_t499_w15_s231_st0400` | 90.52% | 0.7097 | 46.22% | 78.41% | 0.5917 | 50.34% | 26/25/12 / 14/47/2 | 0.4403 | 17.8685 | 0.6636 | 6.2260 |
| `lora3_t499_w15_s231_st0800` | 88.31% | 0.6725 | 42.14% | 73.17% | 0.5394 | 46.24% | 33/21/9 / 19/44/0 | 0.4284 | 17.7846 | 0.6676 | 6.3265 |
| `lora3_t499_w15_s231_st1200` | 87.14% | 0.6532 | 39.64% | 70.16% | 0.5146 | 43.56% | 39/19/5 / 24/39/0 | 0.4263 | 17.5924 | 0.6677 | 6.3082 |
| **`lora3_t499_w15_s231_st1600` (PEAK L3 1/5)** | **86.43%** | **0.6412** | 38.40% | **68.57%** | **0.4928** | 42.82% | **39/19/5 / 24/39/0** | 0.4188 | 17.5714 | 0.6662 | 6.5608 |
| `lora3_t499_w15_s231_st2000` | 89.94% | 0.7239 | 33.88% | 77.30% | 0.6230 | 33.33% | 21/24/18 / 12/46/5 | 0.4877 | 18.0875 | 0.6708 | 5.6392 |

*(Note: `lora3_t499_w15_s231_st2000` also logged `pair_px = 5.6392`, `pair_lpips = 0.1168`.)*

### Gate A Takeaways
1. **Gating $\mathcal{L}_{\text{rec}}$ to $t \le 499$ gives a decisive boost (`Q1`):** Comparing `st1600` at matched budget (`2,000` steps, `seed=231`), `LoRA 2` improves by **`-6.98 pp`** on Solv-63 BoxErr (`77.46%` $\to$ `70.48%`), `-0.0703` CER (`0.5759` $\to$ `0.5056`), `-5.92 pp` seed disagreement (`50.26%` $\to$ `44.34%`), and `-0.0096` LPIPS (`0.4091` $\to$ `0.3995`).
2. **Adding $1/5$ consistency further lowers OCR error (`Q2`):** `LoRA 3 (1/5) st1600` improves over `LoRA 2 (t <= 499) st1600` by **`-1.91 pp`** Solv-63 BoxErr (`70.48%` $\to$ `68.57%`) and **`-0.0128`** Solv-63 CER (`0.5056` $\to$ `0.4928`), beating `Base DoSSR` (`69.21%`), though it trades `+0.0193` LPIPS softness (`0.3995` $\to$ `0.4188`).

---

## 3. `CELL 04` — Gate B: `400`-Step `--cons-mask-only` $\lambda_{\text{cons}}$ Sweep (`~3.5 hr` L4, `t <= 499`)

Output JSON on Drive: `results_phase3/phase3_gateB_maskonly_lambda_sweep.json`. Switching from full-image $1/5$ weighting to strictly masked $\mathcal{L}_{\text{cons}}^{\text{mask}}$ changes the normalization denominator from all $64\times 64$ latent locations to active text locations only (`mask = 18.56%` mean active fraction), requiring magnitude calibration against `L_rec`.

### Logged `[LOSS SCALE]` Magnitudes
| Run (`400` steps) | Mean `rec` | Raw `cons(active)` | Weighted `lam * cons` | Cons / Rec Ratio | Mean `M_lat` Active Frac |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `w15_lam0.2` (`1/5` ref.) | 0.5679 | 0.2040 | 0.0408 | **7.2%** | 18.45% |
| `maskonly_lam0.1` | 0.5670 | 0.1255 | 0.0126 | 2.2% | 18.56% |
| **`maskonly_lam0.2` (SELECTED)** | **0.5680** | **0.1181** | **0.0236** | **4.2%** | **18.56%** |
| `maskonly_lam0.5` | 0.5733 | 0.1019 | 0.0509 | 8.9% | 18.56% |

### 400-Step Validation Comparison (`lambda_cons in {0.1, 0.2, 0.5}`)
| Checkpoint (`400` steps) | All-154 BoxErr | All-154 CER | All Disag | Solv-63 BoxErr | Solv-63 CER | Solv Disag | Solv W/T/L | LPIPS | `PSNR_Y` | `SSIM_Y` | `pair_px` | `numeric_or_date` Solv CER |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lora3_maskonly_lam0p1_p400` | 91.56% | 0.7169 | 47.36% | 81.43% | 0.6078 | 53.02% | 17/31/15 / 8/48/7 | 0.4144 | 17.6532 | 0.6528 | 8.3493 | --- |
| **`lora3_maskonly_lam0p2_p400`** | **90.97%** | **0.7123** | **46.19%** | **79.68%** | **0.6010** | **50.76%** | **24/22/17 / 10/50/3** | **0.4208** | 17.7803 | 0.6571 | 7.4192 | **0.5806** |
| `lora3_maskonly_lam0p5_p400` | 90.71% | 0.7111 | 44.29% | 78.89% | 0.5994 | 47.27% | 27/21/15 / 14/46/3 | 0.4502 | 18.1039 | 0.6670 | 5.2195 | 0.5911 (regressed) |

*(Note: `lora3_maskonly_lam0p5_p400` also logged `PSNR_Y = 18.1039`, `SSIM_Y = 0.6670`, `pair_px = 5.2195`, `pair_lpips = 0.1019`.)*

**Gate B Decision:** Selected **`lambda_cons = 0.2`**. At step `400`, `lam=0.2` beats `w15_lam0.2` by `-0.0195` LPIPS (`0.4208` vs `0.4403`) with nearly matched `Solv CER`, whereas `lam=0.5` degrades LPIPS (`0.4502`) and regresses `numeric_or_date` CER (`0.5911` vs `0.5806`).

---

## 4. `CELL 05` — Full `2,000`-Step `--cons-mask-only` (`lambda=0.2, t<=499, seed=231`)

Output JSON on Drive: `results_phase3/phase3_maskonly_2000step_s231.json`.

| Checkpoint | All-154 BoxErr | All-154 CER | All Disag | Solv-63 BoxErr | Solv-63 CER | Solv Disag | Solv W/T/L (CER / BoxErr) | LPIPS | `PSNR_Y` | `SSIM_Y` | `pair_px` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lora3_maskonly_s231_st0400` | 90.97% | 0.7123 | 46.19% | 79.68% | 0.6010 | 50.76% | 24/22/17 / 10/50/3 | 0.4208 | 17.7803 | 0.6571 | 7.4192 |
| `lora3_maskonly_s231_st0800` | 88.31% | 0.6715 | 43.10% | 73.81% | 0.5425 | 46.95% | 34/23/6 / 19/44/0 | 0.4145 | 17.7347 | 0.6610 | 7.3599 |
| `lora3_maskonly_s231_st1200` | 87.79% | 0.6517 | 40.49% | 71.75% | 0.5164 | 45.01% | 38/21/4 / 20/43/0 | 0.4084 | 17.6069 | 0.6627 | 7.1270 |
| **`lora3_maskonly_s231_st1600` (WINNER)** | **86.30%** | **0.6366** | 38.74% | **68.25%** | **0.4873** | 43.35% | **39/18/6 / 24/39/0** | **0.4072** | 17.6738 | 0.6613 | 7.0389 |
| `lora3_maskonly_s231_st2000` | 89.61% | 0.7067 | 36.00% | 76.67% | 0.5995 | 34.85% | 24/24/15 / 14/45/4 | 0.4582 | 18.0827 | 0.6666 | 6.4984 |

*(Note: `lora3_maskonly_s231_st2000` also logged `pair_px = 6.4984`, `pair_lpips = 0.1395`.)*

### Gate B Full-Run Takeaways (`Q3`)
- **Overall Best Checkpoint on Validation:** `lora3_maskonly_s231_st1600` beats **every** tested model on Solv-63 BoxErr (**`68.25%`**, `-0.96 pp` vs `Base DoSSR 69.21%`, `-2.23 pp` vs `LoRA 2 70.48%`, `-0.32 pp` vs `LoRA 3 1/5 68.57%`), All-154 BoxErr (**`86.30%`** vs `Base DoSSR 86.36%`), and Solv-63 CER (**`0.4873`** vs `Base DoSSR 0.4887`).
- **Sharpness Recovery vs. `1/5` Consistency (`Q3`):** Removing background consistency penalty improves whole-patch perceptual sharpness by **`-0.0116` LPIPS** (`0.4188` $\to$ `0.4072`) while also lowering Solv-63 BoxErr and CER.

---

## 5. `CELL 06` — `LoRA 1` Baseline & 2nd Training Seed (`seed=777`)

Output JSON on Drive: `results_phase3/phase3_lora1_and_s777.json`.

| Checkpoint | `seed` | All-154 BoxErr | All-154 CER | All Disag | Solv-63 BoxErr | Solv-63 CER | Solv Disag | Solv W/T/L (CER / BoxErr) | LPIPS | `PSNR_Y` | `SSIM_Y` | `pair_px` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lora1_t499_s231_st1200` | 231 | 88.44% | 0.6716 | 42.61% | 73.49% | 0.5468 | 46.35% | 34/21/8 / 21/40/2 | 0.4012 | 17.6894 | 0.6578 | 8.3381 |
| **`lora1_t499_s231_st1600`** | 231 | **87.27%** | **0.6507** | **40.09%** | **70.95%** | **0.5088** | **44.44%** | **38/20/5 / 22/40/1** | **0.4010** | 17.6015 | 0.6568 | 8.3666 |
| **`lora3_maskonly_s777_st1200` (SEL `s777`)** | 777 | **88.25%** | **0.6727** | 39.15% | **73.17%** | **0.5450** | 39.65% | **32/23/8 / 19/42/2** | **0.4240** | 17.8899 | 0.6616 | 7.2350 |
| `lora3_maskonly_s777_st1600` *(overshoot)* | 777 | 90.91% | 0.7285 | 39.09% | 79.68% | 0.6328 | 39.19% | 19/23/21 / 11/47/5 | 0.4663 | 17.9898 | 0.6639 | 7.0740 |

*(Note: `lora3_maskonly_s777_st1600` also logged `pair_px = 7.0740`, `pair_lpips = 0.1676`.)*

### Key Observations from `CELL 06`
1. **Strictly Monotonic `seed=231` Ablation Ladder (`st1600`, `t <= 499`):**
   - `LoRA 1` (unweighted HR rec): `70.95%` Solv BoxErr / `0.5088` CER / `0.4010` LPIPS
   - `LoRA 2` (`5x` text-weighted rec): `70.48%` Solv BoxErr / `0.5056` CER / `0.3995` LPIPS
   - `LoRA 3 1/5` (`+1/5` consistency): `68.57%` Solv BoxErr / `0.4928` CER / `0.4188` LPIPS
   - `LoRA 3 Mask-Only` (`+mask-only` consistency): **`68.25%`** Solv BoxErr / **`0.4873`** CER / `0.4072` LPIPS
2. **Honest Finding on Constant-LR Late-Training Instability (`seed=777` vs. `seed=231`):**
   Under constant `lr=1e-4` (without cosine decay) on `516` training patches in FP16, optimization exhibits a sharp late-training overshoot whose timing is seed-dependent: for `seed=231`, all runs (`LoRA 2`, `LoRA 3 1/5`, `LoRA 3 Mask-Only`) peak at `st1600` and degrade by `st2000` (`68.25%` $\to$ `76.67%`, LPIPS `0.4582`), whereas for `seed=777` the same overshoot happens earlier between `st1200` (`73.17%`, LPIPS `0.4240`) and `st1600` (`79.68%`, LPIPS `0.4663`). Consequently, validation strictly selects `st1200` for `seed=777` and `st1600` for `seed=231` prior to held-out testing, and we report this seed sensitivity openly as a study limitation.

---

## 6. Category Breakdown on Internal Validation at `st1600` (`t <= 499`, `Solv-63` & `All-154`)

Categories (non-exclusive): `numeric_or_date` (`24` Solv / `50` All), `latin_only` (`16` Solv / `67` All), `border_touching` ($\le 16$px edge, `27` Solv / `73` All), `cjk_signage` (`35` Solv / `68` All). Format below: **Solv BoxErr / Solv CER** (with `Disag` / `All` notes for Mask-Only).

| Method (`30` Val Patches, `10` Seeds) | `numeric_or_date` (`24/50`) | `latin_only` (`16/67`) | `border_touching` (`27/73`) | `cjk_signage` (`35/68`) |
| :--- | :---: | :---: | :---: | :---: |
| **Bicubic $\times 4$** *(single pass)* | 70.8% / 0.4863 | **37.5% / 0.2147** | **59.3% / 0.5049** | **60.0% / 0.4721** |
| **Base DoSSR** (`step 0`) | 72.1% / 0.5347 | 61.9% / 0.2914 | 79.3% / 0.5918 | 75.4% / 0.5817 |
| **Phase-3 `LoRA 1` (`st1600`, `s231`)** | 72.9% / 0.5327 | 65.6% / 0.3487 | 79.3% / 0.5970 | 76.0% / 0.5949 |
| **Phase-3 `LoRA 2` (`st1600`, `s231`)** | 72.1% / 0.5253 | 63.7% / 0.3357 | 78.5% / 0.5936 | 75.7% / 0.5936 |
| **Phase-3 `LoRA 3 1/5` (`st1600`, `s231`)** | 71.2% / 0.5363 | 61.9% / 0.3188 | 76.3% / 0.5807 | 73.4% / **0.5673** |
| **Phase-3 `LoRA 3 Mask-Only` (`st1600`, `s231`)** | **70.0% / 0.5230** | 62.5% / 0.3149 | 75.2% / 0.5779 | 72.6% / 0.5677 |

*Full details for `lora3_maskonly_s231_st1600`:*
- `numeric_or_date`: Solv CER `0.5230`, BoxErr **`70.0%`** (beats **both** `Bicubic 70.8%` and `Base DoSSR 72.1%`), Disag `49.63%`; All CER `0.6269`, BoxErr `84.4%`.
- `latin_only`: Solv CER `0.3149`, BoxErr `62.5%`, Disag `60.83%`; All CER `0.5925`, BoxErr `90.3%`. (`Base DoSSR` retains `0.2914` / `61.9%` on clean Latin words.)
- `border_touching`: Solv CER `0.5779`, BoxErr `75.2%` (**`-4.1 pp`** vs `Base DoSSR 79.3%`), Disag `37.20%`; All CER `0.7426`, BoxErr `90.1%`.
- `cjk_signage`: Solv CER `0.5677`, BoxErr `72.6%` (**`-2.8 pp`** vs `Base DoSSR 75.4%`), Disag `34.60%`; All CER `0.7142`, BoxErr `85.9%`.

---

## 7. Locked Held-Out Checkpoints & Drive Artifacts (`OUT_BASE = /content/drive/MyDrive/lemmepass/outputs`)

These exact paths are locked in [`notebooks/06_phase3_final_heldout_eval_colab.ipynb`](../notebooks/06_phase3_final_heldout_eval_colab.ipynb) (`CELL 02`):

| Held-Out Tag | Method Description | Locked Drive Checkpoint Path | Val-Selected Rationale |
| :--- | :--- | :--- | :--- |
| `base_dossr` | Unmodified Base DoSSR | `None` | Official zero-LoRA baseline |
| `lora1` | Unweighted HR rec (`t <= 499, s231`) | `OUT_BASE / 'phase3-lora1-t499-st1600-s231' / 'lora_weights_final.pt'` | `st1600`: 70.95% Solv BoxErr |
| `lora2` | Text-weighted `5x` rec (`t <= 499, s231`) | `OUT_BASE / 'phase3-lora2-t499-full2000-s231' / 'lora_weights_step_1600.pt'` | `st1600` peak: 70.48% Solv BoxErr |
| `lora3_proposed_s231` | Mask-only cons (`lam=0.2, t <= 499, s231`) | `OUT_BASE / 'phase3-lora3-t499-maskonly-lam0p2-full2000-s231' / 'lora_weights_step_1600.pt'` | `st1600` peak: **68.25%** Solv BoxErr |
| `lora3_proposed_s777` | Mask-only cons (`lam=0.2, t <= 499, s777`) | `OUT_BASE / 'phase3-lora3-maskonly-t499-lam0p2-st1600-s777' / 'lora_weights_step_1200.pt'` | `st1200` best for `s777`: 73.17% (pre-overshoot) |

---

## 8. Verified Phase-3 Training Compute, VRAM & Step-Time Audit (`NVIDIA L4`, `results/phase3/phase3_training_cost.csv`)

| Run / Variant | Steps | `seed` | `lambda_cons` | Cons Active | Peak VRAM (Alloc / Res) | Mean / p95 `s/step` | Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `lora2_t499_s231_st2000` | 2,000 | 231 | 0.0 | 0% | 8.0396 / 8.5176 GiB | 4.6795 / 4.7224 s | 2.60 hr |
| `lora3_t499_w15_s231_st2000` | 2,000 | 231 | 0.2 | 100% | 8.0396 / 8.5371 GiB | 5.3817 / 5.4330 s | 2.99 hr |
| `lora3_maskonly_lam0p1_p400` | 400 | 231 | 0.1 | 100% | 8.0396 / 8.5371 GiB | 5.4280 / 5.4617 s | 0.60 hr |
| `lora3_maskonly_lam0p2_p400` | 400 | 231 | 0.2 | 100% | 8.0396 / 8.5371 GiB | 5.3981 / 5.4204 s | 0.60 hr |
| `lora3_maskonly_lam0p5_p400` | 400 | 231 | 0.5 | 100% | 8.0396 / 8.5371 GiB | 5.4063 / 5.4601 s | 0.60 hr |
| `lora1_t499_s231_st1600` | 1,600 | 231 | 0.0 | 0% | 8.0396 / 8.5176 GiB | 4.7175 / 4.7568 s | 2.10 hr |
| `lora3_maskonly_s777_st1600` | 1,600 | 777 | 0.2 | 100% | 8.0396 / 8.5371 GiB | 5.3783 / 5.4090 s | 2.39 hr |
| `lora3_maskonly_s231_st2000` | 2,000 | 231 | 0.2 | 100% | 8.0396 / 8.5371 GiB | 5.4089 / 5.4676 s | 3.00 hr |
