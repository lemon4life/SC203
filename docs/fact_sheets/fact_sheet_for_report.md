# Verified Fact Sheet for Group Assignments A4, A5 & Phase 2

**Project:** SC203 Scientific Methods (Class 25A02) — Team 1 (`LEMMEPASS`)  
**Repository & Branch:** `https://github.com/lemon4life/SC203` (`feat/baseline-runner`)  
**Rule for Report Writers (Member 4 — Minh Nhật):**  
- Every number cited in `A4` (*SOTA's Limitations*, submitted), `A5` (*Baseline*, submitted **Tue 17/11/2026**), and the Phase 2 Mentor Report (`docs/lora_phase2_mentor_report.md` / `docs/project_update.tex`) **must** come from a `VERIFIED` row below (or be explicitly marked `PENDING` / `ESTIMATE` until the log/CSV arrives).  
- Do **not** invent numbers, and do **not** mix `2048x2048` accidental `test_HR` stress-test numbers with true `128x128 -> 512x512` `test_LR` baseline numbers.

---

## 1. Team Roster & Roles (`VERIFIED`)

| Member | Full Name | Student ID | Role & Verified Deliverables | Status |
| :--- | :--- | :---: | :--- | :---: |
| **Member 1** | Hoàng Nguyên Anh | `25125002` | GPU & Pipeline Lead (`notebooks/01_dossr_baseline.ipynb` `CELL 01`–`18`, `2,000` 10-seed `512x512` PNGs on Drive), CSV merge, final PDF assembly | `VERIFIED` |
| **Member 2** | Huỳnh Trần Gia Hân | `25125042` | Canon text-box labeling (`images 1–50`, `data/text_boxes_realsr_canon.csv` / `_m2.csv`: `10` readable images, `50` boxes) & 10-seed Canon `text_eval.py` (`results/text_eval_10seed_canon/`) | `VERIFIED` |
| **Member 3** | Hồ Quang Minh | `25125060` | Nikon text-box labeling (`images 51–100`, `data/text_boxes_realsr_nikon.csv` / `_m3.csv`: `15` readable images, `143` boxes), `--rec-only --rotate-vertical` OCR fix (`ca127fe`), HR OCR ceiling check, & 10-seed Nikon `text_eval.py` (`results/text_eval_nikon_*.csv`) | `VERIFIED` |
| **Member 4** | Nguyễn Phan Minh Nhật | `25125033` | LaTeX report (`docs/main.tex` / `docs/A4_sota_limitations.tex`), whole-image metrics (`scripts/compute_metrics.py`, `results/metrics_10seed_*.csv`), 1-page related-methods comparison (`docs/related_methods_ccsr_pnfs_tadisr.md`) | `VERIFIED` |

---

## 2. Dataset & Ground-Truth Text-Box Inventory (`VERIFIED`)

| Fact / Metric | Value | Source (`CSV` / `CELL` / `Doc`) | Status |
| :--- | :--- | :--- | :---: |
| **Evaluation Dataset** | `StableSR_testsets/RealSRVal_crop128` | `CELL 04` (`docs/after_01_dossr_baseline_discovery.md`) | `VERIFIED` |
| **Low-Resolution Input (`test_LR`)** | `100` PNGs (`Canon_001`–`050`, `Nikon_001`–`050`), all `128x128` RGB | `CELL 04` (`251d4a5`) | `VERIFIED` |
| **High-Resolution Ground Truth (`test_HR`)** | `100` PNGs (`Canon_001`–`050`, `Nikon_001`–`050`), all `512x512` RGB ($\times 4$ scale) | `CELL 04` (`251d4a5`) | `VERIFIED` |
| **Total Images with `readable=yes` Text** | **`25 / 100` images** (`10 / 50` Canon + `15 / 50` Nikon) | `data/text_boxes_realsr.csv` (`scripts/merge_text_boxes.py`) | `VERIFIED` |
| **Total `readable=yes` Ground-Truth Word Boxes** | **`193` boxes** (`50` Canon boxes + `143` Nikon boxes; `276` total CSV rows including `83` `readable=no` rows) | `data/text_boxes_realsr.csv` (`23bc03b`) | `VERIFIED` |
| **`Canon_001_LR4.png` (`eduroam`) Word Box** | `x=320, y=38, w=192, h=46`, `transcript=eduroam`, `readable=yes` (tight word crop used by OCR scoring) | `data/text_boxes_realsr_canon.csv` (`daddf0e`) | `VERIFIED` |
| **`Canon_001_LR4.png` (`eduroam`) Full Sign Crop (Figures)** | `x=310, y=5, w=202, h=85` (full sign crop including the 3 Wi-Fi arcs above `eduroam`; used identically by both `plot_eduroam_figure.py` and `plot_eduroam_10seeds.py`) | `CELL 18` (`01dc1e2`), `scripts/plot_eduroam_figure.py`, `scripts/plot_eduroam_10seeds.py` | `VERIFIED` |
| **Eduroam `seed 42` Source PNG Discrepancy Root Cause** | Both `plot_eduroam_figure.py` and `plot_eduroam_10seeds.py` use the **exact same `(310, 5, 202, 85)` crop**, but read **different source PNGs**:<br>1. `CELL 18` (`plot_eduroam_figure.py`) read `outputs/prompt-check-1img-lr128-{default,empty}-sdpa-off-fp16/seed_42/Canon_001_LR4_0.png` (where `smoke_input_prompt_check_1img` held **1 image**, so `Canon_001` received the **1st RNG draw** after `pl.seed_everything(42)`).<br>2. `plot_eduroam_10seeds.py` & `results/text_eval_per_box_seed.csv` read `outputs/seed-study-realsr-100img-10seed-default-prompt-sdpa-off-fp16/seed_42/Canon_001_LR4_0.png` (where `test_LR` held **100 images** walked via unsorted `os.walk()` in `external/DOSSR/utils/file.py:28` after a single `pl.seed_everything(42)` in `external/DOSSR/scripts/inference.py:149`, giving `Canon_001` a later RNG draw).<br>3. `data/text_boxes_realsr.csv` crops `(320, 38, 192, 46)` for OCR, whereas both visualization scripts crop `(310, 5, 202, 85)` to show the whole sign. | Code trace: `external/DOSSR/scripts/inference.py:149-159`, `utils/file.py:28`, `notebooks/01_dossr_baseline.ipynb` `CELL 16–18`, Nov 14, 2026 | `VERIFIED` |

---

## 3. DoSSR Inference Configuration & Hardware Profiling (`VERIFIED`)

| Fact / Metric | Value | Source (`Log` / `CELL` / `Config`) | Status |
| :--- | :--- | :--- | :---: |
| **Paper-Default Sampler Settings** | `steps: 5`, `solver_order: 3`, `t1_fraction: 0.5` ($t_1 = T/2$), `sr_scale: 4`, `color_fix_type: wavelet`, `preprocessor: RealESRNet`, `precision: fp16` | `configs/baseline_realsr_lr128.yaml`, `src/run_dossr.py` | `VERIFIED` |
| **Colab Hardware & Software Stack** | `NVIDIA L4` (`22.5 GiB` VRAM, used for the 10-seed studies; earlier `CELL 03` discovery run used `A100-SXM4-80GB`), Python `3.13.16`, PyTorch `2.11.0+cu130` (`xformers` absent) | `CELL 03`, `CELL 17` (`notebooks/01_dossr_baseline.ipynb`) | `VERIFIED` |
| **True `128x128 -> 512x512` (`test_LR`) VRAM & Latency (`SDPA ON`)** | `peak_allocated = 7.32 GiB`, `peak_reserved = 8.29 GiB`, `sampler = 1.24 s`, `image = 1.75 s` | `CELL 08` & `CELL 09` (`251d4a5`) | `VERIFIED` |
| **True `128x128 -> 512x512` (`test_LR`) VRAM & Latency (`SDPA OFF`, vanilla upstream math)** | `peak_allocated = 7.32 GiB`, `peak_reserved = 8.28 GiB`, `sampler = 1.42 s`, `image = 1.92 s` | `CELL 09` (`251d4a5`) | `VERIFIED` |
| **Pixel Difference (`SDPA ON` vs `SDPA OFF` at `512x512`, `0..255`)** | `max_abs_diff = 2.0000`, `mean_abs_diff = 0.0334` | `CELL 09` (`251d4a5`) | `VERIFIED` |
| **Why `10`-Seed Studies Use `--disable-sdpa` (`SDPA OFF`)** | At `512x512` output, sequence length is $N = 64 \times 64 = 4{,}096$, so vanilla upstream `CrossAttention` + `VAE AttnBlock` runs in `7.32 GiB` (`8.28 GiB` reserved) without any attention patch. All 10-seed studies use `disable_sdpa: true` (`sdpa_enabled: false`) so results reflect 100% unmodified upstream DoSSR math. | `configs/seed_study_realsr_100img_10seed_*_sdpa_off.yaml`, `CELL 09`, `CELL 16–17b` | `VERIFIED` |
| **Accidental `512x512 -> 2048x2048` (`test_HR`) Stress Test (Historical Diagnostic Only)** | Unpatched `fp16`: `80.00 GiB` OOM in `CrossAttention` (`ldm/modules/attention.py:178`). With `CrossAttention` SDPA only: `36.04 GiB` (`fp16`, `7.68 s/img`) and `49.29 GiB` (`fp32`, `21.05 s/img`). With `CrossAttention` + `VAE AttnBlock` SDPA (`5e6a777`): `peak_allocated = 20.51 GiB` (`-15.53 GiB` / `-43%`), `peak_reserved = 34.71 GiB`, `8.33 s/img`. *(Quarantined via `README_DO_NOT_USE_AS_BASELINE.txt`; never mix with `512x512` baseline metrics.)* | `CELL 04` & `CELL 09` (`docs/after_01_dossr_baseline_discovery.md`) | `VERIFIED` |

---

## 4. Determinism, Prompt Wrapper & 10-Seed Study Verification (`VERIFIED`)

| Experiment / Check | Verified Numbers | Source (`CELL` / `Log`) | Status |
| :--- | :--- | :--- | :---: |
| **Same-Seed Determinism (`seed 42` vs `seed 42-repeat`, 3 `test_LR` images)** | `max_abs_diff = 0.0000`, `mean_abs_diff = 0.0000` across `Canon_001_LR4`, `Canon_002_LR4`, `Canon_003_LR4` (bit-exact reproducible when seed is fixed) | `CELL 11` (`251d4a5`) | `VERIFIED` |
| **3-Image Cross-Seed Pixel Spread (`seed 42` vs `seed 43`, `0..255`)** | `Canon_001`: `mean = 5.1717, max = 185.0`; `Canon_002`: `mean = 11.9893, max = 223.0`; `Canon_003`: `mean = 9.3100, max = 255.0`; **3-image aggregate:** `mean = 8.8237, max = 255.0` | `CELL 11` (`251d4a5`) | `VERIFIED` |
| **Prompt Wrapper Equivalence (`default` vs `unwrapped`, `Canon_001_LR4`, `seed 42`, `SDPA OFF`, `fp16`)** | `max_abs_diff = 0.0000`, `mean_abs_diff = 0.0000` (proves `src/dossr_inference_compat.py` prompt wrapper is bit-exact with unmodified upstream DoSSR when `prompt_mode="default"` passes `"clean, high-resolution, 8k"`) | `CELL 16` (`Nov 7, 2026`) | `VERIFIED` |
| **1-Image Prompt Comparison (`empty` `""` vs `default` `"clean, high-resolution, 8k"`, `Canon_001_LR4`, `seed 42`)** | Whole-image pixel diff (`0..255`): `max_abs_diff = 50.0000`, `mean_abs_diff = 0.3704` | `CELL 16` (`Nov 7, 2026`) | `VERIFIED` |
| **Full 10-Seed Study Output Verification (`CELL 17` & `CELL 17b`)** | `10` seeds (`42, 43, 44, 45, 46, 47, 48, 49, 50, 51`) $\times$ `100` `test_LR` images = **`1,000` `512x512` PNGs** for `default` prompt + **`1,000` `512x512` PNGs** for `empty` prompt = **`2,000` `512x512` PNGs total**, all verified with `precision="fp16"`, `sdpa_enabled=False`, `disable_sdpa=True` | `CELL 17` & `CELL 17b` (`01dc1e2`, `git_commit=131e6368`) | `VERIFIED` |

---

## 5. Primary A4 Evidence: 10-Seed Text Restoration & Seed-Instability Evaluation (`VERIFIED`)

### A. OCR Calibration on Sharp Ground-Truth `test_HR` Crops (Member 3 — Commit `ca127fe`)
- **Finding:** Default `rapidocr` runs a 2-stage pipeline (`text_det` $\rightarrow$ `text_rec`). On tightly cropped single-word boxes, `text_det` frequently fails to detect a text polygon and returns `""` (`18 / 143 = 12.6%` exact on Nikon in Colab; `8 / 50 = 16.0%` on Canon).
- **Fix (`--rec-only --rotate-vertical` in `scripts/ocr_check_hr.py` & `scripts/text_eval.py`):** Bypassing `text_det` (`--rec-only`, feeding the ground-truth box directly to `text_rec`) and trying $\pm 90^\circ$ rotations on vertical boxes (`h > 1.5 * w`, `--rotate-vertical`) raised `test_HR` exact-match accuracy on Nikon (`143` boxes) from `12.6%` to **`70.6%` (`101/143`, `rapidocr 1.2.3`)** and **`75.5%` (`108/143`, `rapidocr 1.4.4` on Colab)**, outperforming `easyocr` (`76/143 = 53.1%` on Nikon; `35/50 = 70.0%` on Canon at `2x` upscale).

### B. 10-Seed Quantitative Text Evaluation Table (`25` Readable Images, `193` Boxes, `1,930` Box-Seed Crops, `VERIFIED` as arithmetic on the CSVs)

> **Known caveats (added 11/11, `PENDING` until the unified re-run):**
> 1. The CSVs do not record which OCR backend/version produced them. Nikon used `--upscale 1`, Canon used `--upscale 2` (`crop_upscale` column). The Canon backend (RapidOCR vs EasyOCR) and version are **not recorded anywhere in the repo**; the `8/50 = 16.0%` Canon default figure comes from a chat message, not from a file.
> 2. The `NVIDIA L4` (`22.5 GiB` VRAM) GPU for the 10-seed studies is verified via `CELL 17` / `CELL 17b` (`01dc1e2`, `131e636`), which checked all 20 run manifests on Drive (`precision="fp16"`, `sdpa_enabled=False`, `disable_sdpa=True`); the earlier `A100-SXM4-80GB` log in `CELL 03` (5 Nov) was from the initial discovery run.
> 3. Image-mean values for the HR ceiling were corrected on 11/11 (earlier version had four wrong cells).
*Source CSVs committed in `results/`:*
- Combined 100-image tables: `results/text_eval_summary_by_image.csv`, `results/text_eval_paired_comparison_by_image.csv`, `results/text_eval_hr_ceiling_by_image.csv`, `results/text_eval_hr_ceiling_per_box.csv`, `results/text_eval_bicubic_floor_by_image.csv`, `results/text_eval_bicubic_floor_per_box.csv`, `results/text_eval_per_box_seed.csv`
- Canon subset (`1–50`, `10` images, `50` boxes): `results/text_eval_10seed_canon/*.csv` (and `results/text_eval_canon_*.csv`)
- Nikon subset (`51–100`, `15` images, `143` boxes): `results/text_eval_nikon_*.csv`

| Subset & Evaluation Target | Readable Images / Boxes | Box-Seeds Evaluated | Exact Box Match Rate (`wrong_char == 0`) | Wrong-Char Rate (Box-Wt / Img-Mean) | Mean CER (Box-Wt / Img-Mean) | Cross-Seed OCR Disagreement Rate (Box-Wt / Img-Mean) | Mean Distinct OCR Readings / 10 Seeds (Box-Wt / Img-Mean) | Crop Pixel Seed Spread $L_1$ (`0..255`) (Box-Wt / Img-Mean) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Canon (`1–50`)** — `HR_CEILING` (`test_HR`) | `10` / `50` | `50` | **`35 / 50` (`70.0%`)** | `30.0%` / `40.8%` | `0.0938` / `0.1967` | — | — | — |
| **Canon (`1–50`)** — `BICUBIC_X4_FLOOR` (`test_LR`) | `10` / `50` | `50` | `10 / 50` (`20.0%`) | `80.0%` / `72.8%` | `0.6704` / `0.5964` | — | — | — |
| **Canon (`1–50`)** — **DoSSR 10-Seed (`default`)** | `10` / `50` | `500` | **`170 / 500` (`34.0%`)** | **`66.0%`** / `61.5%` | **`0.6263`** / `0.6528` | **`46.84%`** / `40.94%` | **`4.44`** / `4.11` | **`15.70`** / `17.50` |
| **Nikon (`51–100`)** — `HR_CEILING` (`test_HR`) | `15` / `143` | `143` | **`101 / 143` (`70.6%`)** *(Colab: `75.5%`)* | `29.4%` / `40.2%` | `0.1896` / `0.2864` | — | — | — |
| **Nikon (`51–100`)** — `BICUBIC_X4_FLOOR` (`test_LR`) | `15` / `143` | `143` | `29 / 143` (`20.3%`) | `79.7%` / `70.6%` | `0.7674` / `0.6407` | — | — | — |
| **Nikon (`51–100`)** — **DoSSR 10-Seed (`default`)** | `15` / `143` | `1,430` | **`293 / 1430` (`20.5%`)** | **`79.5%`** / `72.6%` | **`0.7428`** / `0.6400` | **`27.93%`** / `25.33%` | **`2.70`** / `2.67` | **`21.88`** / `18.40` |
| **FULL 100 (`Canon + Nikon`)** — **`HR_CEILING`** | **`25` / `193`** | **`193`** | **`136 / 193` (`70.5%`)** | **`29.5%`** / `40.4%` | **`0.1648`** / `0.2505` | — | — | — |
| **FULL 100 (`Canon + Nikon`)** — **`BICUBIC_X4_FLOOR`** | **`25` / `193`** | **`193`** | **`39 / 193` (`20.2%`)** | **`79.8%`** / `71.5%` | **`0.7423`** / `0.6230` | — | — | — |
| **FULL 100 (`Canon + Nikon`)** — **DoSSR 10-Seed (`default`)** | **`25` / `193`** | **`1,930`** | **`463 / 1930` (`24.0%`)** | **`76.0%`** / **`68.2%`** | **`0.7127`** / **`0.6451`** | **`32.83%`** / **`31.57%`** | **`3.15`** / **`3.25`** | **`20.28`** / **`18.04`** |
| **FULL 100 Paired (`empty - default` prompt)** | **`25` / `193`** | **`1,930` pairs** | $\Delta = +0.16\%$ | **`-0.16%`** / `-0.32%` | **`+0.0001`** / `+0.0068` | — | — | — |

#### Dedicated Breakdown: Full 193 Boxes vs. 136 OCR-Solvable Subset vs. 57 Unsolvable (`VERIFIED` in CSVs)
*Per mentor requirement (Dr. Thuận):* "report riêng kết quả trên 193 ô đã gán nhãn và 136 ô mà OCR khớp bản chép trên ảnh HR."

| Evaluation Cohort | Boxes / Images | Method / Condition | Exact Box Match Rate | Box Error Rate (Box-Wt / Img-Mean) | Mean CER (Box-Wt / Img-Mean) | Cross-Seed OCR Disagreement (Box-Wt / Img-Mean) | Distinct Readings / 10 Seeds |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **All Labeled Boxes (`193` Boxes)** | `193` / `25` | **HR Ceiling (`test_HR`)** | `136 / 193` (`70.5%`) | **`29.53%`** / `40.45%` | `0.1648` / `0.2505` | — | — |
| | `193` / `25` | **Bicubic $\times 4$ Floor** | `39 / 193` (`20.2%`) | **`79.79%`** / `71.50%` | `0.7423` / `0.6230` | — | — |
| | `193` / `25` | **DoSSR 10-Seed (`default`)** | `463 / 1930` (`24.0%`) | **`76.01%`** / `68.18%` | `0.7127` / `0.6451` | **`32.83%`** / `31.57%` | `3.15` |
| **OCR-Solvable Subset (`136` Boxes)** | `136` / `20` | **HR Ceiling (`test_HR`)** | `136 / 136` (`100.0%`) | **`0.00%`** / `0.00%` | **`0.0000`** / `0.0000` | — | — |
| *(Where HR OCR matches human transcript)* | `136` / `20` | **Bicubic $\times 4$ Floor** | `39 / 136` (`28.7%`) | **`71.32%`** / `55.35%` | `0.6626` / `0.5001` | — | — |
| | `136` / `20` | **DoSSR 10-Seed (`default`)** | `458 / 1360` (`33.7%`) | **`66.32%`** / `52.13%` | **`0.6186`** / `0.4782` | **`34.05%`** / `31.10%` | `3.22` |
| **OCR-Unsolvable Subset (`57` Boxes)** | `57` / `20` | **HR Ceiling (`test_HR`)** | `0 / 57` (`0.0%`) | `100.00%` / `100.00%` | `0.5579` / `0.5895` | — | — |
| *(Where HR OCR fails on ground truth)* | `57` / `20` | **Bicubic $\times 4$ Floor** | `0 / 57` (`0.0%`) | `100.00%` / `100.00%` | `0.9323` / `0.8287` | — | — |
| | `57` / `20` | **DoSSR 10-Seed (`default`)** | `5 / 570` (`0.9%`) | `99.12%` / `97.50%` | `0.9370` / `0.8841` | `29.90%` / `32.14%` | `2.98` |

#### Formal Mathematical Definition of Cross-Seed Disagreement (32.83%) (`VERIFIED`)
*Per mentor requirement:* "Ghi rõ cách tính mức bất đồng OCR 32,83% giữa các seed."
For box $b \in \{1, \dots, N\}$ (where $N = 193$ for all labeled boxes, or $N = 136$ for the OCR-solvable subset) evaluated over $K = 10$ seeds (`42..51`), there are $\binom{10}{2} = 45$ unordered pairs of distinct seeds $(i, j)$ with $1 \le i < j \le 10$. Let $T_i(b)$ denote the normalized RapidOCR transcript (`ocr_norm` in `results/text_eval_per_box_seed.csv`) for box $b$ under seed $i$.
The pairwise disagreement rate for box $b$ is:
$$\text{Disagreement}(b) = \frac{1}{\binom{K}{2}} \sum_{1 \le i < j \le K} \mathbf{1}\bigl(T_i(b) \ne T_j(b)\bigr) = \frac{1}{45} \sum_{1 \le i < j \le 10} \mathbf{1}\bigl(T_i(b) \ne T_j(b)\bigr)$$
The dataset-level metrics reported are:
1. **Box-weighted average (`193` boxes):** $\overline{\text{Disagreement}}_{\text{box}} = \frac{1}{193} \sum_{b=1}^{193} \text{Disagreement}(b) = \mathbf{32.83\%}$ (`34.05%` across the `136` OCR-solvable boxes).
2. **Image-mean average (`25` images):** $\overline{\text{Disagreement}}_{\text{img}} = \frac{1}{M} \sum_{m=1}^{M} \left( \frac{1}{|B_m|} \sum_{b \in B_m} \text{Disagreement}(b) \right) = \mathbf{31.57\%}$ (`31.10%` across the `20` images containing the `136` solvable boxes).

### C. Concrete Image-Level Examples of Seed Instability (`VERIFIED` in `results/text_eval_per_box_seed.csv`)
1. **`Canon_001_LR4.png` (`eduroam`, 1 box, 10 seeds):**
   - `wrong_char_rate = 1.00` (`100%`), `cer_mean = 1.70`, `ocr_seed_disagreement_rate = 1.00` (**`100%` of seed pairs disagree**), `num_distinct_ocr_mean = 10.0` (**10 different readings across 10 seeds**), `crop_pixel_seed_spread_l1 = 19.17`.
   - The 10 normalized readings across `seed_42`..`seed_51`:
     - `seed_42`: `n l n w d l odureani`
     - `seed_43`: `eaneed d ] aduronm`
     - `seed_44`: `j 4 4 4 = w l odareum`
     - `seed_45`: `4eae oduroant`
     - `seed_46`: `ys u g1 _ 0 edureain`
     - `seed_47`: `tey * ret c u cduroniv`
     - `seed_48`: `neeo adaroam`
     - `seed_49`: `l u / uuue odoroam`
     - `seed_50`: `3t l ddaroain`
     - `seed_51`: `rne/e aduronm`
2. **`Canon_002_LR4.png` (`SIEMENS` / `Ying Feng` / `Building Diagnostic Consultants`, 15 boxes, 10 seeds):**
   - `wrong_char_rate = 1.00` (`100%`, vs `HR_CEILING = 13.3%` where 13/15 boxes are read perfectly on `test_HR`!), `cer_mean = 0.9675`, `ocr_seed_disagreement_rate = 86.96%`, `num_distinct_ocr_mean = 7.80 / 10`, `crop_pixel_seed_spread_l1 = 16.75`.
   - For `box_id=1` (`SIEMENS`), DoSSR hallucinates 10 completely different strings across `seed_42`..`seed_51`: `pamenl`, `slmle`, `ealmmta`, `fumo`, `dunla`, `e:naa`, `eimill`, `bj}t`, `dimdho`, `51433`.
3. **`Nikon_002_LR4.png` (`Rhinoceros` / `Hornbill`, 2 boxes, 10 seeds):**
   - `wrong_char_rate = 1.00` (`100%`, vs `HR_CEILING = 0.0%` where both words are read with `0` errors on `test_HR`!), `cer_mean = 0.7875`, `ocr_seed_disagreement_rate = 100.0%`, `num_distinct_ocr_mean = 10.0 / 10`, `crop_pixel_seed_spread_l1 = 25.12`.
4. **`Nikon_024_LR4.png` (27 boxes, 10 seeds):**
   - `wrong_char_rate = 94.07%` (vs `HR_CEILING = 18.52%`), `cer_mean = 0.8436` (vs `HR_CEILING = 0.1101`), `ocr_seed_disagreement_rate = 68.64%`, `num_distinct_ocr_mean = 5.44 / 10`, `crop_pixel_seed_spread_l1 = 28.75`.

---

## 6. Whole-Image 10-Seed Metrics (`100` Images $\times$ `10` Seeds `42..51` = `2,000` PNGs vs `test_HR`, `VERIFIED`)

*Source CSVs committed in `results/` (`7564c85`, `9c78cb6`):*
- `results/metrics_realsr_bicubic_x4_summary.csv` (`Bicubic x4` whole-image floor)
- `results/metrics_10seed_default_summary_by_image.csv` & `results/metrics_10seed_default_per_seed.csv`
- `results/metrics_10seed_empty_summary_by_image.csv` & `results/metrics_10seed_empty_per_seed.csv`

| Prompt Mode (`100` images, `SDPA OFF`, `fp16`) | `PSNR_RGB` (dB) (`mean ± std`, `range`) | `SSIM_RGB` (`mean ± std`, `range`) | `PSNR_Y` (dB) (`mean ± std`, `range`) | `SSIM_Y` (`mean ± std`, `range`) | `LPIPS` (AlexNet) (`mean ± std`, `range`) | Pairwise Cross-Seed Pixel Diff (`0..255` `mean` / `max`) | Pairwise Cross-Seed `LPIPS` (`mean` / `max`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Bicubic x4` (`test_LR` $\to$ `512x512` floor)** | **`25.4776 ± 0.0000`** (`0.0000` dB) | **`0.7189 ± 0.0000`** (`0.0000`) | **`27.1128 ± 0.0000`** (`0.0000` dB) | **`0.7561 ± 0.0000`** (`0.0000`) | **`0.4563 ± 0.0000`** (`0.0000`) | **`0.0000`** / `0.00` | **`0.0000`** / `0.0000` |
| **`default` (`"clean, high-resolution, 8k"`, 10 seeds)** | **`22.6353 ± 0.5961`** (`1.8966` dB) | **`0.6406 ± 0.0182`** (`0.0573`) | **`24.1610 ± 0.6170`** (`1.9616` dB) | **`0.6820 ± 0.0179`** (`0.0564`) | **`0.3382 ± 0.0191`** (`0.0608`) | **`10.4508`** / `229.67` | **`0.1727`** / `0.2064` |
| **`empty` (`""`, 10 seeds)** | **`22.6998 ± 0.6079`** (`1.9232` dB) | **`0.6431 ± 0.0184`** (`0.0574`) | **`24.2262 ± 0.6295`** (`1.9930` dB) | **`0.6845 ± 0.0181`** (`0.0565`) | **`0.3352 ± 0.0191`** (`0.0602`) | **`10.3415`** / `229.07` | **`0.1705`** / `0.2039` |
| **Difference (`empty - default`)** | `+0.0645` dB | `+0.0025` | `+0.0652` dB | `+0.0025` | `-0.0030` | `-0.1093` px | `-0.0022` |

---

## 7. Completed Deliverables & Remaining Items (`UPDATED` Dec 1, 2026)

| Item | Owner | Current Status | Where Results Are Saved |
| :--- | :--- | :---: | :--- |
| **`Bicubic x4` Whole-Image Row (`PSNR/SSIM/LPIPS`)** | Member 1 / Member 4 | **`VERIFIED` (Nov 16, 2026)**; PSNR RGB 25.48 dB, SSIM RGB 0.7189, PSNR Y 27.11 dB, SSIM Y 0.7561, LPIPS 0.4563 on 100 `RealSRVal_crop128` pairs | `results/metrics_realsr_bicubic_x4_summary.csv` & `docs/A5_baseline.tex` (`Table 1`) |
| **A5 Cohort Stats (`193` vs. `136` vs. `57`) & Submission** | Member 2 / Member 1 / Member 4 | **`VERIFIED` & Submitted (Nov 17, 2026)** | `results/text_eval_a5_cohort_breakdown.csv`, `results/text_eval_a5_summary.json` & `docs/A5_baseline.tex` |
| **Real-CE $\times 4$ Scene-Level Split & LoRA 2 vs. LoRA 3 Pilot (`lambda=0.5`)** | Member 1 & Member 3 | **`VERIFIED` (Nov 16, 2026)** | `results/lora_pilot_summary.json`, `docs/after_03_lora_pilot_discovery.md`, `docs/M3_3_pilot_reconly_and_crops_notes.md` |
| **Phase 2 Sweep (`lambda=0.1, 0.2`), `t<=499` Gating & 2,000-Step Study** | All 4 Members | **`VERIFIED` & Merged (`42cdaa1`)** | `results/phase2/phase2_2000step_curves_s231.json`, `docs/lora_phase2_mentor_report.md`, `docs/project_update.tex` |

---

## 8. Verified LoRA 2 vs. LoRA 3 Pilot Results on Real-CE $\times 4$ (`notebooks/03_lora_pilot_colab.ipynb` & `M3-3`, `VERIFIED` Nov 15–16, 2026)

*Source:* `CELL 05`–`CELL 07` (`results/lora_pilot_summary.json`, `docs/after_03_lora_pilot_discovery.md`, `results/pilot_lora2_vs_lora3_reconly/`, `results/pilot_lora2_vs_lora3_crops/`, `docs/M3_3_pilot_reconly_and_crops_notes.md`). Strictly separated from Assignment 5 (`RealSRVal_crop128` baseline) per the Dual-Track Decoupling Rule.

- **Controlled Training Setup:** Scene-disjoint Real-CE $\times 4$ (`13mm -> 52mm`, `0` scene overlap), `400` optimizer steps (`batch_size=1`, `grad_accum=4`, $K=2$ noise draws, `seed=231`, `lr=1e-4`, empty prompt `""`, `rank=8`, `alpha=16.0`, `1,659,904` trainable LoRA parameters in `control_model.` + `output_blocks.`). Both configs use `alpha_text=5.0`; LoRA 2 sets `lambda_cons=0.0`, while LoRA 3 sets `lambda_cons=0.5`, `alpha_cons_text=5.0`.
- **Training Cost, Convergence & Peak VRAM:**
  - **LoRA 2:** `step 1` `total=0.9776` (`rec=0.9776, text_l1=0.3544, cons=0.0000`) $\to$ `step 400` `total=0.4878` (`rec=0.4878, text_l1=0.2456`); `mean=4.67s/step` (`p95=4.70s`), `peak_alloc=8.04 GiB`, `peak_res=8.52 GiB`.
  - **LoRA 3:** `step 1` `total=1.0561` (`rec=0.9776, text_l1=0.3544, cons=0.1571`) $\to$ `step 400` `total=0.5501` (`rec=0.4851, text_l1=0.2475, cons=0.1299`); `mean=5.38s/step` (`p95=5.41s`, `+15.20%`), **`peak_alloc=8.04 GiB`, `peak_res=8.52 GiB` (`0.00 GiB` extra VRAM via two-pass backward)**.
- **10-Seed (`42..51`), 5-Step Validation Whole-Patch Metrics (`n=30` patches = `300` PNGs/variant):**
  - **LoRA 2 VAL:** `PSNR_Y=17.6980`, `SSIM_Y=0.6442`, `LPIPS=0.4231`, `pair_px=9.2715`, `pair_lpips=0.2020`.
  - **LoRA 3 VAL:** `PSNR_Y=18.2828` (`+0.5848 dB`), `SSIM_Y=0.6742` (`+0.0300`), `LPIPS=0.4711` (`+0.0480`), `pair_px=3.9405` (**`-57.50%`**), `pair_lpips=0.0726` (**`-64.06%`**).
- **Text-Box OCR Comparison — Corrected `--rec-only --rotate-vertical --upscale 2` (`RapidOCR`, `30` patches / `154` boxes, M3 on Nov 16):**
  - *(Supersedes initial `CELL 07` default `det+rec` run where `DBNet` detector misses artificially degraded `HR Ceiling` to `CER=0.7334` / `wrong_char=0.9291`.)*
  - **Image-mean (`n = 30` patches):**
    - `HR Ceiling`: `wrong_char=0.5791 (±0.0491)`, `CER=0.2722 (±0.0538)`.
    - `Bicubic x4`: `wrong_char=0.7979 (±0.0445)`, `CER=0.5422 (±0.0694)`.
    - `LoRA 2 VAL`: `wrong_char=0.9141 (±0.0269)`, `CER=0.6914 (±0.0518)`, `seed_disagree=0.5197 (±0.0710)`, `crop_px_l1=15.88`.
    - `LoRA 3 VAL`: **`wrong_char=0.8878`** `(±0.0291)`, **`CER=0.6650`** `(±0.0549)`, **`seed_disagree=0.4479`** `(±0.0660)`, **`crop_px_l1=7.13`**.
    - **Paired Delta (`LoRA 3 - LoRA 2`, `n=30`):** **`delta_wrong_char = -0.0262 (±0.0084)`**, **`delta_CER = -0.0264 (±0.0122)`**, `delta_seed_disagree = -0.0718` (**`-13.82%`**), `delta_crop_px_l1 = -8.75` (**`-55.08%`**).
  - **HR-Solvable Subset (`63 / 154` boxes = `40.9%` where `HR wrong_char == 0`):** `Bicubic x4` `wrong_char=0.5556` (`CER=0.4184`), `LoRA 2` `0.8222` (`0.6144`), `LoRA 3` **`0.7603`** (`0.5803`; **`delta_wrong_char = -0.0619`, `delta_CER = -0.0340`**).
- **Visual Check (`results/pilot_lora2_vs_lora3_crops/`):** Masks align cleanly; LoRA 3 improves seed consistency and reduces hallucinations relative to LoRA 2, but `lambda_cons=0.5` across all $t \in [0, 999)$ softens strokes (`LPIPS +0.0480`) and erases thin text (e.g. `2024/06/17`), and both 400-step pilots still trail `Bicubic x4` on complex Chinese characters.

---

## 9. Verified Phase 2 Real-CE $\times 4$ Sweep, Timestep Gating ($t \le 499$), and 2,000-Step Results (`VERIFIED`)

*Source:* `notebooks/04_lora_sweep_and_2000step_colab.ipynb` (`CELL 01–06`, `seed=231`), `results/phase2/phase2_2000step_curves_s231.json`, `results/realce_val_split_and_category_audit.json`, and `docs/lora_phase2_mentor_report.md`.

### A. Dataset Provenance & Leak-Free Split (`data/realce_splits_manifest.json` & `docs/phase2_train_val_scene_pair_ids.csv`)
- **Total Real-CE $\times 4$ Dataset:** **`945`** paired images = **`645`** official `RealCE/train` + **`300`** official `RealCE/val` (left **100% untouched** for final held-out testing).
- **Internal Scene-Disjoint Split (`scripts/split_realce_by_scene.py --split train --scale x4 --val-ratio 0.20 --seed 42`):** **`516`** internal-train pairs/scenes + **`129`** internal-val pairs/scenes (`0` scene overlap).
- **Internal Validation Cohort:** `30` patches from the `129`-pair internal-val partition (`154` annotated boxes; **`63` HR-solvable boxes**), evaluated across fixed reconstruction seeds `42..51` (`per_image_seed: true`, RapidOCR `--rec-only --rotate-vertical --upscale 2`).

### B. FP32 Two-Pass Gradient Audit & Schedule Verification
- **Live `ControlLDM` (`--verify-fp32-grad`, `1,659,904` trainable params / `256` tensors):** Joint vs. two-pass backward matched with `loss_abs_diff = 9.54e-08`, `max_abs_grad_diff = 1.93e-07`, `mean_abs_grad_diff = 9.60e-10`, and `rel_L2 = 2.08e-05` (CPU toy `grad_accum=4`: `loss_abs_diff = 5.66e-08`, `max_abs = 1.49e-08`, `rel_L2 = 4.11e-08`).
- **`trunc_12` Schedule & `cons_t_max = 499`:** $1-\eta_{499} = 2.4674 \times 10^{-6} > 0$, while for $t \in [500, 999]$, $1-\eta_t \equiv 0.0$ ($x_{\text{rect}}(t) = \hat{x}_{\text{LR}}$). `SpacedSampler` 5-step inference evaluates strictly at $t \in \{499, 399, 299, 200, 100\}$.

### C. Compute, VRAM & Timestep Accounting (`seed=231`, `grad_accum=4`, `batch_size=1`, `K=2`)

| Run | Steps / Minibatches | Sampled $t$ (`mean`; $t<500$) | Consistency Active | Peak VRAM (Alloc / Res) | Mean / `p95` `s/step` | Est. Wall Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `LoRA 3 lambda=0.1` pilot | `400` / `1,600` | `488.89`; `50.88%` | `100.00%` | `8.04 / 8.54 GiB` | `5.4411 / 5.4775 s` | `36.3 min` |
| `LoRA 3 lambda=0.2` pilot | `400` / `1,600` | `488.89`; `50.88%` | `100.00%` | `8.04 / 8.52 GiB` | `5.4357 / 5.4833 s` | `36.2 min` |
| `LoRA 3 lambda=0.2, t<=499` pilot | `400` / `1,600` | `488.89`; `50.88%` | `50.88%` | `8.04 / 8.52 GiB` | `5.1045 / 5.4376 s` | `34.0 min` |
| `LoRA 2` full run (`seed=231`) | `2,000` / `8,000` | `502.16`; `49.35%` | `0.00%` | `8.04 / 8.52 GiB` | `4.7407 / 4.7931 s` | `2.63 hr` |
| `LoRA 3` full run (`seed=231`) | `2,000` / `8,000` | `502.16`; `49.35%` | `49.35%` | `8.04 / 8.52 GiB` (`+0.00`) | `5.1035 / 5.4305 s` | `2.84 hr` |

### D. Master Phase 2 Internal Validation Table (`30` Patches, `154` All / `63` HR-Solvable Boxes, Seeds `42..51`)

| Method / Checkpoint | Steps / Minibatches | All-154 BoxErr | All-154 CER | All-154 Disag | Solv-63 BoxErr | Solv-63 CER | Solv-63 Disag | `PSNR_Y` (dB) | `SSIM_Y` | Patch LPIPS | `pair_px` | `pair_lpips` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HR Ceiling** | --- | 59.09% | 0.2908 | --- | 0.00% | 0.0000 | --- | --- | --- | --- | --- | --- |
| **Bicubic $\times 4$** | --- | 80.52% | 0.5770 | --- | 55.56% | 0.4184 | --- | 18.4606 | 0.6381 | 0.5888 | 0.000 | 0.0000 |
| **Base DoSSR** | 0 / 0 | **86.36%** | **0.6263** | **34.85%** | **69.21%** | **0.4887** | **36.90%** | 17.6307 | 0.6345 | **0.3928** | 7.486 | 0.1267 |
| `LoRA 2, step 400` | 400 / 1,600 | 91.82% | 0.7241 | 47.69% | 82.22% | 0.6144 | 51.71% | 17.6980 | 0.6442 | 0.4231 | 9.271 | 0.2020 |
| `LoRA 3, lambda=0.1, full t` | 400 / 1,600 | 91.43% | 0.7222 | 46.08% | 81.27% | 0.6126 | 49.66% | 17.8640 | 0.6572 | 0.4301 | 7.506 | 0.1551 |
| `LoRA 3, lambda=0.2, full t` | 400 / 1,600 | 90.52% | 0.7098 | 45.04% | 79.37% | 0.5918 | 48.29% | 17.9798 | 0.6647 | 0.4411 | 6.192 | 0.1191 |
| `LoRA 3, lambda=0.5` pilot | 400 / 1,600 | 89.42% | 0.6942 | 41.21% | 76.03% | 0.5803 | 41.73% | **18.2828** | **0.6742** | 0.4711 | **3.941** | **0.0726** |
| `LoRA 3, lambda=0.2, t<=499` | 400 / 1,600 | 90.65% | 0.7113 | 45.04% | 79.68% | 0.5962 | 48.32% | 17.9891 | 0.6645 | 0.4411 | 6.226 | 0.1228 |
| `LoRA 2, step 800` | 800 / 3,200 | 91.36% | 0.7297 | 46.91% | 81.75% | 0.6206 | 51.11% | 17.7600 | 0.6476 | 0.4298 | 8.973 | 0.2060 |
| `LoRA 2, step 1,200` | 1,200 / 4,800 | 90.91% | 0.7129 | 45.34% | 79.37% | 0.5952 | 50.93% | 17.5777 | 0.6518 | 0.4107 | 9.164 | 0.1847 |
| `LoRA 2, step 1,600` | 1,600 / 6,400 | 90.06% | 0.6995 | 44.75% | 77.46% | 0.5759 | 50.26% | 17.5143 | 0.6424 | 0.4091 | 9.790 | 0.1974 |
| `LoRA 2, step 2,000` | 2,000 / 8,000 | 90.13% | 0.7101 | 43.32% | 78.25% | 0.5944 | 46.67% | 17.8984 | 0.6521 | 0.4167 | 8.951 | 0.2038 |
| `LoRA 3, step 800` | 800 / 3,200 | 90.58% | 0.7167 | 44.20% | 79.68% | 0.6078 | 47.55% | 18.0584 | 0.6695 | 0.4551 | 5.786 | 0.1173 |
| `LoRA 3, step 1,200` | 1,200 / 4,800 | 90.19% | 0.7019 | 43.95% | 77.46% | 0.5817 | 48.36% | 17.8718 | 0.6700 | 0.4401 | 6.267 | 0.1153 |
| **`LoRA 3, step 1,600` (Best LoRA)** | **1,600 / 6,400** | **88.64%** | **0.6809** | **42.38%** | **74.13%** | **0.5488** | **46.98%** | **17.7842** | **0.6652** | **0.4252** | **6.816** | **0.1183** |
| `LoRA 3, step 2,000` | 2,000 / 8,000 | 89.29% | 0.6889 | 42.05% | 76.03% | 0.5680 | 46.10% | 18.1403 | 0.6738 | 0.4422 | 5.888 | 0.1082 |

### E. Peak Checkpoint (`lora3_s231_st1600`) 4-Category `Solvable-63` CER Breakdown
- `numeric_or_date` (`24 / 50` boxes): `Base DoSSR = 0.5347`, `LoRA 2 st1600 = 0.5581`, **`LoRA 3 st1600 = 0.5440`** (`LoRA 3 st2000 = 0.5715`, Pilot $\lambda=0.5 = 0.5865`).
- `latin_only` (`16 / 67` boxes): `Base DoSSR = 0.2914`, `LoRA 2 st1600 = 0.3991`, **`LoRA 3 st1600 = 0.3899`** (`LoRA 3 st2000 = 0.4120`).
- `border_touching <= 16px` (`27 / 73` boxes): `Base DoSSR = 0.5918`, `LoRA 2 st1600 = 0.6701`, **`LoRA 3 st1600 = 0.6405`** (`LoRA 3 st2000 = 0.6387`).
- `cjk_signage` (`35 / 68` boxes): `Base DoSSR = 0.5817`, `LoRA 2 st1600 = 0.6834`, **`LoRA 3 st1600 = 0.6387`** (`LoRA 3 st2000 = 0.6481`).
- *W/T/L vs. `LoRA 2 step 400` at `LoRA 3 step 1,600`:* Solvable-63 CER `36/22/5`, Solvable-63 BoxErr `20/43/0`.

