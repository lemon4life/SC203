# Phase 2 Mentor Update: Real-CE LoRA Sweep and 2,000-Step Study

**Team:** LEMMEPASS, SC203 Scientific Methods, Class 25A02  
**Report owner:** Nguyen Phan Minh Nhat (M4)  
**Training seed:** 231  
**Validation protocol:** 30 internal Real-CE patches, 10 reconstruction seeds (42-51)  
**Status:** M4 report integration complete; reviewed and merged by M1.

## Executive summary

We evaluated a Real-CE x4 fine-tuning study with LoRA 2 (reconstruction loss only) and LoRA 3 (reconstruction plus cross-noise consistency), using a shared 30-patch internal validation split and 10 fixed reconstruction seeds. In the 400-step sweep, lambda_cons = 0.2 was selected. The consistency term was then gated to t <= 499, matching every UNet timestep used by the five-step DoSSR sampler. Paired 2,000-step LoRA 2 and LoRA 3 runs were evaluated every 400 optimizer steps.

The best observed LoRA checkpoint is LoRA 3 at step 1,600 (6,400 minibatches): Solvable-63 BoxErr is 74.13%, mean CER is 0.5488, and seed OCR disagreement is 46.98%. At the matched step, LoRA 2 has 77.46% BoxErr and 0.5759 CER. LoRA 3 also improves whole-patch PSNR_Y and SSIM_Y over unmodified Base DoSSR and reduces cross-seed pixel spread. Base DoSSR nevertheless has lower OCR error than every fine-tuned checkpoint (69.21% versus 74.13% BoxErr on Solvable-63). Bicubic has the highest PSNR_Y and lowest OCR error in the table (55.56% versus 69.21% Solv-63 BoxErr compared with Base DoSSR), but substantially worse LPIPS (0.5888 versus 0.3928) because bicubic only blurs existing strokes rather than hallucinating sharp wrong characters.

These are internal validation results, not the final held-out benchmark. The checkpoint was selected using these same 30 patches, results use one training seed, and the second training seed (777) was deferred because the seed-231 study used about seven hours of L4 time. The evidence supports reporting the observed differences, but not claiming that the consistency loss alone caused the full improvement or that the checkpoint will generalize to official RealCE/val.

## 1. Dataset and split provenance

The dataset contains 945 paired x4 images: 645 official `RealCE/train` pairs and 300 official `RealCE/val` pairs. Only the 645 official training pairs were split by scene with `scripts/split_realce_by_scene.py --split train --scale x4 --val-ratio 0.20 --seed 42`. The populated manifest records 516 internal-training pairs/scenes and 129 internal-validation pairs/scenes, with no scene overlap. The separate 300-pair official validation set was left untouched and has not been evaluated in this study.

The 30-patch validation cohort is drawn from the 129-pair internal validation partition. Its OCR analysis includes 154 annotated ground-truth boxes, of which 63 are HR-solvable under the study's definition. The complete scene and pair ID lists are attached in [the split ID appendix](phase2_train_val_scene_pair_ids.csv), exported from the populated manifest. The source manifest is `results/phase2/realce_splits_manifest_populated.json`.

| Split level | Pairs/scenes | Use |
|---|---:|---|
| Official RealCE/train | 645 pairs | Source pool for internal train/validation partition |
| Internal training partition | 516 pairs/scenes | LoRA training |
| Internal validation partition | 129 pairs/scenes | Scene-disjoint pool; 30 patches used for this report |
| Official RealCE/val | 300 pairs | Untouched; reserved for final test benchmark |
| Total dataset | 945 pairs | 645 official train + 300 official val |

## 2. Loss formulation and FP32 backward audit

For clean HR latent x0, preprocessed LR latent xLR, timestep t, noise epsilon, and DoSSR's shift schedule eta_t, the mixed clean latent and noisy model input are

`x_rect(t) = eta_t * xLR + (1 - eta_t) * x0`

`x_t = sqrt(alpha_bar_t) * x_rect(t) + sqrt(1 - alpha_bar_t) * epsilon`.

For epsilon parameterization, DoSSR converts the UNet prediction to a clean-latent estimate as

`x0_hat = x_t / sqrt(alpha_bar_t) - sqrt(1 / alpha_bar_t - 1) * epsilon_hat_theta(x_t, t, c)`.

Under DoSSR's rectified-flow schedule, when epsilon_hat_theta = epsilon this expression algebraically recovers x_rect(t) rather than x0, while upstream ControlLDM.shared_step and our LoRA training loop compare x0_hat directly to clean x0.

The training conversion divides by `sqrt(alpha_bar_t)`, not by `1 - eta_t`. The latter is relevant to the shifted interpolation and sampler, but is not a denominator in the training x0 conversion. At t=499, `1 - eta_t = 2.4674e-6`; for t=500..999 it is exactly zero, so `x_rect(t)` equals xLR and carries no HR latent contribution. The five-step `SpacedSampler` queries the UNet at t = [499, 399, 299, 200, 100]. Thus the consistency-loss gate `cons_t_max=499` covers all inference timesteps and avoids activating that term in the t >= 500 region.

LoRA 3 uses a text-weighted reconstruction objective and a cross-noise consistency term. The memory-saving two-pass backward computes the symmetric consistency gradient in two passes while freeing each activation graph. FP32 checks compared that implementation with a simultaneous joint graph:

| Scope | Trainable params | Joint loss | Two-pass loss | Loss abs. diff | Max abs. grad diff | Mean abs. grad diff | Relative L2 grad diff |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU toy, grad_accum=1 | 1-block toy | 2.50256610 | 2.50256628 | 1.79e-07 | 0 | 0 | 0 |
| CPU toy, grad_accum=4 | 1-block toy | 2.54860532 | 2.54860538 | 5.66e-08 | 1.49e-08 | 1.70e-09 | 4.11e-08 |
| Live ControlLDM, FP32 | 1,659,904 (256 tensors, all non-zero) | 2.17437720 | 2.17437711 | 9.54e-08 | 1.93e-07 | 9.60e-10 | 2.08e-05 |

## 3. Training design and compute accounting

All runs used `grad_accum=4`, batch size 1, and two noise draws (K=2). Thus 400 optimizer updates correspond to 1,600 minibatches and 3,200 noisy forward passes; 2,000 updates correspond to 8,000 minibatches and 16,000 noisy forward passes. The full runs saved/evaluated checkpoints at steps 400, 800, 1,200, 1,600, and 2,000.

| Run | Optimizer steps / minibatches | Sampled t mean; t<500 | Consistency active | Peak VRAM alloc./reserved | Mean / p95 sec/step | Estimated wall time |
|---|---:|---:|---:|---:|---:|---:|
| LoRA 3 lambda=0.1 pilot | 400 / 1,600 | 488.89; 50.88% | 100.00% | 8.04 / 8.54 GiB | 5.4411 / 5.4775 | 36.3 min |
| LoRA 3 lambda=0.2 pilot | 400 / 1,600 | 488.89; 50.88% | 100.00% | 8.04 / 8.52 GiB | 5.4357 / 5.4833 | 36.2 min |
| LoRA 3 lambda=0.2, t<=499 pilot | 400 / 1,600 | 488.89; 50.88% | 50.88% | 8.04 / 8.52 GiB | 5.1045 / 5.4376 | 34.0 min |
| LoRA 2 full run, seed 231 | 2,000 / 8,000 | 502.16; 49.35% | 0.00% (lambda=0) | 8.04 / 8.52 GiB | 4.7407 / 4.7931 | 2.63 hr |
| LoRA 3 full run, seed 231 | 2,000 / 8,000 | 502.16; 49.35% | 49.35% | 8.04 / 8.52 GiB | 5.1035 / 5.4305 | 2.84 hr |

The live FP32 check covered 1,659,904 trainable LoRA parameters. Peak allocated/reserved VRAM was effectively unchanged between the paired full runs (about 8.04/8.52 GiB; allocated difference rounds to +0.00 GiB). The optional second training seed, 777, was deferred after the paired seed-231 training and ten-seed intermediate checkpoint evaluations consumed about seven hours of L4 time.

## 4. Master validation results

All OCR values below are from the internal validation cohort and the fixed reconstruction seeds 42-51 (`per_image_seed=true`, RapidOCR recognition-only with vertical rotation and 2x upscaling). `W/T/L` is relative to LoRA 2 at step 400. BoxErr is the percentage of boxes with any recognition error; CER is mean character error rate; Disag is disagreement across reconstruction seeds.

| Method / checkpoint | Steps / minibatches | All-154 BoxErr | All-154 CER | All-154 Disag | Solv-63 BoxErr | Solv-63 CER | Solv-63 Disag | Solv CER W/T/L | Solv BoxErr W/T/L |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HR ceiling | - | 59.09% | 0.2908 | - | 0.00% | 0.0000 | - | - | - |
| Bicubic x4 | - | 80.52% | 0.5770 | - | 55.56% | 0.4184 | - | - | - |
| Base DoSSR | 0 / 0 | 86.36% | 0.6263 | 34.85% | 69.21% | 0.4887 | 36.90% | 38/21/4 | 21/41/1 |
| LoRA 2, step 400 | 400 / 1,600 | 91.82% | 0.7241 | 47.69% | 82.22% | 0.6144 | 51.71% | 0/63/0 | 0/63/0 |
| LoRA 3, lambda=0.1, full t | 400 / 1,600 | 91.43% | 0.7222 | 46.08% | 81.27% | 0.6126 | 49.66% | 17/32/14 | 6/56/1 |
| LoRA 3, lambda=0.2, full t | 400 / 1,600 | 90.52% | 0.7098 | 45.04% | 79.37% | 0.5918 | 48.29% | 26/29/8 | 13/48/2 |
| LoRA 3, lambda=0.5 pilot | 400 / 1,600 | 89.42% | 0.6942 | 41.21% | 76.03% | 0.5803 | 41.73% | 31/22/10 | 17/46/0 |
| LoRA 3, lambda=0.2, t<=499 | 400 / 1,600 | 90.65% | 0.7113 | 45.04% | 79.68% | 0.5962 | 48.32% | 24/31/8 | 14/47/2 |
| LoRA 2, step 800 | 800 / 3,200 | 91.36% | 0.7297 | 46.91% | 81.75% | 0.6206 | 51.11% | 15/30/18 | 7/51/5 |
| LoRA 2, step 1,200 | 1,200 / 4,800 | 90.91% | 0.7129 | 45.34% | 79.37% | 0.5952 | 50.93% | 29/22/12 | 16/44/3 |
| LoRA 2, step 1,600 | 1,600 / 6,400 | 90.06% | 0.6995 | 44.75% | 77.46% | 0.5759 | 50.26% | 35/19/9 | 16/46/1 |
| LoRA 2, step 2,000 | 2,000 / 8,000 | 90.13% | 0.7101 | 43.32% | 78.25% | 0.5944 | 46.67% | 26/23/14 | 12/48/3 |
| LoRA 3, step 800 | 800 / 3,200 | 90.58% | 0.7167 | 44.20% | 79.68% | 0.6078 | 47.55% | 19/27/17 | 13/46/4 |
| LoRA 3, step 1,200 | 1,200 / 4,800 | 90.19% | 0.7019 | 43.95% | 77.46% | 0.5817 | 48.36% | 26/26/11 | 14/48/1 |
| LoRA 3, step 1,600 (best observed LoRA) | 1,600 / 6,400 | 88.64% | 0.6809 | 42.38% | 74.13% | 0.5488 | 46.98% | 36/22/5 | 20/43/0 |
| LoRA 3, step 2,000 | 2,000 / 8,000 | 89.29% | 0.6889 | 42.05% | 76.03% | 0.5680 | 46.10% | 29/23/11 | 18/43/2 |

| Method / checkpoint | PSNR_Y (dB) | SSIM_Y | Patch LPIPS | pair_px | pair_lpips |
|---|---:|---:|---:|---:|---:|
| Bicubic x4 | 18.4606 | 0.6381 | 0.5888 | 0.000 | 0.0000 |
| Base DoSSR | 17.6307 | 0.6345 | 0.3928 | 7.486 | 0.1267 |
| LoRA 2, step 400 | 17.6980 | 0.6442 | 0.4231 | 9.271 | 0.2020 |
| LoRA 3, lambda=0.1, step 400 | 17.8640 | 0.6572 | 0.4301 | 7.506 | 0.1551 |
| LoRA 3, lambda=0.2, step 400 | 17.9798 | 0.6647 | 0.4411 | 6.192 | 0.1191 |
| LoRA 3, lambda=0.5 pilot, step 400 | 18.2828 | 0.6742 | 0.4711 | 3.941 | 0.0726 |
| LoRA 3, lambda=0.2, t<=499, step 400 | 17.9891 | 0.6645 | 0.4411 | 6.226 | 0.1228 |
| LoRA 2, step 800 | 17.7600 | 0.6476 | 0.4298 | 8.973 | 0.2060 |
| LoRA 2, step 1,200 | 17.5777 | 0.6518 | 0.4107 | 9.164 | 0.1847 |
| LoRA 2, step 1,600 | 17.5143 | 0.6424 | 0.4091 | 9.790 | 0.1974 |
| LoRA 2, step 2,000 | 17.8984 | 0.6521 | 0.4167 | 8.951 | 0.2038 |
| LoRA 3, step 800 | 18.0584 | 0.6695 | 0.4551 | 5.786 | 0.1173 |
| LoRA 3, step 1,200 | 17.8718 | 0.6700 | 0.4401 | 6.267 | 0.1153 |
| LoRA 3, step 1,600 | 17.7842 | 0.6652 | 0.4252 | 6.816 | 0.1183 |
| LoRA 3, step 2,000 | 18.1403 | 0.6738 | 0.4422 | 5.888 | 0.1082 |

The image-metric columns are means over 30 validation patches, calculated from the per-image summary CSVs. pair_px and pair_lpips measure cross-seed spread; they are zero for deterministic Bicubic. Small rounding differences can occur from aggregation, for example 9.271 versus 9.272 for LoRA 2 at step 400.

## 5. Category analysis and qualitative findings

The four diagnostic categories overlap because boxes can satisfy more than one criterion. Counts below are the Solvable-63 category sizes from the category audit; the complete All-154 and Solvable-63 tables and W/T/L counts are in [M2's category handoff](m2_phase2_category_and_wtl_tables.md).

| Category | Solvable / all boxes | Base DoSSR CER | LoRA 2 step 1,600 CER | LoRA 3 step 1,600 CER | LoRA 3 step 2,000 CER |
|---|---:|---:|---:|---:|---:|
| numeric_or_date | 24 / 50 | 0.5347 | 0.5581 | 0.5440 | 0.5715 |
| latin_only | 16 / 67 | 0.2914 | 0.3991 | 0.3899 | 0.4120 |
| border_touching <=16 px | 27 / 73 | 0.5918 | 0.6701 | 0.6405 | 0.6387 |
| cjk_signage | 35 / 68 | 0.5817 | 0.6834 | 0.6387 | 0.6481 |

*The step-2,000 category values are taken from M2's per-checkpoint category table. The team's locked summary identifies the selected step-1,600 values as the primary category comparison.*

At step 1,600, LoRA 3 improves Solvable-63 CER over LoRA 2 in all four categories. For numeric/date boxes, LoRA 3 step 1,600 reaches CER 0.5440, near Base DoSSR at 0.5347 and below the lambda=0.5 pilot at 0.5865. This is consistent with the pilot's over-smoothing of thin strokes such as the slash in `2024/06/17`. The Latin, border-touching, and CJK categories also improve from LoRA 2 step 1,600 to LoRA 3 step 1,600. At the aggregate level, the selected checkpoint has 36/22/5 Solvable-63 CER W/T/L and 20/43/0 BoxErr W/T/L against LoRA 2 step 400.

M2 supplied six side-by-side grids for representative cases at seed 42. Each grid shows HR, Bicubic, Base DoSSR, LoRA 2 step 1,600, the lambda=0.5 pilot, and LoRA 3 steps 1,600 and 2,000. The measured OCR transcripts and CERs below are from M2's per-box audit; HR and Bicubic were included as visual references and were not queried in that OCR pass.

### Numeric and date examples

![Date box: 2024/06/17, ip12pro_output_100APPLE_renew_29_patch000.png, box 1, seed 42](figures/01_numeric_20240617.png)

*Figure 1. The thin slash separators are visually fragile. Base DoSSR returned `2024700711` (CER 0.400); LoRA 2 and LoRA 3 at steps 1,600 and 2,000 returned no text (CER 1.000). M2 did not report an OCR transcript for the lambda=0.5 pilot on this box. This is a concrete degradation case for fine-tuning on thin punctuation.*

![Numeric and unit box: 500meters, ip12pro_output_101APPLE_renew_71_patch000.png, box 1, seed 42](figures/02_numeric_500meters_improved.png)

*Figure 2. LoRA 3 with lambda=0.2 and t<=499 recovers the leading 5 more reliably than LoRA 2 at the matched step. LoRA 2 step 1,600 CER is 0.556 (`$00 Mett?`); LoRA 3 steps 1,600 and 2,000 CER are 0.333 (`500 Mettr`). Base DoSSR is still stronger on this example (CER 0.222, `500 Meter`).*

### Latin examples

![Latin box: paas, ip11pro_output_TextSR_renew_114_patch000.png, box 1, seed 42](figures/03_latin_paas.png)

*Figure 3. LoRA 3 step 1,600 improves on LoRA 2 step 1,600 for `paas`: CER falls from 0.500 (`Pees`) to 0.250 (`PaeS`). LoRA 3 step 2,000 also has CER 0.250 (`Paes`), while Base DoSSR reads `Paes` at CER 0.250.*

![Latin box: calendar, ip11pro_output_textSR_211206_renew_8_patch000.png, box 2, seed 42](figures/04_latin_calendar.png)

*Figure 4. This case shows a mixed outcome. LoRA 2 step 1,600 has CER 0.625 (`Carepaop`), while LoRA 3 step 1,600 has CER 0.750 (`Carepllop`); Base DoSSR and LoRA 3 step 2,000 each have CER 0.875. This example should not be described as a LoRA 3 win over LoRA 2.*

### CJK and border-adjacent examples

![CJK box: ip11pro_output_TextSR_renew_114_patch000.png, box 5, seed 42](figures/05_cjk_book.png)

*Figure 5. On this dense multi-stroke box, LoRA 3 step 1,600 reaches CER 0.375, compared with 0.500 for both Base DoSSR and LoRA 2 step 1,600. The grid shows the stroke structure that supports this per-box result.*

![Border-adjacent CJK box: ip11pro_output_TextSR_renew_101_patch000.png, box 3, seed 42](figures/06_cjk_ensemble.png)

*Figure 6. This is a degraded border-touching case. Base DoSSR returned a partial reading at CER 0.600; LoRA 2 step 1,600 and LoRA 3 steps 1,600 and 2,000 returned no text at seed 42 (CER 1.000). The aggregate category improvement therefore does not remove individual edge failures.*

## 6. Timestep gating and interpretation

The 400-step runs sampled t with mean 488.89; 814/1,600 minibatches (50.88%) had t<500. The 2,000-step runs had mean 502.16; 3,948/8,000 minibatches (49.35%) had t<500. With the gate enabled, the consistency term is active on exactly those minibatches; the reconstruction term remains active over all t. At 400 steps, gating changed the selected OCR metrics only modestly: Solv-63 BoxErr was 79.37% for full-t versus 79.68% for t<=499, and CER was 0.5918 versus 0.5962. Mean step time fell from 5.4357 s to 5.1045 s, about 6.1%.

Base DoSSR's OCR lead should be stated as an observed result. One possible explanation is that reconstruction training also includes t>=500, where the mixed latent has no HR contribution and which the five-step sampler does not visit. However, DoSSR pretraining samples the same timestep range with the same loss, so this remains a hypothesis rather than an established cause. Other explanations, including the small training split, text weighting, FP16 training, and overfitting, have not been ruled out.

## 7. Checkpoint curves

Step 0 is Base DoSSR because the LoRA B matrix starts at zero. The supplied plots show the OCR and cross-seed curves across steps 0, 400, 800, 1,200, 1,600, and 2,000.

![Solvable-63 BoxErr and CER by optimizer step](figures/phase2_curve1_ocr_boxerr_cer.png)

*Figure 7. Solvable-63 BoxErr and mean CER. Step 1,600 is the best observed point for both LoRA runs; LoRA 3 reaches 74.13% BoxErr and 0.5488 CER. At step 2,000 it rises to 76.03% and 0.5680.*

![Seed disagreement, LPIPS, and pairwise pixel spread by step](figures/phase2_curve2_disag_lpips_pairpx.png)

*Figure 8. Seed OCR disagreement, whole-patch LPIPS, and pairwise pixel spread. At step 1,600, LoRA 3 pair_px is 6.816 versus Base DoSSR at 7.486. OCR disagreement remains higher for LoRA 3 than Base DoSSR (46.98% versus 36.90%).*

## 8. Limitations and recommended next check

This study uses one training seed and 63 HR-solvable boxes. The step-1,600 checkpoint was selected on the same internal validation patches shown here, so its reported performance is subject to selection optimism. The official 300-pair RealCE/val split remains untouched. The optional seed 777 was not run, so run-to-run variance is unknown. The 2,000-step LoRA 3 checkpoint is mildly worse than step 1,600 on Solvable-63 BoxErr and CER.

The next evaluation should run the selected step-1,600 checkpoint once on the held-out official RealCE/val split, with the evaluation protocol fixed before results are inspected. A second training seed would help estimate training variance if compute becomes available. Neither evaluation is part of the current report.

## Sources and reproducibility files

- Phase-2 team plan: `team_plan_phase2_lora_sweep_2000step.md`.
- M2 category and W/T/L tables: `m2_phase2_category_and_wtl_tables.md`.
- M3 math, gating, and curve analysis: `m3_phase2_math_timestep_curves.md`.
- Archived JSON, CSV, run manifests, and train logs: `results/phase2/` (local folder).
- Populated split manifest: `results/phase2/realce_splits_manifest_populated.json`.
- Complete split ID appendix: `phase2_train_val_scene_pair_ids.csv`.
- Curve source data: `../results/phase2/phase2_2000step_curves_s231.json`.
