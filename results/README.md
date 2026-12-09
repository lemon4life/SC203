# Results

Curated summary CSVs, whole-image metrics tables, and 10-seed text evaluation tables are tracked here by project phase. Large raw image outputs (`512x512` 10-seed PNGs, checkpoints, and Drive artifacts) live outside Git on Google Drive (`/content/drive/MyDrive/lemmepass/outputs/`).

## Folder Structure

- **`results/phase1_baseline/`** — Initial Base DoSSR 10-seed study on `RealSRVal_crop128` (`100` images × `10` seeds, `default` vs. `empty` prompts), Bicubic $\times 4$ & HR OCR bounds, `text_eval_a5_*` cohort summaries, and `Real-CE` feasibility/split audits.
- **`results/phase1_pilot/`** — Initial `400`-step `Real-CE x4` LoRA 2 vs. LoRA 3 pilot (`lora_pilot_summary.json`), RapidOCR `--rec-only` re-score CSVs, and 5 visual crop grids.
- **`results/phase2/`** — Phase-2 `lambda_cons` sweep, `cons_t_max=499` gating, and 2,000-step trajectory JSON (`phase2_2000step_curves_s231.json`).
- **`results/phase3/`** — Final Phase-3 validation curves JSON (`phase3_val_curves_s231.json`), whole-patch metrics CSV (`phase3_val_whole_patch_means.csv`), and L4 VRAM/step-time cost table (`phase3_training_cost.csv`).

*(Held-out Phase-3 and Phase-4 Track 1 & Track 2 (`CCSR-v2`) summary reports live in `docs/fact_sheets/` and [`docs/paper/main.pdf`](../docs/paper/main.pdf).)*
