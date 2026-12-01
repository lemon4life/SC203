# Project Plans Index

## Active / Phase 3 Final Report Plans

| File | Description | Status |
|---|---|---|
| [`../team_plan_phase3_final_report.md`](../team_plan_phase3_final_report.md) | Balanced Phase 3 & Final Report team task plan (mask-only `L_cons`, `t <= 499` gating, `LoRA 1`, CCSR/TADiSR check, `seed=777`, held-out `RealCE/val` + `RealSRVal_crop128`, 95% CIs, Overleaf draft). | **Active** |

## Completed Phase 2 Plans

| File | Description | Status |
|---|---|---|
| [`08_mentor_next_lora_sweep_and_2000step_plan.md`](08_mentor_next_lora_sweep_and_2000step_plan.md) | Technical architecture plan for the Real-CE $\lambda_{\text{cons}}$ sweep, timestep gating ($t \le 499$), FP32 gradient audit, and 2,000-step study. | Completed (`VERIFIED`) |
| [`../team_plan_phase2_lora_sweep_2000step.md`](../team_plan_phase2_lora_sweep_2000step.md) | Phase 2 team task division, dependencies, and verified numbers feeding `docs/lora_phase2_mentor_report.md` and `docs/project_update.tex`. | Completed (`VERIFIED`) |

## Completed Historical Plans (`completed/`)

| File | Scope | Status |
|---|---|---|
| [`completed/00_realsr_baseline_prep_plan.md`](completed/00_realsr_baseline_prep_plan.md) | Early Oct 29 preparation plan (5-image RealSR staging, output inspection, VAE SDPA risk). | Completed / Superseded |
| [`completed/01_realsr_baseline_notebook.md`](completed/01_realsr_baseline_notebook.md) | Standardized `notebooks/01_dossr_baseline.ipynb` and `scripts/check_attention_sdpa.py`. | Completed |
| [`completed/02_realsr_lr128_fix_and_vae_sdpa.md`](completed/02_realsr_lr128_fix_and_vae_sdpa.md) | Fix `test_LR` vs. `test_HR` input path, add SDPA on/off profile, and record `2048x2048` VAE SDPA memory results. | Completed |
| [`completed/03_realsr_metrics_and_lr128_results.md`](completed/03_realsr_metrics_and_lr128_results.md) | Record `CELL 01`–`13` `test_LR` (`128x128 -> 512x512`) results and add `scripts/compute_metrics.py`. | Completed |
| [`completed/04_realsr_10seed_and_prompt_modes.md`](completed/04_realsr_10seed_and_prompt_modes.md) | Group A 10-seed (`42..51`) & prompt-mode wrapper plan, text-box labeling setup, and LoRA feasibility audit. | Completed |
| [`completed/05_a4_a5_team_support.md`](completed/05_a4_a5_team_support.md) | Team support plan for Group Assignment 4 (`SOTA's Limitations`) and Assignment 5 (`Baseline`). | Completed |
| [`completed/05b_a4_a5_team_plan_vi.md`](completed/05b_a4_a5_team_plan_vi.md) | Vietnamese team coordination guide for Group Assignments 4 and 5. | Completed |
| [`completed/06_a5_baseline_implementation.md`](completed/06_a5_baseline_implementation.md) | Master implementation plan for `docs/A5_baseline.tex` (`193` vs. `136` cohorts, Bicubic floor, metric definitions). | Completed |
| [`completed/06b_a5_team_schedule_and_pilot.md`](completed/06b_a5_team_schedule_and_pilot.md) | Assignment 5 schedule, dependencies, and parallel LoRA pilot roadmap. | Completed |
| [`completed/07_realce_split_and_lora_pilot.md`](completed/07_realce_split_and_lora_pilot.md) | Member 1 GPU implementation plan for `Real-CE` scene-level split and the 400-step LoRA 2 vs. LoRA 3 pilot. | Completed |
