# text-stable-dossr

**Keeping letters, numbers, and street signs clear and consistent in AI image upscaling.**

When diffusion super-resolution models sharpen a blurry photo, they start from random noise. That randomness helps invent realistic textures, **but it also causes text to change every time you change the random seed**—even on the exact same input image.

---

## The Problem in One Picture (`eduroam`)

Using frozen 5-step **DoSSR** on the exact same blurry 128×128 input image, two different random runs both look sharp—yet spell completely different words (`"adaromd"` vs. `"odoroem"`):

| Blurry Input (128×128) | Base DoSSR (Run 1 / Seed 46) | Base DoSSR (Run 2 / Seed 48) | Ground Truth (512×512) |
| :---: | :---: | :---: | :---: |
| ![Input LR eduroam](docs/paper/Figures/fig1_lr_eduroam.png) | ![Base DoSSR seed 46](docs/paper/Figures/fig1_seed46_eduroam.png) | ![Base DoSSR seed 48](docs/paper/Figures/fig1_seed48_eduroam.png) | ![Ground Truth HR eduroam](docs/paper/Figures/fig1_hr_eduroam.png) |
| Input | OCR reads: **`adaromd`** | OCR reads: **`odoroem`** | Target: **`eduroam`** |

---

## How Our Fix Works (3 Simple Steps)

We keep the base DoSSR upscaler frozen and train a tiny LoRA add-on (**`1.66M` weights, only `0.12%` of the model**) on paired street-sign photos (`516` training scenes):

1. **Skip dead training steps (`t <= 499`):**  
   Auditing DoSSR's noise schedule (`trunc_12`) showed that half of the training timesteps (`t >= 500`) receive zero high-res target signal and are never visited during 5-step inference. Training only on `t <= 499` cuts validation text error by **6.98 points** right away.
2. **Keep text consistent across random runs (`+0.00 GiB` extra GPU memory):**  
   During training only, we run two random-noise passes per image and penalize differences **strictly inside annotated text boxes** using a two-pass gradient trick—using the exact same **`8.04 GiB`** peak VRAM on an NVIDIA L4. **No text boxes or prompts are needed at test time.**
3. **Turn the LoRA dial to `0.75` at test time (no retraining):**  
   Scaling the trained LoRA weights by `0.75` removes mild fine-tuning drift while keeping the text-stability gains.

---

## Results at a Glance

Every model was tested across **10 random seeds (`42..51`)** on two held-out benchmarks we never tuned on (**lower is better** for error rate, disagreement, and perceptual distance LPIPS):

| Benchmark | Model | Readable Text Error ↓ | Cross-Run Disagreement ↓ | Perceptual Quality (LPIPS) ↓ |
| :--- | :--- | :---: | :---: | :---: |
| **Real-CE Val** *(300 street scenes)* | `Base DoSSR` (unmodified) | 67.60% | 44.80% | **0.3408** |
| | `LoRA 3` (full `1.00`) | 69.65% | 43.91% | 0.3599 |
| | **`LoRA 3 @ 0.75` (Ours)** | **66.94%** | **43.88%** | 0.3425 |
| | `CCSR-v2` *(6-step external ControlNet)* | *61.67%* | *40.92%* | *0.3189* |
| **RealSRVal** *(100 DSLR photos)* | `Base DoSSR` (unmodified) | **69.02%** | 33.01% | **0.3341** |
| | `LoRA 3` (`1.00`) | 70.84% | **17.22%** | 0.4710 |
| | **`LoRA 3 @ 0.75` (Ours)** | 69.51% | 23.65% | 0.4097 |
| | `CCSR-v2` *(6-step external ControlNet)* | *67.62%* | *34.14%* | *0.2935* |

**Key Takeaways:**
- **Beats unweighted and text-weighted LoRA baselines** on `Real-CE` across text error rate, character error, cross-seed disagreement, PSNR, SSIM, and pixel stability (`p < 0.05` via scene-clustered bootstrap CIs).
- **Reverses fine-tuning drift with `0.75` scaling:** On `Real-CE`, `LoRA 3 @ 0.75` beats unmodified `Base DoSSR` on readable text error (**66.94%** vs. 67.60%) with matched perceptual quality (LPIPS 0.3425 vs. 0.3408).
- **Even dedicated pixel-consistent models still scramble letters:** External `CCSR-v2` keeps whole-image pixel variation low, yet still has **40.92%** (`Real-CE`) and **34.14%** (`RealSRVal`) text disagreement across seeds—while `LoRA 3` cuts `RealSRVal` disagreement in half (**17.22%** vs. 34.14%).

---

## Visual Comparisons (`seed=42`, Held-Out `Real-CE`)

Left to right in each strip: **Ground Truth (HR)** | **Bicubic 4×** | **Base DoSSR** | **LoRA 1** | **LoRA 2** | **LoRA 3 (Ours)**

![Held-out word sugar comparison](docs/paper/Figures/01_heldout_win_sugar.png)
*`sugar` (`renew_68`): `LoRA 3` recovers `"sugar"` cleanly while `LoRA 1/2` drift to `"sugen"` / `"sugan"`.*

![Held-out word Tools comparison](docs/paper/Figures/02_heldout_win_tools.png)
*`Tools` (`renew_96`): `LoRA 3` preserves `"Tools"` while `LoRA 1/2` misspell it as `"Teals"` / `"Teols"`.*

---

## Quick Start

### 1. Clone the Repo
```bash
git clone https://github.com/lemon4life/text-stable-dossr.git
cd text-stable-dossr
```

### 2. Run on Google Colab (GPU Experiments)
All training and GPU evaluation notebooks live in `notebooks/` and read/write datasets and checkpoints from Google Drive (`/content/drive/MyDrive/lemmepass` — large weights and images are not stored in Git):

| Notebook | What It Runs |
| :--- | :--- |
| [`01_dossr_baseline.ipynb`](notebooks/01_dossr_baseline.ipynb) | Base DoSSR 10-seed study (`RealSRVal`, default vs. empty prompt) |
| [`02_realce_feasibility_check.ipynb`](notebooks/02_realce_feasibility_check.ipynb) | Audits `Real-CE` pairs and builds scene-disjoint train/val splits |
| [`03_lora_pilot_colab.ipynb`](notebooks/03_lora_pilot_colab.ipynb) | Initial 400-step pilot (`LoRA 2` vs. `LoRA 3`) |
| [`04_lora_sweep_and_2000step_colab.ipynb`](notebooks/04_lora_sweep_and_2000step_colab.ipynb) | Phase-2 $\lambda_{\text{cons}}$ sweep, FP32 gradient check, & 2,000-step curve |
| [`05_phase3_t499_and_maskonly_colab.ipynb`](notebooks/05_phase3_t499_and_maskonly_colab.ipynb) | Active-timestep gating (`t <= 499`) & mask-only consistency ablations |
| [`06_phase3_final_heldout_eval_colab.ipynb`](notebooks/06_phase3_final_heldout_eval_colab.ipynb) | Locked one-shot evaluation on `RealCE/val` & `RealSRVal` + 95% CIs |
| [`07_phase4_track1_drift_and_cosine_colab.ipynb`](notebooks/07_phase4_track1_drift_and_cosine_colab.ipynb) | `--lora-scale` (`0.75`) sweep, Cosine-LR diagnostic, & held-out `0.75` eval |
| [`08_phase4_track2_ccsr_baseline_colab.ipynb`](notebooks/08_phase4_track2_ccsr_baseline_colab.ipynb) | External `CCSR-v2` baseline inside an isolated `uv` Python 3.10 venv |

### 3. Local Setup (Evaluation, Stats & Blind User Study — No GPU Needed)
Use this on macOS/Linux/Windows to run RapidOCR scoring, image quality metrics, bootstrap CIs, or the blind human user-study scripts:

```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows PowerShell: .venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

*(Note: `requirements.txt` comes from macOS Apple Silicon; on Windows/CUDA machines, install a matching `torch` + `torchvision` build first from [pytorch.org](https://pytorch.org/get-started/locally/).)*

---

## Folder Guide

- `src/` — Core DoSSR compatibility helpers and text-masked consistency loss (`src/lora_text_loss.py`)
- `scripts/` — CLI runners for LoRA training, `CCSR-v2`, RapidOCR text evaluation, PSNR/SSIM/LPIPS, 95% CIs, and blind user-study generation/analysis
- `configs/` — YAML experiment configs and fixed evaluation seeds (`configs/seeds_10.yaml`)
- `notebooks/` — Step-by-step Colab notebooks (`01`–`08`)
- `data/` — Tracked bounding-box CSVs and leak-free `Real-CE` split manifest (`data/realce_splits_manifest.json`)
- `results/` — Tracked metric CSVs and summaries organized by phase (`phase1_baseline/`, `phase1_pilot/`, `phase2/`, `phase3/`)
- `docs/` — Cleanly grouped documentation:
  - `docs/paper/` — Springer LNCS paper (`main.tex`, `main.pdf`, figures & bibliography)
  - `docs/slides/` — 20-minute Beamer presentation (`final_presentation.tex`, `final_presentation.pdf`)
  - `docs/fact_sheets/` — Verified experimental data sheets (`Phase 1–4`)
  - `docs/guides/` — Environment setup, related work notes, & blind user-study plan
  - `docs/figures/` — Validation trajectory curve PNGs

---

## Report, Slides & Team

- **Final Paper (Springer LNCS, 19 pages):** [`docs/paper/main.tex`](docs/paper/main.tex) · [`docs/paper/main.pdf`](docs/paper/main.pdf)
- **Final Presentation (20 slides):** [`docs/slides/final_presentation.tex`](docs/slides/final_presentation.tex) · [`docs/slides/final_presentation.pdf`](docs/slides/final_presentation.pdf)
- **Blind User Study Plan:** [`docs/guides/team_plan_blind_user_study.md`](docs/guides/team_plan_blind_user_study.md)

**Team 1 (`LEMMEPASS`) — SC203 Scientific Methods (Class 25A02), University of Science, VNU-HCM**
- **Hoàng Nguyên Anh** (`25125002`) — Pipeline, GPU runs & LoRA infrastructure
- **Huỳnh Trần Gia Hân** (`25125042`) — Text annotation, qualitative crops & blind cards
- **Hồ Quang Minh** (`25125060`) — OCR calibration, loss design & user-study stats
- **Nguyễn Phan Minh Nhật** (`25125033`) — Whole-image metrics, figures, paper & slides
- **Mentor:** **Dr. Nguyễn Trọng Thuận**
