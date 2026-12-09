# Team Plan — Fast Blind Human User Study (Zero GPU)

**Owner:** Team 1 (`LEMMEPASS`) — Allocated to **Members 2, 3, and 4**  
**Motivation:** Supervisor feedback (Mr. Nghĩa) suggested adding blind human preference metrics alongside automated RapidOCR & LPIPS/PSNR/SSIM scores, especially to validate text readability where RapidOCR misses HR targets and cross-seed visual consistency against `Base DoSSR` and `CCSR-v2`.  
**GPU Required:** **None** (uses existing `10`-seed PNG outputs on `/content/drive/MyDrive/lemmepass/outputs/`).  
**Total Effort:** ~**2–3 hours** across Members 2–4 (+ one evening for collecting **25–40 external responses**).

---

## 1. Study Protocol & Scientific Rigor Rules

1. **Compact 3-Minute Format (`16` Visual Comparisons):**
   - **Screening Question (before Q01):** *"Are you an author of this SC203 project?"* (`No / Yes` — authors excluded automatically).
   - **Part 1 — Single-Run Text Legibility (`Q01`–`Q10`, `seed=42`):**
     Side-by-side anonymized `Option A` vs. `Option B` (+ upscaled `Input LR (4x)` on `RealSRVal`):
     - `4` boxes from `RealCE/val`: `Base DoSSR` vs. `LoRA 3 (s231, gamma=0.75)`
     - `2` boxes from `RealSRVal`: `Base DoSSR` vs. `LoRA 3 (s231, gamma=0.75)`
     - `2` boxes from `RealCE/val`: `CCSR-v2` vs. `LoRA 3 (s231, gamma=0.75)`
     - `2` boxes from `RealSRVal`: `CCSR-v2` vs. `LoRA 3 (s231, gamma=0.75)`
     - Choices: `Option A` | `About the same (Tie)` | `Option B`.
   - **Part 2 — Cross-Seed Consistency (`Q11`–`Q16`, `3` random seeds `42, 46, 48`):**
     Stacked `Row A (3 random runs)` vs. `Row B (3 random runs)`:
     - `2` boxes from `RealCE/val`: `Base DoSSR` vs. `LoRA 3 (s231, gamma=0.75)`
     - `1` box from `RealSRVal`: `Base DoSSR` vs. `LoRA 3 (s231, gamma=0.75)`
     - `3` boxes from `RealSRVal`: `CCSR-v2` vs. `LoRA 3 (s231, gamma=1.00)` (tests the `-16.92 pp*` OCR disagreement drop with human eyes)
     - Choices: `Row A` | `About the same (Tie)` | `Row B`.
2. **Non-Cherry-Picked Stratified Sampling (`--seed 42`):**
   Boxes are sampled deterministically across distinct scenes and text categories (`latin_only`, `numeric_or_date`, `border_touching`, plus HR-OCR-missed boxes where available) by [`scripts/build_blind_user_study.py`](../scripts/build_blind_user_study.py).
3. **Strict Double-Blinding:**
   - `A`/`B` order is randomized per item (`seed=42`) and stored solely in `results/user_study/blind_key.csv`.
   - Cards (`q01.png`..`q16.png`) contain zero model names or ground-truth transcripts.
4. **Target Sample & Statistical Reporting:**
   - Collect **`N = 25–40` external respondents** (classmates/friends outside the 4-person team = `400–640` total paired judgments).
   - Report **Win / Tie / Loss %**, **Non-Tie Win %**, **respondent-clustered 95% bootstrap CI (`2,000` resamples)**, **two-sided binomial sign-test $p$-value**, **mean majority agreement %**, and **Fleiss' $\kappa$** via [`scripts/analyze_blind_user_study.py`](../scripts/analyze_blind_user_study.py).

---

## 2. Three-Way Task Allocation & Exact Commands

### Member 2 — Huỳnh Trần Gia Hân (`25125042`): Generate Blind Cards (~45–60 min)
1. Open a **CPU Google Colab** runtime (no GPU needed) and mount Drive (`/content/drive/MyDrive/lemmepass`).
2. Pull branch `feat/baseline-runner`, verify with `--dry-run`, then generate the `16` blind cards:
   ```bash
   git clone -b feat/baseline-runner https://github.com/lemon4life/SC203.git /content/SC203
   cd /content/SC203
   python3 scripts/build_blind_user_study.py --dry-run
   python3 scripts/build_blind_user_study.py \
     --drive-base /content/drive/MyDrive/lemmepass \
     --output-dir results/user_study \
     --seed 42
   ```
   *(Optional: pass `--realce-lr-dir /path/to/RealCE_official_val_patches/val/LR` if staged locally.)*
3. Spot-check all 16 PNGs visually (`q01.png`..`q16.png`) so none are blank/corrupted.
4. Send `results/user_study/cards/` + `results/user_study/form_questions.md` to **Minh** to build the Google Form, and commit `results/user_study/cards/`, `results/user_study/blind_key.csv`, and `results/user_study/form_questions.md` to a feature branch (`feat/user-study-cards`). **Do NOT post `blind_key.csv` in any public survey chat.**

---

### Member 3 — Hồ Quang Minh (`25125060`): Collect Responses & Run Stats (~1 hr active)
1. Create a Google Form using `results/user_study/form_questions.md`:
   - Turn off email/name collection (anonymous) or ignore emails before saving CSV.
   - Add the author screening question (`No` / `Yes`), then `Q01`–`Q10` (`Option A` / `About the same (Tie)` / `Option B`), then `Q11`–`Q16` (`Row A` / `About the same (Tie)` / `Row B`), uploading `cards/q01.png`..`cards/q16.png`.
2. Share the link with classmates/friends outside the team until **`N >= 25` external responses** (target `30–40`).
3. Download responses as CSV (e.g. `responses_raw.csv`, drop timestamp/free-text personal columns if any → save anonymized CSV at `results/user_study/responses_anonymized.csv`).
4. Run statistical analysis locally (100% pure Python stdlib):
   ```bash
   python3 scripts/analyze_blind_user_study.py --dry-run
   python3 scripts/analyze_blind_user_study.py \
     --responses-csv results/user_study/responses_anonymized.csv \
     --blind-key results/user_study/blind_key.csv \
     --output-dir results/user_study
   ```
5. Send `results/user_study/user_study_summary.json` and `results/user_study/user_study_summary.md` to **Nhật** (and commit to `feat/user-study-stats`).

---

### Member 4 — Nguyễn Phan Minh Nhật (`25125033`): Sync Report, Emails & Slides (~45–60 min)
1. Wait for Minh's `results/user_study/user_study_summary.md`.
2. Update [`docs/final_report_lncs/main.tex`](final_report_lncs/main.tex):
   - Fill in real team & mentor email addresses (lines `48–49`, replacing `@placeholder.edu.vn`).
   - Add the compact **Blind Human Evaluation** table (from `user_study_summary.md`'s LaTeX snippet) and a 1-paragraph interpretation inside Section 5 (*Results and Discussion*), and remove "blind human user studies" from the Future Work list in Section 6 (*Conclusion*).
   - Recompile `main.pdf` cleanly (`pdflatex` + `bibtex` + `pdflatex` × 2) with zero overfull warnings.
3. Update [`docs/final_presentation.tex`](final_presentation.tex):
   - Add a 3-row summary block or bar summary on **Slide 13/18** (or insert a crisp **Human Evaluation** slide before Conclusions) and update Slide 19 Future Work; recompile `final_presentation.pdf`.
4. Send PR / ask Member 1 to merge into `feat/baseline-runner` and `main`.

---

## 3. Fast 24-Hour Timeline & Acceptance Checklist

- **Hour 0–1 (Hân):** Run `build_blind_user_study.py`, verify 16 cards + `blind_key.csv`, hand cards + `form_questions.md` to Minh.
- **Hour 1–2 (Minh):** Build & sanity-test Google Form (all 3 team members check once without submitting final bias, or answer `Yes` to author check), launch to external respondents.
- **Hour 2–20:** Reach **`N >= 25`** external responses.
- **Hour 20–22 (Minh):** Export CSV, run `analyze_blind_user_study.py`, share `user_study_summary.md`.
- **Hour 22–24 (Nhật):** Insert table/text into `main.tex` + `final_presentation.tex`, fill real emails, recompile both PDFs.

**Done Criteria:**
- [ ] `cards/q01.png`..`cards/q16.png` + `blind_key.csv` generated with `--seed 42` (`0` model labels leaked).
- [ ] `N >= 25` non-author external respondents collected.
- [ ] `user_study_summary.json` & `user_study_summary.md` generated cleanly.
- [ ] `main.pdf` and `final_presentation.pdf` recompiled with real emails and zero LaTeX errors.

---

## 4. Copy-Paste Assignment Messages

### Tiếng Việt (nhắn nhóm)
> Chào mọi người, mình đã chạy xong toàn bộ thí nghiệm GPU (Notebook 07 & 08 với `LoRA 3 scale=0.75` và baseline `CCSR-v2`) và cập nhật số liệu vào report + slide rồi. Còn phần **Blind User Study** theo góp ý của anh Nghĩa (không cần GPU, làm trong ~1 ngày), mình chia 3 bạn phụ trách nhé (chi tiết lệnh chạy từng bước ở `docs/team_plan_blind_user_study.md` trên nhánh `feat/baseline-runner`):
> - **Gia Hân (`Member 2`):** Mở Colab CPU (mount Drive `lemmepass`), kéo `feat/baseline-runner` và chạy `python3 scripts/build_blind_user_study.py` để tự động xuất `16` ảnh blind (`q01..q16.png` — 10 câu độ rõ chữ + 6 câu độ ổn định 3 seed) và `blind_key.csv`. Kiểm tra ảnh ổn rồi gửi thư mục `cards/` + `form_questions.md` cho Minh (nhớ giữ kín `blind_key.csv`).
> - **Quang Minh (`Member 3`):** Dựa vào `form_questions.md` tạo Google Form (`Option A / Tie / Option B`, kèm câu hỏi lọc `"Are you an author?"`), gửi bạn bè ngoài nhóm làm để lấy tối thiểu **25–30 phản hồi** (~3 phút/người). Chốt form xong tải CSV chạy `python3 scripts/analyze_blind_user_study.py` để ra Win/Tie/Loss %, `95% CI`, `p-value` và gửi bảng tóm tắt cho Nhật.
> - **Minh Nhật (`Member 4`):** Nhận bảng kết quả từ Minh để chèn vào `docs/final_report_lncs/main.tex` và `docs/final_presentation.tex`, đồng thời điền email thật của cả nhóm + thầy Thuận vào `main.tex` (dòng 48–49) rồi compile lại PDF.

### English (team chat)
> Hey team — I've finished all GPU experiments (Notebooks 07 & 08 with `LoRA 3 scale=0.75` and `CCSR-v2`) and synced the results into the paper and slides. For the remaining **blind human user study** (Mr. Nghia's suggestion, zero GPU needed, ~2–3h total across the team), here is the split (exact commands in `docs/team_plan_blind_user_study.md` on `feat/baseline-runner`):
> - **Han (`Member 2`):** Run `scripts/build_blind_user_study.py` on Free Colab CPU (Drive mounted) to deterministically generate the 16 anonymized A/B image cards (`q01..q16.png`: 10 legibility + 6 multi-seed consistency), `form_questions.md`, and `blind_key.csv`. Verify the PNGs and send `cards/` + `form_questions.md` to Minh (keep `blind_key.csv` private until form closes).
> - **Minh (`Member 3`):** Build the 16-question Google Form from `form_questions.md` (with the author screening question), collect **25–40 external responses** (~3 min/person), export CSV, run `scripts/analyze_blind_user_study.py` for Win/Tie/Loss %, sign-test $p$-values, 95% CIs & Fleiss' $\kappa$, and send `user_study_summary.md` to Nhat.
> - **Nhat (`Member 4`):** Add Minh's human-eval table/paragraph to `docs/final_report_lncs/main.tex` and `docs/final_presentation.tex`, replace the placeholder emails in `main.tex` (lines 48–49) with real team + mentor emails, and recompile both PDFs.
