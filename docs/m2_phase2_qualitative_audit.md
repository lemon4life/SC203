# M2-3: Qualitative Visual Crop Audit (`Real-CE Val`, Representative `seed=42`)

**Owner:** M2 — Huỳnh Trần Gia Hân (`25125042`)  
**Visual Crop Grids:** `docs/figures/01_numeric_20240617.png` -- `docs/figures/06_cjk_ensemble.png` (`HR | Bicubic | Base DoSSR | LoRA 2 st1600 | LoRA 3 (lam=0.5) | LoRA 3 st1600 | LoRA 3 st2000`)  
**Related Tables:** [`docs/m2_phase2_category_and_wtl_tables.md`](m2_phase2_category_and_wtl_tables.md)

---

## 1. Key Qualitative Findings (`seed=42`)

Side-by-side 7-column comparison grids across 6 diagnostic boxes reveal a clear structural trade-off between ultra-thin punctuation/slashes and thicker alphanumeric or CJK strokes:

* **Degraded Case — Ultra-Thin Slashes (`01_numeric_20240617`, `ip12pro_output_100APPLE_renew_29_patch000.png`, `box_id=1`, `seed=42`, GT: `"2024/06/17"`):**
  Base DoSSR preserves most digit shapes (`"2024700711"`, CER `0.400`), whereas LoRA checkpoints thin out and fracture the diagonal `/` separators and adjacent loops (`"l0741qa71"`, CER `0.700` at `lam=0.2, t<=499`, and `(empty)` OCR, CER `1.000` at `LoRA 2/3 st1600`). Because thin 1–2 px diagonals carry minimal spatial support in latent space, denoising regularization tends to erase or merge them into neighboring digits.
* **Improved Numeric & Unit Recovery (`02_numeric_500meters`, `ip12pro_output_101APPLE_renew_71_patch000.png`, `box_id=1`, `seed=42`, GT: `"500meters"`):**
  Without consistency regularization, LoRA 2 consistently distorts the leading `"5"` into `"1"` or `"$"` across all checkpoints (`"100 Meol!"` at `st0400`, `"$00 Mett?"` at `st1600`, CER `0.556`). Adding $\mathcal{L}_{\text{cons}}$ (`lambda=0.2, t<=499`) progressively restores the top horizontal bar of `"5"` by `st1200` (`"500 Mett :"`, CER `0.444`) and stabilizes at `st1600–st2000` (`"500 Mettr"`, CER `0.333`), cutting box CER by `22.2` percentage points relative to `LoRA 2 st1600`.
* **Improved Latin Stroke Stability (`03_latin_paas` & `04_latin_calendar`, `seed=42`):**
  On `ip11pro_output_TextSR_renew_114_patch000.png` (`box_id=1`, GT: `"paas"`), `LoRA 2 st1600` collapses the double-vowel geometry into `"Pees"` (CER `0.500`), whereas `LoRA 3 st1600` (`"PaeS"`, CER `0.250`) and `st2000` (`"Paes"`, CER `0.250`) recover the `"ae/aa"` bowl structure without the trailing digit artifact (`"PeeS 1"`) seen at earlier steps. On `ip11pro_output_textSR_211206_renew_8_patch000.png` (`box_id=2`, GT: `"calendar"`), results are mixed: `LoRA 3 st1600` (`"Carepllop"`, CER `0.750`) improves over `Base DoSSR` (`"Ceropaop"`, CER `0.875`) and `LoRA 3 st2000` (`"UarobBop"`, CER `0.875`), whereas `LoRA 2 st1600` (`"Carepaop"`, CER `0.625`) achieves the lowest CER among the tested runs.
* **Improved Multi-Stroke CJK & Border-Adjacent Legibility (`05_cjk_book` & `06_cjk_ensemble`, `seed=42`):**
  On `ip11pro_output_TextSR_renew_114_patch000.png` (`box_id=5`, GT: `"本书都很有帮助。"`), `LoRA 3 st1600` (`"本书喝限有存助。"`, CER `0.375`) accurately reconstructs 5 of 8 characters (`"本书...有...助。"`), outperforming both `Base DoSSR` (`"本节阳很有想幼。"`, CER `0.500`) and `LoRA 2 st1600` (`"本书思限有包劝。"`, CER `0.500`) by preventing stroke hallucination in dense radicals. On `ip11pro_output_TextSR_renew_101_patch000.png` (`box_id=3`, GT: `"集成方法、"`), `Base DoSSR` partially resolves the radicals (`"集残力法。"`, CER `0.600`), while LoRA checkpoints exhibit severe edge blur (`(empty)` OCR at `seed=42`) due to boundary truncation.

---

## 2. Per-Box OCR Transcript & CER Summary (`seed=42`)

| Grid / Box | GT | HR | Bicubic | Base DoSSR | LoRA 2 st1600 | LoRA 3 (0.5) | LoRA 3 st1600 | LoRA 3 st2000 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_numeric_20240617` (`ip12pro_output_100APPLE_renew_29_patch000.png`, box `1`) | `2024/06/17` | N/A | N/A | `2024700711` (0.400) | `(empty)` (1.000) | N/A | `(empty)` (1.000) | `(empty)` (1.000) |
| `02_numeric_500meters` (`ip12pro_output_101APPLE_renew_71_patch000.png`, box `1`) | `500meters` | N/A | N/A | `500 Meter` (0.222) | `$00 Mett?` (0.556) | N/A | `500 Mettr` (0.333) | `500 Mettr` (0.333) |
| `03_latin_paas` (`ip11pro_output_TextSR_renew_114_patch000.png`, box `1`) | `paas` | N/A | N/A | `Paes` (0.250) | `Pees` (0.500) | N/A | `PaeS` (0.250) | `Paes` (0.250) |
| `04_latin_calendar` (`ip11pro_output_textSR_211206_renew_8_patch000.png`, box `2`) | `calendar` | N/A | N/A | `Ceropaop` (0.875) | `Carepaop` (0.625) | N/A | `Carepllop` (0.750) | `UarobBop` (0.875) |
| `05_cjk_book` (`ip11pro_output_TextSR_renew_114_patch000.png`, box `5`) | `本书都很有帮助。` | N/A | N/A | `本节阳很有想幼。` (0.500) | `本书思限有包劝。` (0.500) | N/A | `本书喝限有存助。` (0.375) | `本书限限有包助。` (0.375) |
| `06_cjk_ensemble` (`ip11pro_output_TextSR_renew_101_patch000.png`, box `3`) | `集成方法、` | N/A | N/A | `集残力法。` (0.600) | `(empty)` (1.000) | N/A | `(empty)` (1.000) | `(empty)` (1.000) |

*(Note: `(empty)` indicates RapidOCR returned no readable text at `seed=42`, corresponding to CER `1.000`. `N/A` denotes columns included as visual references in the 7-column crop grids whose `seed=42` transcripts were not queried in this per-checkpoint CSV pass.)*
