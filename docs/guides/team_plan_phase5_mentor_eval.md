# Phase 5 Mentor Checklist — 4-Way Parallel Execution Plan

**Update from Mr. Thuận (2026-12-10):**
- **User study skipped:** Unless we recruit `30–50` users, skip the human user study and put 100% effort into the remaining technical checks below.
- **Notebook to open on Colab:** [`notebooks/09_phase5_mentor_matched_scale0p75_and_s777_colab.ipynb`](../../notebooks/09_phase5_mentor_matched_scale0p75_and_s777_colab.ipynb) (branch `main` of `lemon4life/text-stable-dossr`).

---

## 1. Zero-Conflict 4-Member GPU Allocation

All 4 teammates mount `/content/drive/MyDrive/lemmepass`, run **`CELL 01`** and **`CELL 02`**, and then run **ONLY their assigned cell**. Every cell writes to a separate output folder under `outputs/p5-heldout-...` and `results_phase5_mentor/`, so all 4 can run simultaneously on separate Colab accounts without colliding.

| Member | Notebook 09 Cells | Task | Est. Time (L4) | Free T4 OK? |
| :--- | :--- | :--- | :---: | :---: |
| **Gia Hân (M2)** | `01 -> 02 -> CELL 03` | Held-out eval (`RealSRVal` + `RealCE/val`, `10` seeds) of `LoRA 1 (s231, st1600)` @ `lora_scale = 0.75` | `~2.2 hr` | Yes (`~4.5 hr`, ~7.3 GiB) |
| **Quang Minh (M3)** | `01 -> 02 -> CELL 04` | Held-out eval (`RealSRVal` + `RealCE/val`, `10` seeds) of `LoRA 2 (s231, st1600)` @ `lora_scale = 0.75` | `~2.2 hr` | Yes (`~4.5 hr`, ~7.3 GiB) |
| **Minh Nhật (M4)** | `01 -> 02 -> CELL 05` | Held-out eval (`RealSRVal` + `RealCE/val`, `10` seeds) of `LoRA 3 Mask (s777, st1200)` @ `lora_scale = 0.75` | `~2.2 hr` | Yes (`~4.5 hr`, ~7.3 GiB) |
| **Hoàng Anh (M1 / Lead)** | `01 -> 02 -> CELL 06 -> CELL 07 -> CELL 08` | Train `LoRA 2 (seed=777, t<=499, const lr=1e-4, 2000 st)` + Val30 select + held-out eval @ `0.75`; `CCSR-v2` VRAM probe (~2 min); final `CELL 08` aggregation | `~5.3 hr` | Yes (`~8.0 GiB` VRAM, longer wall time) |

*Resume rule:* All training and 10-seed inference calls use `SKIP_EXISTING = True` and save every seed/checkpoint directly to Drive. If Colab disconnects, reconnect, re-run `CELL 01 -> CELL 02`, and re-run your assigned cell — it skips completed seeds and continues automatically.

---

## 2. Ready-to-Send Short Vietnamese Messages for Teammates

### Tin nhắn chung gửi nhóm (đã chốt skip User Study)
> Mọi người ơi, thầy Thuận vừa duyệt xong feedback: **bỏ qua phần User Study** luôn rồi (chỉ làm khi có 30–50 người), nên 3 bạn khỏi cần làm form/cards nữa nha!
>
> Thay vào đó mình chia nhau chạy song song nốt **Notebook 09** (`notebooks/09_phase5_mentor_matched_scale0p75_and_s777_colab.ipynb` trên branch `main`) để lấy đủ bảng `lora_scale = 0.75` cho `LoRA 1/2/3` và `seed = 777`. Mỗi người mở Colab (T4 hay L4 đều chạy được), chạy `CELL 01` + `CELL 02` xong chỉ bấm **đúng cell của mình** thôi, xong hết thì nhắn mình nha (khoảng ~2.2 tiếng trên L4 hoặc ~4.5 tiếng trên T4, ngắt giữa chừng chạy lại vẫn tự resume từ Drive):
> - **Gia Hân:** chạy `CELL 03` (`LoRA 1 s231 @ 0.75`)
> - **Quang Minh:** chạy `CELL 04` (`LoRA 2 s231 @ 0.75`)
> - **Minh Nhật:** chạy `CELL 05` (`LoRA 3 s777 @ 0.75`)
> - **Hoàng Anh:** chạy `CELL 06 + 07` (`train LoRA 2 s777 + eval @ 0.75 + CCSR VRAM probe`) rồi chốt `CELL 08` tổng hợp.

---

## 3. What `CELL 08` Produces for the Final Report Update
Once all 4 runs finish and someone runs `CELL 08`:
- `results_phase5_mentor/phase5_stability_realce_val.{json,md}`
- `results_phase5_mentor/phase5_stability_realsrval.{json,md}`
- `results_phase5_mentor/ccsr_vram_and_timing_probe.json`
- `results_phase5_mentor/val30_l2_s777/p5_lora2_s777_val_selection.json`
- All paired 95% scene-clustered bootstrap CIs comparing `LoRA 3` vs `LoRA 1`, `LoRA 2`, `Base DoSSR`, and `CCSR-v2` at matched `lora_scale = 0.75` across both `seed = 231` and `seed = 777` (including `All-10 Correct`, `All-10 Unanimous Wrong`, and `Empty OCR`).
