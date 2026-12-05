#!/usr/bin/env python3
"""Controlled LoRA pilot training runner (LoRA 1 / LoRA 2 / LoRA 3) for DoSSR.

Trains LoRA adapters on paired Real-CE (LR, HR, mask) data with:
- Paired data loading bypassing RealESRGANBatchTransform._dequeue_and_enqueue
- Empty prompt conditioning ("") matching baseline finding
- Shared seed / noise-draw loop across LoRA 2 (weighted text L1) and LoRA 3 (+ cross-noise consistency)
- Two-pass exact chain-rule backward for K=2 noise samples
- Peak VRAM and s/step logging to lora_train_log.csv and lora_run_manifest.json
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import csv
from datetime import datetime, timezone
import importlib
import json
import math
from pathlib import Path
import random
import statistics
import sys
import tempfile
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.lora_text_loss import (  # noqa: E402
    boxes_to_hr_mask,
    compute_consistency_l1,
    downsample_mask_to_latent,
    get_lora_parameters,
    inject_lora_adapters,
    load_lora_state_dict,
    run_two_noise_step,
    save_lora_state_dict,
)


AUTHOR_OPENCLIP_CHECKPOINT = Path(
    "/group/ossmodelzoo/qinpecui/downloads/open_clip_pytorch_model.bin"
)


def seed_everything_deterministic(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch deterministically across runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_boxes_index(boxes_csv: Path | None) -> dict[str, list[tuple[float, float, float, float]]]:
    """Load optional OCR/text bounding boxes keyed by image name and stem."""
    index: dict[str, list[tuple[float, float, float, float]]] = {}
    if boxes_csv is None or not boxes_csv.is_file():
        return index
    with boxes_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            image_ref = row.get("image", "").strip()
            if not image_ref:
                continue
            try:
                x = float(row["x"])
                y = float(row["y"])
                w = float(row["w"])
                h = float(row["h"])
            except (KeyError, TypeError, ValueError):
                continue
            if w <= 0.0 or h <= 0.0:
                continue
            box = (x, y, w, h)
            name = Path(image_ref).name
            stem = Path(image_ref).stem
            index.setdefault(name, []).append(box)
            if stem != name:
                index.setdefault(stem, []).append(box)
    return index


class PairedRealCEDataset(Dataset):
    """Paired (LR, HR, mask) dataset reading a split manifest CSV directly."""

    def __init__(
        self,
        manifest_csv: Path,
        *,
        boxes_csv: Path | None = None,
        image_size: int = 512,
        sr_scale: int = 4,
        split_filter: str = "train",
        seed: int = 231,
    ) -> None:
        super().__init__()
        if not manifest_csv.is_file():
            raise FileNotFoundError(f"Training manifest CSV not found: {manifest_csv}")
        with manifest_csv.open("r", encoding="utf-8", newline="") as handle:
            rows = [
                r for r in csv.DictReader(handle) if r.get("split", "").strip() == split_filter
            ]
        if not rows:
            raise ValueError(
                f"No rows with split=={split_filter!r} found in {manifest_csv}"
            )
        self.samples: list[dict[str, str]] = []
        for row in rows:
            lr_p = Path(row["lr_path"]).expanduser()
            hr_p = Path(row["hr_path"]).expanduser()
            if not lr_p.is_file() or not hr_p.is_file():
                raise FileNotFoundError(
                    f"Missing paired file for pair_id={row.get('pair_id')}: lr={lr_p}, hr={hr_p}"
                )
            self.samples.append(row)

        self.boxes_index = load_boxes_index(boxes_csv)
        self.image_size = int(image_size)
        self.sr_scale = int(sr_scale)
        self.seed = int(seed)
        self.bicubic_resample = getattr(getattr(Image, "Resampling", Image), "BICUBIC")

    def __len__(self) -> int:
        return len(self.samples)

    def _lookup_boxes(self, lr_path: Path, hr_path: Path, pair_id: str) -> list[tuple[float, float, float, float]]:
        for key in (
            hr_path.name,
            hr_path.stem,
            lr_path.name,
            lr_path.stem,
            pair_id,
            Path(pair_id).name,
        ):
            if key in self.boxes_index:
                return self.boxes_index[key]
        return []

    def __getitem__(self, idx: int) -> dict[str, Any]:
        row = self.samples[idx]
        lr_path = Path(row["lr_path"]).expanduser()
        hr_path = Path(row["hr_path"]).expanduser()
        lr_im = Image.open(lr_path).convert("RGB")
        hr_im = Image.open(hr_path).convert("RGB")

        hr_w, hr_h = hr_im.size
        lr_w, lr_h = lr_im.size
        if (hr_w, hr_h) != (lr_w * self.sr_scale, lr_h * self.sr_scale):
            raise ValueError(
                f"Scale mismatch for {row.get('pair_id')}: HR={hr_im.size}, LR={lr_im.size}, scale={self.sr_scale}"
            )
        if hr_w < self.image_size or hr_h < self.image_size:
            raise ValueError(
                f"Image {hr_path} ({hr_im.size}) smaller than target crop ({self.image_size})"
            )

        boxes = self._lookup_boxes(lr_path, hr_path, row.get("pair_id", ""))
        if hr_w != self.image_size or hr_h != self.image_size:
            crop_rng = random.Random(self.seed + idx)
            max_left_lr = (hr_w - self.image_size) // self.sr_scale
            max_top_lr = (hr_h - self.image_size) // self.sr_scale
            left_lr = crop_rng.randint(0, max_left_lr)
            top_lr = crop_rng.randint(0, max_top_lr)
            lr_patch_sz = self.image_size // self.sr_scale
            lr_im = lr_im.crop((left_lr, top_lr, left_lr + lr_patch_sz, top_lr + lr_patch_sz))
            left_hr = left_lr * self.sr_scale
            top_hr = top_lr * self.sr_scale
            hr_im = hr_im.crop((left_hr, top_hr, left_hr + self.image_size, top_hr + self.image_size))
            boxes = [(x - left_hr, y - top_hr, w, h) for (x, y, w, h) in boxes]

        lr_up = lr_im.resize((self.image_size, self.image_size), resample=self.bicubic_resample)

        hr_arr = np.asarray(hr_im, dtype=np.float32) / 127.5 - 1.0
        hint_arr = np.asarray(lr_up, dtype=np.float32) / 255.0
        mask_hr = boxes_to_hr_mask(
            boxes, height=self.image_size, width=self.image_size, dtype=torch.float32
        ).squeeze(0)

        return {
            "jpg": torch.from_numpy(hr_arr),
            "hint": torch.from_numpy(hint_arr),
            "txt": "",
            "mask_hr": mask_hr,
            "pair_id": row.get("pair_id", hr_path.stem),
        }


def _patch_dossr_gradient_checkpointing(dossr_root: Path | None = None) -> int:
    """Wrap DoSSR's ldm checkpoint() so frozen base params do not break autograd.grad."""
    if dossr_root is not None:
        dossr_str = str(dossr_root.expanduser().resolve())
        if dossr_str not in sys.path:
            sys.path.insert(0, dossr_str)

    import ldm.modules.diffusionmodules.util as ldm_util

    target_modules: list[Any] = [ldm_util]
    for mod_name in ("ldm.modules.diffusionmodules.openaimodel", "ldm.modules.attention"):
        try:
            target_modules.append(importlib.import_module(mod_name))
        except ImportError:
            pass

    if getattr(ldm_util.checkpoint, "_sc203_trainable_patched", False):
        for mod in target_modules:
            if hasattr(mod, "checkpoint"):
                setattr(mod, "checkpoint", ldm_util.checkpoint)
        return len(target_modules)

    orig_checkpoint = ldm_util.checkpoint

    def _checkpoint_trainable_only(func, inputs, params, flag):
        trainable_params = [p for p in params if getattr(p, "requires_grad", False)]
        return orig_checkpoint(func, inputs, trainable_params, flag)

    _checkpoint_trainable_only._sc203_trainable_patched = True  # type: ignore[attr-defined]
    for mod in target_modules:
        if hasattr(mod, "checkpoint"):
            setattr(mod, "checkpoint", _checkpoint_trainable_only)
    return len(target_modules)


def load_dossr_for_lora(
    *,
    dossr_root: Path,
    model_config: Path,
    checkpoint: Path,
    device: str,
    rank: int,
    alpha: float,
) -> torch.nn.Module:
    """Instantiate ControlLDM, load strict DoSSR weights, and inject trainable LoRA."""
    dossr_str = str(dossr_root.expanduser().resolve())
    if dossr_str not in sys.path:
        sys.path.insert(0, dossr_str)

    import open_clip
    from omegaconf import OmegaConf
    from utils.common import instantiate_from_config, load_state_dict

    orig_create = open_clip.create_model_and_transforms

    def _safe_create(*call_args: Any, **call_kwargs: Any) -> Any:
        if (
            call_kwargs.get("pretrained") == str(AUTHOR_OPENCLIP_CHECKPOINT)
            and not AUTHOR_OPENCLIP_CHECKPOINT.is_file()
        ):
            call_kwargs["pretrained"] = None
        return orig_create(*call_args, **call_kwargs)

    open_clip.create_model_and_transforms = _safe_create
    try:
        cfg = OmegaConf.load(str(model_config.expanduser().resolve()))
        model = instantiate_from_config(cfg)
    finally:
        open_clip.create_model_and_transforms = orig_create

    _patch_dossr_gradient_checkpointing(dossr_root)

    ckpt_path = str(checkpoint.expanduser().resolve())
    try:
        ckpt_state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt_state = torch.load(ckpt_path, map_location="cpu")
    load_state_dict(model, ckpt_state, strict=True)

    model = model.to(device)
    model.eval()
    inject_lora_adapters(model, rank=rank, alpha=alpha)
    return model


def run_controlldm_fp32_grad_check(
    model: Any,
    *,
    device: str,
    alpha_text: float = 5.0,
    lambda_cons: float = 0.2,
    alpha_cons_text: float = 5.0,
    cons_mask_only: bool = False,
    latent_size: int = 32,
    seed: int = 231,
) -> dict[str, Any]:
    """Compare two-pass chain-rule backward vs simultaneous two-branch backward in FP32 on ControlLDM.

    Preserves all model weights, RNG states, and CUDA peak memory stats for subsequent training.
    """
    from src.lora_text_loss import _build_text_weight_map

    py_state = random.getstate()
    np_state = np.random.get_state()
    cpu_rng_state = torch.get_rng_state()
    cuda_rng_state = torch.cuda.get_rng_state_all() if (device.startswith("cuda") and torch.cuda.is_available()) else None

    lora_params = get_lora_parameters(model)
    saved_weights = [p.detach().clone() for p in lora_params]

    try:
        seed_everything_deterministic(seed + 999)
        # Temporarily perturb lora_B so both lora_A and lora_B carry non-zero gradients
        for name, mod in model.named_modules():
            if hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
                with torch.no_grad():
                    mod.lora_A.add_(torch.randn_like(mod.lora_A) * 0.01)
                    mod.lora_B.add_(torch.randn_like(mod.lora_B) * 0.01)

        c_crossattn = torch.randn((1, 77, 1024), device=device, dtype=torch.float32)
        c_latent = torch.randn((1, 4, latent_size, latent_size), device=device, dtype=torch.float32)
        cond = {"c_crossattn": [c_crossattn], "c_latent": [c_latent], "c_preprocess": [c_latent]}
        x_hr_lat = torch.randn((1, 4, latent_size, latent_size), device=device, dtype=torch.float32)
        mask_lat = (torch.rand((1, 1, latent_size, latent_size), device=device) > 0.6).float()
        t = torch.tensor([250], device=device, dtype=torch.long)
        noise_a = torch.randn_like(x_hr_lat)
        noise_b = torch.randn_like(x_hr_lat)

        model.zero_grad(set_to_none=True)
        p_a_j = model.predict_x0_out_mix(x_hr_lat, c_latent, cond, t, noise=noise_a).float()
        p_b_j = model.predict_x0_out_mix(x_hr_lat, c_latent, cond, t, noise=noise_b).float()
        w_rec = _build_text_weight_map(mask_lat, alpha_text)
        cons_term = compute_consistency_l1(
            p_a_j,
            p_b_j,
            mask_lat,
            alpha_cons_text=alpha_cons_text,
            cons_mask_only=cons_mask_only,
        )
        joint_loss = (
            0.5 * (w_rec * (p_a_j - x_hr_lat).abs()).mean()
            + 0.5 * (w_rec * (p_b_j - x_hr_lat).abs()).mean()
            + float(lambda_cons) * cons_term
        )
        joint_loss.backward()
        joint_loss_val = float(joint_loss.detach().item())
        joint_grads = [
            p.grad.detach().float().cpu().clone() if p.grad is not None else torch.zeros_like(p, device="cpu", dtype=torch.float32)
            for p in lora_params
        ]
        del p_a_j, p_b_j, joint_loss

        model.zero_grad(set_to_none=True)
        tp_stats = run_two_noise_step(
            lambda eps: model.predict_x0_out_mix(x_hr_lat, c_latent, cond, t, noise=eps).float(),
            x_hr_lat,
            mask_lat,
            noise_a,
            noise_b,
            alpha_text=alpha_text,
            lambda_cons=lambda_cons,
            alpha_cons_text=alpha_cons_text,
            cons_mask_only=cons_mask_only,
            loss_scale=1.0,
            cons_active=True,
        )
        twopass_grads = [
            p.grad.detach().float().cpu().clone() if p.grad is not None else torch.zeros_like(p, device="cpu", dtype=torch.float32)
            for p in lora_params
        ]

        max_diff = 0.0
        sum_diff = 0.0
        n_elem = 0
        joint_sq = 0.0
        diff_sq = 0.0
        n_nonzero = 0
        for gj, gt in zip(joint_grads, twopass_grads):
            if float(gj.abs().max().item()) > 0.0:
                n_nonzero += 1
            d = (gj - gt).abs()
            max_diff = max(max_diff, float(d.max().item()))
            sum_diff += float(d.double().sum().item())
            n_elem += int(d.numel())
            joint_sq += float(gj.double().pow(2).sum().item())
            diff_sq += float((gj.double() - gt.double()).pow(2).sum().item())

        joint_norm = math.sqrt(joint_sq)
        diff_norm = math.sqrt(diff_sq)
        rel_l2 = diff_norm / joint_norm if joint_norm > 0.0 else diff_norm
        return {
            "precision": "fp32",
            "cons_mask_only": bool(cons_mask_only),
            "latent_size": latent_size,
            "num_lora_tensors": len(lora_params),
            "nonzero_grad_tensors": n_nonzero,
            "num_lora_elements": n_elem,
            "joint_loss": joint_loss_val,
            "twopass_loss": tp_stats["total_loss"],
            "loss_abs_diff": abs(joint_loss_val - tp_stats["total_loss"]),
            "max_abs_grad_diff": max_diff,
            "mean_abs_grad_diff": sum_diff / max(1, n_elem),
            "rel_l2_grad_diff": rel_l2,
            "joint_grad_l2_norm": joint_norm,
        }
    finally:
        with torch.no_grad():
            for p, orig in zip(lora_params, saved_weights):
                p.copy_(orig)
        model.zero_grad(set_to_none=True)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(cpu_rng_state)
        if cuda_rng_state is not None:
            torch.cuda.set_rng_state_all(cuda_rng_state)


def resolve_variant_hyperparams(
    variant: str,
    alpha_text: float,
    lambda_cons: float,
    alpha_cons_text: float,
) -> tuple[float, float, float]:
    """Validate and enforce variant-specific loss hyperparameters."""
    if variant == "lora1":
        return 1.0, 0.0, 1.0
    if variant == "lora2":
        if alpha_text <= 1.0:
            raise ValueError(f"lora2 requires alpha_text > 1.0, got {alpha_text}")
        return float(alpha_text), 0.0, float(alpha_cons_text)
    if variant == "lora3":
        if alpha_text <= 1.0:
            raise ValueError(f"lora3 requires alpha_text > 1.0, got {alpha_text}")
        if lambda_cons <= 0.0:
            raise ValueError(f"lora3 requires lambda_cons > 0.0, got {lambda_cons}")
        return float(alpha_text), float(lambda_cons), float(alpha_cons_text)
    raise ValueError(f"Unsupported variant: {variant}")


def compute_step_lr(
    step: int,
    max_steps: int,
    base_lr: float,
    *,
    lr_scheduler: str = "constant",
    warmup_steps: int = 0,
    min_lr: float = 1e-6,
) -> float:
    """Compute optimizer learning rate for 1-indexed step under constant or warmup+cosine decay."""
    if lr_scheduler not in ("constant", "cosine"):
        raise ValueError(f"Unsupported lr_scheduler: {lr_scheduler!r}")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}")
    if min_lr < 0.0:
        raise ValueError(f"min_lr must be non-negative, got {min_lr}")
    base_lr_f = float(base_lr)
    min_lr_f = float(min_lr)
    if warmup_steps > 0 and step <= warmup_steps:
        return base_lr_f * (float(step) / float(warmup_steps))
    if lr_scheduler == "constant":
        return base_lr_f
    denom = max(1, int(max_steps) - int(warmup_steps))
    progress = min(1.0, max(0.0, float(step - warmup_steps) / float(denom)))
    return min_lr_f + 0.5 * (base_lr_f - min_lr_f) * (1.0 + math.cos(math.pi * progress))


def run_training_loop(
    *,
    model: Any,
    dataloader: DataLoader,
    output_dir: Path,
    variant: str,
    rank: int,
    alpha: float,
    lr: float,
    max_steps: int,
    grad_accum: int,
    num_noise_samples: int,
    alpha_text: float,
    lambda_cons: float,
    alpha_cons_text: float,
    cons_mask_only: bool = False,
    sample_t_min: int = 0,
    sample_t_max: int | None = None,
    cons_t_min: int = 0,
    cons_t_max: int | None = None,
    lr_scheduler: str = "constant",
    warmup_steps: int = 0,
    min_lr: float = 1e-6,
    weight_decay: float = 0.0,
    seed: int,
    device: str,
    precision: str,
    log_every: int,
    save_every: int,
    config_meta: dict[str, Any],
    fp32_grad_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run controlled gradient-accumulated LoRA training and emit logs, weights, and manifest."""
    if num_noise_samples != 2:
        raise ValueError(
            f"Controlled pilot fixes num_noise_samples == 2, got {num_noise_samples}"
        )
    if lr_scheduler not in ("constant", "cosine"):
        raise ValueError(f"Unsupported lr_scheduler: {lr_scheduler!r}")
    if warmup_steps < 0:
        raise ValueError(f"warmup_steps must be non-negative, got {warmup_steps}")
    if min_lr < 0.0:
        raise ValueError(f"min_lr must be non-negative, got {min_lr}")
    if weight_decay < 0.0:
        raise ValueError(f"weight_decay must be non-negative, got {weight_decay}")
    alpha_text_val, lambda_cons_val, alpha_cons_val = resolve_variant_hyperparams(
        variant, alpha_text, lambda_cons, alpha_cons_text
    )
    model_num_t = int(getattr(model, "num_timesteps", 1000))
    sample_t_min_val = max(0, int(sample_t_min))
    sample_t_max_val = (model_num_t - 1) if sample_t_max is None else int(sample_t_max)
    if sample_t_min_val > sample_t_max_val or sample_t_max_val >= model_num_t:
        raise ValueError(
            f"Invalid sample_t window [{sample_t_min_val}, {sample_t_max_val}] for num_timesteps={model_num_t}"
        )
    cons_t_min_val = max(0, int(cons_t_min))
    cons_t_max_val = (model_num_t - 1) if cons_t_max is None else int(cons_t_max)
    if cons_t_min_val > cons_t_max_val:
        raise ValueError(
            f"cons_t_min ({cons_t_min_val}) cannot exceed cons_t_max ({cons_t_max_val})"
        )

    seed_everything_deterministic(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    lora_params = get_lora_parameters(model)
    trainable_params = sum(int(p.numel()) for p in lora_params)
    if trainable_params == 0:
        raise RuntimeError("No trainable LoRA parameters found on model")

    total_expected_minibatches = max_steps * grad_accum
    print(
        f"[{variant}] Start training: max_steps={max_steps} optimizer updates x grad_accum={grad_accum} "
        f"= {total_expected_minibatches} minibatches ({total_expected_minibatches * num_noise_samples} noise forwards) | "
        f"alpha_text={alpha_text_val} | lambda_cons={lambda_cons_val} | cons_mask_only={bool(cons_mask_only)} | "
        f"lr={lr} ({lr_scheduler}, warmup={warmup_steps}, min_lr={min_lr}, wd={weight_decay}) | "
        f"sample_t_window=[{sample_t_min_val}, {sample_t_max_val}] | "
        f"cons_t_window=[{cons_t_min_val}, {cons_t_max_val}] | seed={seed} | precision={precision}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(lora_params, lr=lr, weight_decay=float(weight_decay))
    use_amp = device.startswith("cuda") and precision == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    data_iter = iter(dataloader)
    log_rows: list[dict[str, Any]] = []
    step_times: list[float] = []
    all_sampled_t: list[int] = []
    total_minibatches = 0
    total_cons_active_minibatches = 0

    for step in range(1, max_steps + 1):
        current_lr = compute_step_lr(
            step,
            max_steps,
            lr,
            lr_scheduler=lr_scheduler,
            warmup_steps=warmup_steps,
            min_lr=min_lr,
        )
        for group in optimizer.param_groups:
            group["lr"] = current_lr
        optimizer.zero_grad(set_to_none=True)
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        t_start = time.monotonic()

        accum_metrics = {
            "total_loss": 0.0,
            "rec_loss": 0.0,
            "global_l1": 0.0,
            "text_l1": 0.0,
            "cons_loss": 0.0,
            "cons_weighted_loss": 0.0,
            "mask_active_frac": 0.0,
        }
        step_t_list: list[int] = []
        step_cons_active = 0

        make_autocast = (
            (lambda: torch.autocast(device_type="cuda", dtype=torch.float16, cache_enabled=False))
            if use_amp
            else nullcontext
        )

        for _ in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(dataloader)
                batch = next(data_iter)

            with make_autocast():
                with torch.no_grad():
                    x_hr_lat, cond = model.get_input(batch, model.first_stage_key)
                    preprocess_x = cond["c_preprocess"][0]
                    mask_hr = batch["mask_hr"].to(device=device, dtype=torch.float32)
                    mask_lat = downsample_mask_to_latent(
                        mask_hr, latent_h=x_hr_lat.shape[-2], latent_w=x_hr_lat.shape[-1]
                    )
                    t = torch.randint(
                        sample_t_min_val, sample_t_max_val + 1, (x_hr_lat.shape[0],), device=device
                    ).long()
                    noise_a = torch.randn_like(x_hr_lat)
                    noise_b = torch.randn_like(x_hr_lat)

                t_val = int(t[0].item())
                step_t_list.append(t_val)
                all_sampled_t.append(t_val)
                is_cons_active = (lambda_cons_val > 0.0) and (
                    cons_t_min_val <= t_val <= cons_t_max_val
                )
                total_minibatches += 1
                if is_cons_active:
                    step_cons_active += 1
                    total_cons_active_minibatches += 1

                step_stats = run_two_noise_step(
                    lambda eps: model.predict_x0_out_mix(
                        x_hr_lat, preprocess_x, cond, t, noise=eps
                    ),
                    x_hr_lat,
                    mask_lat,
                    noise_a,
                    noise_b,
                    alpha_text=alpha_text_val,
                    lambda_cons=lambda_cons_val,
                    alpha_cons_text=alpha_cons_val,
                    cons_mask_only=cons_mask_only,
                    loss_scale=1.0 / float(grad_accum),
                    cons_active=is_cons_active,
                    loss_backward_fn=(
                        (lambda loss: scaler.scale(loss).backward()) if use_amp else None
                    ),
                )
            for k in accum_metrics:
                accum_metrics[k] += step_stats[k] / float(grad_accum)

        if use_amp:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(lora_params, max_norm=1.0)
        if use_amp:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_alloc = float(torch.cuda.max_memory_allocated() / (1024.0**3))
            peak_res = float(torch.cuda.max_memory_reserved() / (1024.0**3))
        else:
            peak_alloc = 0.0
            peak_res = 0.0

        step_sec = time.monotonic() - t_start
        step_times.append(step_sec)

        row = {
            "step": step,
            "minibatches_cum": total_minibatches,
            "variant": variant,
            "total_loss": round(accum_metrics["total_loss"], 6),
            "rec_loss": round(accum_metrics["rec_loss"], 6),
            "global_l1": round(accum_metrics["global_l1"], 6),
            "text_l1": round(accum_metrics["text_l1"], 6),
            "cons_loss": round(accum_metrics["cons_loss"], 6),
            "cons_weighted_loss": round(accum_metrics["cons_weighted_loss"], 6),
            "mask_active_frac": round(accum_metrics["mask_active_frac"], 4),
            "t_sampled": "|".join(str(tv) for tv in step_t_list),
            "cons_active_count": step_cons_active,
            "cons_active_ratio": round(step_cons_active / float(grad_accum), 4),
            "cons_active_cum_ratio": round(
                total_cons_active_minibatches / float(max(1, total_minibatches)), 4
            ),
            "lr": round(current_lr, 8),
            "step_time_sec": round(step_sec, 4),
            "peak_vram_allocated_gib": round(peak_alloc, 4),
            "peak_vram_reserved_gib": round(peak_res, 4),
        }
        log_rows.append(row)

        if step == 1 or step % log_every == 0 or step == max_steps:
            print(
                f"[{variant}] step={step}/{max_steps} (mb={total_minibatches}) | t={step_t_list} "
                f"| lr={current_lr:.2e} "
                f"| cons_act={step_cons_active}/{grad_accum} (cum={100.0 * row['cons_active_cum_ratio']:.1f}%) "
                f"| total={row['total_loss']:.4f} | rec={row['rec_loss']:.4f} | text_l1={row['text_l1']:.4f} "
                f"| cons={row['cons_loss']:.4f} | lam*cons={row['cons_weighted_loss']:.4f} "
                f"| mask={100.0 * row['mask_active_frac']:.1f}% | {row['step_time_sec']:.2f}s/step "
                f"| peak_vram={peak_alloc:.2f} GiB",
                flush=True,
            )

        if save_every > 0 and step % save_every == 0 and step < max_steps:
            ckpt_step = output_dir / f"lora_weights_step_{step:04d}.pt"
            save_lora_state_dict(
                model,
                ckpt_step,
                meta={
                    "variant": variant,
                    "step": step,
                    "minibatches": total_minibatches,
                    "rank": rank,
                    "alpha": alpha,
                    "lr_scheduler": lr_scheduler,
                    "warmup_steps": int(warmup_steps),
                    "min_lr": float(min_lr),
                    "weight_decay": float(weight_decay),
                    "lambda_cons": lambda_cons_val,
                    "cons_mask_only": bool(cons_mask_only),
                    "sample_t_min": sample_t_min_val,
                    "sample_t_max": sample_t_max_val,
                    "cons_t_min": cons_t_min_val,
                    "cons_t_max": cons_t_max_val,
                },
            )

    final_weights_path = output_dir / "lora_weights_final.pt"
    save_lora_state_dict(
        model,
        final_weights_path,
        meta={
            "variant": variant,
            "step": max_steps,
            "minibatches": total_minibatches,
            "rank": rank,
            "alpha": alpha,
            "lr_scheduler": lr_scheduler,
            "warmup_steps": int(warmup_steps),
            "min_lr": float(min_lr),
            "weight_decay": float(weight_decay),
            "lambda_cons": lambda_cons_val,
            "cons_mask_only": bool(cons_mask_only),
            "sample_t_min": sample_t_min_val,
            "sample_t_max": sample_t_max_val,
            "cons_t_min": cons_t_min_val,
            "cons_t_max": cons_t_max_val,
        },
    )

    log_csv = output_dir / "lora_train_log.csv"
    with log_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(log_rows[0].keys()))
        writer.writeheader()
        writer.writerows(log_rows)

    n_lt_500 = sum(1 for tv in all_sampled_t if tv < 500)
    n_in_window = sum(1 for tv in all_sampled_t if cons_t_min_val <= tv <= cons_t_max_val)
    t_stats = {
        "sample_t_window": [sample_t_min_val, sample_t_max_val],
        "total_minibatches": total_minibatches,
        "t_min_sampled": min(all_sampled_t),
        "t_max_sampled": max(all_sampled_t),
        "t_mean_sampled": round(statistics.mean(all_sampled_t), 2),
        "t_median_sampled": round(statistics.median(all_sampled_t), 2),
        "count_t_lt_500": n_lt_500,
        "pct_t_lt_500": round(100.0 * n_lt_500 / float(max(1, total_minibatches)), 2),
        "count_t_in_cons_window": n_in_window,
        "pct_t_in_cons_window": round(100.0 * n_in_window / float(max(1, total_minibatches)), 2),
        "cons_active_minibatches": total_cons_active_minibatches,
        "cons_active_ratio": round(total_cons_active_minibatches / float(max(1, total_minibatches)), 4),
    }
    print(
        f"[{variant}] Timestep & Consistency Summary | minibatches={total_minibatches} "
        f"| t_mean={t_stats['t_mean_sampled']} (min={t_stats['t_min_sampled']}, max={t_stats['t_max_sampled']}) "
        f"| t<500: {n_lt_500}/{total_minibatches} ({t_stats['pct_t_lt_500']:.2f}%) "
        f"| cons_active: {total_cons_active_minibatches}/{total_minibatches} "
        f"({100.0 * t_stats['cons_active_ratio']:.2f}%)",
        flush=True,
    )

    sorted_times = sorted(step_times)
    p95_idx = min(len(sorted_times) - 1, math.floor(0.95 * (len(sorted_times) - 1)))
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "variant": variant,
        "seed": seed,
        "prompt": "",
        "device": device,
        "precision": precision,
        "rank": rank,
        "alpha": alpha,
        "lr": lr,
        "lr_scheduler": lr_scheduler,
        "warmup_steps": int(warmup_steps),
        "min_lr": float(min_lr),
        "weight_decay": float(weight_decay),
        "max_steps": max_steps,
        "grad_accum": grad_accum,
        "total_minibatches": total_minibatches,
        "total_noise_forward_evals": total_minibatches * num_noise_samples,
        "num_noise_samples": num_noise_samples,
        "alpha_text": alpha_text_val,
        "lambda_cons": lambda_cons_val,
        "alpha_cons_text": alpha_cons_val,
        "cons_mask_only": bool(cons_mask_only),
        "sample_t_min": sample_t_min_val,
        "sample_t_max": sample_t_max_val,
        "cons_t_min": cons_t_min_val,
        "cons_t_max": cons_t_max_val,
        "timestep_and_consistency_stats": t_stats,
        "fp32_grad_audit": fp32_grad_audit,
        "trainable_lora_params": trainable_params,
        "mean_step_time_sec": round(statistics.mean(step_times), 4),
        "p95_step_time_sec": round(sorted_times[p95_idx], 4),
        "peak_vram_allocated_gib": round(max(r["peak_vram_allocated_gib"] for r in log_rows), 4),
        "peak_vram_reserved_gib": round(max(r["peak_vram_reserved_gib"] for r in log_rows), 4),
        "weights_path": str(final_weights_path),
        "train_log_csv": str(log_csv),
        "extra_config": config_meta,
    }
    manifest_path = output_dir / "lora_run_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def run_dry_run_cpu() -> int:
    """Verify full dataset -> LoRA 2 & LoRA 3 training -> checkpoint load -> run_dossr plumbing on CPU."""
    from src.run_dossr import build_command, manifest_for

    class _MockControlLDM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.first_stage_key = "jpg"
            self.num_timesteps = 1000
            self.control_model = torch.nn.ModuleDict(
                {"to_q": torch.nn.Linear(4, 4), "to_k": torch.nn.Linear(4, 4)}
            )
            self.model = torch.nn.ModuleDict(
                {
                    "diffusion_model": torch.nn.ModuleDict(
                        {
                            "output_blocks": torch.nn.ModuleList(
                                [torch.nn.ModuleDict({"to_v": torch.nn.Linear(4, 4)})]
                            )
                        }
                    )
                }
            )

        def get_input(self, batch: dict[str, Any], first_stage_key: str) -> tuple[torch.Tensor, dict[str, Any]]:
            x_hr = batch[first_stage_key].permute(0, 3, 1, 2).float()
            hint = batch["hint"].permute(0, 3, 1, 2).float()
            x_lat = torch.nn.functional.avg_pool2d(x_hr, kernel_size=4)
            x_lat = torch.cat([x_lat, x_lat[:, :1]], dim=1)
            hint_lat = torch.nn.functional.avg_pool2d(hint, kernel_size=4)
            hint_lat = torch.cat([hint_lat, hint_lat[:, :1]], dim=1)
            return x_lat, {"c_preprocess": [hint_lat], "txt": batch["txt"]}

        def predict_x0_out_mix(
            self,
            x_start: torch.Tensor,
            x_start_hat: torch.Tensor,
            cond: dict[str, Any],
            t: torch.Tensor,
            noise: torch.Tensor,
        ) -> torch.Tensor:
            noisy = (0.5 * x_start + 0.5 * x_start_hat + 0.1 * noise).permute(0, 2, 3, 1)
            ctrl = self.control_model["to_q"](noisy) + self.control_model["to_k"](noisy)
            out = self.model["diffusion_model"]["output_blocks"][0]["to_v"](noisy + ctrl)
            return out.permute(0, 3, 1, 2)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for idx in range(2):
            lr_im = Image.new("RGB", (32, 32), color=(40 + idx * 30, 80, 120))
            hr_im = Image.new("RGB", (128, 128), color=(40 + idx * 30, 80, 120))
            lr_im.save(tmp / f"scene_{idx:03d}_LR4.png")
            hr_im.save(tmp / f"scene_{idx:03d}_HR.png")

        manifest_csv = tmp / "train_manifest.csv"
        with manifest_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["split", "scene_key", "pair_id", "lr_path", "hr_path"]
            )
            writer.writeheader()
            for idx in range(2):
                writer.writerow(
                    {
                        "split": "train",
                        "scene_key": f"scene_{idx:03d}",
                        "pair_id": f"scene_{idx:03d}",
                        "lr_path": str(tmp / f"scene_{idx:03d}_LR4.png"),
                        "hr_path": str(tmp / f"scene_{idx:03d}_HR.png"),
                    }
                )

        boxes_csv = tmp / "boxes.csv"
        with boxes_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["image", "box_id", "x", "y", "w", "h", "transcript", "readable"]
            )
            writer.writeheader()
            writer.writerow(
                {
                    "image": "scene_000_HR.png",
                    "box_id": 1,
                    "x": 16,
                    "y": 16,
                    "w": 64,
                    "h": 32,
                    "transcript": "test",
                    "readable": 1,
                }
            )

        ds = PairedRealCEDataset(
            manifest_csv, boxes_csv=boxes_csv, image_size=128, sr_scale=4, seed=231
        )
        assert len(ds) == 2
        sample0 = ds[0]
        assert sample0["jpg"].shape == (128, 128, 3)
        assert sample0["hint"].shape == (128, 128, 3)
        assert sample0["txt"] == ""
        assert float(sample0["mask_hr"].sum().item()) == 64 * 32

        for tag, variant, alpha_t, l_cons, s_t_max, c_t_max, c_mask_only in (
            ("lora1_t499", "lora1", 1.0, 0.0, 499, 499, False),
            ("lora2", "lora2", 5.0, 0.0, None, None, False),
            ("lora3_full", "lora3", 5.0, 0.2, None, None, False),
            ("lora3_t499", "lora3", 5.0, 0.2, None, 499, False),
            ("lora3_t499_maskonly", "lora3", 5.0, 0.2, 499, 499, True),
        ):
            loader = DataLoader(ds, batch_size=1, shuffle=False)
            mock_model = _MockControlLDM()
            mock_model.eval()
            inject_lora_adapters(mock_model, rank=2, alpha=4.0)
            fp32_check = None
            if tag in ("lora3_t499", "lora3_t499_maskonly"):
                fp32_check = run_controlldm_fp32_grad_check(
                    mock_model,
                    device="cpu",
                    alpha_text=alpha_t,
                    lambda_cons=l_cons,
                    alpha_cons_text=alpha_t,
                    cons_mask_only=c_mask_only,
                    latent_size=8,
                    seed=231,
                )
                assert fp32_check["max_abs_grad_diff"] < 1e-5, fp32_check
                assert fp32_check["cons_mask_only"] is c_mask_only
            out_dir = tmp / f"out_{tag}"
            summary = run_training_loop(
                model=mock_model,
                dataloader=loader,
                output_dir=out_dir,
                variant=variant,
                rank=2,
                alpha=4.0,
                lr=1e-3,
                max_steps=4,
                grad_accum=4,
                num_noise_samples=2,
                alpha_text=alpha_t,
                lambda_cons=l_cons,
                alpha_cons_text=alpha_t,
                cons_mask_only=c_mask_only,
                sample_t_min=0,
                sample_t_max=s_t_max,
                cons_t_min=0,
                cons_t_max=c_t_max,
                seed=231,
                device="cpu",
                precision="fp32",
                log_every=2,
                save_every=2,
                config_meta={"dry_run_cpu": True},
                fp32_grad_audit=fp32_check,
            )
            assert (out_dir / "lora_train_log.csv").is_file()
            with (out_dir / "lora_train_log.csv").open("r", encoding="utf-8") as log_f:
                header = next(csv.reader(log_f))
                assert "cons_weighted_loss" in header and "mask_active_frac" in header
            assert (out_dir / "lora_run_manifest.json").is_file()
            assert (out_dir / "lora_weights_step_0002.pt").is_file()
            assert summary["total_minibatches"] == 16
            if tag == "lora3_full":
                assert summary["timestep_and_consistency_stats"]["cons_active_minibatches"] == 16
                assert summary["timestep_and_consistency_stats"]["cons_active_ratio"] == 1.0
            elif tag == "lora3_t499":
                assert summary["cons_t_max"] == 499
                assert summary["fp32_grad_audit"] is not None
            elif tag == "lora3_t499_maskonly":
                assert summary["cons_mask_only"] is True
                assert summary["sample_t_max"] == 499
                assert summary["timestep_and_consistency_stats"]["t_max_sampled"] <= 499
                assert summary["timestep_and_consistency_stats"]["cons_active_minibatches"] == 16
            weights_file = Path(summary["weights_path"])
            assert weights_file.is_file()
            fresh = _MockControlLDM()
            loaded = load_lora_state_dict(fresh, weights_file)
            assert len(loaded) == 3

        base_cfg = {
            "seed": 42,
            "input_dir": "in",
            "checkpoint": "ckpt.ckpt",
            "model_config": "cfg.yaml",
            "inference_script": "inf.py",
            "steps": 5,
            "solver_order": 3,
            "t1_fraction": 0.5,
            "device": "cuda",
            "sr_scale": 4,
            "color_fix_type": "wavelet",
            "preprocessor": "RealESRNet",
            "precision": "fp16",
            "prompt_mode": "empty",
            "output_root": "out",
        }
        assert "lora_weights" not in manifest_for(base_cfg)
        assert "--lora-weights" not in build_command(base_cfg, tmp / "b")
        lora_cfg = dict(base_cfg, lora_weights="w.pt", per_image_seed=True)
        assert manifest_for(lora_cfg)["per_image_seed"] is True
        cmd = build_command(lora_cfg, tmp / "l")
        assert "--lora-weights" in cmd and "--per-image-seed" in cmd
        assert "--lora-scale" not in cmd

        scaled_cfg = dict(lora_cfg, lora_scale=0.5)
        assert manifest_for(scaled_cfg)["lora_scale"] == 0.5
        cmd_scaled = build_command(scaled_cfg, tmp / "ls")
        assert "--lora-scale" in cmd_scaled and "0.5" in cmd_scaled

        # Verify compute_step_lr progression (constant, warmup+constant, warmup+cosine)
        assert abs(compute_step_lr(1, 10, 1e-4, lr_scheduler="constant") - 1e-4) < 1e-12
        assert abs(compute_step_lr(1, 10, 1e-4, lr_scheduler="constant", warmup_steps=2) - 5e-5) < 1e-12
        assert abs(compute_step_lr(2, 10, 1e-4, lr_scheduler="cosine", warmup_steps=2, min_lr=1e-6) - 1e-4) < 1e-12
        assert abs(compute_step_lr(10, 10, 1e-4, lr_scheduler="cosine", warmup_steps=2, min_lr=1e-6) - 1e-6) < 1e-12

        # Verify cosine LR training loop + lora_scale=0.0/0.5 inference residual scaling
        cos_dir = tmp / "out_cosine"
        cos_loader = DataLoader(ds, batch_size=1, shuffle=False)
        cos_model = _MockControlLDM()
        cos_model.eval()
        inject_lora_adapters(cos_model, rank=2, alpha=4.0)
        cos_summary = run_training_loop(
            model=cos_model,
            dataloader=cos_loader,
            output_dir=cos_dir,
            variant="lora3",
            rank=2,
            alpha=4.0,
            lr=1e-3,
            lr_scheduler="cosine",
            warmup_steps=1,
            min_lr=1e-6,
            weight_decay=1e-2,
            max_steps=4,
            grad_accum=2,
            num_noise_samples=2,
            alpha_text=5.0,
            lambda_cons=0.2,
            alpha_cons_text=5.0,
            cons_mask_only=True,
            sample_t_min=0,
            sample_t_max=499,
            cons_t_min=0,
            cons_t_max=499,
            seed=231,
            device="cpu",
            precision="fp32",
            log_every=2,
            save_every=2,
            config_meta={"dry_run_cpu": True, "cosine": True},
        )
        assert cos_summary["lr_scheduler"] == "cosine"
        assert cos_summary["weight_decay"] == 1e-2
        with (cos_dir / "lora_train_log.csv").open("r", encoding="utf-8") as log_f:
            cos_rows = list(csv.DictReader(log_f))
        assert len(cos_rows) == 4
        assert abs(float(cos_rows[0]["lr"]) - 1e-3) < 1e-7
        assert abs(float(cos_rows[-1]["lr"]) - 1e-6) < 1e-7

        cos_w = Path(cos_summary["weights_path"])
        probe_x = torch.randn(1, 4, 8, 8)
        probe_noise = torch.randn(1, 4, 8, 8)
        probe_cond = {"c_preprocess": [torch.randn(1, 4, 8, 8)]}
        probe_t = torch.tensor([100])
        base_probe = _MockControlLDM()
        base_probe.load_state_dict(
            {k: v for k, v in cos_model.state_dict().items() if "base_layer" not in k and "lora_" not in k},
            strict=False,
        )
        # Re-use cos_model base weights with scale=0.0 vs 0.5 vs 1.0
        m_full = _MockControlLDM()
        m_full.load_state_dict(base_probe.state_dict(), strict=False)
        m0 = _MockControlLDM()
        m0.load_state_dict(base_probe.state_dict(), strict=False)
        m_half = _MockControlLDM()
        m_half.load_state_dict(base_probe.state_dict(), strict=False)
        # Match frozen base layers to cos_model
        for tgt in (m_full, m0, m_half):
            tgt.control_model["to_q"].load_state_dict({"weight": cos_model.control_model["to_q"].base_layer.weight.detach(), "bias": cos_model.control_model["to_q"].base_layer.bias.detach()})
            tgt.control_model["to_k"].load_state_dict({"weight": cos_model.control_model["to_k"].base_layer.weight.detach(), "bias": cos_model.control_model["to_k"].base_layer.bias.detach()})
            tgt.model["diffusion_model"]["output_blocks"][0]["to_v"].load_state_dict({"weight": cos_model.model["diffusion_model"]["output_blocks"][0]["to_v"].base_layer.weight.detach(), "bias": cos_model.model["diffusion_model"]["output_blocks"][0]["to_v"].base_layer.bias.detach()})
        with torch.no_grad():
            y_base = m0.predict_x0_out_mix(probe_x, probe_cond["c_preprocess"][0], probe_cond, probe_t, noise=probe_noise)
            load_lora_state_dict(m0, cos_w, lora_scale=0.0)
            y_s0 = m0.predict_x0_out_mix(probe_x, probe_cond["c_preprocess"][0], probe_cond, probe_t, noise=probe_noise)
            assert float((y_s0 - y_base).abs().max().item()) < 1e-6
            load_lora_state_dict(m_full, cos_w, lora_scale=1.0)
            load_lora_state_dict(m_half, cos_w, lora_scale=0.5)
            y_s1 = m_full.predict_x0_out_mix(probe_x, probe_cond["c_preprocess"][0], probe_cond, probe_t, noise=probe_noise)
            y_s05 = m_half.predict_x0_out_mix(probe_x, probe_cond["c_preprocess"][0], probe_cond, probe_t, noise=probe_noise)
            # Verify scaled residuals remain strictly non-zero and increase with scale
            assert float((y_s05 - y_s0).abs().max().item()) > 0.0
            assert float((y_s1 - y_s0).abs().max().item()) > float((y_s05 - y_s0).abs().max().item()) * 1.1

    dossr_dir = REPO_ROOT / "external" / "DOSSR"
    if (dossr_dir / "ldm" / "modules" / "diffusionmodules" / "util.py").is_file():
        _patch_dossr_gradient_checkpointing(dossr_dir)
        import ldm.modules.diffusionmodules.util as ldm_util

        base_layer = torch.nn.Linear(8, 8)
        for param in base_layer.parameters():
            param.requires_grad_(False)
        lora_a = torch.nn.Parameter(torch.randn(8, 2) * 0.01)
        lora_b = torch.nn.Parameter(torch.randn(2, 8) * 0.01)
        x_in = torch.randn(2, 8, requires_grad=True)

        def _ckpt_block(tensor: torch.Tensor) -> torch.Tensor:
            return base_layer(tensor) + (tensor @ lora_a) @ lora_b

        y_out = ldm_util.checkpoint(
            _ckpt_block,
            (x_in,),
            [base_layer.weight, base_layer.bias, lora_a, lora_b],
            True,
        )
        y_out.sum().backward()
        assert lora_a.grad is not None and lora_b.grad is not None and x_in.grad is not None
        assert base_layer.weight.grad is None and base_layer.bias.grad is None

    print("[PASS] run_lora_trial.py --dry-run-cpu (LoRA 2, LoRA 3, t<=499 gating, FP32 grad check, checkpoints, run_dossr plumbing)")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Controlled LoRA 1/2/3 pilot training for DoSSR.")
    parser.add_argument("--config", type=Path, default=None, help="Optional YAML config with 'lora:' section")
    parser.add_argument("--variant", choices=("lora1", "lora2", "lora3"), default=None)
    parser.add_argument("--train-manifest", type=Path, default=None)
    parser.add_argument("--boxes-csv", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--model-config", type=Path, default=None)
    parser.add_argument("--dossr-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--rank", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--lr-scheduler", choices=("constant", "cosine"), default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--min-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--num-noise-samples", type=int, default=None)
    parser.add_argument("--alpha-text", type=float, default=None)
    parser.add_argument("--lambda-cons", type=float, default=None)
    parser.add_argument("--alpha-cons-text", type=float, default=None)
    parser.add_argument(
        "--cons-mask-only",
        action="store_true",
        help="Compute cross-noise consistency strictly inside the pooled HR text mask M_lat == 1",
    )
    parser.add_argument("--sample-t-min", type=int, default=None, help="Minimum sampled training timestep t (inclusive)")
    parser.add_argument("--sample-t-max", type=int, default=None, help="Maximum sampled training timestep t (inclusive, e.g. 499)")
    parser.add_argument("--cons-t-min", type=int, default=None, help="Minimum timestep t (inclusive) enabling consistency loss")
    parser.add_argument("--cons-t-max", type=int, default=None, help="Maximum timestep t (inclusive) enabling consistency loss, e.g. 499")
    parser.add_argument("--image-size", type=int, default=None)
    parser.add_argument("--sr-scale", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--precision", choices=("fp16", "fp32"), default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument(
        "--verify-fp32-grad",
        action="store_true",
        help="Run a single-minibatch FP32 comparison between two-pass chain-rule backward and simultaneous joint backward before training",
    )
    parser.add_argument("--dry-run-cpu", action="store_true", help="Run offline CPU smoke verification")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run_cpu:
        return run_dry_run_cpu()

    raw_cfg: dict[str, Any] = {}
    if args.config is not None:
        raw_cfg = yaml.safe_load(args.config.expanduser().read_text(encoding="utf-8")) or {}
    lora_cfg = dict(raw_cfg.get("lora", {}))

    def pick(key: str, cli_val: Any, default: Any = None) -> Any:
        if cli_val is not None:
            return cli_val
        if key in lora_cfg and lora_cfg[key] is not None:
            return lora_cfg[key]
        if key in raw_cfg and raw_cfg[key] is not None:
            return raw_cfg[key]
        return default

    variant = pick("variant", args.variant)
    train_manifest = pick("train_manifest", args.train_manifest)
    checkpoint = pick("checkpoint", args.checkpoint)
    model_config = pick("model_config", args.model_config, REPO_ROOT / "external/DOSSR/configs/model/cldm_v21.yaml")
    dossr_root = pick("dossr_root", args.dossr_root, REPO_ROOT / "external/DOSSR")
    output_dir = pick("output_dir", args.output_dir)

    missing = [
        name
        for name, val in (
            ("variant", variant),
            ("train_manifest", train_manifest),
            ("checkpoint", checkpoint),
            ("output_dir", output_dir),
        )
        if not val
    ]
    if missing:
        raise ValueError(f"Missing required arguments/config keys: {missing}")

    boxes_csv_raw = pick("boxes_csv", args.boxes_csv, None)
    boxes_csv = Path(boxes_csv_raw).expanduser() if boxes_csv_raw else None

    rank = int(pick("rank", args.rank, 8))
    alpha = float(pick("alpha", args.alpha, 16.0))
    lr = float(pick("lr", args.lr, 1e-4))
    lr_scheduler = str(pick("lr_scheduler", args.lr_scheduler, "constant"))
    warmup_steps = int(pick("warmup_steps", args.warmup_steps, 0))
    min_lr = float(pick("min_lr", args.min_lr, 1e-6))
    weight_decay = float(pick("weight_decay", args.weight_decay, 0.0))
    max_steps = int(pick("max_steps", args.max_steps, 400))
    batch_size = int(pick("batch_size", args.batch_size, 1))
    grad_accum = int(pick("grad_accum", args.grad_accum, 4))
    num_noise_samples = int(pick("num_noise_samples", args.num_noise_samples, 2))
    alpha_text = float(pick("alpha_text", args.alpha_text, 1.0 if variant == "lora1" else 5.0))
    lambda_cons = float(pick("lambda_cons", args.lambda_cons, 0.5 if variant == "lora3" else 0.0))
    alpha_cons_text = float(pick("alpha_cons_text", args.alpha_cons_text, alpha_text))
    cons_mask_only = bool(args.cons_mask_only or lora_cfg.get("cons_mask_only", False))
    sample_t_min = int(pick("sample_t_min", args.sample_t_min, 0))
    sample_t_max_raw = pick("sample_t_max", args.sample_t_max, None)
    sample_t_max = int(sample_t_max_raw) if sample_t_max_raw is not None else None
    cons_t_min = int(pick("cons_t_min", args.cons_t_min, 0))
    cons_t_max_raw = pick("cons_t_max", args.cons_t_max, None)
    cons_t_max = int(cons_t_max_raw) if cons_t_max_raw is not None else None
    image_size = int(pick("image_size", args.image_size, 512))
    sr_scale = int(pick("sr_scale", args.sr_scale, 4))
    seed = int(pick("seed", args.seed, 231))
    precision = str(pick("precision", args.precision, "fp16"))
    device = str(pick("device", args.device, "cuda"))
    log_every = int(pick("log_every", args.log_every, 10))
    save_every = int(pick("save_every", args.save_every, 200))
    verify_fp32_grad = bool(args.verify_fp32_grad or lora_cfg.get("verify_fp32_grad", False))

    seed_everything_deterministic(seed)
    dataset = PairedRealCEDataset(
        Path(train_manifest).expanduser(),
        boxes_csv=boxes_csv,
        image_size=image_size,
        sr_scale=sr_scale,
        split_filter="train",
        seed=seed,
    )
    generator = torch.Generator().manual_seed(seed)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=0,
        generator=generator,
    )

    model = load_dossr_for_lora(
        dossr_root=Path(dossr_root),
        model_config=Path(model_config),
        checkpoint=Path(checkpoint),
        device=device,
        rank=rank,
        alpha=alpha,
    )

    fp32_audit = None
    if verify_fp32_grad and variant == "lora3":
        print("[Audit] Running FP32 two-pass vs simultaneous joint backward check on ControlLDM...", flush=True)
        fp32_audit = run_controlldm_fp32_grad_check(
            model,
            device=device,
            alpha_text=alpha_text,
            lambda_cons=lambda_cons,
            alpha_cons_text=alpha_cons_text,
            cons_mask_only=cons_mask_only,
            latent_size=32,
            seed=seed,
        )
        print("[Audit] FP32 gradient check result:", json.dumps(fp32_audit), flush=True)

    run_training_loop(
        model=model,
        dataloader=dataloader,
        output_dir=Path(output_dir).expanduser(),
        variant=variant,
        rank=rank,
        alpha=alpha,
        lr=lr,
        lr_scheduler=lr_scheduler,
        warmup_steps=warmup_steps,
        min_lr=min_lr,
        weight_decay=weight_decay,
        max_steps=max_steps,
        grad_accum=grad_accum,
        num_noise_samples=num_noise_samples,
        alpha_text=alpha_text,
        lambda_cons=lambda_cons,
        alpha_cons_text=alpha_cons_text,
        cons_mask_only=cons_mask_only,
        sample_t_min=sample_t_min,
        sample_t_max=sample_t_max,
        cons_t_min=cons_t_min,
        cons_t_max=cons_t_max,
        seed=seed,
        device=device,
        precision=precision,
        log_every=log_every,
        save_every=save_every,
        config_meta={"config_path": str(args.config) if args.config else None},
        fp32_grad_audit=fp32_audit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
