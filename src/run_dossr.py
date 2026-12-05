#!/usr/bin/env python3
"""Run the checked-in DoSSR inference entry point from a YAML config."""

from __future__ import annotations

import argparse
import codecs
import json
import logging
import shutil
import subprocess
import sys
import os
import re
import time
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.env_info import DEFAULT_LOG_DIR, configure_logging, log_run_info  # noqa: E402

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
IMAGE_TIME = re.compile(r"Execution time:\s*([0-9]+(?:\.[0-9]+)?)\s*seconds")
UPSTREAM_DEFAULT_POSITIVE_PROMPT = "clean, high-resolution, 8k"
VALID_PROMPT_MODES = ("default", "empty", "unwrapped")
REQUIRED_CONFIG = {
    "seed",
    "input_dir",
    "output_root",
    "checkpoint",
    "model_config",
    "inference_script",
    "dossr_root",
    "log_dir",
    "steps",
    "solver_order",
    "t1_fraction",
    "device",
    "sr_scale",
    "color_fix_type",
    "preprocessor",
}


def load_config(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as stream:
        values = yaml.safe_load(stream)
    if not isinstance(values, dict):
        raise ValueError("YAML config must contain a mapping at its top level")
    missing = REQUIRED_CONFIG.difference(values)
    if missing:
        raise ValueError(f"Config is missing required fields: {sorted(missing)}")
    return values


def output_path(config: dict[str, Any]) -> Path:
    return Path(config["output_root"]).expanduser() / f"seed_{int(config['seed'])}"


def manifest_for(config: dict[str, Any]) -> dict[str, Any]:
    prompt_mode = str(config.get("prompt_mode", "default"))
    positive_prompt = "" if prompt_mode == "empty" else UPSTREAM_DEFAULT_POSITIVE_PROMPT
    disable_sdpa = bool(config.get("disable_sdpa", False))
    disable_vae_sdpa = bool(config.get("disable_vae_sdpa", False))
    manifest: dict[str, Any] = {
        "seed": int(config["seed"]),
        "input_dir": str(Path(config["input_dir"]).expanduser()),
        "checkpoint": str(Path(config["checkpoint"]).expanduser()),
        "model_config": str(Path(config["model_config"]).expanduser()),
        "steps": int(config["steps"]),
        "solver_order": int(config["solver_order"]),
        "t1_fraction": float(config["t1_fraction"]),
        "device": config["device"],
        "sr_scale": float(config["sr_scale"]),
        "color_fix_type": config["color_fix_type"],
        "preprocessor": config["preprocessor"],
        "precision": config.get("precision", "fp32"),
        "prompt_mode": prompt_mode,
        "positive_prompt": positive_prompt,
        "sdpa_enabled": not disable_sdpa,
        "vae_sdpa_enabled": (not disable_sdpa) and (not disable_vae_sdpa),
        "offload_condition_encoder": bool(config.get("offload_condition_encoder", False)),
        "tiled": config.get("tiled", False),
        "tile_size": int(config.get("tile_size", 512)),
        "tile_stride": int(config.get("tile_stride", 256)),
        "output_root": str(Path(config["output_root"]).expanduser()),
    }
    if disable_sdpa:
        manifest["disable_sdpa"] = True
    if disable_vae_sdpa:
        manifest["disable_vae_sdpa"] = True
    if config.get("lora_weights") is not None:
        manifest["lora_weights"] = str(Path(str(config["lora_weights"])).expanduser())
        if float(config.get("lora_scale", 1.0)) != 1.0:
            manifest["lora_scale"] = float(config["lora_scale"])
    if config.get("per_image_seed", False):
        manifest["per_image_seed"] = True
    return manifest


def validate_runtime(config: dict[str, Any]) -> None:
    if int(config["steps"]) != 5:
        raise ValueError("The Phase 1 paper-default baseline requires steps: 5")
    if int(config["solver_order"]) != 3:
        raise ValueError("DoSSR inference fixes the solver to 3rd order; solver_order must be 3")
    if float(config["t1_fraction"]) != 0.5:
        raise ValueError("DoSSR trunc_12 fixes t1 to T/2; t1_fraction must be 0.5")
    if config["preprocessor"] != "RealESRNet":
        raise ValueError("The vanilla multi-step checkpoint uses the RealESRNet preprocessor")
    if config.get("precision", "fp32") not in {"fp32", "fp16"}:
        raise ValueError("precision must be one of: fp32, fp16")
    if config.get("precision", "fp32") != "fp16":
        raise ValueError(
            f"Runner stopped: precision must be 'fp16' for baseline runs, got {config.get('precision', 'fp32')!r}"
        )
    if config.get("prompt_mode", "default") not in VALID_PROMPT_MODES:
        raise ValueError(f"prompt_mode must be one of: {', '.join(VALID_PROMPT_MODES)}")
    if config.get("precision", "fp32") == "fp16" and config["device"] != "cuda":
        raise ValueError("fp16 autocast is currently supported only with device: cuda")
    if config.get("offload_condition_encoder", False) and config["device"] != "cuda":
        raise ValueError("condition-encoder offload is currently supported only with device: cuda")
    if not isinstance(config.get("tiled", False), bool):
        raise ValueError("tiled must be a YAML boolean")
    if config.get("tiled", False):
        if int(config.get("tile_size", 512)) <= 0:
            raise ValueError("tile_size must be a positive pixel value when tiled is true")
        if int(config.get("tile_stride", 256)) <= 0:
            raise ValueError("tile_stride must be a positive pixel value when tiled is true")
    if config["device"] not in {"cuda", "mps", "cpu"}:
        raise ValueError("device must be one of: cuda, mps, cpu")
    if int(config["seed"]) < 0:
        raise ValueError("seed must be a non-negative integer")

    import torch

    if config["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Config requests CUDA, but torch.cuda.is_available() is false")
    if config["device"] == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise RuntimeError("Config requests MPS, but this PyTorch runtime has no available MPS device")


def prepare_output(directory: Path, manifest: dict[str, Any], overwrite: bool) -> None:
    manifest_path = directory / "run_manifest.json"
    if directory.exists():
        if overwrite:
            if directory.resolve().parent != Path(manifest["output_root"]).resolve():
                raise ValueError(f"Refusing to remove unexpected output path: {directory}")
            shutil.rmtree(directory)
        elif manifest_path.is_file():
            with manifest_path.open(encoding="utf-8") as stream:
                existing = json.load(stream)
            # Older manifests predate precision / prompt_mode / sdpa fields.
            existing.setdefault("precision", "fp32")
            if existing.get("precision") != "fp16":
                raise RuntimeError(
                    f"Runner stopped: existing run_manifest.json at {manifest_path} does not say "
                    f"precision 'fp16' (found {existing.get('precision')!r})."
                )
            existing.setdefault("prompt_mode", manifest["prompt_mode"])
            existing.setdefault("positive_prompt", manifest["positive_prompt"])
            existing.setdefault(
                "sdpa_enabled", not bool(existing.get("disable_sdpa", False))
            )
            existing.setdefault(
                "vae_sdpa_enabled",
                (not bool(existing.get("disable_sdpa", False)))
                and (not bool(existing.get("disable_vae_sdpa", False))),
            )
            existing.setdefault("offload_condition_encoder", False)
            existing.setdefault("tiled", False)
            existing.setdefault("tile_size", 512)
            existing.setdefault("tile_stride", 256)
            current = manifest
            if existing != current:
                raise FileExistsError(
                    f"Output exists with a different run manifest: {directory}. "
                    "Choose a new output_root/seed or pass --overwrite to replace it."
                )
        elif any(directory.iterdir()):
            raise FileExistsError(
                f"Output directory exists without a run manifest: {directory}. "
                "Choose a new output_root/seed or pass --overwrite to replace it."
            )

    if manifest.get("precision") != "fp16":
        raise RuntimeError(
            f"Runner stopped: run_manifest.json requires precision 'fp16', got {manifest.get('precision')!r}."
        )
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    written_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if written_manifest.get("precision") != "fp16":
        raise RuntimeError(
            f"Runner stopped: {manifest_path} does not say precision 'fp16' "
            f"(found {written_manifest.get('precision')!r})."
        )


def build_command(
    config: dict[str, Any], output_dir: Path, *, profile_memory: bool = False
) -> list[str]:
    prompt_mode = str(config.get("prompt_mode", "default"))
    command = [
        sys.executable,
        "-u",
        str(REPO_ROOT / "src" / "dossr_inference_compat.py"),
        "--inference-script",
        str(Path(config["inference_script"]).expanduser()),
        "--precision",
        str(config.get("precision", "fp32")),
        "--prompt-mode",
        prompt_mode,
        "--",
        "--ckpt",
        str(Path(config["checkpoint"]).expanduser()),
        "--config",
        str(Path(config["model_config"]).expanduser()),
        "--input",
        str(Path(config["input_dir"]).expanduser()),
        "--steps",
        str(int(config["steps"])),
        "--sr_scale",
        str(config["sr_scale"]),
        "--color_fix_type",
        str(config["color_fix_type"]),
        "--output",
        str(output_dir),
        "--device",
        str(config["device"]),
        "--seed",
        str(int(config["seed"])),
        "--skip_if_exist",
    ]
    if config.get("offload_condition_encoder", False):
        command.insert(command.index("--"), "--offload-condition-encoder")
    if config.get("disable_sdpa", False):
        command.insert(command.index("--"), "--disable-sdpa")
    if config.get("disable_vae_sdpa", False):
        command.insert(command.index("--"), "--disable-vae-sdpa")
    if config.get("lora_weights") is not None:
        lora_cmd = [
            "--lora-weights",
            str(Path(str(config["lora_weights"])).expanduser()),
        ]
        if float(config.get("lora_scale", 1.0)) != 1.0:
            lora_cmd.extend(["--lora-scale", str(float(config["lora_scale"]))])
        command[command.index("--") : command.index("--")] = lora_cmd
    if config.get("per_image_seed", False):
        command.insert(command.index("--"), "--per-image-seed")
    if profile_memory:
        command.insert(command.index("--"), "--profile-memory")
    if config.get("tiled", False):
        command.extend([
            "--tiled",
            "--tile_size",
            str(int(config.get("tile_size", 512))),
            "--tile_stride",
            str(int(config.get("tile_stride", 256))),
        ])
    return command


def stream_process_output(stream, logger: logging.Logger) -> tuple[int, int]:
    """Log child output as it arrives, treating tqdm carriage returns as line breaks."""
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    pending = ""
    cache_hits = 0
    cache_misses = 0
    last_image = "unknown"

    def log_line(line: str) -> None:
        nonlocal cache_hits, cache_misses, last_image
        logger.info("DoSSR | %s", line)
        if line.startswith("skip "):
            cache_hits += 1
            last_image = line.removeprefix("skip ")
        elif line.startswith("save to "):
            cache_misses += 1
            last_image = line.removeprefix("save to ")
        match = IMAGE_TIME.search(line)
        if match:
            logger.info(
                "IMAGE PROFILE | path=%s | elapsed_seconds=%s",
                last_image,
                match.group(1),
            )

    while True:
        chunk = os.read(stream.fileno(), 4096)
        if not chunk:
            break
        pieces = re.split(r"[\r\n]", pending + decoder.decode(chunk))
        for line in pieces[:-1]:
            line = ANSI_ESCAPE.sub("", line).strip()
            if line:
                log_line(line)
        pending = pieces[-1]

    pending += decoder.decode(b"", final=True)
    pending = ANSI_ESCAPE.sub("", pending).strip()
    if pending:
        log_line(pending)
    return cache_hits, cache_misses


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "baseline_realsr_lr128.yaml",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Remove and recreate this seed's output directory before inference",
    )
    parser.add_argument(
        "--precision",
        choices=("fp32", "fp16"),
        default=None,
        help="Override YAML precision (default: fp32)",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Enable CUDA float16 autocast; equivalent to --precision fp16",
    )
    parser.add_argument(
        "--offload-condition-encoder",
        action="store_true",
        help="Move DoSSR's condition encoder to cuda:1 when available, or use CPU fallback",
    )
    parser.add_argument(
        "--profile-memory",
        action="store_true",
        help="Log CUDA allocator snapshots around model loading and sampling",
    )
    parser.add_argument(
        "--disable-sdpa",
        action="store_true",
        help="Disable runtime PyTorch SDPA patches and retain upstream einsum/bmm attention",
    )
    parser.add_argument(
        "--disable-vae-sdpa",
        action="store_true",
        help="Disable only the runtime VAE AttnBlock SDPA patch while keeping CrossAttention SDPA",
    )
    parser.add_argument(
        "--prompt-mode",
        choices=VALID_PROMPT_MODES,
        default=None,
        help=(
            "Override YAML prompt_mode: 'default' ('clean, high-resolution, 8k'), "
            "'empty' (''), or 'unwrapped' (no wrapper on SpacedSampler)."
        ),
    )
    parser.add_argument(
        "--lora-weights",
        type=Path,
        default=None,
        help="Optional LoRA weights file (.pt) to inject during inference",
    )
    parser.add_argument(
        "--per-image-seed",
        action="store_true",
        help="Enable sorted file ordering and per-image pl.seed_everything(seed)",
    )
    args = parser.parse_args()

    try:
        config_path = args.config.expanduser().resolve()
        config = load_config(config_path)
        config_precision = config.get("precision", "fp32")
        if args.fp16 and args.precision == "fp32":
            raise ValueError("Use either --fp16 or --precision, not both with conflicting values")
        if args.fp16:
            config["precision"] = "fp16"
        elif args.precision is not None:
            config["precision"] = args.precision
        else:
            config["precision"] = config_precision
        if args.prompt_mode is not None:
            config["prompt_mode"] = args.prompt_mode
        else:
            config["prompt_mode"] = str(config.get("prompt_mode", "default"))
        if args.offload_condition_encoder:
            config["offload_condition_encoder"] = True
        else:
            config["offload_condition_encoder"] = bool(
                config.get("offload_condition_encoder", False)
            )
        if args.disable_sdpa:
            config["disable_sdpa"] = True
        else:
            config["disable_sdpa"] = bool(config.get("disable_sdpa", False))
        if args.disable_vae_sdpa:
            config["disable_vae_sdpa"] = True
        else:
            config["disable_vae_sdpa"] = bool(config.get("disable_vae_sdpa", False))
        if args.lora_weights is not None:
            config["lora_weights"] = str(args.lora_weights.expanduser())
        else:
            config["lora_weights"] = config.get("lora_weights", None)
        if args.per_image_seed:
            config["per_image_seed"] = True
        else:
            config["per_image_seed"] = bool(config.get("per_image_seed", False))
        log_dir = Path(config["log_dir"]).expanduser()
    except Exception as error:
        print(f"Configuration error: {error}", file=sys.stderr)
        return 2

    logger, log_path = configure_logging("run_dossr", log_dir)
    run_arguments = {"cli": vars(args), "config": config}
    log_run_info(logger, run_arguments, seed=int(config["seed"]))
    logger.info("Log file: %s", log_path)
    logger.info("Config file: %s", config_path)

    try:
        validate_runtime(config)
        input_dir = Path(config["input_dir"]).expanduser()
        checkpoint = Path(config["checkpoint"]).expanduser()
        model_config = Path(config["model_config"]).expanduser()
        inference_script = Path(config["inference_script"]).expanduser()
        dossr_root = Path(config["dossr_root"]).expanduser()
        for label, path in (
            ("input directory", input_dir),
            ("checkpoint", checkpoint),
            ("model config", model_config),
            ("DoSSR inference script", inference_script),
            ("DoSSR repository", dossr_root),
        ):
            if not path.exists():
                raise FileNotFoundError(f"Missing {label}: {path}")
        if not input_dir.is_dir():
            raise NotADirectoryError(input_dir)
        if input_dir.name.lower() == "test_hr" or (input_dir / "test_HR").exists():
            raise ValueError(
                f"Refusing input_dir that points to or contains test_HR: {input_dir}. "
                "Use a leaf low-resolution folder such as RealSRVal_crop128/test_LR."
            )
        images = [p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
        if not images:
            raise ValueError(f"No supported images found under {input_dir}")

        destination = output_path(config)
        manifest = manifest_for(config)
        prepare_output(destination, manifest, args.overwrite)
        command = build_command(config, destination, profile_memory=args.profile_memory)
        logger.info("Input images: %s", len(images))
        logger.info("Output folder: %s", destination)
        logger.info("DoSSR command: %s", command)

        run_started = time.monotonic()
        process = subprocess.Popen(
            command,
            cwd=dossr_root,
            env={
                **os.environ,
                "PYTHONPATH": os.pathsep.join(
                    [str(dossr_root), os.environ.get("PYTHONPATH", "")]
                ).rstrip(os.pathsep),
            },
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        assert process.stdout is not None
        cache_hits, cache_misses = stream_process_output(process.stdout, logger)
        return_code = process.wait()
        logger.info(
            "OUTPUT CACHE | hits=%s | misses=%s | meaning=existing PNG reused vs newly saved PNG",
            cache_hits,
            cache_misses,
        )
        logger.info("Runner elapsed time: %.2fs", time.monotonic() - run_started)
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, command)
        logger.info("BASELINE COMPLETED | images=%s | output=%s", len(images), destination)
        return 0
    except Exception as error:
        logger.exception("BASELINE FAILED | %s", type(error).__name__)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
