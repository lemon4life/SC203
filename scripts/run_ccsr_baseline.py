#!/usr/bin/env python3
"""Standardized multi-seed wrapper for external csslc/CCSR inference matching SC203 eval contracts."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

from PIL import Image
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def load_seeds(seeds_file: Path | None, cli_seeds: list[int] | None) -> list[int]:
    if cli_seeds:
        seeds = [int(s) for s in cli_seeds]
    elif seeds_file is not None:
        raw = yaml.safe_load(seeds_file.expanduser().read_text(encoding="utf-8"))
        if isinstance(raw, dict) and "seeds" in raw:
            seeds = [int(s) for s in raw["seeds"]]
        elif isinstance(raw, list):
            seeds = [int(s) for s in raw]
        else:
            raise ValueError(f"Invalid seeds YAML structure in {seeds_file}")
    else:
        raise ValueError("Provide either --seeds-file or --seeds")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError(f"Seeds must be non-empty and unique, got {seeds}")
    return seeds


def detect_ccsr_script(ccsr_root: Path, ccsr_script: Path | None) -> Path:
    if ccsr_script is not None:
        resolved = ccsr_script.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"CCSR script not found: {resolved}")
        return resolved
    root = ccsr_root.expanduser().resolve()
    for candidate in ("test_ccsr_tile.py", "inference_ccsr.py", "inference.py"):
        p = root / candidate
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"No CCSR inference script (test_ccsr_tile.py / inference_ccsr.py) found in {root}"
    )


def inspect_supported_flags(
    python_exe: str,
    script_path: Path,
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
) -> set[str]:
    """Query `--help` and read script text to detect supported CLI flags safely."""
    flags: set[str] = set()
    try:
        proc = subprocess.run(
            [python_exe, str(script_path), "--help"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
            cwd=cwd,
            env=env,
        )
        text = proc.stdout + "\n" + proc.stderr
        for token in text.split():
            if token.startswith("--"):
                flags.add(token.rstrip(",):]"))
    except Exception:
        pass
    try:
        src = script_path.read_text(encoding="utf-8", errors="ignore")
        for line in src.splitlines():
            if "add_argument" in line and "--" in line:
                for part in line.split("'"):
                    if part.startswith("--"):
                        flags.add(part)
                for part in line.split('"'):
                    if part.startswith("--"):
                        flags.add(part)
    except Exception:
        pass
    return flags


def build_ccsr_arg_list(
    *,
    supported_flags: set[str],
    pretrained_model_path: Path,
    controlnet_model_path: Path,
    vae_model_path: Path,
    image_dir: Path,
    out_dir: Path,
    baseline_name: str,
    sample_method: str,
    steps: int,
    t_max: float,
    t_min: float,
    start_point: str,
    guidance_scale: float,
    upscale: int,
    process_size: int,
    seed: int,
) -> list[str]:
    """Construct CLI arguments compatible with csslc/CCSR test_ccsr_tile / inference variants."""
    args: list[str] = []

    def add_if(flag: str, val: Any, fallback_flags: tuple[str, ...] = ()) -> None:
        if not supported_flags or flag in supported_flags:
            args.extend([flag, str(val)])
            return
        for fb in fallback_flags:
            if fb in supported_flags:
                args.extend([fb, str(val)])
                return

    add_if("--pretrained_model_path", pretrained_model_path)
    add_if("--controlnet_model_path", controlnet_model_path)
    add_if("--vae_model_path", vae_model_path)
    add_if("--baseline_name", baseline_name)
    add_if("--image_path", image_dir, ("--input", "--input_dir"))
    add_if("--output_dir", out_dir, ("--output",))
    add_if("--sample_method", sample_method)
    add_if("--num_inference_steps", steps, ("--steps",))
    add_if("--t_max", t_max)
    add_if("--t_min", t_min)
    add_if("--start_point", start_point)
    add_if("--guidance_scale", guidance_scale)
    add_if("--upscale", upscale, ("--sr_scale",))
    add_if("--process_size", process_size)
    if "--start_steps" in supported_flags:
        args.extend(["--start_steps", "999"])
    if "--sample_times" in supported_flags:
        args.extend(["--sample_times", "1"])
    if baseline_name == "ccsr-v2" and "--use_vae_encode_condition" in supported_flags:
        args.append("--use_vae_encode_condition")
    if "--seed" in supported_flags:
        args.extend(["--seed", str(int(seed))])
    return args


def _collect_and_verify_outputs(
    seed_out_dir: Path,
    input_images: list[Path],
    expected_out_size: int,
) -> int:
    """Normalize CCSR outputs into flat `<seed_dir>/<stem>.png` and verify size."""
    expected_dim = (expected_out_size, expected_out_size)
    found_by_stem: dict[str, Path] = {}
    for p in sorted(seed_out_dir.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and not p.name.endswith("_compare.png"):
            found_by_stem.setdefault(p.stem, p)

    verified = 0
    for in_path in input_images:
        stem = in_path.stem
        out_path = seed_out_dir / f"{stem}.png"
        if not out_path.is_file():
            # Check exact stem or CCSR suffix matches (e.g. `<stem>_ccsr.png` or subdir output)
            cand = found_by_stem.get(stem)
            if cand is None:
                prefix_matches = [
                    p for st, p in found_by_stem.items() if st == stem or st.startswith(f"{stem}_")
                ]
                cand = prefix_matches[0] if prefix_matches else None
            if cand is None:
                raise FileNotFoundError(
                    f"Expected CCSR output for {in_path.name} missing under {seed_out_dir}"
                )
            with Image.open(cand) as im:
                im.convert("RGB").save(out_path)
            if cand.resolve() != out_path.resolve():
                cand.unlink(missing_ok=True)
        with Image.open(out_path) as out_im:
            if out_im.size != expected_dim:
                raise ValueError(
                    f"Output {out_path} has size {out_im.size}, expected {expected_dim}"
                )
        verified += 1
    return verified


def run_ccsr_baseline(
    *,
    ccsr_root: Path,
    ccsr_script: Path | None,
    pretrained_model_path: Path,
    controlnet_model_path: Path,
    vae_model_path: Path,
    input_dir: Path,
    output_root: Path,
    seeds: list[int],
    baseline_name: str = "ccsr-v2",
    sample_method: str = "ddpm",
    steps: int = 6,
    t_max: float = 0.6667,
    t_min: float = 0.5,
    start_point: str = "lr",
    guidance_scale: float = 4.5,
    upscale: int = 4,
    process_size: int = 512,
    expected_input_size: int = 128,
    expected_output_size: int = 512,
    strict_smoke: bool = False,
    skip_existing: bool = True,
    python_exe: str = sys.executable,
) -> dict[str, Any]:
    """Run external CCSR inference deterministically across requested seeds."""
    script_path = detect_ccsr_script(ccsr_root, ccsr_script)
    in_dir = input_dir.expanduser().resolve()
    if not in_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: {in_dir}")
    all_inputs = sorted(
        p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not all_inputs:
        raise ValueError(f"No input images found in {in_dir}")
    for p in all_inputs:
        with Image.open(p) as im:
            if im.size != (expected_input_size, expected_input_size):
                raise ValueError(f"Input {p} has size {im.size}, expected {(expected_input_size, expected_input_size)}")

    active_seeds = list(seeds[:2]) if strict_smoke else list(seeds)
    out_root = (
        output_root.expanduser().parent / f"{output_root.name}_smoke"
        if strict_smoke
        else output_root.expanduser()
    )
    out_root.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"
    ccsr_root_resolved = str(ccsr_root.expanduser().resolve())
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{ccsr_root_resolved}:{existing_pp}" if existing_pp else ccsr_root_resolved

    supported_flags = inspect_supported_flags(
        python_exe,
        script_path,
        cwd=Path(ccsr_root_resolved),
        env=env,
    )

    with tempfile.TemporaryDirectory(prefix="sc203-ccsr-in-") as tmpdir:
        if strict_smoke:
            staged_in = Path(tmpdir) / "smoke_in"
            staged_in.mkdir(parents=True, exist_ok=True)
            active_inputs = all_inputs[:5]
            for src_im in active_inputs:
                shutil.copy2(src_im, staged_in / src_im.name)
            run_input_dir = staged_in
        else:
            active_inputs = all_inputs
            run_input_dir = in_dir

        seed_summaries: list[dict[str, Any]] = []
        wrapper_code = (
            "import random, runpy, sys, numpy as np, torch; "
            "exec('try:\\n import huggingface_hub\\n if not hasattr(huggingface_hub, \"cached_download\"): huggingface_hub.cached_download = huggingface_hub.hf_hub_download\\nexcept Exception:\\n pass\\ntry:\\n import diffusers.loaders as _dl\\n if not hasattr(_dl, \"FromOriginalControlnetMixin\") and hasattr(_dl, \"FromOriginalModelMixin\"): _dl.FromOriginalControlnetMixin = _dl.FromOriginalModelMixin\\nexcept Exception:\\n pass\\ntry:\\n import diffusers.models.attention as _da\\n from diffusers.models import normalization as _dn\\n if not hasattr(_da, \"AdaGroupNorm\") and hasattr(_dn, \"AdaGroupNorm\"): _da.AdaGroupNorm = _dn.AdaGroupNorm\\nexcept Exception:\\n pass'); "
            "seed = int(sys.argv[1]); script = sys.argv[2]; sys.argv = [script] + sys.argv[3:]; "
            "random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); "
            "torch.cuda.manual_seed_all(seed) if torch.cuda.is_available() else None; "
            "runpy.run_path(script, run_name='__main__')"
        )

        for seed in active_seeds:
            seed_dir = out_root / f"seed_{seed}"
            manifest_path = seed_dir / "run_manifest.json"
            if skip_existing and manifest_path.is_file():
                try:
                    n_ok = _collect_and_verify_outputs(seed_dir, active_inputs, expected_output_size)
                    if n_ok == len(active_inputs):
                        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
                        print(f"[SKIP] CCSR seed={seed} already complete ({n_ok} images)", flush=True)
                        seed_summaries.append(existing)
                        continue
                except Exception:
                    pass

            seed_dir.mkdir(parents=True, exist_ok=True)
            ccsr_args = build_ccsr_arg_list(
                supported_flags=supported_flags,
                pretrained_model_path=pretrained_model_path.expanduser().resolve(),
                controlnet_model_path=controlnet_model_path.expanduser().resolve(),
                vae_model_path=vae_model_path.expanduser().resolve(),
                image_dir=run_input_dir,
                out_dir=seed_dir,
                baseline_name=baseline_name,
                sample_method=sample_method,
                steps=steps,
                t_max=t_max,
                t_min=t_min,
                start_point=start_point,
                guidance_scale=guidance_scale,
                upscale=upscale,
                process_size=process_size,
                seed=seed,
            )
            cmd = [python_exe, "-u", "-c", wrapper_code, str(seed), str(script_path), *ccsr_args]
            print(f"[CCSR] Running seed={seed} on {len(active_inputs)} images...", flush=True)
            t0 = time.monotonic()
            subprocess.run(cmd, cwd=ccsr_root_resolved, env=env, check=True)
            elapsed = time.monotonic() - t0
            n_ok = _collect_and_verify_outputs(seed_dir, active_inputs, expected_output_size)

            seed_manifest = {
                "created_at": datetime.now(timezone.utc).isoformat(),
                "method": "ccsr",
                "baseline_name": baseline_name,
                "seed": int(seed),
                "input_dir": str(in_dir),
                "output_dir": str(seed_dir),
                "num_images": n_ok,
                "sample_method": sample_method,
                "steps": int(steps),
                "t_max": float(t_max),
                "t_min": float(t_min),
                "start_point": start_point,
                "guidance_scale": float(guidance_scale),
                "upscale": int(upscale),
                "process_size": int(process_size),
                "total_wall_sec": round(elapsed, 3),
                "mean_sec_per_image": round(elapsed / float(max(1, n_ok)), 4),
                "script_path": str(script_path),
                "strict_smoke": bool(strict_smoke),
            }
            manifest_path.write_text(json.dumps(seed_manifest, indent=2) + "\n", encoding="utf-8")
            seed_summaries.append(seed_manifest)

    return {
        "output_root": str(out_root),
        "num_seeds": len(seed_summaries),
        "num_images_per_seed": len(active_inputs),
        "seeds": [s["seed"] for s in seed_summaries],
        "mean_sec_per_image": round(
            sum(s["mean_sec_per_image"] for s in seed_summaries) / float(max(1, len(seed_summaries))),
            4,
        ),
    }


def run_dry_run_cpu() -> int:
    """Offline CPU verification using a mock CCSR inference script."""
    with tempfile.TemporaryDirectory(prefix="sc203-ccsr-dry-") as tmpdir:
        tmp = Path(tmpdir)
        mock_root = tmp / "CCSR"
        mock_root.mkdir()
        mock_script = mock_root / "test_ccsr_tile.py"
        mock_script.write_text(
            "import argparse\n"
            "from pathlib import Path\n"
            "from PIL import Image\n"
            "import random\n"
            "p = argparse.ArgumentParser()\n"
            "p.add_argument('--pretrained_model_path', required=True)\n"
            "p.add_argument('--controlnet_model_path', required=True)\n"
            "p.add_argument('--vae_model_path', required=True)\n"
            "p.add_argument('--baseline_name', default='ccsr-v2')\n"
            "p.add_argument('--image_path', required=True)\n"
            "p.add_argument('--output_dir', required=True)\n"
            "p.add_argument('--sample_method', default='ddpm')\n"
            "p.add_argument('--num_inference_steps', type=int, default=6)\n"
            "p.add_argument('--t_max', type=float, default=0.6667)\n"
            "p.add_argument('--t_min', type=float, default=0.5)\n"
            "p.add_argument('--start_point', default='lr')\n"
            "p.add_argument('--guidance_scale', type=float, default=4.5)\n"
            "p.add_argument('--upscale', type=int, default=4)\n"
            "p.add_argument('--process_size', type=int, default=512)\n"
            "args = p.parse_args()\n"
            "out = Path(args.output_dir); out.mkdir(parents=True, exist_ok=True)\n"
            "c = random.randint(0, 255)\n"
            "for im_p in sorted(Path(args.image_path).glob('*.png')):\n"
            "    Image.new('RGB', (512, 512), (c, c, c)).save(out / f'{im_p.stem}.png')\n",
            encoding="utf-8",
        )
        in_dir = tmp / "inputs"
        in_dir.mkdir()
        for idx in range(7):
            Image.new("RGB", (128, 128), (idx * 20, idx * 20, idx * 20)).save(in_dir / f"img_{idx:02d}.png")
        dummy_weights = tmp / "weights"
        dummy_weights.mkdir()

        smoke_res = run_ccsr_baseline(
            ccsr_root=mock_root,
            ccsr_script=None,
            pretrained_model_path=dummy_weights,
            controlnet_model_path=dummy_weights,
            vae_model_path=dummy_weights,
            input_dir=in_dir,
            output_root=tmp / "ccsr_out",
            seeds=[42, 43, 44],
            strict_smoke=True,
            skip_existing=False,
        )
        assert smoke_res["num_seeds"] == 2
        assert smoke_res["num_images_per_seed"] == 5
        assert smoke_res["seeds"] == [42, 43]

        full_res = run_ccsr_baseline(
            ccsr_root=mock_root,
            ccsr_script=None,
            pretrained_model_path=dummy_weights,
            controlnet_model_path=dummy_weights,
            vae_model_path=dummy_weights,
            input_dir=in_dir,
            output_root=tmp / "ccsr_out",
            seeds=[42, 43],
            strict_smoke=False,
            skip_existing=True,
        )
        assert full_res["num_images_per_seed"] == 7
        # Re-run with skip_existing=True to confirm resume path succeeds
        resumed = run_ccsr_baseline(
            ccsr_root=mock_root,
            ccsr_script=None,
            pretrained_model_path=dummy_weights,
            controlnet_model_path=dummy_weights,
            vae_model_path=dummy_weights,
            input_dir=in_dir,
            output_root=tmp / "ccsr_out",
            seeds=[42, 43],
            strict_smoke=False,
            skip_existing=True,
        )
        assert resumed["num_seeds"] == 2

    print("[PASS] run_ccsr_baseline.py --dry-run-cpu (smoke, wrapper seeding, 512x512 check, resume)")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ccsr-root", type=Path, default=Path("/content/external_CCSR"))
    parser.add_argument("--ccsr-script", type=Path, default=None)
    parser.add_argument("--python-exe", type=str, default=sys.executable)
    parser.add_argument("--pretrained-model-path", type=Path, default=None)
    parser.add_argument("--controlnet-model-path", type=Path, default=None)
    parser.add_argument("--vae-model-path", type=Path, default=None)
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--seeds-file", type=Path, default=Path("configs/seeds_10.yaml"))
    parser.add_argument("--seeds", type=int, nargs="*", default=None)
    parser.add_argument("--baseline-name", type=str, default="ccsr-v2")
    parser.add_argument("--sample-method", type=str, default="ddpm")
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--t-max", type=float, default=0.6667)
    parser.add_argument("--t-min", type=float, default=0.5)
    parser.add_argument("--start-point", type=str, default="lr")
    parser.add_argument("--guidance-scale", type=float, default=4.5)
    parser.add_argument("--upscale", type=int, default=4)
    parser.add_argument("--process-size", type=int, default=512)
    parser.add_argument("--expected-input-size", type=int, default=128)
    parser.add_argument("--expected-output-size", type=int, default=512)
    parser.add_argument("--strict-smoke", action="store_true")
    parser.add_argument("--skip-existing", action="store_true", default=True)
    parser.add_argument("--no-skip-existing", action="store_false", dest="skip_existing")
    parser.add_argument("--dry-run-cpu", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run_cpu:
        return run_dry_run_cpu()
    required = {
        "--pretrained-model-path": args.pretrained_model_path,
        "--controlnet-model-path": args.controlnet_model_path,
        "--vae-model-path": args.vae_model_path,
        "--input-dir": args.input_dir,
        "--output-root": args.output_root,
    }
    missing = [k for k, v in required.items() if v is None]
    if missing:
        raise ValueError(f"Missing required arguments: {missing}")

    seeds = load_seeds(args.seeds_file, args.seeds)
    summary = run_ccsr_baseline(
        ccsr_root=args.ccsr_root,
        ccsr_script=args.ccsr_script,
        pretrained_model_path=args.pretrained_model_path,
        controlnet_model_path=args.controlnet_model_path,
        vae_model_path=args.vae_model_path,
        input_dir=args.input_dir,
        output_root=args.output_root,
        seeds=seeds,
        baseline_name=args.baseline_name,
        sample_method=args.sample_method,
        steps=args.steps,
        t_max=args.t_max,
        t_min=args.t_min,
        start_point=args.start_point,
        guidance_scale=args.guidance_scale,
        upscale=args.upscale,
        process_size=args.process_size,
        expected_input_size=args.expected_input_size,
        expected_output_size=args.expected_output_size,
        strict_smoke=args.strict_smoke,
        skip_existing=args.skip_existing,
        python_exe=args.python_exe,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
