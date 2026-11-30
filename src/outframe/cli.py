"""Local Outframe commands."""

import argparse
import json
import platform
import shutil
import sys
from contextlib import redirect_stdout
from pathlib import Path
from uuid import uuid4

from .geometry import IntrinsicsCalibration
from .pipeline import Settings, reconstruct
from .scene import read_scene


def doctor() -> dict:
    info = {
        "python": platform.python_version(), "os": platform.platform(), "machine": platform.machine(),
        "ffmpeg": shutil.which("ffmpeg"), "ffprobe": shutil.which("ffprobe"),
    }
    try:
        import importlib.util
        import torch
    except ImportError:
        info["torch"] = None
        return info
    info.update(
        torch=torch.__version__, torch_cuda=torch.version.cuda, cuda=torch.cuda.is_available(),
        mps=torch.backends.mps.is_available(),
    )
    info["depth_anything_3_installed"] = importlib.util.find_spec("depth_anything_3") is not None
    if info["cuda"]:
        free, total = torch.cuda.mem_get_info()
        info.update(
            gpu=torch.cuda.get_device_name(), compute_capability=torch.cuda.get_device_capability(),
            wheel_architectures=torch.cuda.get_arch_list(), free_vram_bytes=free, total_vram_bytes=total,
            cuda_smoke=(torch.ones(4, device="cuda") * 2).sum().item() == 8,
        )
    return info


def main() -> int:
    parser = argparse.ArgumentParser(prog="outframe")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor")
    run = commands.add_parser("reconstruct")
    run.add_argument("video", type=Path)
    run.add_argument("--out", type=Path)
    run.add_argument("--profile", choices=["default", "low-vram", "high-detail"], default="default")
    run.add_argument("--device", choices=["auto", "cpu", "cuda"])
    run.add_argument("--completion", choices=["none", "architectural"])
    run.add_argument("--intrinsics", type=Path, help="Use a JSON lens calibration for the display-oriented video")
    for field in ("keyframes", "resolution", "gaussian-budget", "voxel-resolution", "optimization-steps"):
        run.add_argument(f"--{field}", type=int)
    inspect = commands.add_parser("inspect")
    inspect.add_argument("scene", type=Path)
    train = commands.add_parser("train")
    train.add_argument("--config", type=Path, required=True)
    start = train.add_mutually_exclusive_group()
    start.add_argument("--resume", type=Path)
    start.add_argument("--initialize-from", type=Path, help="Start with weights from a compatible checkpoint")
    train.add_argument("--stop-at", type=float, help="Stop updates at this Unix timestamp")
    train.add_argument("--defer-test", action="store_true", help="Reserve test evaluation for a later command")
    check_completion = commands.add_parser("evaluate-completion")
    check_completion.add_argument("--checkpoint", type=Path, required=True)
    reference = check_completion.add_mutually_exclusive_group(required=True)
    reference.add_argument("--manifest", type=Path)
    reference.add_argument("--sample", type=Path)
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--config", type=Path, required=True)
    server = commands.add_parser("serve")
    server.add_argument("--root", type=Path, default=Path("artifacts/server"))
    server.add_argument("--port", type=int, default=8000)
    server.add_argument("--frontend", type=Path, default=Path("frontend/dist"))
    args = parser.parse_args()
    try:
        match args.command:
            case "doctor":
                result = doctor()
            case "reconstruct":
                overrides = {
                    key: getattr(args, key) for key in (
                        "device", "completion", "keyframes", "resolution", "gaussian_budget",
                        "voxel_resolution", "optimization_steps",
                    )
                }
                output = args.out or (Path("artifacts") / uuid4().hex[:12])
                calibration = IntrinsicsCalibration.read(args.intrinsics) if args.intrinsics else None
                with redirect_stdout(sys.stderr):
                    result = reconstruct(
                        args.video, output, Settings.for_profile(args.profile, **overrides),
                        calibration=calibration,
                        progress=lambda stage: print(stage, file=sys.stderr, flush=True),
                    )
                print(f"Scene saved to {output / 'scene.json'}", file=sys.stderr)
            case "inspect":
                result = read_scene(args.scene)
            case "train":
                from .training import train

                result = train(args.config, resume=args.resume, initialize_from=args.initialize_from,
                               deadline=args.stop_at, defer_test=args.defer_test)
            case "evaluate-completion":
                from .training import evaluate_completion

                result = evaluate_completion(args.checkpoint, manifest=args.manifest, sample=args.sample)
            case "evaluate":
                from .evaluation import evaluate

                result = evaluate(args.config)
            case "serve":
                import uvicorn

                from .api import create_app

                uvicorn.run(create_app(args.root, args.frontend), host="127.0.0.1", port=args.port)
                return 0
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (ValueError, RuntimeError, OSError, ImportError) as exc:
        print(f"outframe: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
