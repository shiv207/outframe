"""Run actual CUDA and gsplat kernels, including rasterization gradients."""

import json
import sys
import traceback
from contextlib import redirect_stdout
from time import perf_counter

import torch


result = {"torch": torch.__version__, "torch_cuda": torch.version.cuda}
try:
    result.update(
        gpu=torch.cuda.get_device_name(),
        compute_capability=torch.cuda.get_device_capability(),
        wheel_architectures=torch.cuda.get_arch_list(),
        free_and_total_vram_bytes=torch.cuda.mem_get_info(),
    )
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    x = torch.arange(1024, dtype=torch.float32, device="cuda", requires_grad=True)
    loss = (x * x).sum()
    loss.backward()
    torch.testing.assert_close(x.grad, 2 * x)
    torch.cuda.synchronize()
    result["kernel"] = {
        "passed": True, "seconds": perf_counter() - started,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    del x, loss

    with redirect_stdout(sys.stderr):
        import gsplat
        from gsplat import rasterization

    result["gsplat"] = gsplat.__version__
    torch.cuda.reset_peak_memory_stats()
    started = perf_counter()
    means = torch.tensor([[-.2, 0., 2.], [.2, 0., 2.], [0., .2, 2.5]],
                         device="cuda", requires_grad=True)
    quats = torch.tensor([[1., 0., 0., 0.]] * 3, device="cuda")
    scales = torch.full((3, 3), .08, device="cuda", requires_grad=True)
    opacities = torch.full((3,), .8, device="cuda", requires_grad=True)
    colors = torch.tensor([[1., .2, .1], [.1, 1., .2], [.2, .1, 1.]],
                          device="cuda", requires_grad=True)
    view = torch.eye(4, device="cuda")[None]
    k = torch.tensor([[[60., 0., 32.], [0., 60., 32.], [0., 0., 1.]]], device="cuda")
    with redirect_stdout(sys.stderr):
        rgb, alpha, _ = rasterization(means, quats, scales, opacities, colors, view, k,
                                     64, 64, packed=True, radius_clip=0.)
    assert rgb.shape == (1, 64, 64, 3) and torch.isfinite(rgb).all()
    assert alpha.max() > 0
    loss = rgb.square().mean() + .01 * alpha.mean()
    loss.backward()
    for parameter in (means, scales, opacities, colors):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    torch.cuda.synchronize()
    result["rasterization"] = {
        "forward_passed": True, "backward_passed": True,
        "seconds_including_jit": perf_counter() - started, "loss": loss.item(),
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
    }
except Exception as exc:
    result["error"] = f"{type(exc).__name__}: {exc}"
    traceback.print_exc()
finally:
    print(json.dumps(result, indent=2))
sys.exit(1 if "error" in result else 0)
