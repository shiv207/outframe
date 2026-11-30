"""Binary 3D Gaussian Splatting PLY plus optional CUDA optimization."""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

SH0 = 0.28209479177387814
FIELDS = (
    "x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
    "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3",
)


@dataclass(frozen=True)
class Splats:
    xyz: np.ndarray
    dc: np.ndarray
    opacity_logit: np.ndarray
    log_scale: np.ndarray
    quat: np.ndarray

    @property
    def rgb(self) -> np.ndarray:
        return (self.dc * SH0 + 0.5).clip(0, 1)


def make_splats(xyz: np.ndarray, rgb: np.ndarray, cell: float) -> Splats:
    count = len(xyz)
    quat = np.zeros((count, 4), dtype=np.float32)
    quat[:, 0] = 1.
    return Splats(
        xyz.astype(np.float32), (rgb.astype(np.float32) / 255. - .5) / SH0,
        np.full((count, 1), 1.4, dtype=np.float32),
        np.full((count, 3), np.log(cell * .75), dtype=np.float32), quat,
    )


def write_splats(path: Path, splats: Splats) -> None:
    count = len(splats.xyz)
    data = np.column_stack((
        splats.xyz, np.zeros((count, 3)), splats.dc, splats.opacity_logit,
        splats.log_scale, splats.quat,
    )).astype("<f4")
    with path.open("wb") as stream:
        stream.write(f"ply\nformat binary_little_endian 1.0\nelement vertex {count}\n".encode())
        for name in FIELDS:
            stream.write(f"property float {name}\n".encode())
        stream.write(b"end_header\n")
        data.tofile(stream)


def read_splats(path: Path) -> Splats:
    if not path.is_file():
        raise ValueError(f"Gaussian PLY unavailable: {path}")
    with path.open("rb") as stream:
        if stream.readline() != b"ply\n" or stream.readline() != b"format binary_little_endian 1.0\n":
            raise ValueError("Expected a binary little-endian Outframe Gaussian PLY")
        vertex = stream.readline(64).split()
        if len(vertex) != 3 or vertex[:2] != [b"element", b"vertex"]:
            raise ValueError("Invalid Gaussian PLY vertex element")
        count = int(vertex[2])
        fields = tuple(stream.readline(64).decode().strip() for _ in FIELDS)
        if fields != tuple(f"property float {name}" for name in FIELDS):
            raise ValueError("Unexpected Gaussian PLY vertex schema")
        if stream.readline(64) != b"end_header\n" or count < 0:
            raise ValueError("Invalid Gaussian PLY header")
        data = np.fromfile(stream, dtype="<f4")
    if data.size != count * len(FIELDS) or not np.isfinite(data).all():
        raise ValueError("Invalid Gaussian PLY vertex data")
    data = data.reshape((count, len(FIELDS)))
    return Splats(data[:, :3], data[:, 6:9], data[:, 9:10], data[:, 10:13], data[:, 13:17])


def write_points(path: Path, xyz: np.ndarray, rgb: np.ndarray) -> None:
    data = np.empty(len(xyz), dtype=[("xyz", "<f4", (3,)), ("rgb", "u1", (3,))])
    data["xyz"], data["rgb"] = xyz, rgb
    with path.open("wb") as stream:
        stream.write((
            f"ply\nformat binary_little_endian 1.0\nelement vertex {len(xyz)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        ).encode())
        data.tofile(stream)


def optimize(
    splats: Splats, geometry, steps: int, check_cancel: Callable[[], None],
    *, gradient_weight: float = .75,
) -> Splats:
    """Keep evidence centers fixed during appearance and footprint refinement."""
    try:
        import torch
        from gsplat import rasterization
    except ImportError as exc:
        raise RuntimeError("Install the cuda-splats extra to optimize Gaussians") from exc

    if not torch.cuda.is_available():
        raise RuntimeError("Gaussian optimization requires a CUDA device")
    device = torch.device("cuda")
    xyz = torch.tensor(splats.xyz, device=device)
    quat = torch.tensor(splats.quat, device=device)
    initial_scale = torch.tensor(splats.log_scale, device=device)
    scale = torch.nn.Parameter(initial_scale.clone())
    opacity = torch.nn.Parameter(torch.tensor(splats.opacity_logit[:, 0], device=device))
    colors = torch.nn.Parameter(torch.tensor(splats.rgb, device=device))
    optimizer = torch.optim.Adam((scale, opacity, colors), lr=.015)
    height, width = geometry.rgb.shape[1:3]
    for step in range(steps):
        check_cancel()
        index = step % len(geometry.cameras)
        camera = geometry.cameras[index]
        pose = torch.eye(4, device=device)
        pose[:3] = torch.as_tensor(camera.w2c, dtype=torch.float32, device=device)
        k = torch.as_tensor(camera.k, dtype=torch.float32, device=device)
        target = torch.tensor(geometry.rgb[index] / 255., dtype=torch.float32, device=device)
        render, alpha, _ = rasterization(
            xyz, quat, scale.exp(), opacity.sigmoid(), colors.clamp(0, 1),
            pose[None], k[None], width, height, packed=True, radius_clip=0.,
        )
        error = render[0] - target
        coverage = alpha[0].detach()
        loss = (error.abs() * (coverage > .05)).mean()
        supported = coverage > .25
        horizontal_error = (error[:, 1:] - error[:, :-1]).abs()
        vertical_error = (error[1:] - error[:-1]).abs()
        # Compare image gradients only between pairs of covered pixels.
        loss = loss + gradient_weight * (
            (horizontal_error * (supported[:, 1:] & supported[:, :-1])).mean()
            + (vertical_error * (supported[1:] & supported[:-1])).mean()
        )
        loss = loss + .01 * (scale - initial_scale).square().mean()
        if not torch.isfinite(loss):
            raise RuntimeError("gsplat optimization produced a non-finite loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            scale.copy_(torch.maximum(initial_scale - .7, torch.minimum(scale, initial_scale + .7)))
            opacity.clamp_(-6, 6)
            colors.clamp_(0, 1)
    return Splats(
        splats.xyz, (colors.detach().cpu().numpy() - .5) / SH0,
        opacity.detach().cpu().numpy()[:, None], scale.detach().cpu().numpy(), splats.quat,
    )
