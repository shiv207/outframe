"""Geometry exchange uses optical-axis depth and right-handed OpenCV cameras."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from .ingestion import Frame

@dataclass(frozen=True)
class Camera:
    k: np.ndarray
    w2c: np.ndarray

    @property
    def center(self) -> np.ndarray:
        return -self.w2c[:3, :3].T @ self.w2c[:3, 3]


def rescale_intrinsics(
    k: np.ndarray, source: tuple[int, int], target: tuple[int, int]
) -> np.ndarray:
    return np.diag([target[0] / source[0], target[1] / source[1], 1.]) @ k


@dataclass(frozen=True)
class IntrinsicsCalibration:
    image_size: tuple[int, int]
    fx: float
    fy: float
    cx: float
    cy: float

    @classmethod
    def read(cls, path: Path) -> "IntrinsicsCalibration":
        data = json.loads(path.read_text())
        if not isinstance(data, dict) or set(data) != {"image_size", "fx", "fy", "cx", "cy"}:
            raise ValueError("Calibration must define image_size, fx, fy, cx, and cy")
        size = data["image_size"]
        if (not isinstance(size, list) or len(size) != 2
                or any(type(value) is not int or value <= 0 for value in size)):
            raise ValueError("Calibration image_size must be [width, height] in pixels")
        fx, fy, cx, cy = (data[key] for key in ("fx", "fy", "cx", "cy"))
        if not all(type(value) in (int, float) and np.isfinite(value) for value in (fx, fy, cx, cy)):
            raise ValueError("Calibration focal lengths and principal point must be finite numbers")
        width, height = size
        if min(fx, fy) <= 0 or not (0 <= cx < width and 0 <= cy < height):
            raise ValueError("Calibration needs positive focal lengths and a principal point inside the frame")
        return cls((width, height), float(fx), float(fy), float(cx), float(cy))

    def matrix(self, target: tuple[int, int]) -> np.ndarray:
        k = np.array([[self.fx, 0., self.cx], [0., self.fy, self.cy], [0., 0., 1.]])
        return rescale_intrinsics(k, self.image_size, target)


def unproject(camera: Camera, pixels: np.ndarray, depth: np.ndarray) -> np.ndarray:
    homogeneous = np.column_stack((pixels, np.ones(len(pixels))))
    local = (homogeneous @ np.linalg.inv(camera.k).T) * depth[:, None]
    return (local - camera.w2c[:3, 3]) @ camera.w2c[:3, :3]


def project(camera: Camera, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    local = points @ camera.w2c[:3, :3].T + camera.w2c[:3, 3]
    homogeneous = local @ camera.k.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return homogeneous[:, :2] / homogeneous[:, 2:3], local[:, 2]


@dataclass(frozen=True)
class Geometry:
    depth: np.ndarray
    confidence: np.ndarray
    rgb: np.ndarray
    cameras: tuple[Camera, ...]
    model: str
    revision: str
    scale: str = "relative"


class GeometryBackend(Protocol):
    def infer(self, frames: list["Frame"], resolution: int, device: str) -> Geometry: ...


class DepthAnything:
    def infer(self, frames: list["Frame"], resolution: int, device: str) -> Geometry:
        from .da3_runtime import DA3_MODEL, DA3_REVISION, predict

        prediction = predict([frame.rgb for frame in frames], resolution=resolution, device=device)
        if prediction.depth is None or prediction.conf is None or prediction.processed_images is None:
            raise RuntimeError("DA3 did not return aligned RGB, depth and confidence")
        if prediction.intrinsics is None or prediction.extrinsics is None:
            raise RuntimeError("DA3 did not return camera calibration")
        depth = np.asarray(prediction.depth, dtype=np.float32)
        confidence = np.asarray(prediction.conf, dtype=np.float32)
        rgb = np.asarray(prediction.processed_images, dtype=np.uint8)
        if depth.ndim != 3 or depth.shape != confidence.shape or rgb.shape != (*depth.shape, 3):
            raise RuntimeError("DA3 depth, confidence and processed images disagree in shape")
        if len(depth) != len(frames) or len(prediction.intrinsics) != len(frames) or len(
            prediction.extrinsics
        ) != len(frames):
            raise RuntimeError("DA3 output frame count disagrees with its input")
        cameras = tuple(
            Camera(np.asarray(k, dtype=np.float64), np.asarray(pose, dtype=np.float64)[:3, :4])
            for k, pose in zip(prediction.intrinsics, prediction.extrinsics, strict=True)
        )
        if any(
            camera.k.shape != (3, 3)
            or camera.w2c.shape != (3, 4)
            or not np.isfinite(camera.w2c).all()
            or not np.isfinite(camera.k).all()
            or min(camera.k[0, 0], camera.k[1, 1]) <= 0
            or not np.allclose(camera.w2c[:, :3] @ camera.w2c[:, :3].T, np.eye(3), atol=1e-3)
            or np.linalg.det(camera.w2c[:, :3]) <= 0
            for camera in cameras
        ):
            raise RuntimeError("DA3 returned invalid camera matrices")
        return Geometry(depth, confidence, rgb, cameras, DA3_MODEL, DA3_REVISION)
