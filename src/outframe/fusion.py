"""Retain depth samples with cross-view geometric support."""

from dataclasses import dataclass

import numpy as np

from .geometry import Geometry, project, unproject


@dataclass(frozen=True)
class Observations:
    points: tuple[np.ndarray, ...]
    colors: tuple[np.ndarray, ...]
    agreement: tuple[np.ndarray, ...]
    candidate_count: int


@dataclass(frozen=True)
class Cloud:
    xyz: np.ndarray
    rgb: np.ndarray
    samples: np.ndarray
    agreement: np.ndarray
    cell: float


def valid_depth(geometry: Geometry) -> np.ndarray:
    valid = np.isfinite(geometry.depth) & (geometry.depth > 0) & np.isfinite(geometry.confidence)
    for index, mask in enumerate(valid):
        if mask.any():
            z = geometry.depth[index]
            score = geometry.confidence[index]
            near, far = np.percentile(z[mask], [.5, 98.5])
            threshold = np.percentile(score[mask], 15)
            valid[index] &= (z >= near) & (z <= far) & (score >= threshold)
    return valid


def observe(
    geometry: Geometry, pixel_stride: int = 2, depth_tolerance: float = .05, batch: int = 8192
) -> Observations:
    valid = valid_depth(geometry)
    height, width = valid.shape[1:]
    points: list[np.ndarray] = []
    colors: list[np.ndarray] = []
    agreement: list[np.ndarray] = []
    candidate_count = 0
    for index, camera in enumerate(geometry.cameras):
        y, x = np.nonzero(valid[index, ::pixel_stride, ::pixel_stride])
        y, x = y * pixel_stride, x * pixel_stride
        xyz = unproject(camera, np.column_stack((x, y)), geometry.depth[index, y, x])
        candidate_count += len(xyz)
        matches = np.zeros(len(xyz), dtype=np.uint8)
        contradictions = np.zeros(len(xyz), dtype=np.uint8)
        for other, target in enumerate(geometry.cameras):
            if index == other:
                continue
            for start in range(0, len(xyz), batch):
                stop = start + batch
                uv, z = project(target, xyz[start:stop])
                u, v = uv.T
                visible = np.flatnonzero(
                    (z > 0) & (u >= 0) & (v >= 0) & (u <= width - 1) & (v <= height - 1)
                )
                ix, iy = np.rint(uv[visible]).astype(np.int32).T
                supported = valid[other, iy, ix]
                visible, ix, iy = visible[supported], ix[supported], iy[supported]
                expected = geometry.depth[other, iy, ix]
                relative = (z[visible] - expected) / expected
                matches[start + visible] += (np.abs(relative) <= depth_tolerance)
                # A sample behind the depth in the other view can be occluded.
                contradictions[start + visible] += relative < -depth_tolerance
        # One agreeing view supports a surface only if stronger direct contradictions are absent.
        keep = (matches > 0) & (matches > contradictions)
        points.append(xyz[keep])
        colors.append(geometry.rgb[index, y[keep], x[keep]])
        agreement.append(matches[keep] + 1)
    return Observations(tuple(points), tuple(colors), tuple(agreement), candidate_count)


def downsample(observations: Observations, cell: float, budget: int) -> Cloud:
    xyz = np.concatenate(observations.points)
    rgb = np.concatenate(observations.colors)
    agreement = np.concatenate(observations.agreement)
    low = xyz.min(axis=0)
    while True:
        index = np.floor((xyz - low) / cell).astype(np.int32)
        _, inverse, counts = np.unique(index, axis=0, return_inverse=True, return_counts=True)
        if len(counts) <= budget:
            break
        cell *= 1.22
    positions = np.column_stack([
        np.bincount(inverse, weights=values) / counts for values in xyz.T
    ])
    colors = np.column_stack([
        np.bincount(inverse, weights=values) / counts for values in rgb.T
    ])
    support = np.zeros(len(counts), dtype=np.uint8)
    np.maximum.at(support, inverse, agreement)
    return Cloud(positions, colors.round().astype(np.uint8), counts, support, cell)
