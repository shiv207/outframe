"""Voxel evidence, robust structural planes, and bounded architectural inference."""

from dataclasses import dataclass, field
from itertools import product

import numpy as np
from scipy.spatial import cKDTree


@dataclass
class Grid:
    origin: np.ndarray
    cell: float
    shape: tuple[int, int, int]
    surface: np.ndarray = field(init=False)
    free: np.ndarray = field(init=False)
    inferred: np.ndarray = field(init=False)

    UNKNOWN = 0
    FREE = 1
    SURFACE = 2
    INFERRED = 3

    def __post_init__(self) -> None:
        self.surface = np.zeros(self.shape, dtype=np.uint32)
        self.free = np.zeros(self.shape, dtype=np.uint32)
        self.inferred = np.zeros(self.shape, dtype=np.uint8)

    @property
    def state(self) -> np.ndarray:
        state = np.where(self.inferred, self.INFERRED, self.UNKNOWN).astype(np.uint8)
        state[self.free > 0] = self.FREE
        state[self.surface > 0] = self.SURFACE
        return state

    def index(self, points: np.ndarray) -> np.ndarray:
        return np.floor((points - self.origin) / self.cell).astype(np.int32)

    def centers(self, index: np.ndarray) -> np.ndarray:
        return self.origin + (index + .5) * self.cell

    @classmethod
    def around(cls, points: np.ndarray, resolution: int) -> "Grid":
        low, high = points.min(axis=0), points.max(axis=0)
        cell = max(np.ptp(points, axis=0).max(), 1e-6) / (resolution - 4)
        origin = low - 2 * cell
        shape = np.minimum(np.ceil((high - low) / cell).astype(int) + 4, resolution)
        return cls(origin, float(cell), (int(shape[0]), int(shape[1]), int(shape[2])))


def integrate(grid: Grid, origin: np.ndarray, endpoints: np.ndarray, batch: int = 4096) -> None:
    """Traverse rays up to a one-voxel margin before each surface."""
    start = grid.index(origin)
    limits = np.asarray(grid.shape)
    if np.any((start < 0) | (start >= limits)):
        raise ValueError("Ray origin falls outside the grid")
    for offset in range(0, len(endpoints), batch):
        hit = endpoints[offset:offset + batch]
        target = grid.index(hit)
        if np.any((target < 0) | (target >= limits)):
            raise ValueError("Ray endpoint falls outside the grid")
        np.add.at(grid.surface, tuple(target.T), 1)
        grid.inferred[tuple(target.T)] = 0

        vector = hit - origin
        distance = np.linalg.norm(vector, axis=1)
        ray = np.divide(vector, distance[:, None], out=np.zeros_like(vector), where=distance[:, None] > 0)
        step = np.sign(ray).astype(np.int32)
        index = np.broadcast_to(start, target.shape).copy()
        boundary = grid.origin + (index + (step > 0)) * grid.cell
        moving = step != 0
        crossing = np.divide(
            boundary - origin, ray, out=np.full_like(ray, np.inf), where=moving,
        )
        delta = np.divide(grid.cell, np.abs(ray), out=np.full_like(ray, np.inf), where=moving)
        stop = distance - grid.cell
        active = stop > 0
        # Require a complete ray segment through the cell before claiming free space.
        for _ in range(sum(grid.shape)):
            next_t = crossing.min(axis=1)
            active &= next_t < stop
            if not active.any():
                break
            selected = tuple(index[active].T)
            np.add.at(grid.free, selected, 1)
            grid.inferred[selected] = 0
            crossed = (crossing <= next_t[:, None] + 1e-10) & active[:, None]
            index += crossed * step
            np.add(crossing, delta, out=crossing, where=crossed)


@dataclass(frozen=True)
class Plane:
    normal: np.ndarray
    offset: float
    kind: str
    support: np.ndarray

    def metadata(self) -> dict:
        return {
            "normal": self.normal.tolist(), "offset": self.offset, "kind": self.kind,
            "support": len(self.support),
            "bounds": [self.support.min(axis=0).tolist(), self.support.max(axis=0).tolist()],
        }


def fit_planes(
    points: np.ndarray, cell: float, up: np.ndarray, camera_height: float, limit: int = 7
) -> list[Plane]:
    rng = np.random.default_rng(0)
    remaining = points
    minimum = max(12, min(100, int(.035 * len(points))))
    planes: list[Plane] = []
    tolerance = .65 * cell
    for _ in range(limit):
        if len(remaining) < minimum:
            break
        trial = remaining[rng.choice(len(remaining), min(6000, len(remaining)), replace=False)]
        samples = trial[rng.integers(len(trial), size=(240, 3))]
        normals = np.cross(samples[:, 1] - samples[:, 0], samples[:, 2] - samples[:, 0])
        norms = np.linalg.norm(normals, axis=1)
        valid = norms > 1e-9
        normals = normals[valid] / norms[valid, None]
        anchors = samples[valid, 0]
        # Prefer planes nearly horizontal or vertical without snapping or enforcing right angles.
        alignment = np.abs(normals @ up)
        eligible = (alignment > .91) | (alignment < .30)
        normals, anchors = normals[eligible], anchors[eligible]
        if not len(normals):
            break
        offsets = -np.sum(normals * anchors, axis=1)
        counts = (np.abs(trial @ normals.T + offsets) <= tolerance).sum(axis=0)
        best = int(np.argmax(counts))
        hits = np.abs(remaining @ normals[best] + offsets[best]) <= tolerance
        support = remaining[hits]
        if len(support) < minimum:
            break
        remaining = remaining[~hits]
        center = support.mean(axis=0)
        _, singular, basis = np.linalg.svd(support - center, full_matrices=False)
        if singular[1] / np.sqrt(len(support)) < .8 * cell:
            continue
        normal = basis[-1]
        alignment = float(normal @ up)
        height = float(center @ up) - camera_height
        if abs(alignment) > .91 and abs(height) > 1.5 * cell:
            normal = normal * np.sign(alignment)
            kind = "floor" if height < 0 else "ceiling"
        elif abs(alignment) < .30:
            kind = "wall"
        else:
            continue
        planes.append(Plane(normal, -float(center @ normal), kind, support))
    return planes


_CORNERS = np.asarray(list(product((0., 1.), repeat=3)))
_EDGES = np.asarray([
    (a, b) for a in range(8) for b in range(a + 1, 8)
    if np.count_nonzero(_CORNERS[a] != _CORNERS[b]) == 1
])


def _section(low: np.ndarray, cell: float, plane: Plane, axes: np.ndarray) -> np.ndarray:
    corners = low + _CORNERS * cell
    distance = corners @ plane.normal + plane.offset
    a, b = _EDGES.T
    crossed = (distance[a] < 0) != (distance[b] < 0)
    a, b = a[crossed], b[crossed]
    ratios = distance[a] / (distance[a] - distance[b])
    points = np.concatenate((
        corners[a] + (corners[b] - corners[a]) * ratios[:, None],
        corners[np.abs(distance) <= 1e-10 * cell],
    ))
    if not len(points):
        return points
    points = np.unique(np.round((points - low) / cell, 8), axis=0) * cell + low
    flat = (points - points.mean(axis=0)) @ axes.T
    return points[np.argsort(np.arctan2(flat[:, 1], flat[:, 0]))]


def complete(grid: Grid, planes: list[Plane]) -> tuple[np.ndarray, np.ndarray]:
    indices = np.argwhere(grid.state == grid.UNKNOWN)
    centers = grid.centers(indices)
    vertices: list[np.ndarray] = []
    triangles: list[tuple[int, int, int]] = []
    offset = 0
    for plane in planes:
        normal = plane.normal
        tangent = np.cross(normal, np.eye(3)[np.argmin(np.abs(normal))])
        tangent /= np.linalg.norm(tangent)
        axes = np.stack([tangent, np.cross(normal, tangent)])
        distance = np.abs(centers @ normal + plane.offset)
        near = distance <= .5 * grid.cell * np.abs(normal).sum()
        candidates = indices[near]
        tree = cKDTree(plane.support @ axes.T)
        support_distance, _ = tree.query(centers[near] @ axes.T)
        for index in candidates[support_distance <= 2.25 * grid.cell]:
            key = tuple(index)
            if grid.inferred[key]:
                continue
            polygon = _section(grid.origin + index * grid.cell, grid.cell, plane, axes)
            if len(polygon) < 3:
                continue
            grid.inferred[key] = 1
            vertices.append(polygon)
            triangles.extend((offset, offset + i, offset + i + 1) for i in range(1, len(polygon) - 1))
            offset += len(polygon)
    return (
        np.concatenate(vertices).astype(np.float32) if vertices else np.empty((0, 3), dtype=np.float32),
        np.asarray(triangles, dtype=np.uint32).reshape((-1, 3)),
    )
