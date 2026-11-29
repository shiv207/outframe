"""Decode display-oriented frames and select sharp, overlapping keyframes."""

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryFile

import cv2
import numpy as np

MAX_SECONDS = 120
MAX_CANDIDATES = 72
MAX_IMAGE_SIDE = 640


@dataclass(frozen=True)
class Video:
    width: int
    height: int
    duration: float
    fps: str
    rotation_degrees: int
    codec: str
    camera_tags: dict[str, str]


@dataclass(frozen=True)
class Frame:
    timestamp: float
    rgb: np.ndarray


@dataclass(frozen=True)
class Selection:
    frames: list[Frame]
    status: str
    pairs_with_overlap: int
    pairs_with_parallax: int


def probe(path: Path) -> Video:
    if path.suffix.lower() not in {".mp4", ".mov"}:
        raise ValueError("Choose an MP4 or MOV video")
    if not path.is_file():
        raise ValueError(f"Video unavailable: {path}")
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_streams",
                "-show_format", "-of", "json", str(path.absolute()),
            ],
            capture_output=True, check=True, timeout=20,
        )
        data = json.loads(result.stdout)
        stream = data["streams"][0]
        metadata = data["format"]
        if "mp4" not in metadata["format_name"].split(","):
            raise ValueError("Only MP4 and MOV containers are supported")
        duration = float(stream.get("duration") or metadata["duration"])
        width, height = int(stream["width"]), int(stream["height"])
        tags = {**metadata.get("tags", {}), **stream.get("tags", {})}
        rotation = next(
            (int(item["rotation"]) for item in stream.get("side_data_list", []) if "rotation" in item),
            int(tags.get("rotate", 0)),
        )
    except FileNotFoundError as exc:
        raise RuntimeError("Install FFmpeg and FFprobe") from exc
    except (subprocess.SubprocessError, KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError("Unreadable or unsupported video") from exc
    if not 0 < duration <= MAX_SECONDS:
        raise ValueError(f"Video duration must be between 0 and {MAX_SECONDS} seconds")
    if not (16 <= min(width, height) <= max(width, height) <= 8192):
        raise ValueError("Unsupported video dimensions")
    return Video(
        width, height, duration, stream["avg_frame_rate"], rotation, stream["codec_name"],
        {key: value for key, value in tags.items() if any(
            field in key.lower() for field in ("make", "model", "lens", "focal", "software")
        )},
    )


def decode(path: Path) -> tuple[Video, list[Frame]]:
    video = probe(path)
    w, h = video.width, video.height
    if video.rotation_degrees % 180:
        w, h = h, w
    resize = min(1., MAX_IMAGE_SIDE / max(w, h))
    w, h = max(2, round(w * resize / 2) * 2), max(2, round(h * resize / 2) * 2)
    interval = max(.16, video.duration / (MAX_CANDIDATES - 1))
    filters = (
        f"select=isnan(prev_selected_t)+gte(t-prev_selected_t\\,{interval:.7f}),"
        f"scale={w}:{h}:flags=area,showinfo"
    )
    with TemporaryFile() as log:
        try:
            result = subprocess.run(
                [
                    "ffmpeg", "-nostdin", "-v", "info", "-xerror", "-threads", "2",
                    "-filter_threads", "1", "-i", str(path.absolute()), "-map", "0:v:0",
                    "-vf", filters, "-fps_mode", "passthrough", "-frames:v", str(MAX_CANDIDATES),
                    "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
                ],
                stdout=subprocess.PIPE, stderr=log, check=True, timeout=120,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            raise ValueError("Unable to decode the video within resource limits") from exc
        log.seek(0)
        times = [float(t) for t in re.findall(rb"\bn:\s*\d+\s+pts:\s*-?\d+\s+pts_time:([-+\d.e]+)", log.read())]
    frame_bytes = w * h * 3
    if not times or len(result.stdout) != len(times) * frame_bytes:
        raise ValueError("Decoded frames and timestamps disagree")
    frames = np.frombuffer(result.stdout, dtype=np.uint8).reshape((-1, h, w, 3))
    return video, [Frame(time, rgb) for time, rgb in zip(times, frames, strict=True)]


@dataclass(frozen=True)
class Features:
    xy: np.ndarray
    descriptors: np.ndarray | None
    sharpness: float


def pair(left: Features, right: Features, side: int) -> tuple[bool, bool, float]:
    if left.descriptors is None or right.descriptors is None:
        return False, False, 0.
    if min(len(left.descriptors), len(right.descriptors)) < 20:
        return False, False, 0.
    matcher = cv2.BFMatcher()
    candidates = matcher.knnMatch(left.descriptors, right.descriptors, k=2)
    matches = [match for match, other in candidates if match.distance < .72 * other.distance]
    if len(matches) < 20:
        return False, False, 0.
    a = np.float32([left.xy[match.queryIdx] for match in matches])
    b = np.float32([right.xy[match.trainIdx] for match in matches])
    spacing = np.ptp(a, axis=0)
    if np.min(spacing) < .12 * side:
        return False, False, 0.
    threshold = max(1.2, side / 360)
    homography, inliers = cv2.findHomography(a, b, cv2.RANSAC, threshold)
    homography_support = 0 if inliers is None else np.count_nonzero(inliers)
    _, consistent = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, threshold, .995)
    epipolar_support = 0 if consistent is None else np.count_nonzero(consistent)
    if homography_support < max(12, .45 * len(matches)) and epipolar_support < max(15, .55 * len(matches)):
        return False, False, 0.
    motion = float(np.median(np.linalg.norm(a - b, axis=1)))
    if homography is None or consistent is None:
        return True, False, motion
    projected = cv2.perspectiveTransform(a[:, None, :], homography)[:, 0, :]
    residual = np.linalg.norm(projected - b, axis=1)
    # A single homography also fits pure rotation and a single flat scene.
    off_plane = (residual > 2. * threshold) & (consistent.ravel() != 0)
    parallax = (
        off_plane.sum() >= max(8, int(.10 * len(matches)))
        and np.min(np.ptp(a[off_plane], axis=0)) > .05 * side
    )
    return True, bool(parallax), motion


def select(frames: list[Frame], budget: int) -> Selection:
    detector = cv2.SIFT_create(nfeatures=650)
    features = []
    for frame in frames:
        gray = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2GRAY)
        keypoints, descriptors = detector.detectAndCompute(gray, None)
        sharpness = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        features.append(Features(np.asarray([point.pt for point in keypoints]), descriptors, sharpness))
    side = max(frames[0].rgb.shape[:2])
    edges = {
        (i, j): pair(features[i], features[j], side)
        for i in range(len(frames))
        for j in range(i + 1, min(len(frames), i + 5))
    }
    groups: list[list[int]] = []
    group_of: dict[int, int] = {}
    for i in range(len(frames)):
        linked = {group_of[j] for j in range(max(0, i - 4), i) if edges[j, i][0]}
        if not linked:
            group_of[i] = len(groups)
            groups.append([i])
            continue
        base = min(linked)
        for other in sorted(linked - {base}):
            for j in groups[other]:
                group_of[j] = base
            groups[base].extend(groups[other])
            groups[other].clear()
        groups[base].append(i)
        group_of[i] = base
    sequence = sorted(max(groups, key=len))
    activity = np.zeros(len(frames))
    for (i, j), (overlap, parallax, motion) in edges.items():
        if overlap:
            score = min(motion / max(side * .045, 1), 1.) + float(parallax)
            activity[i] = max(activity[i], score)
            activity[j] = max(activity[j], score)
    indices = [
        max(part, key=lambda i: np.log1p(features[i].sharpness) + .65 * activity[i])
        for part in np.array_split(sequence, min(len(sequence), budget))
    ]
    pairs = [
        edges[i, j] if (i, j) in edges else pair(features[i], features[j], side)
        for index, i in enumerate(indices)
        for j in indices[index + 1:index + 4]
    ]
    overlap = sum(match[0] for match in pairs)
    parallax = sum(match[1] for match in pairs)
    if len(indices) < 2 or not overlap:
        status = "insufficient_overlap"
    elif not parallax:
        status = "insufficient_parallax"
    else:
        status = "supported"
    return Selection([frames[i] for i in indices], status, overlap, parallax)
