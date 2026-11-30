"""Decode display-oriented frames and select sharp, overlapping keyframes."""

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryFile

import cv2
import numpy as np

MAX_SECONDS = 600
MIN_CANDIDATES = 72
MAX_CANDIDATES = 160
SECONDS_PER_CANDIDATE = 3.75
MAX_IMAGE_SIDE = 640
MIN_PHOTOS = 2
MAX_PHOTOS = 40
PHOTO_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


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


@dataclass(frozen=True)
class PhotoSet:
    paths: tuple[Path, ...]
    filenames: tuple[str, ...]
    name: str


@dataclass(frozen=True)
class PhotoSetInfo:
    image_count: int
    filenames: tuple[str, ...]
    display_sizes: tuple[tuple[int, int], ...]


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
        raise ValueError(f"Video duration must be between 0 and {MAX_SECONDS // 60} minutes")
    if not (16 <= min(width, height) <= max(width, height) <= 8192):
        raise ValueError("Unsupported video dimensions")
    return Video(
        width, height, duration, stream["avg_frame_rate"], rotation, stream["codec_name"],
        {key: value for key, value in tags.items() if any(
            field in key.lower() for field in ("make", "model", "lens", "focal", "software")
        )},
    )


def _candidate_count(duration: float) -> int:
    return min(MAX_CANDIDATES, max(MIN_CANDIDATES, int(np.ceil(duration / SECONDS_PER_CANDIDATE))))


def decode(path: Path) -> tuple[Video, list[Frame]]:
    video = probe(path)
    w, h = video.width, video.height
    if video.rotation_degrees % 180:
        w, h = h, w
    resize = min(1., MAX_IMAGE_SIDE / max(w, h))
    w, h = max(2, round(w * resize / 2) * 2), max(2, round(h * resize / 2) * 2)
    candidate_count = _candidate_count(video.duration)
    interval = max(.16, video.duration / (candidate_count - 1))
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
                    "-vf", filters, "-fps_mode", "passthrough", "-frames:v", str(candidate_count),
                    "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
                ],
                stdout=subprocess.PIPE, stderr=log, check=True,
                timeout=min(600, max(120, video.duration * 2)),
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


def decode_photos(photo_set: PhotoSet) -> tuple[PhotoSetInfo, list[Frame]]:
    if not MIN_PHOTOS <= len(photo_set.paths) <= MAX_PHOTOS:
        raise ValueError(f"Choose between {MIN_PHOTOS} and {MAX_PHOTOS} photos")
    if len(photo_set.paths) != len(photo_set.filenames):
        raise ValueError("Photo paths and filenames disagree")
    frames = []
    sizes = []
    for index, path in enumerate(photo_set.paths):
        if path.suffix.lower() not in PHOTO_EXTENSIONS or not path.is_file():
            raise ValueError(f"Unsupported or missing photo: {path.name}")
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Unreadable photo: {path.name}")
        height, width = image.shape[:2]
        if not (16 <= min(width, height) <= max(width, height) <= 8192):
            raise ValueError(f"Unsupported photo dimensions: {path.name}")
        sizes.append((width, height))
        resize = min(1., MAX_IMAGE_SIDE / max(width, height))
        if resize < 1.:
            image = cv2.resize(
                image,
                (max(2, round(width * resize / 2) * 2), max(2, round(height * resize / 2) * 2)),
                interpolation=cv2.INTER_AREA,
            )
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        frames.append(Frame(float(index), rgb))
    return PhotoSetInfo(len(frames), photo_set.filenames, tuple(sizes)), frames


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
    primary = sorted(max(groups, key=len))

    def anchors(group: list[int]) -> list[int]:
        return [max(part, key=lambda i: features[i].sharpness)
                for part in np.array_split(group, min(6, len(group)))]

    def bridges(left: list[int], right: list[int]) -> dict:
        links = {}
        for i in left:
            for j in right:
                a, b = sorted((i, j))
                match = pair(features[a], features[b], side)
                if match[0]:
                    links[i, j] = match
        if (len({i for i, _ in links}) >= 2 and len({j for _, j in links}) >= 2
                and any(match[1] for match in links.values())):
            return {tuple(sorted(key)): match for key, match in links.items()}
        return {}

    def choose(sequence: list[int], matches: dict) -> list[int]:
        activity = np.zeros(len(frames))
        for (i, j), (overlap, parallax, motion) in matches.items():
            if overlap:
                score = min(motion / max(side * .045, 1), 1.) + float(parallax)
                activity[i] = max(activity[i], score)
                activity[j] = max(activity[j], score)
        return [
            max(part, key=lambda i: np.log1p(features[i].sharpness) + .65 * activity[i])
            for part in np.array_split(sequence, min(len(sequence), budget))
        ]

    # Reserve enough keyframes for both groups before rejoining a returning view.
    indices = choose(primary, edges)
    min_group_frames = 5
    if budget >= 2 * min_group_frames:
        primary_anchors = anchors(primary)
        for group in sorted(groups, key=len, reverse=True)[1:]:
            if len(group) < min_group_frames:
                break
            sequence = sorted(primary + group)
            if budget * len(group) < min_group_frames * len(sequence):
                continue
            links = bridges(primary_anchors, anchors(sorted(group)))
            if not links:
                continue
            candidate = choose(sequence, {**edges, **links})
            left = [i for i in candidate if i in primary]
            right = [i for i in candidate if i in group]
            if min(len(left), len(right)) >= min_group_frames and bridges(left, right):
                indices = candidate
                break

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
