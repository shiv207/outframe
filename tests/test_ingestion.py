import subprocess

import cv2
import numpy as np
import pytest

from outframe.ingestion import Frame, decode, select


def test_ffmpeg_decodes_real_frames_and_rejects_corruption(tmp_path):
    path = tmp_path / "video.mov"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
        "testsrc2=size=128x96:rate=12:duration=1", "-c:v", "mpeg4", str(path),
    ], check=True)
    metadata, frames = decode(path)
    assert (metadata.width, metadata.height) == (128, 96)
    assert len(frames) >= 4
    assert frames[0].rgb.shape == (96, 128, 3)
    assert frames[1].timestamp > frames[0].timestamp
    path = tmp_path / "broken.mp4"
    path.write_bytes(b"broken")
    with pytest.raises(ValueError, match="Unreadable"):
        decode(path)


def test_homography_only_motion_is_underconstrained():
    generator = np.random.default_rng(4)
    image = generator.integers(0, 255, size=(280, 280, 3), dtype=np.uint8)
    frames = []
    for i in range(6):
        transform = cv2.getRotationMatrix2D((140., 140.), 3. * i, 1.)
        frames.append(Frame(i * .25, cv2.warpAffine(image, transform, (280, 280))))
    selection = select(frames, 4)
    assert len(selection.frames) == 4
    assert selection.pairs_with_overlap > 0
    assert selection.status == "insufficient_parallax"


def test_feature_pair_detects_translation_and_returns_json_native_support():
    from outframe.ingestion import Features, pair

    rng = np.random.default_rng(18)
    xyz = np.column_stack((rng.uniform(-1.6, 1.6, (120, 2)), rng.uniform(2., 4., 120)))
    projected = (xyz[:, :2] / xyz[:, 2:]) * 290. + 160.
    shifted = ((xyz[:, :2] - np.array([.3, 0.])) / xyz[:, 2:]) * 290. + 160.
    descriptors = rng.random((len(xyz), 64), dtype=np.float32)
    left = Features(projected, descriptors, 10.)
    right = Features(shifted, descriptors, 10.)
    overlap, parallax, _ = pair(left, right, 320)
    assert overlap is True
    assert parallax is True
