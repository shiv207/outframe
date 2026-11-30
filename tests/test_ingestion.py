import subprocess

import cv2
import numpy as np
import pytest

from outframe.ingestion import Frame, PhotoSet, _candidate_count, decode, decode_photos, select


def test_candidate_preprocessing_scales_for_long_videos_with_a_fixed_bound():
    assert _candidate_count(25) == 72
    assert _candidate_count(120) == 72
    assert _candidate_count(300) == 80
    assert _candidate_count(600) == 160


def test_photo_preprocessing_reads_multiple_oriented_images_without_modifying_sources(tmp_path):
    paths = (tmp_path / "one.jpg", tmp_path / "two.png")
    first = np.random.default_rng(10).integers(0, 256, (96, 128, 3), dtype=np.uint8)
    second = np.random.default_rng(11).integers(0, 256, (96, 128, 3), dtype=np.uint8)
    assert cv2.imwrite(str(paths[0]), cv2.cvtColor(first, cv2.COLOR_RGB2BGR))
    assert cv2.imwrite(str(paths[1]), cv2.cvtColor(second, cv2.COLOR_RGB2BGR))
    before = tuple(path.read_bytes() for path in paths)
    info, frames = decode_photos(PhotoSet(paths, ("one.jpg", "two.png"), "Photo set (2 images)"))
    assert info.image_count == 2
    assert info.display_sizes == ((128, 96), (128, 96))
    assert [frame.timestamp for frame in frames] == [0., 1.]
    assert all(frame.rgb.shape == (96, 128, 3) for frame in frames)
    assert tuple(path.read_bytes() for path in paths) == before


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


def test_preprocessing_accepts_long_video_and_scales_candidate_scan(tmp_path):
    path = tmp_path / "long.mp4"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
        "testsrc2=size=32x32:rate=1:duration=600", "-c:v", "mpeg4", str(path),
    ], check=True, timeout=30)
    metadata, frames = decode(path)
    assert metadata.duration == 600
    assert len(frames) <= _candidate_count(metadata.duration)
    assert len(frames) > 72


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


@pytest.mark.parametrize("returns_to_same_area", [True, False])
def test_selection_rejoins_matching_views_after_a_gap_with_enough_budget(returns_to_same_area):
    rng = np.random.default_rng(14)

    def textures():
        return (rng.integers(0, 256, (280, 280, 3), dtype=np.uint8),
                rng.integers(0, 256, (105, 125, 3), dtype=np.uint8))

    def sweep(texture, start):
        far, near = texture
        for i in range(6):
            transform = np.float32([[1, 0, -4 * i], [0, 1, -2 * i]])
            image = cv2.warpAffine(far, transform, (280, 280), borderMode=cv2.BORDER_REFLECT)
            x, y = 100 - 11 * i, 85 - 6 * i
            image[y:y + 105, x:x + 125] = near
            yield Frame(float(start + i), image)

    first = textures()
    second = first if returns_to_same_area else textures()
    gap = [Frame(float(i), np.zeros_like(first[0])) for i in range(6, 11)]
    frames = [*sweep(first, 0), *gap, *sweep(second, 11)]
    small = select(frames, 8)
    full = select(frames, 12)
    assert small.status == full.status == "supported"
    assert [f.timestamp for f in small.frames] == list(range(6))
    expected = [*range(6), *range(11, 17)] if returns_to_same_area else list(range(6))
    assert [f.timestamp for f in full.frames] == expected
