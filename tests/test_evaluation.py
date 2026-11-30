import numpy as np
import pytest

from outframe.evaluation import _novel_view, render
from outframe.geometry import Camera
from outframe.splats import make_splats


def test_gaussian_renderer_respects_pose_alpha_and_depth():
    splats = make_splats(
        np.array([[0., 0., 2.], [0., 0., 3.]]),
        np.array([[255, 0, 0], [0, 0, 255]], dtype=np.uint8),
        .08,
    )
    k = np.array([[40., 0., 16.], [0., 40., 16.], [0., 0., 1.]])
    pose = np.eye(4)[:3]
    image, alpha, depth = render(splats, Camera(k, pose), 32, 32)
    assert np.unravel_index(alpha.argmax(), alpha.shape) == (16, 16)
    assert image[16, 16, 0] > image[16, 16, 2]
    assert 2 < depth[16, 16] < 3
    assert alpha[0, 0] == 0
    pose[0, 3] = -.2
    _, moved, _ = render(splats, Camera(k, pose), 32, 32)
    assert np.unravel_index(moved.argmax(), moved.shape)[1] < 16


def test_novel_view_exports_the_render_scored_on_held_out_pixels(tmp_path):
    splats = make_splats(np.array([[0., 0., 2.]]), np.array([[255, 0, 0]], dtype=np.uint8), .08)
    k = np.array([[40., 0., 16.], [0., 40., 16.], [0., 0., 1.]])
    pose = np.eye(4)[:3]
    reference = tmp_path / "reference.npz"
    output = tmp_path / "render.npz"
    rgb = np.full((32, 32, 3), 255, dtype=np.uint8)
    valid = np.ones((32, 32), dtype=bool)
    valid[0] = False
    np.savez(reference, intrinsics=k, world_to_camera=pose, rgb=rgb, valid=valid,
             timestamp=.2, depth=np.full((32, 32), 2.))
    with pytest.raises(ValueError, match="held-out timestamp"):
        _novel_view(splats, reference, [.2], render_path=output)
    assert not output.exists()

    scores = _novel_view(splats, reference, [0.], render_path=output)
    with np.load(output) as saved:
        mse = ((1. - saved["rgb"][valid]) ** 2).mean()
        assert scores["psnr_db"] == pytest.approx(-10. * np.log10(mse))
        assert scores["valid_pixel_coverage"] == pytest.approx(np.mean(saved["alpha"][valid] >= .25))
        assert scores["depth_rmse"] == pytest.approx(0.)


def test_close_splats_outside_the_frustum_do_not_fill_the_render():
    splats = make_splats(
        np.array([[2., 0., .02], [0., 0., .001], [0., 0., 2.]]),
        np.array([[0, 255, 0], [0, 0, 255], [255, 0, 0]], dtype=np.uint8), .08,
    )
    camera = Camera(np.array([[40., 0., 16.], [0., 40., 16.], [0., 0., 1.]]), np.eye(4)[:3])
    image, _, depth = render(splats, camera, 32, 32, near_plane=.01)
    assert image[16, 16, 0] > .25
    assert np.max(image[..., 1:]) == pytest.approx(0.)
    assert depth[16, 16] == pytest.approx(2.)
