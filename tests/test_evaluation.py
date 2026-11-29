import numpy as np

from outframe.evaluation import render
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
