import numpy as np
import pytest

from outframe.geometry import Camera, project, rescale_intrinsics, unproject
from outframe.spatial import Grid, integrate, complete, fit_planes
from outframe.splats import make_splats, read_splats, write_splats


def test_camera_round_trip_uses_camera_z_and_world_to_camera():
    k = rescale_intrinsics(np.diag([100., 120., 1.]), (100, 80), (50, 40))
    np.testing.assert_allclose(k, [[50, 0, 0], [0, 60, 0], [0, 0, 1]])
    w2c = np.array([[0., -1., 0., 1.], [1., 0., 0., 2.], [0., 0., 1., 3.]])
    camera = Camera(k, w2c)
    np.testing.assert_allclose(camera.center, [-2, 1, -3])
    pixels = np.array([[25., 30.], [0., 0.]])
    depth = np.array([4., 2.])
    points = unproject(camera, pixels, depth)
    np.testing.assert_allclose(points, [[0, -1, 1], [-2, 1, -1]])
    actual_pixels, actual_depth = project(camera, points)
    np.testing.assert_allclose(actual_pixels, pixels, atol=1e-8)
    np.testing.assert_allclose(actual_depth, depth)


def test_visibility_preserves_unknown_and_surface_priority():
    grid = Grid(np.zeros(3), 1., (6, 6, 6))
    integrate(grid, np.array([0.5, 0.5, 0.5]), np.array([[4.5, .5, .5], [3.5, .5, .5]]))
    assert grid.state[0, 0, 0] == grid.FREE
    assert grid.state[1, 0, 0] == grid.FREE
    assert grid.state[3, 0, 0] == grid.SURFACE
    assert grid.state[4, 0, 0] == grid.SURFACE
    assert grid.state[5, 0, 0] == grid.UNKNOWN
    assert grid.state[2, 1, 0] == grid.UNKNOWN
    np.testing.assert_array_equal(grid.index(np.array([[1., 2.99, -.01]])), [[1, 2, -1]])


def test_completion_writes_only_unknown_near_supported_plane():
    grid = Grid(np.zeros(3), 1., (12, 12, 12))
    support = np.array([[x + .5, 4.5, z + .5] for x in range(3, 8) for z in range(3, 8)])
    grid.surface[tuple(grid.index(support).T)] = 1
    grid.free[2, 4, 4] = 2
    planes = fit_planes(support, grid.cell, np.array([0., 1., 0.]), grid.cell)
    before = grid.state
    vertices, triangles = complete(grid, planes)
    after = grid.state
    assert len(vertices) > 0 and len(triangles) > 0
    assert np.count_nonzero(after == grid.INFERRED) > 0
    np.testing.assert_array_equal(before[before != grid.UNKNOWN], after[before != grid.UNKNOWN])
    assert after[2, 4, 4] == grid.FREE
    assert after[11, 4, 4] == grid.UNKNOWN


def test_gaussian_ply_round_trip_contains_covariance_opacity_and_color(tmp_path):
    xyz = np.array([[0., 0., 1.], [1., 2., 3.]])
    rgb = np.array([[0, 128, 255], [255, 0, 127]], dtype=np.uint8)
    splats = make_splats(xyz, rgb, .1)
    path = tmp_path / "gaussians.ply"
    write_splats(path, splats)
    with path.open("rb") as f:
        assert f.readline() == b"ply\n"
        assert b"property float rot_3\n" in f.read(512)
    result = read_splats(path)
    np.testing.assert_allclose(result.xyz, xyz)
    np.testing.assert_allclose(result.dc, splats.dc)
    np.testing.assert_allclose(np.exp(result.log_scale), .075)
    np.testing.assert_allclose(result.quat[:, 0], 1)
    assert np.isfinite(result.opacity_logit).all()
    with pytest.raises(ValueError):
        read_splats(tmp_path / "missing.ply")


def test_cross_view_fusion_requires_agreement_and_does_not_carve_occluded_hits():
    from outframe.fusion import downsample, observe
    from outframe.geometry import Geometry

    k = np.array([[20., 0., 8.], [0., 20., 8.], [0., 0., 1.]])
    pose = np.eye(4)[:3]
    second = pose.copy()
    second[0, 3] = -.2
    images = np.full((2, 16, 16, 3), 120, dtype=np.uint8)
    depth = np.full((2, 16, 16), 2., dtype=np.float32)
    geometry = Geometry(depth, np.ones_like(depth), images, (Camera(k, pose), Camera(k, second)), "x", "x")
    observations = observe(geometry)
    cloud = downsample(observations, .1, 50)
    assert 0 < len(cloud.xyz) <= 50
    np.testing.assert_allclose(cloud.xyz[:, 2], 2.)
    assert (cloud.agreement == 2).all()
    depth[1] = 4.
    assert sum(map(len, observe(geometry).points)) == 0
