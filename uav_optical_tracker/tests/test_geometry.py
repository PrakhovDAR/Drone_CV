import math
from pathlib import Path

import numpy as np
import pytest

from edge_node.geometry import CameraGeometry, CameraIntrinsics


def test_optical_axis_center_gives_zero_angles_and_z_ray():
    geom = CameraGeometry.from_fov(width=1920, height=1080, hfov_deg=60.0)
    alpha, beta, ray = geom.pixel_to_angles_and_ray(960.0, 540.0)

    assert math.isclose(alpha, 0.0, abs_tol=1e-12)
    assert math.isclose(beta, 0.0, abs_tol=1e-12)
    assert np.allclose(ray, (0.0, 0.0, 1.0), atol=1e-12)


def test_fov_horizontal_edge_matches_half_hfov():
    hfov_deg = 60.0
    geom = CameraGeometry.from_fov(width=1920, height=1080, hfov_deg=hfov_deg)

    # Правый край кадра по горизонтальной оси: u = width, v = cy
    alpha_r, beta_r, ray_r = geom.pixel_to_angles_and_ray(1920.0, 540.0)
    assert math.isclose(alpha_r, math.radians(hfov_deg / 2.0), abs_tol=1e-9)
    assert math.isclose(beta_r, 0.0, abs_tol=1e-12)
    assert math.isclose(np.linalg.norm(ray_r), 1.0, abs_tol=1e-12)


def test_nonzero_distortion_undistort_and_backprojection():
    intrinsics = CameraIntrinsics(
        camera_id="cam_dist",
        width=1920,
        height=1080,
        fx=1400.0,
        fy=1405.0,
        cx=955.0,
        cy=535.0,
        dist_coeffs=(-0.18, 0.04, 0.001, -0.0015, -0.005),
    )
    geom = CameraGeometry(intrinsics)

    test_pixels = [(955.0, 535.0), (1300.0, 400.0), (420.0, 810.0), (1600.0, 900.0)]
    for u, v in test_pixels:
        alpha, beta, ray = geom.pixel_to_angles_and_ray(u, v)
        assert math.isclose(np.linalg.norm(ray), 1.0, abs_tol=1e-12)
        assert ray[2] > 0.0

        u_back, v_back = geom.angles_to_pixel(alpha, beta)
        assert math.isclose(u_back, u, abs_tol=1e-3)
        assert math.isclose(v_back, v, abs_tol=1e-3)


def test_optical_range_monotonicity_and_thin_lens_formula():
    geom = CameraGeometry.from_fov(
        width=1920,
        height=1080,
        hfov_deg=60.0,
        class_ref_sizes_m={0: 0.50},
    )
    r_small = geom.estimate_range_m(10.0, class_id=0)
    r_medium = geom.estimate_range_m(20.0, class_id=0)
    r_large = geom.estimate_range_m(40.0, class_id=0)

    #bbox> - ближе объект (строго монотонное убывание)
    assert r_small > r_medium > r_large > 0.0
    assert math.isclose(r_small, 2.0 * r_medium, rel_tol=1e-9)
    assert math.isclose(r_medium, 2.0 * r_large, rel_tol=1e-9)


@pytest.mark.parametrize(
    "bad_bbox",
    [
        [100.0, 100.0, 100.0, 100.0],       # нулевые ширина и высота
        [200.0, 200.0, 150.0, 180.0],       # инвертированные координаты
        [0.0, 0.0, 0.0001, 0.0001],         # субпиксельный вырожденный bbox
        [float("nan"), 10.0, 20.0, 30.0],   # NaN
        [10.0, float("inf"), 20.0, 30.0],   # Inf
    ],
)
def test_degenerate_bboxes_produce_no_nan_inf_or_exceptions(bad_bbox):
    geom = CameraGeometry.from_fov(width=1280, height=720, hfov_deg=60.0, min_bbox_px=1.0)
    meas = geom.measure_bbox(bad_bbox, class_id=0)

    assert meas.is_degenerate is True
    assert math.isfinite(meas.azimuth_rad)
    assert math.isfinite(meas.elevation_rad)
    assert math.isfinite(meas.bbox_size_px) and meas.bbox_size_px >= 1.0
    assert math.isfinite(meas.approx_range_m) and meas.approx_range_m > 0.0
    assert all(math.isfinite(c) for c in meas.ray_cam)
    assert math.isclose(np.linalg.norm(meas.ray_cam), 1.0, abs_tol=1e-12)


def test_load_from_ini(tmp_path: Path):
    ini_file = tmp_path / "cam.ini"
    ini_file.write_text(
        """
[camera]
camera_id = cam_test

[intrinsics]
calibration_mode = matrix
width = 1280
height = 720
fx = 1000.0
fy = 1000.0
cx = 640.0
cy = 360.0
k1 = -0.1
k2 = 0.01

[reference_sizes_m]
default = 0.40
0 = 0.60
""",
        encoding="utf-8",
    )
    geom = CameraGeometry.from_ini(ini_file)
    assert geom.intrinsics.camera_id == "cam_test"
    assert geom.intrinsics.fx == 1000.0
    assert geom.get_ref_size_m(0) == 0.60
    assert geom.get_ref_size_m(99) == 0.40