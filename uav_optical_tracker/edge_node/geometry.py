from __future__ import annotations

import configparser
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraIntrinsics:
    camera_id: str
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    dist_coeffs: Tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0)

    def as_matrix(self) -> np.ndarray:
        return np.array(
            [
                [self.fx, 0.0, self.cx],
                [0.0, self.fy, self.cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def as_dist_array(self) -> np.ndarray:
        return np.array(self.dist_coeffs, dtype=np.float64).reshape(-1, 1)


@dataclass(frozen=True)
class OpticalMeasurement:

    azimuth_rad: float
    elevation_rad: float
    w_px: float
    h_px: float
    bbox_size_px: float
    approx_range_m: float
    ray_cam: Tuple[float, float, float]
    center_px: Tuple[float, float]
    is_degenerate: bool = False


class CameraGeometry:

    def __init__(
        self,
        intrinsics: CameraIntrinsics,
        class_ref_sizes_m: Optional[Dict[int, float]] = None,
        default_ref_size_m: float = 0.45,
        min_bbox_px: float = 1.0,
    ) -> None:
        if intrinsics.fx <= 0.0 or intrinsics.fy <= 0.0:
            raise ValueError("Фокусные расстояния fx и fy должны быть строго положительными.")
        if min_bbox_px <= 0.0:
            raise ValueError("min_bbox_px должен быть строго положительным.")

        self.intrinsics = intrinsics
        self.K = intrinsics.as_matrix()
        self.D = intrinsics.as_dist_array()
        self.class_ref_sizes_m: Dict[int, float] = dict(class_ref_sizes_m or {})
        self.default_ref_size_m = float(default_ref_size_m)
        self.min_bbox_px = float(min_bbox_px)
        self._has_distortion = bool(np.any(np.abs(self.D) > 1e-12))

    @classmethod
    def from_fov(
        cls,
        width: int,
        height: int,
        hfov_deg: float,
        vfov_deg: Optional[float] = None,
        camera_id: str = "cam_01",
        class_ref_sizes_m: Optional[Dict[int, float]] = None,
        default_ref_size_m: float = 0.45,
        min_bbox_px: float = 1.0,
    ) -> "CameraGeometry":
        if width <= 0 or height <= 0:
            raise ValueError("Разрешение кадра width и height должно быть положительным.")
        if not (0.0 < hfov_deg < 180.0):
            raise ValueError("hfov_deg должен лежать в интервале (0, 180) градусов.")

        fx = (width / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)
        if vfov_deg is not None:
            if not (0.0 < vfov_deg < 180.0):
                raise ValueError("vfov_deg должен лежать в интервале (0, 180) градусов.")
            fy = (height / 2.0) / math.tan(math.radians(vfov_deg) / 2.0)
        else:
            fy = fx

        intrinsics = CameraIntrinsics(
            camera_id=camera_id,
            width=int(width),
            height=int(height),
            fx=float(fx),
            fy=float(fy),
            cx=width / 2.0,
            cy=height / 2.0,
            dist_coeffs=(0.0, 0.0, 0.0, 0.0, 0.0),
        )
        return cls(
            intrinsics=intrinsics,
            class_ref_sizes_m=class_ref_sizes_m,
            default_ref_size_m=default_ref_size_m,
            min_bbox_px=min_bbox_px,
        )

    @classmethod
    def from_ini(cls, ini_path: str | Path) -> "CameraGeometry":
        parser = configparser.ConfigParser()
        read_files = parser.read(ini_path, encoding="utf-8")
        if not read_files:
            raise FileNotFoundError(f"Конфигурационный файл не найден: {ini_path}")

        camera_id = parser.get("camera", "camera_id", fallback="cam_01").strip()
        sec = parser["intrinsics"]
        mode = sec.get("calibration_mode", fallback="fov").strip().lower()
        width = sec.getint("width", fallback=1920)
        height = sec.getint("height", fallback=1080)

        # Загрузка эталонных размеров W_ref
        class_ref_sizes: Dict[int, float] = {}
        default_ref = 0.45
        if parser.has_section("reference_sizes_m"):
            for key, val in parser.items("reference_sizes_m"):
                if key.strip().lower() == "default":
                    default_ref = float(val)
                else:
                    class_ref_sizes[int(key)] = float(val)

        min_bbox_px = 1.0
        if parser.has_section("kalman_lead"):
            min_bbox_px = parser.getfloat("kalman_lead", "min_bbox_size_px", fallback=1.0)

        if mode == "fov":
            hfov_deg = sec.getfloat("hfov_deg", fallback=60.0)
            vfov_raw = sec.get("vfov_deg", fallback="").strip()
            vfov_deg = float(vfov_raw) if vfov_raw else None
            return cls.from_fov(
                width=width,
                height=height,
                hfov_deg=hfov_deg,
                vfov_deg=vfov_deg,
                camera_id=camera_id,
                class_ref_sizes_m=class_ref_sizes,
                default_ref_size_m=default_ref,
                min_bbox_px=min_bbox_px,
            )

        if mode == "matrix":
            intrinsics = CameraIntrinsics(
                camera_id=camera_id,
                width=width,
                height=height,
                fx=sec.getfloat("fx"),
                fy=sec.getfloat("fy"),
                cx=sec.getfloat("cx"),
                cy=sec.getfloat("cy"),
                dist_coeffs=(
                    sec.getfloat("k1", fallback=0.0),
                    sec.getfloat("k2", fallback=0.0),
                    sec.getfloat("p1", fallback=0.0),
                    sec.getfloat("p2", fallback=0.0),
                    sec.getfloat("k3", fallback=0.0),
                ),
            )
            return cls(
                intrinsics=intrinsics,
                class_ref_sizes_m=class_ref_sizes,
                default_ref_size_m=default_ref,
                min_bbox_px=min_bbox_px,
            )

        raise ValueError(f"Неизвестный calibration_mode='{mode}'. Ожидается 'fov' или 'matrix'.")

    def get_ref_size_m(self, class_id: int) -> float:
        return self.class_ref_sizes_m.get(int(class_id), self.default_ref_size_m)

    def undistort_pixel(self, u: float, v: float) -> Tuple[float, float]:
        if not (math.isfinite(u) and math.isfinite(v)):
            raise ValueError(f"Координаты пикселя должны быть конечными числами, получено: ({u}, {v})")

        if not self._has_distortion:
            x_n = (u - self.intrinsics.cx) / self.intrinsics.fx
            y_n = (v - self.intrinsics.cy) / self.intrinsics.fy
            return float(x_n), float(y_n)

        pts = np.array([[[float(u), float(v)]]], dtype=np.float64)
        if hasattr(cv2, "undistortPointsIter"):
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-12)
            undist = cv2.undistortPointsIter(pts, self.K, self.D, None, None, criteria)
        else:
            undist = cv2.undistortPoints(pts, self.K, self.D)
        x_n = float(undist[0, 0, 0])
        y_n = float(undist[0, 0, 1])
        return x_n, y_n

    def pixel_to_angles_and_ray(
        self, u: float, v: float
    ) -> Tuple[float, float, Tuple[float, float, float]]:
        """
            alpha = atan(x_n)
            beta  = atan(y_n / sqrt(1 + x_n^2))
            ray_cam = (x_n, y_n, 1) / sqrt(x_n^2 + y_n^2 + 1)
        """
        x_n, y_n = self.undistort_pixel(u, v)
        alpha = math.atan(x_n)
        beta = math.atan(y_n / math.sqrt(1.0 + x_n * x_n))
        norm = math.sqrt(x_n * x_n + y_n * y_n + 1.0)
        ray_cam = (x_n / norm, y_n / norm, 1.0 / norm)
        return alpha, beta, ray_cam

    def angles_to_pixel(self, azimuth_rad: float, elevation_rad: float) -> Tuple[float, float]:
        limit = math.pi / 2.0 - 1e-4
        alpha = max(-limit, min(limit, float(azimuth_rad)))
        beta = max(-limit, min(limit, float(elevation_rad)))

        x_n = math.tan(alpha)
        y_n = math.tan(beta) * math.sqrt(1.0 + x_n * x_n)

        if not self._has_distortion:
            u = self.intrinsics.fx * x_n + self.intrinsics.cx
            v = self.intrinsics.fy * y_n + self.intrinsics.cy
            return float(u), float(v)

        obj_pt = np.array([[[x_n, y_n, 1.0]]], dtype=np.float64)
        rvec = np.zeros((3, 1), dtype=np.float64)
        tvec = np.zeros((3, 1), dtype=np.float64)
        img_pt, _ = cv2.projectPoints(obj_pt, rvec, tvec, self.K, self.D)
        return float(img_pt[0, 0, 0]), float(img_pt[0, 0, 1])

    def estimate_range_m(self, bbox_size_px: float, class_id: int = 0) -> float:
        """
        Оценочная оптическая дальность по формуле тонкой линзы:
            R_opt = (fx * W_ref(class_id)) / max(s_px, min_bbox_px)
        """
        w_ref = self.get_ref_size_m(class_id)
        if not math.isfinite(bbox_size_px) or bbox_size_px <= 0.0:
            s_safe = self.min_bbox_px
        else:
            s_safe = max(float(bbox_size_px), self.min_bbox_px)
        return float((self.intrinsics.fx * w_ref) / s_safe)

    def measure_bbox(
        self, bbox: Sequence[float], class_id: int = 0
    ) -> OpticalMeasurement:
        if len(bbox) != 4:
            raise ValueError(f"bbox должен содержать 4 числа [x1, y1, x2, y2], получено {len(bbox)}")

        vals = [float(c) for c in bbox]
        if not all(math.isfinite(v) for v in vals):
            # Защита от битых координат: возврат безопасного центра кадра
            u, v = self.intrinsics.cx, self.intrinsics.cy
            alpha, beta, ray = self.pixel_to_angles_and_ray(u, v)
            return OpticalMeasurement(
                azimuth_rad=alpha,
                elevation_rad=beta,
                w_px=0.0,
                h_px=0.0,
                bbox_size_px=self.min_bbox_px,
                approx_range_m=self.estimate_range_m(self.min_bbox_px, class_id),
                ray_cam=ray,
                center_px=(u, v),
                is_degenerate=True,
            )

        x1, y1, x2, y2 = vals
        is_degenerate = (x2 <= x1) or (y2 <= y1)
        w_px = max(0.0, x2 - x1)
        h_px = max(0.0, y2 - y1)
        raw_s = max(w_px, h_px)
        if raw_s < self.min_bbox_px:
            is_degenerate = True

        s_safe = max(raw_s, self.min_bbox_px)
        u = 0.5 * (x1 + x2)
        v = 0.5 * (y1 + y2)

        alpha, beta, ray = self.pixel_to_angles_and_ray(u, v)
        approx_range = self.estimate_range_m(s_safe, class_id)

        return OpticalMeasurement(
            azimuth_rad=alpha,
            elevation_rad=beta,
            w_px=w_px,
            h_px=h_px,
            bbox_size_px=s_safe,
            approx_range_m=approx_range,
            ray_cam=ray,
            center_px=(u, v),
            is_degenerate=is_degenerate,
        )