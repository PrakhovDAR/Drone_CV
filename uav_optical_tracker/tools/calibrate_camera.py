from __future__ import annotations

import argparse
import configparser
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


@dataclass
class CalibrationResult:
    rms_px: float
    width: int
    height: int
    K: np.ndarray
    D: np.ndarray
    used_images: int


def calibrate_chessboard(
    image_paths: List[Path],
    cols: int,
    rows: int,
    square_size_m: float,
) -> CalibrationResult:
    pattern_size = (cols, rows)
    objp = np.zeros((rows * cols, 3), dtype=np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * float(square_size_m)

    objpoints: List[np.ndarray] = []
    imgpoints: List[np.ndarray] = []
    img_size: Optional[Tuple[int, int]] = None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-4)

    for path in image_paths:
        img = cv2.imread(str(path))
        if img is None:
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        if img_size is None:
            img_size = (w, h)
        elif img_size != (w, h):
            continue

        found, corners = cv2.findChessboardCorners(gray, pattern_size, None)
        if found:
            corners_sub = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
            objpoints.append(objp)
            imgpoints.append(corners_sub)

    if len(objpoints) < 5 or img_size is None:
        raise RuntimeError(f"Найдено слишком мало валидных снимков шахматной доски: {len(objpoints)} (нужно >= 5).")

    rms, K, D, _, _ = cv2.calibrateCamera(objpoints, imgpoints, img_size, None, None)
    D_flat = D.reshape(-1)
    D5 = np.zeros((5,), dtype=np.float64)
    D5[: min(5, len(D_flat))] = D_flat[: min(5, len(D_flat))]

    return CalibrationResult(
        rms_px=float(rms),
        width=img_size[0],
        height=img_size[1],
        K=K.astype(np.float64),
        D=D5,
        used_images=len(objpoints),
    )


def save_intrinsics_to_ini(ini_path: Path, res: CalibrationResult) -> None:
    parser = configparser.ConfigParser()
    if ini_path.exists():
        parser.read(ini_path, encoding="utf-8")

    if not parser.has_section("intrinsics"):
        parser.add_section("intrinsics")

    sec = parser["intrinsics"]
    sec["calibration_mode"] = "matrix"
    sec["width"] = str(res.width)
    sec["height"] = str(res.height)
    sec["fx"] = f"{res.K[0, 0]:.6f}"
    sec["fy"] = f"{res.K[1, 1]:.6f}"
    sec["cx"] = f"{res.K[0, 2]:.6f}"
    sec["cy"] = f"{res.K[1, 2]:.6f}"
    sec["k1"] = f"{res.D[0]:.8f}"
    sec["k2"] = f"{res.D[1]:.8f}"
    sec["p1"] = f"{res.D[2]:.8f}"
    sec["p2"] = f"{res.D[3]:.8f}"
    sec["k3"] = f"{res.D[4]:.8f}"

    if not parser.has_section("extrinsics"):
        parser.add_section("extrinsics")
        parser["extrinsics"]["rvec"] = "0.0, 0.0, 0.0"
        parser["extrinsics"]["tvec"] = "0.0, 0.0, 0.0"

    ini_path.parent.mkdir(parents=True, exist_ok=True)
    with ini_path.open("w", encoding="utf-8") as f:
        parser.write(f)


def run_synthetic_self_test() -> None:
    from edge_node.geometry import CameraGeometry

    rng = np.random.default_rng(2026)
    width, height = 1920, 1080
    K_gt = np.array(
        [[1450.0, 0.0, 962.0], [0.0, 1455.0, 538.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    D_gt = np.array([-0.14, 0.03, 0.0008, -0.0006, -0.004], dtype=np.float64)

    cols, rows, sq = 9, 6, 0.025
    objp = np.zeros((rows * cols, 3), dtype=np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * sq

    objpoints: List[np.ndarray] = []
    imgpoints: List[np.ndarray] = []

    for _ in range(18):
        rvec = rng.uniform(-0.45, 0.45, size=(3, 1)).astype(np.float64)
        tvec = np.array(
            [[rng.uniform(-0.12, 0.02)], [rng.uniform(-0.08, 0.02)], [rng.uniform(0.45, 0.85)]],
            dtype=np.float64,
        )
        proj, _ = cv2.projectPoints(objp, rvec, tvec, K_gt, D_gt)
        proj_noisy = (proj + rng.normal(0.0, 0.15, size=proj.shape)).astype(np.float32)
        objpoints.append(objp)
        imgpoints.append(proj_noisy)

    rms, K_est, D_est, _, _ = cv2.calibrateCamera(objpoints, imgpoints, (width, height), None, None)
    res = CalibrationResult(
        rms_px=float(rms),
        width=width,
        height=height,
        K=K_est,
        D=D_est.reshape(-1)[:5],
        used_images=len(objpoints),
    )

    assert res.rms_px <= 0.5, f"Превышен допуск RMS: {res.rms_px:.4f} > 0.5 пикс."
    assert abs(res.K[0, 0] - K_gt[0, 0]) < 15.0, "Высокая ошибка восстановления fx"
    assert abs(res.K[1, 1] - K_gt[1, 1]) < 15.0, "Высокая ошибка восстановления fy"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_ini = Path(tmpdir) / "camera_calib_test.ini"
        save_intrinsics_to_ini(tmp_ini, res)
        geom = CameraGeometry.from_ini(tmp_ini)
        assert abs(geom.intrinsics.fx - res.K[0, 0]) < 1e-4
        assert abs(geom.intrinsics.dist_coeffs[0] - res.D[0]) < 1e-6

    print(
        f"[SELF-TEST PASSED] RMS={res.rms_px:.4f} px (<= 0.5), "
        f"fx={res.K[0, 0]:.2f} (GT {K_gt[0, 0]:.2f}), "
        f"k1={res.D[0]:.5f} (GT {D_gt[0]:.5f}), .ini round-trip OK."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Калибровка камеры и сохранение K, D в .ini (ТЗ 0.3)")
    parser.add_argument("--self-test", action="store_true", help="Синтетическая проверка алгоритма без реальной камеры")
    parser.add_argument("--images-dir", type=Path, default=None, help="Папка со снимками шахматной доски")
    parser.add_argument("--cols", type=int, default=9, help="Число внутренних углов по горизонтали")
    parser.add_argument("--rows", type=int, default=6, help="Число внутренних углов по вертикали")
    parser.add_argument("--square-size", type=float, default=0.025, help="Размер клетки в метрах")
    parser.add_argument("--out-ini", type=Path, default=Path("config/camera_01.ini"))
    parser.add_argument("--max-rms", type=float, default=0.5, help="Допуск RMS репроекции (пикс.)")
    args = parser.parse_args()

    if args.self_test:
        run_synthetic_self_test()
        return

    if args.images_dir is None:
        raise SystemExit("Укажите --images-dir <папка_со_снимками> или запустите --self-test.")

    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    images = sorted(p for p in args.images_dir.glob("*") if p.suffix.lower() in exts)
    res = calibrate_chessboard(images, cols=args.cols, rows=args.rows, square_size_m=args.square_size)

    print(f"Использовано снимков: {res.used_images} | RMS репроекции: {res.rms_px:.4f} пикс.")
    print("Матрица K:\n", res.K)
    print("Коэффициенты дисторсии D [k1, k2, p1, p2, k3]:", res.D)

    if res.rms_px > args.max_rms:
        print(f"[WARNING] RMS={res.rms_px:.4f} превышает допуск {args.max_rms} пикс. Файл .ini НЕ перезаписан.")
        sys.exit(1)

    save_intrinsics_to_ini(args.out_ini, res)
    print(f"[OK] Калибровка сохранена в {args.out_ini}")


if __name__ == "__main__":
    main()