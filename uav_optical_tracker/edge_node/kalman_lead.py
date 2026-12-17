from __future__ import annotations

import configparser
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class KalmanLeadConfig:
    lead_horizon_s: float = 1.0
    trajectory_step_s: float = 0.1
    max_coast_sec: float = 0.8
    min_bbox_size_px: float = 2.0
    history_len: int = 60

    # Спектральная плотность рывка (process noise) и СКО измерений
    process_jerk_ang: float = 0.25
    process_jerk_size: float = 60.0
    meas_std_ang_rad: float = 0.0025
    meas_std_size_px: float = 0.75

    # Начальные дисперсии ненаблюдаемых производных (скорость и ускорение)
    init_vel_std_ang: float = 0.5
    init_acc_std_ang: float = 0.5
    init_vel_std_size: float = 30.0
    init_acc_std_size: float = 30.0

    # Демпфирование и сатурация ускорения при прогнозе
    acc_damping_tau_s: float = 0.5
    acc_decay_rate: float = 1.8
    max_ang_acc_rad_s2: float = 2.5
    max_size_acc_px_s2: float = 150.0

    # Безопасные границы шага времени
    min_dt_s: float = 1e-4
    max_dt_s: float = 1.0

    @classmethod
    def from_ini(cls, ini_path: str | Path) -> "KalmanLeadConfig":
        parser = configparser.ConfigParser()
        read_files = parser.read(ini_path, encoding="utf-8")
        if not read_files:
            raise FileNotFoundError(f"Конфигурационный файл не найден: {ini_path}")
        if not parser.has_section("kalman_lead"):
            return cls()

        sec = parser["kalman_lead"]
        return cls(
            lead_horizon_s=sec.getfloat("lead_horizon_s", fallback=cls.lead_horizon_s),
            trajectory_step_s=sec.getfloat("trajectory_step_s", fallback=cls.trajectory_step_s),
            max_coast_sec=sec.getfloat("max_coast_sec", fallback=cls.max_coast_sec),
            min_bbox_size_px=sec.getfloat("min_bbox_size_px", fallback=cls.min_bbox_size_px),
            history_len=sec.getint("history_len", fallback=cls.history_len),
            process_jerk_ang=sec.getfloat("process_jerk_ang", fallback=cls.process_jerk_ang),
            process_jerk_size=sec.getfloat("process_jerk_size", fallback=cls.process_jerk_size),
            meas_std_ang_rad=sec.getfloat("meas_std_ang_rad", fallback=cls.meas_std_ang_rad),
            meas_std_size_px=sec.getfloat("meas_std_size_px", fallback=cls.meas_std_size_px),
            acc_damping_tau_s=sec.getfloat("acc_damping_tau_s", fallback=cls.acc_damping_tau_s),
            acc_decay_rate=sec.getfloat("acc_decay_rate", fallback=cls.acc_decay_rate),
            max_ang_acc_rad_s2=sec.getfloat("max_ang_acc_rad_s2", fallback=cls.max_ang_acc_rad_s2),
            max_size_acc_px_s2=sec.getfloat("max_size_acc_px_s2", fallback=cls.max_size_acc_px_s2),
        )


@dataclass(frozen=True)
class LeadPoint:
    dt_s: float
    azimuth_rad: float
    elevation_rad: float
    bbox_size_px: float
    approx_range_m: float

    def to_payload(self, include_range: bool = False) -> Dict[str, float]:
        data = {
            "dt_s": round(self.dt_s, 4),
            "azimuth_rad": round(self.azimuth_rad, 6),
            "elevation_rad": round(self.elevation_rad, 6),
            "bbox_size_px": round(self.bbox_size_px, 3),
        }
        if include_range:
            data["approx_range_m"] = round(self.approx_range_m, 2)
        return data


@dataclass(frozen=True)
class HistorySample:
    timestamp_ns: int
    azimuth_rad: float
    elevation_rad: float
    bbox_size_px: float
    approx_range_m: float
    is_coasting: bool


@dataclass(frozen=True)
class TrackKinematicState:
    azimuth_rad: float
    elevation_rad: float
    bbox_size_px: float
    angular_vel_rad_s: Tuple[float, float]
    angular_acc_rad_s2: Tuple[float, float]
    bbox_size_vel_px_s: float
    bbox_size_acc_px_s2: float
    approx_range_m: float
    is_approaching: bool
    is_coasting: bool
    coast_elapsed_s: float
    lead_horizon_s: float
    lead_target: LeadPoint
    predicted_trajectory: List[LeadPoint]


class KalmanLeadFilter:
    """
        Constant Acceleration:
        x = [alpha, beta, s, v_alpha, v_beta, v_s, a_alpha, a_beta, a_s]^T
        z = [alpha, beta, s]^T
    """

    def __init__(
        self,
        config: Optional[KalmanLeadConfig] = None,
        fx: float = 1600.0,
        ref_size_m: float = 0.45,
    ) -> None:
        if fx <= 0.0 or ref_size_m <= 0.0:
            raise ValueError("fx и ref_size_m должны быть строго положительными.")

        self.config = config or KalmanLeadConfig()
        self.fx = float(fx)
        self.ref_size_m = float(ref_size_m)

        self.x = np.zeros((9, 1), dtype=np.float64)
        self.P = np.eye(9, dtype=np.float64)

        self.H = np.zeros((3, 9), dtype=np.float64)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0

        self.R = np.diag(
            [
                self.config.meas_std_ang_rad ** 2,
                self.config.meas_std_ang_rad ** 2,
                self.config.meas_std_size_px ** 2,
            ]
        ).astype(np.float64)

        self._I9 = np.eye(9, dtype=np.float64)
        self.initialized: bool = False
        self.last_timestamp_ns: Optional[int] = None
        self.is_coasting: bool = False
        self.coast_elapsed_s: float = 0.0
        self.update_count: int = 0
        self.history: Deque[HistorySample] = deque(maxlen=self.config.history_len)

    @property
    def is_expired(self) -> bool:
        return self.initialized and (self.coast_elapsed_s > self.config.max_coast_sec)

    @staticmethod
    def build_F(dt: float) -> np.ndarray:
        F = np.eye(9, dtype=np.float64)
        half_dt2 = 0.5 * dt * dt
        for i in range(3):
            F[i, i + 3] = dt
            F[i, i + 6] = half_dt2
            F[i + 3, i + 6] = dt
        return F

    def build_Q(self, dt: float) -> np.ndarray:
        Q = np.zeros((9, 9), dtype=np.float64)
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        dt5 = dt4 * dt

        q_block_unit = np.array(
            [
                [dt5 / 20.0, dt4 / 8.0, dt3 / 6.0],
                [dt4 / 8.0, dt3 / 3.0, dt2 / 2.0],
                [dt3 / 6.0, dt2 / 2.0, dt],
            ],
            dtype=np.float64,
        )

        q_densities = (
            self.config.process_jerk_ang,
            self.config.process_jerk_ang,
            self.config.process_jerk_size,
        )
        for axis_idx, q_val in enumerate(q_densities):
            idx = [axis_idx, axis_idx + 3, axis_idx + 6]
            Q[np.ix_(idx, idx)] = q_val * q_block_unit
        return Q

    def initialize(
        self,
        azimuth_rad: float,
        elevation_rad: float,
        bbox_size_px: float,
        timestamp_ns: int,
    ) -> None:
        s_safe = max(float(bbox_size_px), self.config.min_bbox_size_px)
        self.x = np.array(
            [[float(azimuth_rad)], [float(elevation_rad)], [s_safe], [0.0], [0.0], [0.0], [0.0], [0.0], [0.0]],
            dtype=np.float64,
        )
        self.P = np.diag(
            [
                self.config.meas_std_ang_rad ** 2,
                self.config.meas_std_ang_rad ** 2,
                self.config.meas_std_size_px ** 2,
                self.config.init_vel_std_ang ** 2,
                self.config.init_vel_std_ang ** 2,
                self.config.init_vel_std_size ** 2,
                self.config.init_acc_std_ang ** 2,
                self.config.init_acc_std_ang ** 2,
                self.config.init_acc_std_size ** 2,
            ]
        ).astype(np.float64)

        self.initialized = True
        self.last_timestamp_ns = int(timestamp_ns)
        self.is_coasting = False
        self.coast_elapsed_s = 0.0
        self.update_count = 1
        self._append_history(int(timestamp_ns))

    def predict(self, dt: float, mark_coasting: bool = True) -> None:
        if not self.initialized:
            raise RuntimeError("Нельзя вызвать predict() до инициализации фильтра.")

        dt_safe = max(self.config.min_dt_s, min(float(dt), self.config.max_dt_s))
        F = self.build_F(dt_safe)
        Q = self.build_Q(dt_safe)

        self.x = F @ self.x
        self.x[2, 0] = max(self.config.min_bbox_size_px, float(self.x[2, 0]))
        self.P = F @ self.P @ F.T + Q

        if mark_coasting:
            self.is_coasting = True
            self.coast_elapsed_s += dt_safe

    def update(
        self,
        azimuth_rad: float,
        elevation_rad: float,
        bbox_size_px: float,
    ) -> None:
        if not self.initialized:
            raise RuntimeError("Нельзя вызвать update() до инициализации фильтра.")

        s_safe = max(float(bbox_size_px), self.config.min_bbox_size_px)
        z = np.array([[float(azimuth_rad)], [float(elevation_rad)], [s_safe]], dtype=np.float64)

        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + (K @ y)
        self.x[2, 0] = max(self.config.min_bbox_size_px, float(self.x[2, 0]))

        # Форма Джозефа
        I_KH = self._I9 - (K @ self.H)
        self.P = (I_KH @ self.P @ I_KH.T) + (K @ self.R @ K.T)
        self.P = 0.5 * (self.P + self.P.T)

        self.is_coasting = False
        self.coast_elapsed_s = 0.0
        self.update_count += 1

    def step(
        self,
        timestamp_ns: int,
        measurement: Optional[Tuple[float, float, float]] = None,
    ) -> Optional[TrackKinematicState]:
        ts = int(timestamp_ns)
        if not self.initialized:
            if measurement is None:
                return None
            self.initialize(measurement[0], measurement[1], measurement[2], ts)
            return self.get_state()

        assert self.last_timestamp_ns is not None
        raw_dt = (ts - self.last_timestamp_ns) * 1e-9
        dt = max(self.config.min_dt_s, raw_dt)
        self.last_timestamp_ns = ts

        self.predict(dt, mark_coasting=(measurement is None))
        if measurement is not None:
            self.update(measurement[0], measurement[1], measurement[2])

        self._append_history(ts)
        return self.get_state()

    def _damped_acc_displacement(self, a: float, a_max: float, tau: float) -> float:
        a_sat = max(-a_max, min(a_max, float(a)))
        tau0 = self.config.acc_damping_tau_s
        lam = self.config.acc_decay_rate

        if tau <= tau0 or lam <= 0.0:
            return 0.5 * a_sat * tau * tau

        u = tau - tau0
        exp_term = math.exp(-lam * u)
        # Интеграл: const на [0, tau0], a_sat * exp(-lam*(t-tau0)) при t > tau0
        return (
            0.5 * a_sat * tau0 * tau0
            + a_sat * tau0 * u
            + (a_sat / lam) * (u - (1.0 - exp_term) / lam)
        )

    def _range_from_size(self, s_px: float) -> float:
        s_safe = max(float(s_px), self.config.min_bbox_size_px)
        return float((self.fx * self.ref_size_m) / s_safe)

    def predict_point(self, tau_s: float) -> LeadPoint:
        if not self.initialized:
            raise RuntimeError("Фильтр не инициализирован.")
        tau = max(0.0, float(tau_s))

        alpha, beta, s = float(self.x[0, 0]), float(self.x[1, 0]), float(self.x[2, 0])
        v_alpha, v_beta, v_s = float(self.x[3, 0]), float(self.x[4, 0]), float(self.x[5, 0])
        a_alpha, a_beta, a_s = float(self.x[6, 0]), float(self.x[7, 0]), float(self.x[8, 0])

        d_alpha = self._damped_acc_displacement(a_alpha, self.config.max_ang_acc_rad_s2, tau)
        d_beta = self._damped_acc_displacement(a_beta, self.config.max_ang_acc_rad_s2, tau)
        d_s = self._damped_acc_displacement(a_s, self.config.max_size_acc_px_s2, tau)

        alpha_pred = alpha + v_alpha * tau + d_alpha
        beta_pred = beta + v_beta * tau + d_beta
        s_pred = max(self.config.min_bbox_size_px, s + v_s * tau + d_s)
        r_pred = self._range_from_size(s_pred)

        return LeadPoint(
            dt_s=tau,
            azimuth_rad=alpha_pred,
            elevation_rad=beta_pred,
            bbox_size_px=s_pred,
            approx_range_m=r_pred,
        )

    def predict_trajectory(
        self,
        horizon_s: Optional[float] = None,
        step_s: Optional[float] = None,
    ) -> List[LeadPoint]:
        h = float(self.config.lead_horizon_s if horizon_s is None else horizon_s)
        dt = float(self.config.trajectory_step_s if step_s is None else step_s)
        if h <= 0.0 or dt <= 0.0:
            return []

        points: List[LeadPoint] = []
        n_steps = max(1, int(round(h / dt)))
        for idx in range(1, n_steps + 1):
            tau = min(h, idx * dt)
            points.append(self.predict_point(tau))
            if abs(tau - h) < 1e-9:
                break
        return points

    def _append_history(self, timestamp_ns: int) -> None:
        s_cur = max(self.config.min_bbox_size_px, float(self.x[2, 0]))
        self.history.append(
            HistorySample(
                timestamp_ns=timestamp_ns,
                azimuth_rad=float(self.x[0, 0]),
                elevation_rad=float(self.x[1, 0]),
                bbox_size_px=s_cur,
                approx_range_m=self._range_from_size(s_cur),
                is_coasting=self.is_coasting,
            )
        )

    def get_state(self) -> TrackKinematicState:
        if not self.initialized:
            raise RuntimeError("Фильтр не инициализирован.")

        alpha, beta, s = float(self.x[0, 0]), float(self.x[1, 0]), float(self.x[2, 0])
        v_alpha, v_beta, v_s = float(self.x[3, 0]), float(self.x[4, 0]), float(self.x[5, 0])
        a_alpha, a_beta, a_s = float(self.x[6, 0]), float(self.x[7, 0]), float(self.x[8, 0])

        lead_target = self.predict_point(self.config.lead_horizon_s)
        trajectory = self.predict_trajectory()

        return TrackKinematicState(
            azimuth_rad=alpha,
            elevation_rad=beta,
            bbox_size_px=s,
            angular_vel_rad_s=(v_alpha, v_beta),
            angular_acc_rad_s2=(a_alpha, a_beta),
            bbox_size_vel_px_s=v_s,
            bbox_size_acc_px_s2=a_s,
            approx_range_m=self._range_from_size(s),
            is_approaching=(v_s > 0.0),
            is_coasting=self.is_coasting,
            coast_elapsed_s=self.coast_elapsed_s,
            lead_horizon_s=self.config.lead_horizon_s,
            lead_target=lead_target,
            predicted_trajectory=trajectory,
        )