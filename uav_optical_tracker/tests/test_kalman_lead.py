import math
import numpy as np
from edge_node.kalman_lead import KalmanLeadConfig, KalmanLeadFilter


def test_constant_velocity_recovery_with_variable_dt():
    rng = np.random.default_rng(42)
    cfg = KalmanLeadConfig(
        process_jerk_ang=0.01,
        process_jerk_size=5.0,
        meas_std_ang_rad=0.0015,
        meas_std_size_px=0.35,
    )
    kf = KalmanLeadFilter(config=cfg, fx=1600.0, ref_size_m=0.45)

    # Эталонная траектория
    a0, b0, s0 = 0.05, -0.03, 18.0
    va_gt, vb_gt, vs_gt = 0.12, -0.06, 5.0

    t = 0.0
    steady_states = []
    while t < 2.5:
        alpha_gt = a0 + va_gt * t
        beta_gt = b0 + vb_gt * t
        s_gt = s0 + vs_gt * t

        meas = (
            alpha_gt + float(rng.normal(0.0, 0.0015)),
            beta_gt + float(rng.normal(0.0, 0.0015)),
            s_gt + float(rng.normal(0.0, 0.35)),
        )
        state = kf.step(int(t * 1e9), meas)
        if t >= 1.2 and state is not None:
            steady_states.append(state)
        t += float(rng.uniform(0.025, 0.045))  # dt (~22..40 FPS)

    assert len(steady_states) > 10
    va_est = float(np.mean([st.angular_vel_rad_s[0] for st in steady_states]))
    vb_est = float(np.mean([st.angular_vel_rad_s[1] for st in steady_states]))
    vs_est = float(np.mean([st.bbox_size_vel_px_s for st in steady_states]))
    aa_est = float(np.mean([st.angular_acc_rad_s2[0] for st in steady_states]))
    ab_est = float(np.mean([st.angular_acc_rad_s2[1] for st in steady_states]))

    assert abs(va_est - va_gt) < 0.015
    assert abs(vb_est - vb_gt) < 0.015
    assert abs(vs_est - vs_gt) < 0.8
    assert abs(aa_est) < 0.03
    assert abs(ab_est) < 0.03
    assert steady_states[-1].is_approaching is True


def test_constant_acceleration_recovery():
    rng = np.random.default_rng(7)
    cfg = KalmanLeadConfig(
        process_jerk_ang=0.01,
        process_jerk_size=5.0,
        meas_std_ang_rad=0.0006,
        meas_std_size_px=0.2,
    )
    kf = KalmanLeadFilter(config=cfg, fx=1600.0, ref_size_m=0.45)

    va0, vb0, vs0 = 0.04, -0.02, 2.0
    aa_gt, ab_gt, as_gt = 0.10, -0.05, 2.0

    dt = 1.0 / 30.0
    t = 0.0
    steady_aa = []
    steady_ab = []
    state = None
    for step_idx in range(95):
        t = step_idx * dt
        alpha_gt = va0 * t + 0.5 * aa_gt * t * t
        beta_gt = vb0 * t + 0.5 * ab_gt * t * t
        s_gt = 16.0 + vs0 * t + 0.5 * as_gt * t * t

        meas = (
            alpha_gt + float(rng.normal(0.0, 0.0005)),
            beta_gt + float(rng.normal(0.0, 0.0005)),
            s_gt + float(rng.normal(0.0, 0.15)),
        )
        state = kf.step(int(t * 1e9), meas)
        if step_idx >= 45 and state is not None:
            steady_aa.append(state.angular_acc_rad_s2[0])
            steady_ab.append(state.angular_acc_rad_s2[1])

    assert state is not None
    va_true_end = va0 + aa_gt * t
    vb_true_end = vb0 + ab_gt * t
    assert abs(state.angular_vel_rad_s[0] - va_true_end) < 0.02
    assert abs(state.angular_vel_rad_s[1] - vb_true_end) < 0.02
    assert abs(float(np.mean(steady_aa)) - aa_gt) < 0.02
    assert abs(float(np.mean(steady_ab)) - ab_gt) < 0.02


def test_coasting_recovery_and_expiration():
    cfg = KalmanLeadConfig(max_coast_sec=0.8)
    kf = KalmanLeadFilter(config=cfg, fx=1600.0, ref_size_m=0.45)

    dt = 0.04
    t = 0.0
    for _ in range(25):
        kf.step(int(t * 1e9), (0.1 * t, -0.05 * t, 20.0 + 2.0 * t))
        t += dt

    alpha_before_coast = kf.get_state().azimuth_rad

    #  0.4 с (< max_coast_sec)
    for _ in range(10):
        state = kf.step(int(t * 1e9), measurement=None)
        t += dt

    assert state is not None
    assert state.is_coasting is True
    assert kf.is_expired is False
    assert state.azimuth_rad > alpha_before_coast + 0.02

    state = kf.step(int(t * 1e9), (0.1 * t, -0.05 * t, 20.0 + 2.0 * t))
    t += dt
    assert state is not None
    assert state.is_coasting is False
    assert state.coast_elapsed_s == 0.0

    # Длительная потеря цели
    for _ in range(25):
        kf.step(int(t * 1e9), measurement=None)
        t += dt

    assert kf.is_expired is True


def test_kalman_lead_rmse_beats_naive_extrapolation():
    rng = np.random.default_rng(123)
    cfg = KalmanLeadConfig(
        lead_horizon_s=0.5,
        process_jerk_ang=0.25,
        meas_std_ang_rad=0.003,
        meas_std_size_px=0.5,
    )
    kf = KalmanLeadFilter(config=cfg, fx=1600.0, ref_size_m=0.45)

    def gt_pos(time_s: float):
        alpha = 0.20 * math.sin(0.7 * time_s)
        beta = 0.12 * math.cos(0.5 * time_s)
        size = 24.0 + 4.0 * math.sin(0.4 * time_s)
        return alpha, beta, size

    dt = 1.0 / 30.0
    horizon = 0.5
    sigma_ang = 0.003

    prev_meas = None
    kf_sq_errs = []
    naive_sq_errs = []

    for step_idx in range(120):
        t = step_idx * dt
        a_gt, b_gt, s_gt = gt_pos(t)
        meas = (
            a_gt + float(rng.normal(0.0, sigma_ang)),
            b_gt + float(rng.normal(0.0, sigma_ang)),
            s_gt + float(rng.normal(0.0, 0.5)),
        )
        state = kf.step(int(t * 1e9), meas)

        # Замер ошибок 
        if step_idx >= 20 and prev_meas is not None and state is not None:
            a_fut, b_fut, _ = gt_pos(t + horizon)

            # Ошибка фильтра Калмана
            lead = kf.predict_point(horizon)
            kf_err2 = (lead.azimuth_rad - a_fut) ** 2 + (lead.elevation_rad - b_fut) ** 2
            kf_sq_errs.append(kf_err2)
            
            va_raw = (meas[0] - prev_meas[0]) / dt
            vb_raw = (meas[1] - prev_meas[1]) / dt
            a_naive = meas[0] + va_raw * horizon
            b_naive = meas[1] + vb_raw * horizon
            naive_err2 = (a_naive - a_fut) ** 2 + (b_naive - b_fut) ** 2
            naive_sq_errs.append(naive_err2)

        prev_meas = meas

    rmse_kf = math.sqrt(float(np.mean(kf_sq_errs)))
    rmse_naive = math.sqrt(float(np.mean(naive_sq_errs)))

    assert rmse_kf < rmse_naive * 0.4


def test_acceleration_damping_limits_long_horizon_divergence():
    cfg = KalmanLeadConfig(
        acc_damping_tau_s=0.5,
        acc_decay_rate=2.0,
        max_ang_acc_rad_s2=2.0,
    )
    kf = KalmanLeadFilter(config=cfg, fx=1600.0, ref_size_m=0.45)
    kf.initialize(0.0, 0.0, 20.0, timestamp_ns=0)

    # Ускорение a_alpha = 1.0 рад/с^2 
    kf.x[6, 0] = 1.0
    pt_short = kf.predict_point(0.4)
    assert math.isclose(pt_short.azimuth_rad, 0.5 * 1.0 * (0.4 ** 2), rel_tol=1e-9)
    pt_long = kf.predict_point(2.0)
    undamped_long = 0.5 * 1.0 * (2.0 ** 2)
    assert pt_long.azimuth_rad < undamped_long * 0.75
    assert pt_long.azimuth_rad > pt_short.azimuth_rad
    traj = kf.predict_trajectory(horizon_s=1.0, step_s=0.1)
    assert len(traj) == 10
    assert math.isclose(traj[-1].dt_s, 1.0, abs_tol=1e-9)