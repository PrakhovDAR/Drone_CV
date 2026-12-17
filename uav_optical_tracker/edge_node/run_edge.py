from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from edge_node.capture import CaptureConfig, VideoCaptureSource
from edge_node.detector import DetectorConfig, create_detector
from edge_node.geometry import CameraGeometry
from edge_node.kalman_lead import KalmanLeadConfig, KalmanLeadFilter, TrackKinematicState
from edge_node.publisher import PublisherConfig, build_track_payload, create_publisher
from edge_node.tracker import SmallTargetByteTracker, TrackerConfig


@dataclass
class ActiveTrackContext:

    track_id: int
    class_id: int
    confidence: float
    aspect_ratio_h_over_w: float
    kf: KalmanLeadFilter
    last_bbox: Tuple[float, float, float, float]
    last_wh: Tuple[float, float]
    last_ray_cam: Tuple[float, float, float]
    last_state: Optional[TrackKinematicState] = None


def _angles_to_unit_ray(azimuth_rad: float, elevation_rad: float) -> Tuple[float, float, float]:
    limit = math.pi / 2.0 - 1e-4
    alpha = max(-limit, min(limit, float(azimuth_rad)))
    beta = max(-limit, min(limit, float(elevation_rad)))
    x_n = math.tan(alpha)
    y_n = math.tan(beta) * math.sqrt(1.0 + x_n * x_n)
    norm = math.sqrt(x_n * x_n + y_n * y_n + 1.0)
    return (x_n / norm, y_n / norm, 1.0 / norm)


def _size_to_wh(size_px: float, aspect_h_over_w: float) -> Tuple[float, float]:
    ar = max(0.25, min(4.0, float(aspect_h_over_w)))
    if ar <= 1.0:
        return (size_px, size_px * ar)
    return (size_px / ar, size_px)


def draw_debug_hud(
    frame_bgr: np.ndarray,
    camera_id: str,
    frame_id: int,
    fps: float,
    proc_ms: float,
    packets_sent: int,
    geometry: CameraGeometry,
    active_tracks: Dict[int, ActiveTrackContext],
) -> np.ndarray:
    """
      - текущий bbox (зелёный — активный трек, оранжевый — coasting);
      - вектор угловой скорости;
      - след истории траектории;
      - прогнозная кривая траектории;
      - точка упреждения и масштабированный bbox упреждения.
    """
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    def _clamp_pt(u: float, v: float) -> Tuple[int, int]:
        return (int(max(-w, min(2 * w, round(u)))), int(max(-h, min(2 * h, round(v)))))

    for tid, ctx in active_tracks.items():
        st = ctx.last_state
        if st is None:
            continue

        is_coast = st.is_coasting
        main_color = (0, 165, 255) if is_coast else (0, 255, 0)

        hist_pts = []
        for sample in ctx.kf.history:
            uh, vh = geometry.angles_to_pixel(sample.azimuth_rad, sample.elevation_rad)
            hist_pts.append(_clamp_pt(uh, vh))
        if len(hist_pts) >= 2:
            cv2.polylines(vis, [np.array(hist_pts, dtype=np.int32)], False, (255, 220, 0), 2, cv2.LINE_AA)

        uc, vc = geometry.angles_to_pixel(st.azimuth_rad, st.elevation_rad)
        if is_coast:
            bw, bh = _size_to_wh(st.bbox_size_px, ctx.aspect_ratio_h_over_w)
            x1, y1 = int(round(uc - 0.5 * bw)), int(round(vc - 0.5 * bh))
            x2, y2 = int(round(uc + 0.5 * bw)), int(round(vc + 0.5 * bh))
        else:
            x1, y1, x2, y2 = [int(round(c)) for c in ctx.last_bbox]
        cv2.rectangle(vis, (x1, y1), (x2, y2), main_color, 2)

        vel_horizon = 0.5
        uv_end, vv_end = geometry.angles_to_pixel(
            st.azimuth_rad + st.angular_vel_rad_s[0] * vel_horizon,
            st.elevation_rad + st.angular_vel_rad_s[1] * vel_horizon,
        )
        cv2.arrowedLine(
            vis,
            _clamp_pt(uc, vc),
            _clamp_pt(uv_end, vv_end),
            (0, 255, 255),
            2,
            tipLength=0.25,
        )

        pred_pts = [_clamp_pt(uc, vc)]
        for lp in st.predicted_trajectory:
            up, vp = geometry.angles_to_pixel(lp.azimuth_rad, lp.elevation_rad)
            pred_pts.append(_clamp_pt(up, vp))
        if len(pred_pts) >= 2:
            cv2.polylines(vis, [np.array(pred_pts, dtype=np.int32)], False, (255, 0, 255), 2, cv2.LINE_AA)

        lead = st.lead_target
        ul, vl = geometry.angles_to_pixel(lead.azimuth_rad, lead.elevation_rad)
        lw, lh = _size_to_wh(lead.bbox_size_px, ctx.aspect_ratio_h_over_w)
        lx1, ly1 = int(round(ul - 0.5 * lw)), int(round(vl - 0.5 * lh))
        lx2, ly2 = int(round(ul + 0.5 * lw)), int(round(vl + 0.5 * lh))
        cv2.rectangle(vis, (lx1, ly1), (lx2, ly2), (0, 0, 255), 1, cv2.LINE_AA)
        cv2.drawMarker(vis, _clamp_pt(ul, vl), (0, 0, 255), cv2.MARKER_CROSS, 14, 2)

        tag = f"ID:{tid} {'COAST' if is_coast else f'{ctx.confidence:.2f}'} R~{st.approx_range_m:.0f}m"
        cv2.putText(
            vis,
            tag,
            (max(4, x1), max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            main_color,
            2,
            cv2.LINE_AA,
        )

    hud_text = (
        f"{camera_id} | frame={frame_id} | FPS={fps:5.1f} | "
        f"proc={proc_ms:5.1f}ms | tracks={len(active_tracks)} | tx={packets_sent}"
    )
    cv2.rectangle(vis, (0, 0), (min(w, 760), 30), (20, 20, 20), -1)
    cv2.putText(vis, hud_text, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA)
    return vis


def main() -> None:
    parser = argparse.ArgumentParser(description="Периферийный узел камеры (Camera Edge Node, MVP)")
    parser.add_argument("--config", type=Path, default=Path("config/camera_01.ini"), help="Путь к .ini камеры")
    parser.add_argument("--camera-id", type=str, default=None, help="Переопределить camera_id")
    parser.add_argument("--source", type=str, default=None, help="Переопределить путь к видеофайлу/потоку")
    parser.add_argument("--endpoint", type=str, default=None, help="Переопределить адрес middleware")
    parser.add_argument("--model", type=str, default=None, help="Переопределить путь к весам модели")
    parser.add_argument("--no-display", action="store_true", help="Отключить окно OpenCV (headless-режим)")
    parser.add_argument("--save-video", type=Path, default=None, help="Сохранить отладочное видео с HUD в файл")
    parser.add_argument("--realtime-file", action="store_true", help="Выдерживать исходный FPS при чтении видеофайла")
    args = parser.parse_args()

    cap_cfg = CaptureConfig.from_ini(args.config)
    det_cfg = DetectorConfig.from_ini(args.config)
    trk_cfg = TrackerConfig.from_ini(args.config)
    kf_cfg = KalmanLeadConfig.from_ini(args.config)
    pub_cfg = PublisherConfig.from_ini(args.config)
    geometry = CameraGeometry.from_ini(args.config)

    if args.camera_id:
        cap_cfg = replace(cap_cfg, camera_id=args.camera_id)
        pub_cfg = replace(pub_cfg, camera_id=args.camera_id)
    if args.source:
        cap_cfg = replace(cap_cfg, source=args.source)
    if args.endpoint:
        pub_cfg = replace(pub_cfg, endpoint=args.endpoint)
    if args.model:
        det_cfg = replace(det_cfg, model_path=args.model)

    detector = create_detector(det_cfg)
    tracker = SmallTargetByteTracker(trk_cfg)
    active_tracks: Dict[int, ActiveTrackContext] = {}

    writer: Optional[cv2.VideoWriter] = None
    win_name = f"UAV Edge Node - {cap_cfg.camera_id}"
    proc_times_ms: List[float] = []
    ema_fps = 0.0
    prev_loop_mono = time.perf_counter()

    print(
        f"[EDGE:{cap_cfg.camera_id}] Запуск | source=({cap_cfg.source_type}) {cap_cfg.source} | "
        f"backend={det_cfg.backend} | middleware={pub_cfg.transport} -> {pub_cfg.endpoint}"
    )

    try:
        with VideoCaptureSource(cap_cfg) as capture, create_publisher(pub_cfg) as publisher:
            frame_period_s = 1.0 / max(1.0, capture.source_fps)

            while True:
                t_loop_start = time.perf_counter()
                pkt = capture.read()
                if pkt is None:
                    print(f"[EDGE:{cap_cfg.camera_id}] Источник видео завершён.")
                    break

                if pkt.frame_id == 1:
                    fh, fw = pkt.image.shape[:2]
                    if (fw, fh) != (geometry.intrinsics.width, geometry.intrinsics.height):
                        print(
                            f"[EDGE:{cap_cfg.camera_id}] ВНИМАНИЕ: разрешение кадра {fw}x{fh} отличается от "
                            f"[intrinsics] {geometry.intrinsics.width}x{geometry.intrinsics.height} в {args.config}."
                        )

                detections = detector.detect(pkt)
                confirmed_tracks = tracker.update(detections, timestamp_ns=pkt.timestamp_ns)
                matched_ids = set()

                for tr in confirmed_tracks:
                    matched_ids.add(tr.track_id)
                    meas = geometry.measure_bbox(tr.bbox, class_id=tr.class_id)
                    ar = (meas.h_px / meas.w_px) if meas.w_px > 1e-3 else 1.0

                    ctx = active_tracks.get(tr.track_id)
                    if ctx is None:
                        kf = KalmanLeadFilter(
                            config=kf_cfg,
                            fx=geometry.intrinsics.fx,
                            ref_size_m=geometry.get_ref_size_m(tr.class_id),
                        )
                        ctx = ActiveTrackContext(
                            track_id=tr.track_id,
                            class_id=tr.class_id,
                            confidence=tr.confidence,
                            aspect_ratio_h_over_w=ar,
                            kf=kf,
                            last_bbox=tr.bbox,
                            last_wh=(meas.w_px, meas.h_px),
                            last_ray_cam=meas.ray_cam,
                        )
                        active_tracks[tr.track_id] = ctx

                    ctx.class_id = tr.class_id
                    ctx.confidence = tr.confidence
                    ctx.aspect_ratio_h_over_w = 0.7 * ctx.aspect_ratio_h_over_w + 0.3 * ar
                    ctx.last_bbox = tr.bbox
                    ctx.last_wh = (meas.w_px, meas.h_px)
                    ctx.last_ray_cam = meas.ray_cam
                    ctx.last_state = ctx.kf.step(
                        pkt.timestamp_ns,
                        measurement=(meas.azimuth_rad, meas.elevation_rad, meas.bbox_size_px),
                    )

                expired_ids: List[int] = []
                for tid, ctx in active_tracks.items():
                    if tid not in matched_ids:
                        ctx.last_state = ctx.kf.step(pkt.timestamp_ns, measurement=None)
                        if ctx.kf.is_expired:
                            expired_ids.append(tid)
                        elif ctx.last_state is not None:
                            ctx.last_ray_cam = _angles_to_unit_ray(
                                ctx.last_state.azimuth_rad, ctx.last_state.elevation_rad
                            )
                            ctx.last_wh = _size_to_wh(
                                ctx.last_state.bbox_size_px, ctx.aspect_ratio_h_over_w
                            )

                for tid in expired_ids:
                    del active_tracks[tid]

                tracks_payload = [
                    build_track_payload(
                        track_id=ctx.track_id,
                        class_id=ctx.class_id,
                        confidence=ctx.confidence,
                        bbox_wh_px=ctx.last_wh,
                        ray_cam=ctx.last_ray_cam,
                        state=ctx.last_state,
                    )
                    for ctx in active_tracks.values()
                    if ctx.last_state is not None
                ]
                publisher.publish_frame(
                    frame_id=pkt.frame_id,
                    timestamp_ns=pkt.timestamp_ns,
                    tracks=tracks_payload,
                )

                now_mono = time.perf_counter()
                proc_ms = (now_mono - t_loop_start) * 1000.0
                proc_times_ms.append(proc_ms)
                inst_fps = 1.0 / max(1e-6, now_mono - prev_loop_mono)
                ema_fps = inst_fps if ema_fps == 0.0 else (0.9 * ema_fps + 0.1 * inst_fps)
                prev_loop_mono = now_mono

                need_vis = (not args.no_display) or (args.save_video is not None)
                if need_vis:
                    vis = draw_debug_hud(
                        frame_bgr=pkt.image,
                        camera_id=cap_cfg.camera_id,
                        frame_id=pkt.frame_id,
                        fps=ema_fps,
                        proc_ms=proc_ms,
                        packets_sent=publisher.packets_sent,
                        geometry=geometry,
                        active_tracks=active_tracks,
                    )
                    if args.save_video is not None:
                        if writer is None:
                            args.save_video.parent.mkdir(parents=True, exist_ok=True)
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            vh, vw = vis.shape[:2]
                            writer = cv2.VideoWriter(
                                str(args.save_video), fourcc, capture.source_fps, (vw, vh)
                            )
                        writer.write(vis)
                    if not args.no_display:
                        cv2.imshow(win_name, vis)
                        key = cv2.waitKey(1) & 0xFF
                        if key in (27, ord("q")):
                            break

                if args.realtime_file and cap_cfg.source_type == "file":
                    elapsed = time.perf_counter() - t_loop_start
                    if elapsed < frame_period_s:
                        time.sleep(frame_period_s - elapsed)

            if proc_times_ms:
                p50 = float(np.percentile(proc_times_ms, 50))
                p95 = float(np.percentile(proc_times_ms, 95))
                print(
                    f"[EDGE:{cap_cfg.camera_id}] Итог: кадров={len(proc_times_ms)} | "
                    f"proc p50={p50:.1f}ms, p95={p95:.1f}ms | "
                    f"отправлено пакетов={publisher.packets_sent}, dropped={publisher.dropped_packets}"
                )
    except KeyboardInterrupt:
        print(f"\n[EDGE:{cap_cfg.camera_id}] Остановлен по Ctrl+C.")
    finally:
        detector.close()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()