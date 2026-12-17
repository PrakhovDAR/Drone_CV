from __future__ import annotations

import argparse
import datetime as dt
import math
import os
import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from central_node.logger import TelemetryLogger
from central_node.subscriber import CentralConfig, CentralSubscriber


def render_console_hud(sub: CentralSubscriber, start_mono: float) -> str:
    uptime = time.monotonic() - start_mono
    lines = [
        "=" * 94,
        f" CENTRAL UAV TRACKER HUD (MVP) | Bind: {sub.bound_endpoint} | "
        f"Packets: {sub.total_packets} (bad: {sub.invalid_packets}) | Uptime: {uptime:6.1f}s",
        "=" * 94,
    ]
    if not sub.cameras:
        lines.append("  Ожидание подключений периферийных узлов (edge_node/run_edge.py)...")
        return "\n".join(lines)

    for cam_id in sorted(sub.cameras):
        cam = sub.cameras[cam_id]
        badge = "ONLINE " if cam.status == "online" else "OFFLINE"
        lines.append(
            f"[{badge}] {cam_id:<10} | frame={cam.last_frame_id:<6} | "
            f"latency={cam.last_latency_ms:6.2f} ms | pkts={cam.packets_received:<6} | "
            f"tracks={len(cam.active_tracks)}"
        )
        for tid in sorted(cam.active_tracks):
            tr = cam.active_tracks[tid]
            a_deg = math.degrees(float(tr["azimuth_rad"]))
            b_deg = math.degrees(float(tr["elevation_rad"]))
            lead = tr["lead_target"]
            la_deg = math.degrees(float(lead["azimuth_rad"]))
            lb_deg = math.degrees(float(lead["elevation_rad"]))
            coast = "COAST" if tr["is_coasting"] else "TRACK"
            lines.append(
                f"    -> ID={tid:<3} cls={tr['class_id']} [{coast}] "
                f"az={a_deg:+6.2f}° el={b_deg:+6.2f}° s={tr['bbox_size_px']:5.1f}px "
                f"R~{tr['approx_range_m']:6.1f}m | "
                f"LEAD({tr['lead_horizon_s']:.1f}s): az={la_deg:+6.2f}° el={lb_deg:+6.2f}° "
                f"R~{lead['approx_range_m']:6.1f}m"
            )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Центральный узел приёма телеметрии БПЛА (ТЗ 2.1)")
    parser.add_argument("--config", type=Path, default=Path("config/central.ini"))
    parser.add_argument("--bind", type=str, default=None, help="Переопределить bind_endpoint")
    parser.add_argument("--no-clear", action="store_true", help="Не очищать экран при обновлении HUD")
    args = parser.parse_args()

    cfg = CentralConfig.from_ini(args.config)
    if args.bind:
        cfg = CentralConfig(**{**cfg.__dict__, "bind_endpoint": args.bind})

    session_tag = dt.datetime.now().strftime("session_%Y%m%d_%H%M%S")
    start_mono = time.monotonic()
    last_hud = 0.0
    hud_period = 1.0 / max(0.5, cfg.hud_refresh_hz)

    with CentralSubscriber(cfg) as sub, TelemetryLogger(
        log_dir=cfg.log_dir,
        session_name=session_tag,
        enable_csv=cfg.enable_csv,
        enable_jsonl=cfg.enable_jsonl,
        flush_every_n=cfg.flush_every_n,
    ) as logger:
        print(f"[CENTRAL] Запущен на {sub.bound_endpoint}. Логи: {cfg.log_dir}/{session_tag}.*")
        try:
            while True:
                msg = sub.poll_once(timeout_ms=50)
                if msg is not None:
                    logger.log_packet(msg.packet, msg.recv_timestamp_ns, msg.latency_ms)

                now = time.monotonic()
                if (now - last_hud) >= hud_period:
                    if not args.no_clear:
                        os.system("cls" if os.name == "nt" else "clear")
                    print(render_console_hud(sub, start_mono), flush=True)
                    last_hud = now
        except KeyboardInterrupt:
            print("\n[CENTRAL] Остановка по Ctrl+C. Логи сохранены.")


if __name__ == "__main__":
    main()