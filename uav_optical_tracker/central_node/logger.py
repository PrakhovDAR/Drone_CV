from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict, Optional, TextIO


CSV_COLUMNS = [
    "recv_timestamp_ns",
    "timestamp_ns",
    "latency_ms",
    "camera_id",
    "frame_id",
    "is_heartbeat",
    "track_id",
    "class_id",
    "confidence",
    "azimuth_rad",
    "elevation_rad",
    "bbox_size_px",
    "approx_range_m",
    "v_alpha_rad_s",
    "v_beta_rad_s",
    "a_alpha_rad_s2",
    "a_beta_rad_s2",
    "lead_horizon_s",
    "lead_azimuth_rad",
    "lead_elevation_rad",
    "lead_bbox_size_px",
    "lead_range_m",
    "ray_x",
    "ray_y",
    "ray_z",
    "is_coasting",
]

class TelemetryLogger:

    def __init__(
        self,
        log_dir: str | Path = "logs",
        session_name: str = "telemetry",
        enable_csv: bool = True,
        enable_jsonl: bool = True,
        flush_every_n: int = 10,
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.enable_csv = bool(enable_csv)
        self.enable_jsonl = bool(enable_jsonl)
        self.flush_every_n = max(1, int(flush_every_n))

        self.csv_path: Optional[Path] = (
            self.log_dir / f"{session_name}.csv" if self.enable_csv else None
        )
        self.jsonl_path: Optional[Path] = (
            self.log_dir / f"{session_name}.jsonl" if self.enable_jsonl else None
        )

        self._csv_file: Optional[TextIO] = None
        self._csv_writer: Optional[csv.DictWriter] = None
        self._jsonl_file: Optional[TextIO] = None
        self._write_counter: int = 0
        self.records_written: int = 0

        if self.csv_path is not None:
            self._csv_file = self.csv_path.open("w", newline="", encoding="utf-8")
            self._csv_writer = csv.DictWriter(self._csv_file, fieldnames=CSV_COLUMNS)
            self._csv_writer.writeheader()

        if self.jsonl_path is not None:
            self._jsonl_file = self.jsonl_path.open("w", encoding="utf-8")

    def log_packet(
        self,
        packet: Dict[str, Any],
        recv_timestamp_ns: int,
        latency_ms: float,
    ) -> None:
        if self._jsonl_file is not None:
            enriched = {
                "recv_timestamp_ns": int(recv_timestamp_ns),
                "latency_ms": round(float(latency_ms), 3),
                "packet": packet,
            }
            self._jsonl_file.write(json.dumps(enriched, ensure_ascii=False) + "\n")

        if self._csv_writer is not None:
            tracks = packet.get("tracks", [])
            base = {
                "recv_timestamp_ns": int(recv_timestamp_ns),
                "timestamp_ns": int(packet["timestamp_ns"]),
                "latency_ms": round(float(latency_ms), 3),
                "camera_id": packet["camera_id"],
                "frame_id": int(packet["frame_id"]),
            }
            if not tracks:
                row = {**base, "is_heartbeat": True}
                self._csv_writer.writerow(row)
                self.records_written += 1
            else:
                for tr in tracks:
                    ang_v = tr.get("angular_vel_rad_s", [0.0, 0.0])
                    ang_a = tr.get("angular_acc_rad_s2", [0.0, 0.0])
                    lead = tr.get("lead_target", {})
                    ray = tr.get("ray_cam", [0.0, 0.0, 1.0])
                    row = {
                        **base,
                        "is_heartbeat": False,
                        "track_id": tr.get("track_id"),
                        "class_id": tr.get("class_id"),
                        "confidence": tr.get("confidence"),
                        "azimuth_rad": tr.get("azimuth_rad"),
                        "elevation_rad": tr.get("elevation_rad"),
                        "bbox_size_px": tr.get("bbox_size_px"),
                        "approx_range_m": tr.get("approx_range_m"),
                        "v_alpha_rad_s": ang_v[0],
                        "v_beta_rad_s": ang_v[1],
                        "a_alpha_rad_s2": ang_a[0],
                        "a_beta_rad_s2": ang_a[1],
                        "lead_horizon_s": tr.get("lead_horizon_s"),
                        "lead_azimuth_rad": lead.get("azimuth_rad"),
                        "lead_elevation_rad": lead.get("elevation_rad"),
                        "lead_bbox_size_px": lead.get("bbox_size_px"),
                        "lead_range_m": lead.get("approx_range_m"),
                        "ray_x": ray[0],
                        "ray_y": ray[1],
                        "ray_z": ray[2],
                        "is_coasting": tr.get("is_coasting"),
                    }
                    self._csv_writer.writerow(row)
                    self.records_written += 1

        self._write_counter += 1
        if self._write_counter % self.flush_every_n == 0:
            self.flush()

    def flush(self) -> None:
        if self._csv_file is not None:
            self._csv_file.flush()
        if self._jsonl_file is not None:
            self._jsonl_file.flush()

    def close(self) -> None:
        self.flush()
        if self._csv_file is not None:
            self._csv_file.close()
            self._csv_file = None
            self._csv_writer = None
        if self._jsonl_file is not None:
            self._jsonl_file.close()
            self._jsonl_file = None

    def __enter__(self) -> "TelemetryLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()