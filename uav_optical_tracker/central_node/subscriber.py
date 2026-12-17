from __future__ import annotations

import configparser
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import zmq

from edge_node.publisher import deserialize_packet, validate_telemetry_packet


@dataclass(frozen=True)
class CentralConfig:
    transport: str = "zmq"
    bind_endpoint: str = "tcp://0.0.0.0:5555"
    serialization: str = "json"
    camera_timeout_sec: float = 3.0
    log_dir: str = "logs"
    enable_csv: bool = True
    enable_jsonl: bool = True
    flush_every_n: int = 10
    hud_refresh_hz: float = 4.0

    @classmethod
    def from_ini(cls, ini_path: str | Path) -> "CentralConfig":
        parser = configparser.ConfigParser()
        if not parser.read(ini_path, encoding="utf-8"):
            raise FileNotFoundError(f"Конфигурационный файл не найден: {ini_path}")

        net = parser["network"] if parser.has_section("network") else {}
        log = parser["logging"] if parser.has_section("logging") else {}
        hud = parser["hud"] if parser.has_section("hud") else {}

        return cls(
            transport=str(net.get("transport", "zmq")).strip().lower(),
            bind_endpoint=str(net.get("bind_endpoint", "tcp://0.0.0.0:5555")).strip(),
            serialization=str(net.get("serialization", "json")).strip().lower(),
            camera_timeout_sec=float(net.get("camera_timeout_sec", 3.0)),
            log_dir=str(log.get("log_dir", "logs")).strip(),
            enable_csv=str(log.get("enable_csv", "true")).strip().lower() == "true",
            enable_jsonl=str(log.get("enable_jsonl", "true")).strip().lower() == "true",
            flush_every_n=int(log.get("flush_every_n", 10)),
            hud_refresh_hz=float(hud.get("refresh_hz", 4.0)),
        )


@dataclass
class CameraState:
    camera_id: str
    status: str = "online"  # "online" | "offline"
    last_seen_monotonic: float = 0.0
    last_frame_id: int = -1
    last_timestamp_ns: int = 0
    last_latency_ms: float = 0.0
    packets_received: int = 0
    active_tracks: Dict[int, Dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class ReceivedMessage:
    packet: Dict[str, Any]
    recv_timestamp_ns: int
    latency_ms: float


class CentralSubscriber:
    def __init__(
        self,
        config: CentralConfig,
        context: Optional[zmq.Context] = None,
    ) -> None:
        if config.transport != "zmq":
            raise ValueError(f"В MVP для CentralSubscriber поддерживается только zmq, получено: {config.transport}")

        self.config = config
        self._ctx = context or zmq.Context.instance()
        self._socket = self._ctx.socket(zmq.SUB)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.setsockopt(zmq.RCVHWM, 1000)
        self._socket.setsockopt(zmq.SUBSCRIBE, b"")
        self._socket.bind(config.bind_endpoint)

        self._poller = zmq.Poller()
        self._poller.register(self._socket, zmq.POLLIN)

        self.bound_endpoint: str = self._socket.getsockopt_string(zmq.LAST_ENDPOINT)
        self.cameras: Dict[str, CameraState] = {}
        self.invalid_packets: int = 0
        self.total_packets: int = 0
        self._closed = False

    def poll_once(self, timeout_ms: int = 50) -> Optional[ReceivedMessage]:
        if self._closed:
            return None

        events = dict(self._poller.poll(timeout_ms))
        if self._socket not in events:
            self.check_timeouts()
            return None

        parts = self._socket.recv_multipart()
        recv_ns = time.time_ns()
        now_mono = time.monotonic()
        raw_payload = parts[-1] if parts else b""
        try:
            packet = deserialize_packet(raw_payload, self.config.serialization)
            validate_telemetry_packet(packet)
        except Exception:
            self.invalid_packets += 1
            self.check_timeouts(now_mono)
            return None

        latency_ms = (recv_ns - int(packet["timestamp_ns"])) * 1e-6
        cam_id = str(packet["camera_id"])
        tracks = packet.get("tracks", [])

        cam = self.cameras.get(cam_id)
        if cam is None:
            cam = CameraState(camera_id=cam_id)
            self.cameras[cam_id] = cam

        cam.status = "online"
        cam.last_seen_monotonic = now_mono
        cam.last_frame_id = int(packet["frame_id"])
        cam.last_timestamp_ns = int(packet["timestamp_ns"])
        cam.last_latency_ms = float(latency_ms)
        cam.packets_received += 1
        cam.active_tracks = {int(tr["track_id"]): tr for tr in tracks}

        self.total_packets += 1
        self.check_timeouts(now_mono)
        return ReceivedMessage(packet=packet, recv_timestamp_ns=recv_ns, latency_ms=latency_ms)

    def check_timeouts(self, now_monotonic: Optional[float] = None) -> List[str]:
        now = time.monotonic() if now_monotonic is None else float(now_monotonic)
        newly_offline: List[str] = []
        for cam_id, cam in self.cameras.items():
            if cam.status == "online" and (now - cam.last_seen_monotonic) > self.config.camera_timeout_sec:
                cam.status = "offline"
                cam.active_tracks.clear()
                newly_offline.append(cam_id)
        return newly_offline

    def get_online_cameras(self) -> List[str]:
        return sorted(cid for cid, st in self.cameras.items() if st.status == "online")

    def get_offline_cameras(self) -> List[str]:
        return sorted(cid for cid, st in self.cameras.items() if st.status == "offline")

    def close(self) -> None:
        if not self._closed:
            self._poller.unregister(self._socket)
            self._socket.close(linger=0)
            self._closed = True

    def __enter__(self) -> "CentralSubscriber":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()