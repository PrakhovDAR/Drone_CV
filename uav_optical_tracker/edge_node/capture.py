from __future__ import annotations

import configparser
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import cv2
import numpy as np


@dataclass(frozen=True)
class FramePacket:
    camera_id: str
    frame_id: int
    timestamp_ns: int
    image: np.ndarray


@dataclass(frozen=True)
class CaptureConfig:
    camera_id: str = "cam_01"
    source_type: str = "file"  # "file" | "rtsp" | "usb" | "csi"
    source: str = "data/sample_drone.mp4"
    drop_oldest: bool = True
    loop_file: bool = False
    width: int = 1920
    height: int = 1080
    target_fps: float = 30.0
    read_timeout_s: float = 2.0

    @classmethod
    def from_ini(cls, ini_path: Union[str, Path]) -> "CaptureConfig":
        parser = configparser.ConfigParser()
        if not parser.read(ini_path, encoding="utf-8"):
            raise FileNotFoundError(f"Конфигурационный файл не найден: {ini_path}")

        cam = parser["camera"] if parser.has_section("camera") else {}
        intr = parser["intrinsics"] if parser.has_section("intrinsics") else {}

        return cls(
            camera_id=str(cam.get("camera_id", "cam_01")).strip(),
            source_type=str(cam.get("source_type", "file")).strip().lower(),
            source=str(cam.get("source", "data/sample_drone.mp4")).strip(),
            drop_oldest=str(cam.get("drop_oldest", "true")).strip().lower() == "true",
            loop_file=str(cam.get("loop_file", "false")).strip().lower() == "true",
            width=int(intr.get("width", 1920)),
            height=int(intr.get("height", 1080)),
            target_fps=float(cam.get("target_fps", 30.0)),
        )


def _build_csi_gstreamer_pipeline(
    sensor_id: str,
    width: int,
    height: int,
    fps: float,
) -> str:
    if "nvarguscamerasrc" in sensor_id or "!" in sensor_id:
        return sensor_id
    sid = int(sensor_id) if sensor_id.isdigit() else 0
    return (
        f"nvarguscamerasrc sensor-id={sid} ! "
        f"video/x-raw(memory:NVMM), width=(int){width}, height=(int){height}, "
        f"format=(string)NV12, framerate=(fraction){int(round(fps))}/1 ! "
        f"nvvidconv ! video/x-raw, format=(string)BGRx ! "
        f"videoconvert ! video/x-raw, format=(string)BGR ! appsink drop=1 sync=false"
    )


class VideoCaptureSource:
    def __init__(self, config: CaptureConfig) -> None:
        self.config = config
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_id: int = 0
        self._last_ts_ns: int = 0
        self._source_fps: float = config.target_fps

        # Асинхронный буфер глубиной 1 кадр (политика drop-oldest для живых потоков)
        self._is_live = config.source_type in ("rtsp", "usb", "csi")
        self._use_drop_oldest_thread = self._is_live and config.drop_oldest
        self._cond = threading.Condition()
        self._latest_packet: Optional[FramePacket] = None
        self._dropped_frames: int = 0
        self._stop_event = threading.Event()
        self._eof: bool = False
        self._thread: Optional[threading.Thread] = None

    @property
    def source_fps(self) -> float:
        return self._source_fps

    @property
    def dropped_frames(self) -> int:
        return self._dropped_frames

    def _next_monotonic_wall_ns(self) -> int:
        now_ns = time.time_ns()
        if now_ns <= self._last_ts_ns:
            now_ns = self._last_ts_ns + 1
        self._last_ts_ns = now_ns
        return now_ns

    def open(self) -> "VideoCaptureSource":
        stype = self.config.source_type
        src = self.config.source

        if stype == "file":
            path = Path(src)
            if not path.exists():
                raise FileNotFoundError(f"Видеофайл не найден: {path.resolve()}")
            cap = cv2.VideoCapture(str(path))
        elif stype == "rtsp":
            cap = cv2.VideoCapture(src, cv2.CAP_FFMPEG)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        elif stype == "usb":
            dev_idx = int(src) if src.isdigit() else src
            cap = cv2.VideoCapture(dev_idx)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
            cap.set(cv2.CAP_PROP_FPS, self.config.target_fps)
        elif stype == "csi":
            pipeline = _build_csi_gstreamer_pipeline(
                src, self.config.width, self.config.height, self.config.target_fps
            )
            cap = cv2.VideoCapture(pipeline, cv2.CAP_GSTREAMER)
        else:
            raise ValueError(
                f"Неизвестный source_type='{stype}'. Допустимые значения: file, rtsp, usb, csi."
            )

        if not cap.isOpened():
            cap.release()
            raise RuntimeError(f"Не удалось открыть видеоисточник ({stype}): {src}")

        self._cap = cap
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if 1.0 <= fps <= 240.0:
            self._source_fps = fps

        self._stop_event.clear()
        self._eof = False

        if self._use_drop_oldest_thread:
            self._thread = threading.Thread(
                target=self._capture_loop,
                name=f"capture-{self.config.camera_id}",
                daemon=True,
            )
            self._thread.start()

        return self

    def _capture_loop(self) -> None:
        assert self._cap is not None
        while not self._stop_event.is_set():
            ok, frame = self._cap.read()
            ts_ns = self._next_monotonic_wall_ns()
            if not ok or frame is None:
                with self._cond:
                    self._eof = True
                    self._cond.notify_all()
                break

            self._frame_id += 1
            packet = FramePacket(
                camera_id=self.config.camera_id,
                frame_id=self._frame_id,
                timestamp_ns=ts_ns,
                image=frame,
            )
            with self._cond:
                if self._latest_packet is not None:
                    self._dropped_frames += 1
                self._latest_packet = packet
                self._cond.notify_all()

    def read(self, timeout_s: Optional[float] = None) -> Optional[FramePacket]:
        if self._cap is None:
            raise RuntimeError("Источник видео не открыт. Вызовите open() перед read().")

        if self._use_drop_oldest_thread:
            wait_s = self.config.read_timeout_s if timeout_s is None else float(timeout_s)
            with self._cond:
                if self._latest_packet is None and not self._eof:
                    self._cond.wait(timeout=wait_s)
                pkt = self._latest_packet
                self._latest_packet = None
                return pkt

        ok, frame = self._cap.read()
        if not ok or frame is None:
            if self.config.source_type == "file" and self.config.loop_file:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    return None
            else:
                return None

        ts_ns = self._next_monotonic_wall_ns()
        self._frame_id += 1
        return FramePacket(
            camera_id=self.config.camera_id,
            frame_id=self._frame_id,
            timestamp_ns=ts_ns,
            image=frame,
        )

    def close(self) -> None:
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._latest_packet = None

    def __enter__(self) -> "VideoCaptureSource":
        return self.open()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()