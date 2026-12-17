import configparser
import json
import os
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple, Type, Union

from edge_node.kalman_lead import TrackKinematicState

SCHEMA_VERSION = "1.0"

REQUIRED_PACKET_KEYS = (
    "schema_version",
    "camera_id",
    "frame_id",
    "timestamp_ns",
    "tracks",
)

REQUIRED_TRACK_KEYS = (
    "track_id",
    "class_id",
    "confidence",
    "azimuth_rad",
    "elevation_rad",
    "bbox_size_px",
    "bbox_wh_px",
    "approx_range_m",
    "angular_vel_rad_s",
    "angular_acc_rad_s2",
    "bbox_size_vel_px_s",
    "bbox_size_acc_px_s2",
    "lead_horizon_s",
    "lead_target",
    "predicted_trajectory",
    "ray_cam",
    "is_coasting",
)

_LOCAL_DDS_XML = (
    "<CycloneDDS><Domain><General>"
    "<Interfaces><NetworkInterface autodetermine=\"true\" multicast=\"default\"/></Interfaces>"
    "<AllowMulticast>default</AllowMulticast>"
    "</General><Discovery>"
    "<ParticipantIndex>auto</ParticipantIndex>"
    "<MaxAutoParticipantIndex>100</MaxAutoParticipantIndex>"
    "</Discovery></Domain></CycloneDDS>"
)

_DDS_ENVELOPE_TYPE: Optional[Type[Any]] = None


@dataclass(frozen=True)
class PublisherConfig:

    camera_id: str = "cam_01"
    transport: str = "zmq"  # "zmq" | "cyclonedds"
    endpoint: str = "tcp://127.0.0.1:5555"
    serialization: str = "json"  # "json" | "msgpack"
    heartbeat_interval_s: float = 1.0
    snd_hwm: int = 100
    dds_domain_id: int = 0
    dds_topic: str = "uav_telemetry"
    dds_history_depth: int = 1
    dds_local_only: bool = True

    @classmethod
    def from_ini(cls, ini_path: Union[str, Path]) -> "PublisherConfig":
        parser = configparser.ConfigParser()
        if not parser.read(ini_path, encoding="utf-8"):
            raise FileNotFoundError(f"Конфигурационный файл не найден: {ini_path}")

        camera_id = parser.get("camera", "camera_id", fallback="cam_01").strip()
        if not parser.has_section("middleware"):
            return cls(camera_id=camera_id)

        sec = parser["middleware"]
        return cls(
            camera_id=camera_id,
            transport=sec.get("transport", fallback="zmq").strip().lower(),
            endpoint=sec.get("endpoint", fallback="tcp://127.0.0.1:5555").strip(),
            serialization=sec.get("serialization", fallback="json").strip().lower(),
            heartbeat_interval_s=sec.getfloat("heartbeat_interval_s", fallback=1.0),
            snd_hwm=sec.getint("snd_hwm", fallback=100),
            dds_domain_id=sec.getint("dds_domain_id", fallback=0),
            dds_topic=sec.get("dds_topic", fallback="uav_telemetry").strip(),
            dds_history_depth=sec.getint("dds_history_depth", fallback=1),
            dds_local_only=sec.getboolean("dds_local_only", fallback=True),
        )


def build_track_payload(
    track_id: int,
    class_id: int,
    confidence: float,
    bbox_wh_px: Tuple[float, float],
    ray_cam: Tuple[float, float, float],
    state: TrackKinematicState,
) -> Dict[str, Any]:
    return {
        "track_id": int(track_id),
        "class_id": int(class_id),
        "confidence": round(float(confidence), 4),
        "azimuth_rad": round(float(state.azimuth_rad), 6),
        "elevation_rad": round(float(state.elevation_rad), 6),
        "bbox_size_px": round(float(state.bbox_size_px), 3),
        "bbox_wh_px": [round(float(bbox_wh_px[0]), 2), round(float(bbox_wh_px[1]), 2)],
        "approx_range_m": round(float(state.approx_range_m), 2),
        "angular_vel_rad_s": [
            round(float(state.angular_vel_rad_s[0]), 6),
            round(float(state.angular_vel_rad_s[1]), 6),
        ],
        "angular_acc_rad_s2": [
            round(float(state.angular_acc_rad_s2[0]), 6),
            round(float(state.angular_acc_rad_s2[1]), 6),
        ],
        "bbox_size_vel_px_s": round(float(state.bbox_size_vel_px_s), 4),
        "bbox_size_acc_px_s2": round(float(state.bbox_size_acc_px_s2), 4),
        "lead_horizon_s": round(float(state.lead_horizon_s), 3),
        "lead_target": {
            "azimuth_rad": round(float(state.lead_target.azimuth_rad), 6),
            "elevation_rad": round(float(state.lead_target.elevation_rad), 6),
            "bbox_size_px": round(float(state.lead_target.bbox_size_px), 3),
            "approx_range_m": round(float(state.lead_target.approx_range_m), 2),
        },
        "predicted_trajectory": [
            pt.to_payload(include_range=False) for pt in state.predicted_trajectory
        ],
        "ray_cam": [
            round(float(ray_cam[0]), 6),
            round(float(ray_cam[1]), 6),
            round(float(ray_cam[2]), 6),
        ],
        "is_coasting": bool(state.is_coasting),
    }


def build_telemetry_packet(
    camera_id: str,
    frame_id: int,
    timestamp_ns: int,
    tracks: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "camera_id": str(camera_id),
        "frame_id": int(frame_id),
        "timestamp_ns": int(timestamp_ns),
        "tracks": list(tracks),
    }


def validate_telemetry_packet(packet: Dict[str, Any]) -> None:
    if not isinstance(packet, dict):
        raise ValueError("Пакет телеметрии должен быть словарём.")

    for key in REQUIRED_PACKET_KEYS:
        if key not in packet:
            raise ValueError(f"Отсутствует обязательное поле пакета: '{key}'")

    if packet["schema_version"] != SCHEMA_VERSION:
        raise ValueError(
            f"Неподдерживаемая версия схемы: {packet['schema_version']} (ожидается {SCHEMA_VERSION})"
        )
    if not isinstance(packet["camera_id"], str) or not packet["camera_id"]:
        raise ValueError("Поле 'camera_id' должно быть непустой строкой.")
    if not isinstance(packet["frame_id"], int) or packet["frame_id"] < 0:
        raise ValueError("Поле 'frame_id' должно быть неотрицательным int.")
    if not isinstance(packet["timestamp_ns"], int) or packet["timestamp_ns"] <= 0:
        raise ValueError("Поле 'timestamp_ns' должно быть положительным int.")
    if not isinstance(packet["tracks"], list):
        raise ValueError("Поле 'tracks' должно быть списком.")

    for tr in packet["tracks"]:
        if not isinstance(tr, dict):
            raise ValueError("Каждый элемент 'tracks' должен быть словарём.")
        for tkey in REQUIRED_TRACK_KEYS:
            if tkey not in tr:
                raise ValueError(f"Отсутствует обязательное поле трека: '{tkey}'")
        ray = tr["ray_cam"]
        if not isinstance(ray, (list, tuple)) or len(ray) != 3:
            raise ValueError("Поле 'ray_cam' должно содержать 3 компоненты [dx, dy, dz].")


def serialize_packet(packet: Dict[str, Any], fmt: str = "json") -> bytes:
    fmt_l = fmt.lower()
    if fmt_l == "json":
        return json.dumps(packet, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    if fmt_l == "msgpack":
        try:
            import msgpack
        except ImportError as exc:
            raise ImportError(
                "Библиотека 'msgpack' не установлена. Выполните: pip install msgpack"
            ) from exc
        return bytes(msgpack.packb(packet, use_bin_type=True))
    raise ValueError(f"Неподдерживаемый формат сериализации: '{fmt}'. Ожидается 'json' или 'msgpack'.")


def deserialize_packet(payload: bytes, fmt: str = "json") -> Dict[str, Any]:
    fmt_l = fmt.lower()
    if fmt_l == "json":
        return json.loads(payload.decode("utf-8"))
    if fmt_l == "msgpack":
        try:
            import msgpack
        except ImportError as exc:
            raise ImportError(
                "Библиотека 'msgpack' не установлена. Выполните: pip install msgpack"
            ) from exc
        return msgpack.unpackb(payload, raw=False)
    raise ValueError(f"Неподдерживаемый формат десериализации: '{fmt}'. Ожидается 'json' или 'msgpack'.")


def get_dds_envelope_type() -> Type[Any]:
    global _DDS_ENVELOPE_TYPE
    if _DDS_ENVELOPE_TYPE is not None:
        return _DDS_ENVELOPE_TYPE

    try:
        from cyclonedds.idl import IdlStruct
        from cyclonedds.idl.annotations import keylist
        from cyclonedds.idl.types import int64, sequence, uint8
    except ImportError as exc:
        raise ImportError(
            "Библиотека 'cyclonedds' не установлена. Выполните: pip install cyclonedds"
        ) from exc

    @dataclass
    @keylist(["camera_id"])
    class TelemetryEnvelope(IdlStruct, typename="uav.TelemetryEnvelope"):
        camera_id: str
        frame_id: int64
        timestamp_ns: int64
        encoding: str
        payload: sequence[uint8]

    _DDS_ENVELOPE_TYPE = TelemetryEnvelope
    return _DDS_ENVELOPE_TYPE


class TransportPublisher(ABC):
    def __init__(self, config: PublisherConfig) -> None:
        self.config = config
        self._last_publish_monotonic: float = 0.0
        self.packets_sent: int = 0
        self.dropped_packets: int = 0

    @abstractmethod
    def _send_raw(
        self,
        topic: str,
        payload: bytes,
        frame_id: int,
        timestamp_ns: int,
    ) -> bool:
        raise NotImplementedError

    @abstractmethod
    def close(self) -> None:
        raise NotImplementedError

    def publish_frame(
        self,
        frame_id: int,
        timestamp_ns: Optional[int],
        tracks: Sequence[Dict[str, Any]],
        force_heartbeat: bool = False,
    ) -> bool:
        now_mono = time.monotonic()
        has_tracks = len(tracks) > 0
        heartbeat_due = (
            force_heartbeat
            or self._last_publish_monotonic == 0.0
            or (now_mono - self._last_publish_monotonic) >= self.config.heartbeat_interval_s
        )
        if not has_tracks and not heartbeat_due:
            return False

        ts_ns = int(time.time_ns() if timestamp_ns is None else timestamp_ns)
        packet = build_telemetry_packet(
            camera_id=self.config.camera_id,
            frame_id=frame_id,
            timestamp_ns=ts_ns,
            tracks=tracks,
        )
        validate_telemetry_packet(packet)
        payload = serialize_packet(packet, self.config.serialization)

        sent = self._send_raw(
            topic=self.config.camera_id,
            payload=payload,
            frame_id=int(frame_id),
            timestamp_ns=ts_ns,
        )
        if sent:
            self._last_publish_monotonic = now_mono
            self.packets_sent += 1
        else:
            self.dropped_packets += 1
        return sent

    def __enter__(self) -> "TransportPublisher":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class ZmqPublisher(TransportPublisher):
    def __init__(
        self,
        config: PublisherConfig,
        context: Optional[Any] = None,
    ) -> None:
        super().__init__(config)
        try:
            import zmq
        except ImportError as exc:
            raise ImportError(
                "Библиотека 'pyzmq' не установлена. Выполните: pip install pyzmq"
            ) from exc

        self._zmq = zmq
        self._ctx = context or zmq.Context.instance()
        self._socket = self._ctx.socket(zmq.PUB)
        self._socket.setsockopt(zmq.LINGER, 0)
        self._socket.setsockopt(zmq.SNDHWM, max(1, int(config.snd_hwm)))
        self._socket.connect(config.endpoint)
        self._closed = False

    def pump_events(self) -> None:
        if not self._closed:
            self._socket.getsockopt(self._zmq.EVENTS)

    def _send_raw(
        self,
        topic: str,
        payload: bytes,
        frame_id: int,
        timestamp_ns: int,
    ) -> bool:
        if self._closed:
            raise RuntimeError("Попытка отправки в закрытый ZmqPublisher.")
        self.pump_events()
        try:
            self._socket.send_multipart(
                [topic.encode("utf-8"), payload],
                flags=self._zmq.NOBLOCK,
            )
            return True
        except self._zmq.Again:
            return False

    def close(self) -> None:
        if not self._closed:
            self._socket.close(linger=0)
            self._closed = True


class CycloneDDSPublisher(TransportPublisher):
    def __init__(self, config: PublisherConfig) -> None:
        super().__init__(config)
        try:
            from cyclonedds.core import Policy, Qos
            from cyclonedds.domain import DomainParticipant
            from cyclonedds.pub import DataWriter
            from cyclonedds.topic import Topic
        except ImportError as exc:
            raise ImportError(
                "Библиотека 'cyclonedds' не установлена. Выполните: pip install cyclonedds"
            ) from exc

        if config.dds_local_only and not os.environ.get("CYCLONEDDS_URI"):
            os.environ["CYCLONEDDS_URI"] = _LOCAL_DDS_XML

        self._envelope_cls = get_dds_envelope_type()
        self._qos = Qos(
            Policy.Reliability.BestEffort,
            Policy.History.KeepLast(max(1, int(config.dds_history_depth))),
        )
        self._participant = DomainParticipant(int(config.dds_domain_id))
        self._topic = Topic(
            self._participant,
            config.dds_topic,
            self._envelope_cls,
            qos=self._qos,
        )
        self._writer = DataWriter(self._participant, self._topic, qos=self._qos)
        self._closed = False

    def _send_raw(
        self,
        topic: str,
        payload: bytes,
        frame_id: int,
        timestamp_ns: int,
    ) -> bool:
        if self._closed:
            raise RuntimeError("Попытка отправки в закрытый CycloneDDSPublisher.")

        sample = self._envelope_cls(
            camera_id=str(topic),
            frame_id=int(frame_id),
            timestamp_ns=int(timestamp_ns),
            encoding=self.config.serialization,
            payload=list(payload),
        )
        self._writer.write(sample)
        return True

    def close(self) -> None:
        if not self._closed:
            # DDS-сущности (writer -> topic -> participant)
            self._writer = None
            self._topic = None
            self._participant = None
            self._closed = True


def create_publisher(
    config: PublisherConfig,
    zmq_context: Optional[Any] = None,
) -> TransportPublisher:
    transport = config.transport.strip().lower()
    if transport == "zmq":
        return ZmqPublisher(config, context=zmq_context)
    if transport == "cyclonedds":
        return CycloneDDSPublisher(config)
    raise ValueError(
        f"Неизвестный транспорт '{config.transport}'. Поддерживаются: 'zmq', 'cyclonedds'."
    )