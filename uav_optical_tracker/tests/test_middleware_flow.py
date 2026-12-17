import csv
import json
import time
from pathlib import Path
from typing import Sequence

import pytest

from central_node.logger import TelemetryLogger
from central_node.subscriber import CentralConfig, CentralSubscriber
from edge_node.kalman_lead import KalmanLeadFilter
from edge_node.publisher import (
    PublisherConfig,
    ZmqPublisher,
    build_track_payload,
    validate_telemetry_packet,
)


def _pump_zmq_handshake(
    sub: CentralSubscriber,
    pubs: Sequence[ZmqPublisher],
    duration_s: float = 0.20,
) -> None:
    deadline = time.monotonic() + duration_s
    while time.monotonic() < deadline:
        sub.poll_once(timeout_ms=10)
        for pub in pubs:
            pub.pump_events()


def _make_sample_track(track_id: int, az: float, el: float, size_px: float) -> dict:
    kf = KalmanLeadFilter(fx=1600.0, ref_size_m=0.45)
    kf.step(1_000_000_000, (az, el, size_px))
    state = kf.step(1_040_000_000, (az + 0.002, el - 0.001, size_px + 0.2))
    assert state is not None
    return build_track_payload(
        track_id=track_id,
        class_id=0,
        confidence=0.88,
        bbox_wh_px=(size_px, size_px * 0.8),
        ray_cam=(0.141, -0.031, 0.9895),
        state=state,
    )


@pytest.mark.parametrize("serialization", ["json", "msgpack"])
def test_multi_camera_flow_latency_and_logging(tmp_path: Path, serialization: str):
    central_cfg = CentralConfig(
        bind_endpoint="tcp://127.0.0.1:0",
        serialization=serialization,
        camera_timeout_sec=1.5,
        log_dir=str(tmp_path),
        enable_csv=True,
        enable_jsonl=True,
        flush_every_n=1,
    )

    with CentralSubscriber(central_cfg) as sub, TelemetryLogger(
        log_dir=tmp_path,
        session_name=f"test_{serialization}",
        enable_csv=True,
        enable_jsonl=True,
        flush_every_n=1,
    ) as logger:
        endpoint = sub.bound_endpoint
        cams = ["cam_01", "cam_02", "cam_03"]
        pubs = [
            ZmqPublisher(
                PublisherConfig(
                    camera_id=cid,
                    endpoint=endpoint,
                    serialization=serialization,
                    heartbeat_interval_s=0.1,
                )
            )
            for cid in cams
        ]

        try:
            _pump_zmq_handshake(sub, pubs, duration_s=0.20)
            pubs[0].publish_frame(10, None, [_make_sample_track(1, 0.12, -0.02, 24.0)])
            pubs[1].publish_frame(20, None, [_make_sample_track(2, -0.08, 0.05, 18.0)])
            pubs[2].publish_frame(30, None, [], force_heartbeat=True)

            received = []
            deadline = time.monotonic() + 2.0
            while len(received) < 3 and time.monotonic() < deadline:
                msg = sub.poll_once(timeout_ms=50)
                if msg is not None:
                    validate_telemetry_packet(msg.packet)
                    logger.log_packet(msg.packet, msg.recv_timestamp_ns, msg.latency_ms)
                    received.append(msg)

            assert len(received) == 3
            assert set(sub.get_online_cameras()) == set(cams)
            assert sub.invalid_packets == 0
            for msg in received:
                assert -1.0 <= msg.latency_ms <= 10.0
                for tr in msg.packet["tracks"]:
                    assert len(tr["ray_cam"]) == 3
        finally:
            for p in pubs:
                p.close()

    csv_path = tmp_path / f"test_{serialization}.csv"
    jsonl_path = tmp_path / f"test_{serialization}.jsonl"
    assert csv_path.exists() and jsonl_path.exists()

    with csv_path.open("r", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    jsonl_rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]

    assert len(csv_rows) == 3
    assert len(jsonl_rows) == 3
    assert {r["camera_id"] for r in csv_rows} == set(cams)
    assert any(r["is_heartbeat"] == "True" and r["camera_id"] == "cam_03" for r in csv_rows)


def test_heartbeat_timeout_offline_and_sender_restart():
    central_cfg = CentralConfig(
        bind_endpoint="tcp://127.0.0.1:0",
        serialization="json",
        camera_timeout_sec=0.35,
    )

    with CentralSubscriber(central_cfg) as sub:
        endpoint = sub.bound_endpoint
        pub_cfg = PublisherConfig(
            camera_id="cam_restart",
            endpoint=endpoint,
            serialization="json",
            heartbeat_interval_s=0.1,
        )

        pub1 = ZmqPublisher(pub_cfg)
        _pump_zmq_handshake(sub, [pub1], duration_s=0.20)
        pub1.publish_frame(1, None, [], force_heartbeat=True)

        msg = sub.poll_once(timeout_ms=300)
        assert msg is not None
        assert sub.cameras["cam_restart"].status == "online"

        pub1.close()
        time.sleep(0.45)
        newly_offline = sub.check_timeouts()
        assert "cam_restart" in newly_offline
        assert sub.cameras["cam_restart"].status == "offline"
        assert "cam_restart" in sub.get_offline_cameras()

        pub2 = ZmqPublisher(pub_cfg)
        try:
            _pump_zmq_handshake(sub, [pub2], duration_s=0.20)
            pub2.publish_frame(2, None, [_make_sample_track(7, 0.05, 0.01, 22.0)])
            msg2 = sub.poll_once(timeout_ms=300)
            assert msg2 is not None
            assert sub.cameras["cam_restart"].status == "online"
            assert 7 in sub.cameras["cam_restart"].active_tracks
        finally:
            pub2.close()