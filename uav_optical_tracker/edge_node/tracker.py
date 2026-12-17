from __future__ import annotations

import configparser
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class TrackerConfig:
    conf_low: float = 0.15
    conf_high: float = 0.45
    n_min_frames: int = 3
    track_buffer_frames: int = 30
    match_iou_thresh: float = 0.25
    fallback_center_dist_px: float = 80.0

    @classmethod
    def from_ini(cls, ini_path: Union[str, Path]) -> "TrackerConfig":
        parser = configparser.ConfigParser()
        if not parser.read(ini_path, encoding="utf-8"):
            raise FileNotFoundError(f"Конфигурационный файл не найден: {ini_path}")

        det = parser["detector"] if parser.has_section("detector") else {}
        trk = parser["tracker"] if parser.has_section("tracker") else {}

        return cls(
            conf_low=float(det.get("conf_low", cls.conf_low)),
            conf_high=float(det.get("conf_high", cls.conf_high)),
            n_min_frames=int(trk.get("n_min_frames", cls.n_min_frames)),
            track_buffer_frames=int(trk.get("track_buffer_frames", cls.track_buffer_frames)),
            match_iou_thresh=float(trk.get("match_iou_thresh", cls.match_iou_thresh)),
            fallback_center_dist_px=float(
                trk.get("fallback_center_dist_px", cls.fallback_center_dist_px)
            ),
        )


@dataclass(frozen=True)
class Track2D:
    track_id: int
    class_id: int
    bbox: Tuple[float, float, float, float]
    confidence: float
    track_state: str  # "confirmed"


class _InternalTrack:
    def __init__(self, track_id: int, det: np.ndarray) -> None:
        self.track_id = track_id
        self.bbox = det[:4].astype(np.float64).copy()
        self.confidence = float(det[4])
        self.class_id = int(det[5])
        self.vel_xy = np.zeros(2, dtype=np.float64)
        self.hits: int = 1
        self.consecutive_hits: int = 1
        self.time_since_update: int = 0
        self.is_confirmed: bool = False

    def predict(self) -> np.ndarray:
        self.bbox[0] += self.vel_xy[0]
        self.bbox[2] += self.vel_xy[0]
        self.bbox[1] += self.vel_xy[1]
        self.bbox[3] += self.vel_xy[1]
        self.time_since_update += 1
        return self.bbox

    def update(self, det: np.ndarray, n_min_frames: int) -> None:
        new_bbox = det[:4].astype(np.float64)
        old_center = np.array([0.5 * (self.bbox[0] + self.bbox[2]), 0.5 * (self.bbox[1] + self.bbox[3])])
        new_center = np.array([0.5 * (new_bbox[0] + new_bbox[2]), 0.5 * (new_bbox[1] + new_bbox[3])])

        step_disp = new_center - old_center
        self.vel_xy = 0.6 * self.vel_xy + 0.4 * step_disp
        self.bbox = new_bbox.copy()
        self.confidence = float(det[4])
        self.class_id = int(det[5])
        self.hits += 1
        self.consecutive_hits = (self.consecutive_hits + 1) if self.time_since_update <= 1 else 1
        self.time_since_update = 0
        if not self.is_confirmed and self.consecutive_hits >= n_min_frames:
            self.is_confirmed = True


def _iou_and_center_dist(
    boxes_a: np.ndarray, boxes_b: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    na, nb = len(boxes_a), len(boxes_b)
    if na == 0 or nb == 0:
        return np.zeros((na, nb), dtype=np.float64), np.zeros((na, nb), dtype=np.float64)

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    iou = np.where(union > 1e-9, inter / union, 0.0)

    ca = np.column_stack([0.5 * (boxes_a[:, 0] + boxes_a[:, 2]), 0.5 * (boxes_a[:, 1] + boxes_a[:, 3])])
    cb = np.column_stack([0.5 * (boxes_b[:, 0] + boxes_b[:, 2]), 0.5 * (boxes_b[:, 1] + boxes_b[:, 3])])
    dist = np.linalg.norm(ca[:, None, :] - cb[None, :, :], axis=2)
    return iou, dist


class SmallTargetByteTracker:
    def __init__(self, config: Optional[TrackerConfig] = None) -> None:
        self.config = config or TrackerConfig()
        self._tracks: List[_InternalTrack] = []
        self._next_id: int = 1

    def _associate(
        self,
        tracks: List[_InternalTrack],
        dets: np.ndarray,
        iou_thresh: float,
        max_center_dist: float,
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        if not tracks or len(dets) == 0:
            return [], list(range(len(tracks))), list(range(len(dets)))

        t_boxes = np.array([t.bbox for t in tracks], dtype=np.float64)
        d_boxes = dets[:, :4].astype(np.float64)
        iou_mat, dist_mat = _iou_and_center_dist(t_boxes, d_boxes)

        BIG_COST = 1e6
        cost = np.full((len(tracks), len(dets)), BIG_COST, dtype=np.float64)

        iou_ok = iou_mat >= iou_thresh
        cost[iou_ok] = 1.0 - iou_mat[iou_ok]

        if max_center_dist > 0.0:
            fallback_ok = (~iou_ok) & (dist_mat <= max_center_dist)
            cost[fallback_ok] = 1.0 + (dist_mat[fallback_ok] / max_center_dist)

        row_ind, col_ind = linear_sum_assignment(cost)
        matched: List[Tuple[int, int]] = []
        matched_t = set()
        matched_d = set()

        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < BIG_COST * 0.5:
                matched.append((int(r), int(c)))
                matched_t.add(int(r))
                matched_d.add(int(c))

        unmatched_t = [i for i in range(len(tracks)) if i not in matched_t]
        unmatched_d = [j for j in range(len(dets)) if j not in matched_d]
        return matched, unmatched_t, unmatched_d

    def update(self, detections: np.ndarray, timestamp_ns: Optional[int] = None) -> List[Track2D]:
        _ = timestamp_ns 

        for tr in self._tracks:
            tr.predict()

        dets = np.asarray(detections, dtype=np.float32)
        if dets.ndim != 2 or dets.shape[0] == 0:
            self._prune_stale_tracks()
            return []

        high_mask = dets[:, 4] >= self.config.conf_high
        low_mask = (dets[:, 4] >= self.config.conf_low) & (~high_mask)
        dets_high = dets[high_mask]
        dets_low = dets[low_mask]

        matched_1, unmatched_t_idx, unmatched_d_high_idx = self._associate(
            self._tracks,
            dets_high,
            iou_thresh=self.config.match_iou_thresh,
            max_center_dist=self.config.fallback_center_dist_px,
        )
        updated_tracks: List[_InternalTrack] = []
        for t_i, d_i in matched_1:
            self._tracks[t_i].update(dets_high[d_i], self.config.n_min_frames)
            updated_tracks.append(self._tracks[t_i])

        candidates_2_idx = [
            i for i in unmatched_t_idx if self._tracks[i].time_since_update <= 3
        ]
        candidates_2 = [self._tracks[i] for i in candidates_2_idx]
        matched_2, _, _ = self._associate(
            candidates_2,
            dets_low,
            iou_thresh=max(0.15, self.config.match_iou_thresh * 0.6),
            max_center_dist=self.config.fallback_center_dist_px * 0.75,
        )
        for local_t_i, d_i in matched_2:
            tr = candidates_2[local_t_i]
            tr.update(dets_low[d_i], self.config.n_min_frames)
            updated_tracks.append(tr)

        for d_i in unmatched_d_high_idx:
            new_tr = _InternalTrack(self._next_id, dets_high[d_i])
            self._next_id += 1
            if self.config.n_min_frames <= 1:
                new_tr.is_confirmed = True
                updated_tracks.append(new_tr)
            self._tracks.append(new_tr)

        self._prune_stale_tracks()

        confirmed_out: List[Track2D] = []
        for tr in updated_tracks:
            if tr.is_confirmed:
                confirmed_out.append(
                    Track2D(
                        track_id=tr.track_id,
                        class_id=tr.class_id,
                        bbox=(
                            float(tr.bbox[0]),
                            float(tr.bbox[1]),
                            float(tr.bbox[2]),
                            float(tr.bbox[3]),
                        ),
                        confidence=tr.confidence,
                        track_state="confirmed",
                    )
                )
        return confirmed_out

    def _prune_stale_tracks(self) -> None:
        kept: List[_InternalTrack] = []
        for tr in self._tracks:
            if not tr.is_confirmed and tr.time_since_update > 1:
                continue
            if tr.time_since_update <= self.config.track_buffer_frames:
                kept.append(tr)
        self._tracks = kept