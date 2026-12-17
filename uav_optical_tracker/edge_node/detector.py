from __future__ import annotations

import configparser
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from edge_node.capture import FramePacket

EMPTY_DETECTIONS = np.zeros((0, 6), dtype=np.float32)


@dataclass(frozen=True)
class DetectorConfig:
    backend: str = "pytorch"  # "pytorch" | "onnx" | "tensorrt"
    model_path: str = "weights/uav_yolov8n.pt"
    imgsz: int = 640
    conf_low: float = 0.15
    conf_high: float = 0.45
    iou_thresh: float = 0.45
    device: str = "0"
    allowed_classes: Optional[Tuple[int, ...]] = None

    @classmethod
    def from_ini(cls, ini_path: Union[str, Path]) -> "DetectorConfig":
        parser = configparser.ConfigParser()
        if not parser.read(ini_path, encoding="utf-8"):
            raise FileNotFoundError(f"Конфигурационный файл не найден: {ini_path}")
        if not parser.has_section("detector"):
            return cls()

        sec = parser["detector"]
        raw_cls = sec.get("allowed_classes", fallback="").strip()
        allowed = (
            tuple(int(c.strip()) for c in raw_cls.split(",") if c.strip())
            if raw_cls
            else None
        )
        return cls(
            backend=sec.get("backend", fallback="pytorch").strip().lower(),
            model_path=sec.get("model_path", fallback="weights/uav_yolov8n.pt").strip(),
            imgsz=sec.getint("imgsz", fallback=640),
            conf_low=sec.getfloat("conf_low", fallback=0.15),
            conf_high=sec.getfloat("conf_high", fallback=0.45),
            iou_thresh=sec.getfloat("iou_thresh", fallback=0.45),
            device=sec.get("device", fallback="0").strip(),
            allowed_classes=allowed,
        )


def _letterbox(image_bgr: np.ndarray, imgsz: int) -> Tuple[np.ndarray, float, int, int]:
    h, w = image_bgr.shape[:2]
    scale = min(imgsz / float(h), imgsz / float(w))
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    pad_y = (imgsz - nh) // 2
    pad_x = (imgsz - nw) // 2
    canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    chw = np.transpose(rgb, (2, 0, 1))
    return np.ascontiguousarray(chw[None, ...]), scale, pad_x, pad_y


def _postprocess_yolo_raw(
    raw_output: np.ndarray,
    orig_hw: Tuple[int, int],
    scale: float,
    pad_x: int,
    pad_y: int,
    conf_thresh: float,
    iou_thresh: float,
    allowed_classes: Optional[Tuple[int, ...]] = None,
) -> np.ndarray:
    out = np.asarray(raw_output, dtype=np.float32)
    if out.ndim == 3:
        out = out[0]
    if out.size == 0:
        return EMPTY_DETECTIONS.copy()

    orig_h, orig_w = orig_hw

    if out.ndim == 2 and out.shape[1] == 6 and out.shape[0] != 6:
        mask = out[:, 4] >= conf_thresh
        dets = out[mask]
        if len(dets) == 0:
            return EMPTY_DETECTIONS.copy()
        boxes = dets[:, :4].copy()
        boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - pad_x) / scale, 0.0, float(orig_w))
        boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - pad_y) / scale, 0.0, float(orig_h))
        res = np.column_stack([boxes, dets[:, 4], dets[:, 5]]).astype(np.float32)
        if allowed_classes is not None:
            res = res[np.isin(res[:, 5].astype(np.int64), allowed_classes)]
        return res

    if out.shape[0] < out.shape[1]:
        out = out.T

    if out.shape[1] < 5:
        return EMPTY_DETECTIONS.copy()

    cx, cy, bw, bh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
    cls_scores = out[:, 4:]
    cls_ids = np.argmax(cls_scores, axis=1)
    confs = cls_scores[np.arange(len(cls_ids)), cls_ids]

    keep = confs >= conf_thresh
    if allowed_classes is not None:
        keep &= np.isin(cls_ids, allowed_classes)
    if not np.any(keep):
        return EMPTY_DETECTIONS.copy()

    cx, cy, bw, bh = cx[keep], cy[keep], bw[keep], bh[keep]
    confs = confs[keep]
    cls_ids = cls_ids[keep]

    x1 = np.clip((cx - 0.5 * bw - pad_x) / scale, 0.0, float(orig_w))
    y1 = np.clip((cy - 0.5 * bh - pad_y) / scale, 0.0, float(orig_h))
    x2 = np.clip((cx + 0.5 * bw - pad_x) / scale, 0.0, float(orig_w))
    y2 = np.clip((cy + 0.5 * bh - pad_y) / scale, 0.0, float(orig_h))

    max_wh = float(max(orig_w, orig_h)) + 16.0
    offsets = cls_ids.astype(np.float32) * max_wh
    nms_boxes = np.column_stack([x1 + offsets, y1 + offsets, np.maximum(0.0, x2 - x1), np.maximum(0.0, y2 - y1)])
    indices = cv2.dnn.NMSBoxes(
        bboxes=nms_boxes.tolist(),
        scores=confs.tolist(),
        score_threshold=float(conf_thresh),
        nms_threshold=float(iou_thresh),
    )
    if len(indices) == 0:
        return EMPTY_DETECTIONS.copy()

    idx = np.asarray(indices, dtype=np.int64).reshape(-1)
    result = np.column_stack([x1[idx], y1[idx], x2[idx], y2[idx], confs[idx], cls_ids[idx]]).astype(np.float32)
    return result


class DetectorBackend(ABC):
    def __init__(self, config: DetectorConfig) -> None:
        self.config = config

    @abstractmethod
    def detect(self, frame: Union[FramePacket, np.ndarray]) -> np.ndarray:
        raise NotImplementedError

    def close(self) -> None:
        pass

    @staticmethod
    def _extract_image(frame: Union[FramePacket, np.ndarray]) -> np.ndarray:
        return frame.image if isinstance(frame, FramePacket) else frame


class PyTorchDetector(DetectorBackend):
    def __init__(self, config: DetectorConfig) -> None:
        super().__init__(config)
        try:
            import torch
            from ultralytics import YOLO
        except ImportError as exc:
            raise ImportError(
                "Для backend='pytorch' установите ultralytics и torch: pip install ultralytics"
            ) from exc

        self._device = config.device
        if self._device.lower() != "cpu" and not torch.cuda.is_available():
            print("[DETECTOR] CUDA недоступна в PyTorch — переключение инференса на CPU.")
            self._device = "cpu"

        self._model = YOLO(config.model_path)

    def detect(self, frame: Union[FramePacket, np.ndarray]) -> np.ndarray:
        img = self._extract_image(frame)
        if img is None or img.size == 0:
            return EMPTY_DETECTIONS.copy()

        results = self._model.predict(
            source=img,
            imgsz=self.config.imgsz,
            conf=self.config.conf_low,
            iou=self.config.iou_thresh,
            device=self._device,
            classes=list(self.config.allowed_classes) if self.config.allowed_classes else None,
            verbose=False,
        )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return EMPTY_DETECTIONS.copy()

        boxes = results[0].boxes
        xyxy = boxes.xyxy.cpu().numpy().astype(np.float32)
        conf = boxes.conf.cpu().numpy().astype(np.float32).reshape(-1, 1)
        cls = boxes.cls.cpu().numpy().astype(np.float32).reshape(-1, 1)
        return np.hstack([xyxy, conf, cls]).astype(np.float32)


class OnnxRuntimeDetector(DetectorBackend):
    def __init__(self, config: DetectorConfig) -> None:
        super().__init__(config)
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "Для backend='onnx' установите onnxruntime: pip install onnxruntime (или onnxruntime-gpu)"
            ) from exc

        avail = ort.get_available_providers()
        providers: List[str] = []
        if config.device.lower() != "cpu" and "CUDAExecutionProvider" in avail:
            providers.append("CUDAExecutionProvider")
        providers.append("CPUExecutionProvider")

        self._session = ort.InferenceSession(config.model_path, providers=providers)
        self._input_name = self._session.get_inputs()[0].name

    def detect(self, frame: Union[FramePacket, np.ndarray]) -> np.ndarray:
        img = self._extract_image(frame)
        if img is None or img.size == 0:
            return EMPTY_DETECTIONS.copy()

        inp, scale, pad_x, pad_y = _letterbox(img, self.config.imgsz)
        raw_out = self._session.run(None, {self._input_name: inp})[0]
        return _postprocess_yolo_raw(
            raw_output=raw_out,
            orig_hw=(img.shape[0], img.shape[1]),
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            conf_thresh=self.config.conf_low,
            iou_thresh=self.config.iou_thresh,
            allowed_classes=self.config.allowed_classes,
        )


class TensorRTDetector(DetectorBackend):

    def __init__(self, config: DetectorConfig) -> None:
        super().__init__(config)
        try:
            import tensorrt as trt
            import torch
        except ImportError as exc:
            raise ImportError(
                "Для backend='tensorrt' требуются установленные tensorrt и torch с поддержкой CUDA."
            ) from exc

        if not torch.cuda.is_available():
            raise RuntimeError("TensorRTDetector требует доступную NVIDIA CUDA GPU.")

        self._torch = torch
        engine_bytes = Path(config.model_path).read_bytes()
        logger = trt.Logger(trt.Logger.ERROR)
        self._runtime = trt.Runtime(logger)
        self._engine = self._runtime.deserialize_cuda_engine(engine_bytes)
        if self._engine is None:
            raise RuntimeError(f"Не удалось десериализовать TensorRT-движок: {config.model_path}")
        self._context = self._engine.create_execution_context()

        self._tensors: Dict[str, "torch.Tensor"] = {}
        self._input_name: str = ""
        self._output_name: str = ""

        for idx in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(idx)
            mode = self._engine.get_tensor_mode(name)
            shape = tuple(self._engine.get_tensor_shape(name))
            dtype_trt = self._engine.get_tensor_dtype(name)
            dtype_torch = torch.float16 if dtype_trt == trt.DataType.HALF else torch.float32
            buf = torch.zeros(shape, dtype=dtype_torch, device="cuda")
            self._tensors[name] = buf
            self._context.set_tensor_address(name, int(buf.data_ptr()))
            if mode == trt.TensorIOMode.INPUT:
                self._input_name = name
            else:
                self._output_name = name

    def detect(self, frame: Union[FramePacket, np.ndarray]) -> np.ndarray:
        img = self._extract_image(frame)
        if img is None or img.size == 0:
            return EMPTY_DETECTIONS.copy()

        inp, scale, pad_x, pad_y = _letterbox(img, self.config.imgsz)
        in_tensor = self._tensors[self._input_name]
        src = self._torch.from_numpy(inp).to(device="cuda", dtype=in_tensor.dtype)
        in_tensor.copy_(src)

        stream = self._torch.cuda.current_stream()
        self._context.execute_async_v3(stream_handle=int(stream.cuda_stream))
        self._torch.cuda.synchronize()

        raw_out = self._tensors[self._output_name].float().cpu().numpy()
        return _postprocess_yolo_raw(
            raw_output=raw_out,
            orig_hw=(img.shape[0], img.shape[1]),
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            conf_thresh=self.config.conf_low,
            iou_thresh=self.config.iou_thresh,
            allowed_classes=self.config.allowed_classes,
        )


def create_detector(config: DetectorConfig) -> DetectorBackend:
    b = config.backend.strip().lower()
    if b == "pytorch":
        return PyTorchDetector(config)
    if b == "onnx":
        return OnnxRuntimeDetector(config)
    if b == "tensorrt":
        return TensorRTDetector(config)
    raise ValueError(f"Неизвестный backend детектора '{config.backend}'. Допустимы: pytorch, onnx, tensorrt.")