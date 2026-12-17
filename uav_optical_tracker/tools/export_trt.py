from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def letterbox_preprocess(image_bgr: np.ndarray, imgsz: int) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    scale = min(imgsz / h, imgsz / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(image_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    top = (imgsz - nh) // 2
    left = (imgsz - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized

    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    chw = np.transpose(rgb, (2, 0, 1))
    return np.ascontiguousarray(chw[None, ...])


def collect_images(calib_dir: Path, max_images: int = 1000) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    paths = sorted(p for p in calib_dir.rglob("*") if p.suffix.lower() in exts)
    return paths[:max_images]


def export_static_onnx(pt_path: Path, onnx_path: Path, imgsz: int, opset: int = 17) -> Path:
    from ultralytics import YOLO

    model = YOLO(str(pt_path))
    exported = model.export(
        format="onnx",
        imgsz=imgsz,
        batch=1,
        dynamic=False,
        simplify=True,
        opset=opset,
    )
    exported_path = Path(exported)
    if exported_path.resolve() != onnx_path.resolve():
        onnx_path.parent.mkdir(parents=True, exist_ok=True)
        onnx_path.write_bytes(exported_path.read_bytes())
    print(f"[ONNX] Сохранён статический граф (batch=1): {onnx_path}")
    return onnx_path


def _make_trt_calibrator(
    calib_images: List[Path],
    imgsz: int,
    cache_file: Path,
    calibrator_type: str = "entropy",
):
    import tensorrt as trt
    import torch

    base_cls = (
        trt.IInt8EntropyCalibrator2
        if calibrator_type.lower() == "entropy"
        else trt.IInt8MinMaxCalibrator
    )

    class ImagePTQCalibrator(base_cls):
        def __init__(self) -> None:
            super().__init__()
            self.images = calib_images
            self.imgsz = imgsz
            self.cache_file = cache_file
            self.idx = 0
            self.device_buf = torch.empty((1, 3, imgsz, imgsz), dtype=torch.float32, device="cuda")

        def get_batch_size(self) -> int:
            return 1

        def get_batch(self, names):
            if self.idx >= len(self.images):
                return None
            img = cv2.imread(str(self.images[self.idx]))
            self.idx += 1
            if img is None:
                return self.get_batch(names)
            inp = letterbox_preprocess(img, self.imgsz)
            self.device_buf.copy_(torch.from_numpy(inp).to("cuda", non_blocking=False))
            return [int(self.device_buf.data_ptr())]

        def read_calibration_cache(self):
            if self.cache_file.exists():
                return self.cache_file.read_bytes()
            return None

        def write_calibration_cache(self, cache):
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            self.cache_file.write_bytes(cache)

    return ImagePTQCalibrator()


def build_trt_engine(
    onnx_path: Path,
    engine_path: Path,
    precision: str,
    imgsz: int,
    calib_images: Optional[List[Path]] = None,
    calibrator_type: str = "entropy",
    workspace_mb: int = 2048,
) -> Path:
    
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)

    if not parser.parse(onnx_path.read_bytes()):
        errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("Ошибка парсинга ONNX в TensorRT:\n" + "\n".join(errors))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mb * (1 << 20))

    prec = precision.lower()
    if prec == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    elif prec in ("int8", "int8_mixed"):
        if not calib_images:
            raise ValueError(f"Для режима '{prec}' необходим калибровочный датасет (--calib-dir).")
        config.set_flag(trt.BuilderFlag.INT8)
        config.set_flag(trt.BuilderFlag.FP16)
        cache_file = engine_path.with_suffix(".calib.cache")
        config.int8_calibrator = _make_trt_calibrator(
            calib_images=calib_images,
            imgsz=imgsz,
            cache_file=cache_file,
            calibrator_type=calibrator_type,
        )

        if prec == "int8_mixed":
            config.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
            num_layers = network.num_layers
            head_start = max(0, num_layers - 20)
            for idx in range(num_layers):
                layer = network.get_layer(idx)
                name_l = (layer.name or "").lower()
                is_input_or_head = (
                    idx < 3
                    or idx >= head_start
                    or any(k in name_l for k in ("detect", "cv2", "cv3", "dfl", "concat", "softmax"))
                )
                if is_input_or_head and layer.type not in (trt.LayerType.SHAPE, trt.LayerType.CONSTANT):
                    layer.precision = trt.DataType.HALF
                    for out_i in range(layer.num_outputs):
                        if layer.get_output(out_i).dtype == trt.DataType.FLOAT:
                            layer.set_output_type(out_i, trt.DataType.HALF)
    elif prec != "fp32":
        raise ValueError(f"Неподдерживаемый режим точности: {precision}")

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"Не удалось скомпилировать TensorRT-движок для режима {precision}.")

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.write_bytes(bytes(serialized))
    print(f"[TRT:{prec.upper()}] Движок сохранён: {engine_path}")
    return engine_path


def benchmark_trt_engine(engine_path: Path, imgsz: int, warmup: int = 20, runs: int = 100) -> Dict[str, float]:
    import tensorrt as trt
    import torch

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    logger = trt.Logger(trt.Logger.ERROR)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
    context = engine.create_execution_context()

    tensors: Dict[str, torch.Tensor] = {}
    for idx in range(engine.num_io_tensors):
        name = engine.get_tensor_name(idx)
        shape = tuple(engine.get_tensor_shape(name))
        dtype_trt = engine.get_tensor_dtype(name)
        dtype_torch = torch.float16 if dtype_trt == trt.DataType.HALF else torch.float32
        tensors[name] = torch.zeros(shape, dtype=dtype_torch, device="cuda")
        context.set_tensor_address(name, int(tensors[name].data_ptr()))

    stream = torch.cuda.current_stream()
    for _ in range(warmup):
        context.execute_async_v3(stream_handle=int(stream.cuda_stream))
    torch.cuda.synchronize()

    latencies_ms: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        context.execute_async_v3(stream_handle=int(stream.cuda_stream))
        torch.cuda.synchronize()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    p50 = float(np.percentile(latencies_ms, 50))
    p95 = float(np.percentile(latencies_ms, 95))
    fps = 1000.0 / p50 if p50 > 0 else 0.0
    vram_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024))

    return {
        "latency_p50_ms": round(p50, 3),
        "latency_p95_ms": round(p95, 3),
        "fps": round(fps, 1),
        "vram_mb": round(vram_mb, 1),
    }


def check_numerical_convergence(
    pt_path: Path,
    onnx_path: Path,
    trt_engine_path: Optional[Path],
    sample_image: Path,
    imgsz: int,
) -> Dict[str, float]:
    import onnxruntime as ort
    from ultralytics import YOLO

    img = cv2.imread(str(sample_image))
    if img is None:
        raise FileNotFoundError(f"Не удалось прочитать контрольный кадр: {sample_image}")

    inp = letterbox_preprocess(img, imgsz)
    pt_model = YOLO(str(pt_path))
    pt_res = pt_model.predict(source=img, imgsz=imgsz, conf=0.25, verbose=False)[0]
    pt_boxes = pt_res.boxes.xyxy.cpu().numpy() if pt_res.boxes is not None else np.zeros((0, 4))

    # Проверка ONNX Runtime на сыром выходе сети
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    in_name = sess.get_inputs()[0].name
    onnx_out = sess.run(None, {in_name: inp})[0]

    report: Dict[str, float] = {
        "pt_detections": float(len(pt_boxes)),
        "onnx_output_abs_max": round(float(np.max(np.abs(onnx_out))), 4),
    }

    if trt_engine_path and trt_engine_path.exists():
        trt_model = YOLO(str(trt_engine_path), task="detect")
        trt_res = trt_model.predict(source=img, imgsz=imgsz, conf=0.25, verbose=False)[0]
        trt_boxes = trt_res.boxes.xyxy.cpu().numpy() if trt_res.boxes is not None else np.zeros((0, 4))
        report["trt_detections"] = float(len(trt_boxes))
        if len(pt_boxes) > 0 and len(trt_boxes) > 0:
            n = min(len(pt_boxes), len(trt_boxes))
            report["pt_vs_trt_bbox_max_diff_px"] = round(float(np.max(np.abs(pt_boxes[:n] - trt_boxes[:n]))), 3)

    return report


def format_markdown_table(rows: List[Dict[str, object]]) -> str:
    header = "| Режим | p50 (мс) | p95 (мс) | FPS | VRAM (МБ) | mAP@0.5 | Small Recall |"
    sep = "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
    lines = [header, sep]
    for r in rows:
        lines.append(
            f"| {r['mode']} | {r.get('latency_p50_ms', '-')} | {r.get('latency_p95_ms', '-')} | "
            f"{r.get('fps', '-')} | {r.get('vram_mb', '-')} | {r.get('mAP50', '-')} | {r.get('small_recall', '-')} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Экспорт ONNX/TensorRT и бенчмарк FP32/FP16/INT8 (ТЗ 0.2)")
    parser.add_argument("--weights", type=Path, required=True, help="Путь к обученным весам .pt")
    parser.add_argument("--imgsz", type=int, choices=[640, 1280], default=640)
    parser.add_argument("--out-dir", type=Path, default=Path("weights/trt_bench"))
    parser.add_argument("--calib-dir", type=Path, default=None, help="Папка с 500-2000 фото для INT8 PTQ")
    parser.add_argument("--calibrator", choices=["entropy", "minmax"], default="entropy")
    parser.add_argument("--modes", nargs="+", default=["fp32", "fp16", "int8", "int8_mixed"])
    parser.add_argument("--data", type=Path, default=None, help="dataset YAML для валидации mAP@0.5")
    parser.add_argument("--val-images", type=Path, default=None, help="Папка val-фото для Small Recall")
    parser.add_argument("--val-labels", type=Path, default=None, help="Папка val-разметки для Small Recall")
    parser.add_argument("--sample-image", type=Path, default=None, help="Контрольный кадр для проверки сходимости")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = args.out_dir / f"{args.weights.stem}_{args.imgsz}.onnx"
    export_static_onnx(args.weights, onnx_path, args.imgsz)

    calib_images = collect_images(args.calib_dir) if args.calib_dir else []
    rows: List[Dict[str, object]] = []
    first_engine: Optional[Path] = None

    for mode in args.modes:
        if mode in ("int8", "int8_mixed") and not calib_images:
            print(f"[SKIP] Режим {mode} пропущен: не указан --calib-dir.")
            continue

        eng_path = args.out_dir / f"{args.weights.stem}_{args.imgsz}_{mode}.engine"
        build_trt_engine(
            onnx_path=onnx_path,
            engine_path=eng_path,
            precision=mode,
            imgsz=args.imgsz,
            calib_images=calib_images,
            calibrator_type=args.calibrator,
        )
        if first_engine is None:
            first_engine = eng_path

        metrics: Dict[str, object] = {"mode": mode.upper()}
        metrics.update(benchmark_trt_engine(eng_path, args.imgsz))

        if args.data:
            from ultralytics import YOLO

            trt_yolo = YOLO(str(eng_path), task="detect")
            val_res = trt_yolo.val(data=str(args.data), imgsz=args.imgsz, verbose=False)
            metrics["mAP50"] = round(float(val_res.box.map50), 4)

            if args.val_images and args.val_labels:
                from tools.train_uav import evaluate_small_objects

                small_res = evaluate_small_objects(trt_yolo, args.val_images, args.val_labels, imgsz=args.imgsz)
                metrics["small_recall"] = small_res["small_objects_recall"]

        rows.append(metrics)

    table_md = format_markdown_table(rows)
    print("\n=== Сравнительная таблица бенчмарка (ТЗ 0.2) ===")
    print(table_md)

    report = {"benchmark": rows}
    if args.sample_image:
        report["convergence"] = check_numerical_convergence(
            args.weights, onnx_path, first_engine, args.sample_image, args.imgsz
        )
        print("\n=== Численная сходимость ===")
        print(json.dumps(report["convergence"], indent=2, ensure_ascii=False))

    (args.out_dir / "benchmark_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (args.out_dir / "benchmark_table.md").write_text(table_md, encoding="utf-8")


if __name__ == "__main__":
    main()