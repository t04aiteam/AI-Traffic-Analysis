from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import cached_property
from typing import Callable, Dict, List, Optional, Union
import logging
import os
import re

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from tracking.bytetrack.adapter import ByteTrackAdapter
from tracking.deep_sort import DeepSort
from tracking.deep_sort.deep.feature_extractor import Extractor
from tracking.sort import Sort
from tracking.tracker_kind import TrackerKind
from utils.defaults import DEFAULT_PLATE_IMGSZ
from utils.idle_model import IdleModel, optional_seconds
from utils.gpu_admission import NEED_MIB, GpuAdmission
from utils.utils import (
    BGR_COLORS,
    VEHICLES,
    Vehicle,
    check_image_size,
    check_legit_plate,
    compute_color,
    crop_expanded_plate,
    draw_text,
    gettime,
    map_label,
)

log = logging.getLogger(__name__)

PPOCR_DET_LONG_SIDE_PX = 960
PPOCR_DET_CAP = dict(
    text_det_limit_type="max", text_det_limit_side_len=PPOCR_DET_LONG_SIDE_PX
)


def ppocr_text_and_confidence(results: list) -> tuple[str, float]:
    """Join a PP-OCR result's texts; confidence is the mean recognition score."""
    if not results:
        return "", 0.0
    texts = results[0].get("rec_texts", [])
    scores = results[0].get("rec_scores", [])
    return " ".join(texts), float(sum(scores) / len(scores)) if scores else 0.0


def fpo_text_and_confidence(predictions: list) -> tuple[str, float]:
    """Text and mean per-character probability of fast-plate-ocr's first prediction."""
    if not predictions:
        return "", 0.0
    first = predictions[0]
    text = getattr(first, "plate", "") or ""
    probs = getattr(first, "char_probs", None)
    if probs is None or len(probs) == 0 or not text:
        return text, 0.0
    return text, float(np.mean(probs[: len(text)]))


FPO_NAMES = ("fpo", "fast-plate-ocr", "fastplateocr")
PPV6_NAMES = ("ppv6", "ppocr-v6", "ppocrv6", "ppocr_v6")
FPO_DEVICES = ("auto", "cpu")


@dataclass
class StreamState:
    """Tracking state of one video stream: its tracker and the vehicles it has seen.

    Frames of one stream share one StreamState and nothing else does, so build a
    new one (TrafficAnalysisService.new_stream) for every independent input.
    """

    tracker: Union[Sort, DeepSort, ByteTrackAdapter]
    vehicles: Dict[int, Vehicle] = field(default_factory=dict)


class TrafficAnalysisService:
    """
    AI Traffic Analysis Service - Core processing pipeline.

    Analyzes traffic scenes with vehicle detection, license plate recognition,
    and multi-object tracking capabilities.

    - Detects vehicles and plates with YOLO
    - Tracks with SORT/DeepSORT
    - OCR with PaddleOCR
    - Exposes `process_frame` and `collect_plate_bursts`, on a caller's StreamState
    """

    def __init__(self, opts: object) -> None:
        """Set up model slots, the live stream and options; models load on first use.

        Args:
            opts: runtime options (device, weights, OCR engine, thresholds,
                model_idle_s, preload).
        """
        self.opts = opts
        if hasattr(opts, "deepsort"):
            raise TypeError("opts.deepsort was replaced by opts.tracker (a TrackerKind)")

        requested_device = getattr(self.opts, "device", "auto")
        self.opts.device = self._resolve_device(requested_device)
        self._is_cuda = str(self.opts.device).lower().startswith("cuda")
        self._gpu_admit = (
            GpuAdmission.from_env(self._cuda_index()).admit if self._is_cuda else None
        )
        self._idle_s = optional_seconds(getattr(self.opts, "model_idle_s", None))

        fpo_device = str(getattr(self.opts, "fpo_device", "auto")).strip().lower()
        if fpo_device not in FPO_DEVICES:
            raise ValueError(f"FPO_DEVICE={fpo_device!r}: expected one of {FPO_DEVICES}")
        self._fpo_wants_cuda = self._is_cuda and fpo_device == "auto"
        self.fpo_device: Optional[str] = None
        self.fpo_cpu_fallback = False

        self.vehicle_detector = self._create_vehicle_detector(self.opts.vehicle_weight)
        self.plate_detector = self._slot(
            "plate_detector", lambda: self._load_yolo(self.opts.plate_weight)
        )

        self.read_plate = bool(getattr(self.opts, "read_plate", True))
        self.ocr_engine_name = (
            str(getattr(self.opts, "ocr_engine", "paddle")).strip().lower()
        )
        self._init_ocr_engine()
        self.ocr_thres: float = float(getattr(self.opts, "ocr_thres", 0.9))

        self.sr_engine_name = (
            str(getattr(self.opts, "sr_engine", "none")).strip().lower()
        )
        self.sr_scale = int(getattr(self.opts, "sr_scale", 2))
        self._init_sr_engine()

        self._dual_fpo = (
            getattr(self, "ocr", None)
            if self.ocr_engine_name in FPO_NAMES
            else self._slot("dual_fpo", self._build_fpo, on_gpu=lambda: self._fpo_wants_cuda)
        )
        self._dual_ppocr = (
            getattr(self, "ocr", None)
            if self.ocr_engine_name in PPV6_NAMES
            else self._slot("dual_ppocr", self._build_ppv6, on_gpu=self._paddle_on_gpu)
        )

        self.tracker_kind: TrackerKind = getattr(self.opts, "tracker", TrackerKind.SORT)
        self.dsort_weight: str = str(
            getattr(self.opts, "dsort_weight", "weights/tracking/deepsort/ckpt.t7")
        )
        self._reid = self._create_reid()
        # The one long-lived stream (/predict/frame); everything else is new_stream().
        self.live_stream = self.new_stream()

        self.color = BGR_COLORS
        self.lang = getattr(self.opts, "lang", "en")

        if getattr(self.opts, "preload", True):
            self.preload_models()

    def preload_models(self) -> None:
        """Load the detectors, the primary OCR and any ReID model now (startup preload)."""
        primary = getattr(self, "ocr", None)
        for slot in (self.vehicle_detector, self.plate_detector, primary, self._reid):
            if slot is not None:
                slot.warm()

    def model_slots(self) -> Dict[str, IdleModel]:
        """All model slots, for /health and the GPU probe.

        Returns:
            Slot name to slot, each slot once.
        """
        slots = [
            self.vehicle_detector,
            self.plate_detector,
            getattr(self, "ocr", None),
            self._dual_fpo,
            self._dual_ppocr,
            getattr(self, "sr_engine", None),
            self._reid,
        ]
        out: Dict[str, IdleModel] = {}
        for s in slots:
            if isinstance(s, IdleModel) and all(s is not o for o in out.values()):
                out[s.name] = s
        return out

    @property
    def idle_s(self) -> Optional[float]:
        """Seconds a model may sit unused before unloading; None means never."""
        return self._idle_s

    def unload_models(self) -> None:
        """Drop every resident model now (waits for in-flight inferences)."""
        for slot in self.model_slots().values():
            slot.unload()

    def _cuda_index(self) -> int:
        """CUDA ordinal of the resolved device (`cuda` alone means 0).

        Returns:
            Device index.
        """
        _, _, idx = str(self.opts.device).partition(":")
        return int(idx) if idx.isdigit() else 0

    def _load_yolo(self, weight_path: str) -> YOLO:
        """Load a YOLO detector onto the configured device.

        Args:
            weight_path: weights file.

        Returns:
            The detector.
        """
        detector = YOLO(weight_path, task="detect")
        if str(weight_path).endswith(
            ".pt"
        ):  # exported formats (onnx, engine) have no .to()
            detector.to(self.opts.device)
        return detector

    def _slot(
        self,
        name: str,
        factory: Callable[[], object],
        on_gpu: Callable[[], bool] = lambda: True,
    ) -> IdleModel:
        """Model slot with this service's idle timeout and GPU admission.

        Args:
            name: slot name; needs an entry in gpu_admission.NEED_MIB.
            factory: builds the model on first use.
            on_gpu: asked at each load; False when the model stays on the CPU of a GPU
                server: no admission.

        Returns:
            An empty slot.

        Raises:
            ValueError: the slot has no GPU memory need. Checked on every device, so a
                new slot fails in CPU tests and not on a full GPU.
        """
        if name not in NEED_MIB:
            raise ValueError(f"model slot {name} has no entry in gpu_admission.NEED_MIB")
        gate = getattr(self, "_gpu_admit", None)
        return IdleModel(
            name,
            factory,
            getattr(self, "_idle_s", None),
            admit=lambda slot: gate(slot) if gate and on_gpu() else nullcontext(),
        )

    def _create_vehicle_detector(self, weight_path: str) -> IdleModel:
        return self._slot("vehicle_detector", lambda: self._load_yolo(weight_path))

    def _resolve_device(self, requested: Optional[str]) -> str:
        if requested is None:
            requested = "auto"
        requested = str(requested).strip().lower()
        if requested in {"auto", ""}:
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        if requested.isdigit():
            return f"cuda:{requested}" if torch.cuda.is_available() else "cpu"
        if requested == "cuda":
            return "cuda:0" if torch.cuda.is_available() else "cpu"
        if requested.startswith("cuda") and not torch.cuda.is_available():
            return "cpu"
        return requested

    def _create_reid(self) -> Optional[IdleModel]:
        """Model slot for DeepSORT's appearance extractor, shared by every stream.

        The slot loads the checkpoint once and serialises inference.

        Returns:
            The slot, or None when the tracker needs no appearance model.

        Raises:
            FileNotFoundError: the checkpoint is missing. Checked here so that a
                wrong path stops startup although the model loads on first use.
        """
        if self.tracker_kind is not TrackerKind.DEEPSORT:
            return None
        if not os.path.isfile(self.dsort_weight):
            raise FileNotFoundError(f"DeepSORT checkpoint not found: {self.dsort_weight}")
        return self._slot(
            "deepsort_reid",
            lambda: Extractor(self.dsort_weight, use_cuda=self._is_cuda),
        )

    def new_stream(self) -> StreamState:
        """Fresh tracking state for one independent video, image or camera.

        Returns:
            An empty stream of the configured tracker kind.
        """
        if self.tracker_kind is TrackerKind.DEEPSORT:
            tracker = DeepSort(
                self._reid,
                max_dist=0.2,
                min_confidence=0.3,
                nms_max_overlap=0.5,
                max_iou_distance=0.7,
                max_age=70,
                n_init=3,
                nn_budget=100,
            )
        elif self.tracker_kind is TrackerKind.BYTETRACK:
            tracker = ByteTrackAdapter()
        else:
            tracker = Sort()
        return StreamState(tracker)

    def reset(self) -> None:
        """Start the live stream over."""
        self.live_stream = self.new_stream()

    def _update_tracker(
        self, stream: StreamState, boxes: object, frame: np.ndarray
    ) -> np.ndarray:
        """Feed one frame of ultralytics boxes to a stream's tracker.

        Returns rows of x1, y1, x2, y2, track_id for the tracks seen in this frame.
        """
        cpu_boxes = boxes.cpu()
        if self.tracker_kind is TrackerKind.DEEPSORT:
            return stream.tracker.update(cpu_boxes.xywh, cpu_boxes.conf, frame)
        if self.tracker_kind is TrackerKind.BYTETRACK:
            return stream.tracker.update(cpu_boxes.xyxy, cpu_boxes.conf, frame.shape)
        return stream.tracker.update(cpu_boxes.xyxy).astype(int)

    def set_vehicle_weight(self, weight_path: str) -> None:
        if not weight_path:
            raise ValueError("Vehicle weight path must be provided")
        candidate = self._create_vehicle_detector(weight_path)
        try:
            candidate.warm()
        except Exception:
            candidate.close()
            raise
        old, self.vehicle_detector = self.vehicle_detector, candidate
        self.opts.vehicle_weight = weight_path
        old.close()
        self.reset()

    def _build_fpo(self) -> object:
        """Load fast-plate-ocr on the configured GPU (or CPU) and record where it runs.

        ONNX Runtime falls back to the CPU when its CUDA provider is missing or cannot
        load, so the session's own providers are checked, not the request.

        Returns:
            LicensePlateRecognizer.
        """
        from fast_plate_ocr import LicensePlateRecognizer

        model_name = str(getattr(self.opts, "fpo_model", "cct-s-v2-global-model"))
        if not self._fpo_wants_cuda:
            recognizer = LicensePlateRecognizer(model_name, device="cpu")
            self.fpo_device, self.fpo_cpu_fallback = "cpu", False
            return recognizer
        # device="cuda" would always pick GPU 0; pin the configured ordinal.
        providers = [("CUDAExecutionProvider", {"device_id": self._cuda_index()})]
        recognizer = LicensePlateRecognizer(model_name, providers=providers)
        got = recognizer.model.get_providers()
        self.fpo_cpu_fallback = "CUDAExecutionProvider" not in got
        self.fpo_device = "cpu" if self.fpo_cpu_fallback else f"cuda:{self._cuda_index()}"
        if self.fpo_cpu_fallback:
            log.warning(
                "fast-plate-ocr was asked for cuda:%d but runs on the CPU (session "
                "providers: %s): install onnxruntime-gpu built for this machine's CUDA, "
                "or set FPO_DEVICE=cpu",
                self._cuda_index(),
                got,
            )
        return recognizer

    @cached_property
    def _paddle_device(self) -> str:
        """Where PaddleOCR runs: `gpu:N` only when Paddle itself can use that GPU, else `cpu`.

        torch seeing a GPU says nothing about Paddle: uv.lock installs its CPU build. Asked
        for a GPU it does not have, paddlex switches to the CPU and to oneDNN, whatever
        enable_mkldnn says, and PP-OCRv6 crashes there. Imports paddle, so ask at load time.
        """
        if not self._is_cuda:
            return "cpu"
        import paddle

        index = self._cuda_index()
        built = paddle.device.is_compiled_with_cuda()
        if built and index < paddle.device.cuda.device_count():
            return f"gpu:{index}"
        log.warning(
            "PaddleOCR runs on the CPU although the service uses cuda:%d: %s",
            index,
            "Paddle does not see that GPU" if built else "paddlepaddle is the CPU build",
        )
        return "cpu"

    def _paddle_on_gpu(self) -> bool:
        return self._paddle_device != "cpu"

    def _build_ppv6(self) -> object:
        """Load PP-OCRv6 medium det+rec.

        Returns:
            PaddleOCR.
        """
        import os as _os

        _os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddleocr import PaddleOCR

        return PaddleOCR(
            text_detection_model_name="PP-OCRv6_medium_det",
            text_recognition_model_name="PP-OCRv6_medium_rec",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=False,  # oneDNN PIR path crashes on PP-OCRv6 (ConvertPirAttribute2RuntimeAttribute)
            device=self._paddle_device,
            **PPOCR_DET_CAP,
        )

    def _build_paddle(self) -> object:
        """Load PaddleOCR with its default models.

        Returns:
            PaddleOCR.
        """
        from paddleocr import PaddleOCR

        return PaddleOCR(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=False,  # oneDNN PIR path crashes on PP-OCRv6 (ConvertPirAttribute2RuntimeAttribute)
            device=self._paddle_device,
            **PPOCR_DET_CAP,
        )

    def _init_ocr_engine(self) -> None:
        engine = self.ocr_engine_name
        if engine == "paddle":
            self.ocr = self._slot("ocr_paddle", self._build_paddle, on_gpu=self._paddle_on_gpu)
            self._ocr_predict = self._ocr_predict_paddle
        elif engine in FPO_NAMES:
            self.ocr = self._slot("ocr_fpo", self._build_fpo, on_gpu=lambda: self._fpo_wants_cuda)
            self._ocr_predict = self._ocr_predict_fpo
        elif engine in PPV6_NAMES:
            self.ocr = self._slot("ocr_ppv6", self._build_ppv6, on_gpu=self._paddle_on_gpu)
            self._ocr_predict = self._ocr_predict_paddle
        elif engine == "none":
            self.ocr = None
            self._ocr_predict = lambda img: ("", 0.0)
        else:
            raise ValueError(
                f"Unknown OCR_ENGINE: {engine!r} (expected 'paddle', 'ppv6', 'fpo', or 'none')"
            )

    def _ocr_predict_paddle(self, plate_image):
        return ppocr_text_and_confidence(self.ocr.predict(input=plate_image))

    def _ocr_predict_fpo(self, plate_image):
        if plate_image is None or plate_image.size == 0:
            return "", 0.0
        # fast-plate-ocr expects RGB ndarray; pipeline gives BGR
        if plate_image.ndim == 3 and plate_image.shape[2] == 3:
            img = cv2.cvtColor(plate_image, cv2.COLOR_BGR2RGB)
        else:
            img = plate_image
        return fpo_text_and_confidence(self.ocr.run(img, return_confidence=True))

    def read_primary_ocr(self, plate_image: np.ndarray) -> tuple[str, float]:
        """Raw text and confidence of a BGR plate crop from the primary OCR engine."""
        return self._ocr_predict(plate_image)

    def _init_sr_engine(self) -> None:
        from utils.sr import create_sr_engine

        if self.sr_engine_name in ("", "none"):
            self.sr_engine = None
            return
        self.sr_engine = self._slot(
            f"sr_{self.sr_engine_name}",
            lambda: create_sr_engine(
                self.sr_engine_name,
                device=str(self.opts.device),
                scale=self.sr_scale,
                realesrgan_weight=getattr(self.opts, "realesrgan_weight", None),
            ),
        )

    def _extract_plate_text(self, plate_image):
        plate_info, conf_val = self._ocr_predict(plate_image)
        if not plate_info:
            return "", 0.0
        plate_info = re.sub(r"[^A-Za-z0-9\-.]", "", plate_info)
        if (
            plate_info
            and len(plate_info) > 2
            and plate_info[0].isalpha()
            and plate_info[2] == "C"
        ):
            plate_info = plate_info[:2] + "0" + plate_info[3:]
        return plate_info, conf_val

    def process_frame(self, frame: np.ndarray, stream: StreamState) -> np.ndarray:
        """Detect, track and read plates on the next frame of a stream.

        Args:
            frame: BGR image.
            stream: the stream this frame belongs to; updated in place.

        Returns:
            An annotated copy of the frame.
        """
        if frame is None or frame.size == 0:
            return frame

        displayed_frame = frame.copy()
        t0 = gettime()

        detection = self.vehicle_detector(
            frame,
            verbose=False,
            imgsz=640,
            device=self.opts.device,
            conf=self.opts.vconf,
        )[0]
        boxes = detection.boxes

        det_xyxy = boxes.xyxy.cpu().numpy() if len(boxes) else np.empty((0, 4))
        det_cls = (
            boxes.cls.cpu().numpy().astype(int)
            if len(boxes)
            else np.empty((0,), dtype=int)
        )

        label_lookup = VEHICLES.get(self.lang, VEHICLES.get("en", []))

        def resolve_label(cls_idx: int) -> str:
            try:
                return map_label(cls_idx, label_lookup)
            except Exception:
                return str(cls_idx)

        # Load outside the try: a refused or failed load must not read as "no vehicles".
        if self._reid is not None:
            self._reid.warm()
        try:
            outputs = self._update_tracker(stream, boxes, frame)
        except Exception:
            outputs = np.empty((0, 5), dtype=int)

        def _iou(a, b):
            x1 = max(a[0], b[0])
            y1 = max(a[1], b[1])
            x2 = min(a[2], b[2])
            y2 = min(a[3], b[3])
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            if inter <= 0:
                return 0.0
            area_a = max(0, a[2] - a[0]) * max(0, a[3] - a[1])
            area_b = max(0, b[2] - b[0]) * max(0, b[3] - b[1])
            union = area_a + area_b - inter
            return float(inter) / float(union + 1e-6)

        in_frame_ids: List[int] = []
        det_label_for_track: Dict[int, str] = {}

        for i in range(len(outputs)):
            tid = int(outputs[i, -1])
            in_frame_ids.append(tid)
            if tid not in stream.vehicles:
                stream.vehicles[tid] = Vehicle(track_id=tid)
            v = stream.vehicles[tid]
            v.bbox_xyxy = outputs[i, :4]

            x1, y1, x2, y2 = v.bbox_xyxy
            cv2.rectangle(
                displayed_frame,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                compute_color(tid),
                1,
            )

            if det_xyxy.shape[0] > 0:
                tb = np.array([float(x1), float(y1), float(x2), float(y2)])
                best_iou, best_idx = 0.0, None
                for j in range(det_xyxy.shape[0]):
                    iou_val = _iou(tb, det_xyxy[j])
                    if iou_val > best_iou:
                        best_iou, best_idx = iou_val, j
                if best_idx is not None and best_iou > 0.1:
                    label_text = resolve_label(int(det_cls[best_idx]))
                    det_label_for_track[tid] = label_text
                    v.vehicle_type = label_text

        if det_xyxy.shape[0] > 0 and det_cls.size > 0:
            for idx in range(det_xyxy.shape[0]):
                box = det_xyxy[idx].astype(int)
                label_text = resolve_label(int(det_cls[idx]))
                try:
                    draw_text(
                        img=displayed_frame,
                        text=str(label_text),
                        pos=(int(box[0]), int(box[1])),
                        text_color=self.color["blue"],
                        text_color_bg=self.color["green"],
                    )
                except Exception:
                    continue

        for tid in in_frame_ids:
            if tid not in det_label_for_track:
                v = stream.vehicles[tid]
                label_text = v.vehicle_type if v.vehicle_type else f"ID {tid}"
                x1, y1, x2, _ = v.bbox_xyxy.astype(int)
                try:
                    draw_text(
                        img=displayed_frame,
                        text=str(label_text),
                        pos=(int(x1), int(y1)),
                        text_color=self.color["blue"],
                        text_color_bg=self.color["green"],
                    )
                except Exception:
                    continue
        if self.read_plate and in_frame_ids:
            active: List[Vehicle] = []
            crops: List[np.ndarray] = []
            for tid in in_frame_ids:
                v = stream.vehicles[tid]
                box = v.bbox_xyxy.astype(int)
                success = (
                    (v.ocr_conf > self.ocr_thres)
                    and len(v.plate_number) > 5
                    and check_legit_plate(v.plate_number)
                )
                if success:
                    draw_text(
                        img=displayed_frame,
                        text=v.plate_number,
                        pos=(box[0], box[1] + 26),
                        text_color=self.color["blue"],
                        text_color_bg=self.color["green"],
                    )
                    continue

                crop = frame[box[1] : box[3], box[0] : box[2], :]
                v.vehicle_image = crop
                if not check_image_size(crop, 112, 112):
                    continue
                active.append(v)
                crops.append(crop)

            if crops:
                detections = self.plate_detector(
                    crops,
                    verbose=False,
                    imgsz=640,
                    device=self.opts.device,
                    conf=self.opts.pconf,
                )
                with_plate: List[Vehicle] = []
                for idx, det in enumerate(detections):
                    v = active[idx]
                    crop = crops[idx]
                    box = v.bbox_xyxy.astype(int)
                    plate_xyxy = det.boxes.xyxy
                    if len(plate_xyxy) < 1:
                        continue
                    pxyxy = plate_xyxy[0].cpu().numpy().astype(int)
                    src = (int(pxyxy[0] + box[0]), int(pxyxy[1] + box[1]))
                    dst = (int(pxyxy[2] + box[0]), int(pxyxy[3] + box[1]))
                    cv2.rectangle(displayed_frame, src, dst, self.color["green"], 2)

                    try:
                        cropped_plate = crop_expanded_plate(pxyxy, crop, 0.15)
                    except Exception:
                        cropped_plate = np.zeros((8, 8, 3), dtype=np.uint8)

                    v.plate_image = cropped_plate
                    v.license_plate_bbox = pxyxy + np.array(
                        [box[0], box[1], box[0], box[1]]
                    )
                    with_plate.append(v)

                for v in with_plate:
                    ocr_input = v.plate_image
                    if self.sr_engine is not None and v.ocr_conf < self.ocr_thres:
                        try:
                            ocr_input = self.sr_engine.enhance(v.plate_image)
                        except Exception:
                            ocr_input = v.plate_image
                    text, conf = self._extract_plate_text(ocr_input)
                    if conf > v.ocr_conf:
                        v.plate_number = text
                        v.ocr_conf = conf

        dt = gettime() - t0
        fps = int(round(1.0 / dt, 0)) if dt > 0 else 0
        draw_text(
            img=displayed_frame,
            text=f"FPS: {fps}",
            font_scale=1,
            font_thickness=2,
            text_color=self.color["blue"],
            text_color_bg=self.color["white"],
        )

        return displayed_frame

    def detect_vehicles_only(self, frame: np.ndarray) -> np.ndarray:
        if frame is None or frame.size == 0:
            return frame

        annotated = frame.copy()
        detection = self.vehicle_detector(
            frame,
            verbose=False,
            imgsz=640,
            device=self.opts.device,
            conf=self.opts.vconf,
        )[0]

        label_lookup = VEHICLES.get(self.lang, VEHICLES.get("en", []))

        for box in detection.boxes:
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            x1, y1, x2, y2 = xyxy
            conf = float(box.conf[0])
            cls_idx = int(box.cls[0])
            try:
                label = map_label(cls_idx, label_lookup)
            except Exception:
                label = str(cls_idx)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                annotated,
                f"{label} {conf:.2f}",
                (x1, max(y1 - 5, 0)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        return annotated

    def _ocr_plates_fpo(self, crop: np.ndarray) -> tuple:
        if crop.ndim == 3 and crop.shape[2] == 3:
            img = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        else:
            img = crop
        return fpo_text_and_confidence(self._dual_fpo.run(img, return_confidence=True))

    def _ocr_plates_ppocr(self, crop: np.ndarray) -> tuple:
        return ppocr_text_and_confidence(self._dual_ppocr.predict(input=crop))

    def collect_plate_bursts(
        self,
        frames: list,
        stream: StreamState,
        min_frames: int = 8,
        max_frames: int = 32,
    ) -> dict:
        """Group per-track plate crops across frames.

        Args:
            frames: BGR ndarrays (already decoded video frames).
            stream: tracking state for this video; updated in place.
            min_frames: drop tracks with fewer crops than this.
            max_frames: keep at most this many evenly-spaced crops per track.

        Returns:
            {track_id: [plate_crop_bgr, ...]} for tracks with >= min_frames crops.
        """
        from utils.plate_burst import select_burst_window

        buckets = {}
        for frame in frames:
            if frame is None or frame.size == 0:
                continue
            det = self.vehicle_detector(
                frame,
                verbose=False,
                imgsz=640,
                device=self.opts.device,
                conf=self.opts.vconf,
            )[0]
            boxes = det.boxes
            if len(boxes) == 0:
                continue
            if self._reid is not None:
                self._reid.warm()
            try:
                outputs = self._update_tracker(stream, boxes, frame)
            except Exception:
                continue
            if len(outputs) == 0:
                continue

            tids, vcrops = [], []
            for i in range(len(outputs)):
                tid = int(outputs[i, -1])
                x1, y1, x2, y2 = outputs[i, :4]
                vcrop = frame[max(y1, 0) : max(y2, 0), max(x1, 0) : max(x2, 0), :]
                if vcrop.size == 0:
                    continue
                tids.append(tid)
                vcrops.append(vcrop)
            if not vcrops:
                continue

            pdets = self.plate_detector(
                vcrops,
                verbose=False,
                imgsz=640,
                device=self.opts.device,
                conf=self.opts.pconf,
            )
            for idx, pdet in enumerate(pdets):
                plate_xyxy = pdet.boxes.xyxy
                if len(plate_xyxy) < 1:
                    continue
                pxyxy = plate_xyxy[0].cpu().numpy().astype(int)
                try:
                    plate_crop = crop_expanded_plate(pxyxy, vcrops[idx], 0.15)
                except Exception:
                    continue
                if plate_crop is None or plate_crop.size == 0:
                    continue
                # copy: a view would pin the whole decoded frame until the end
                buckets.setdefault(tids[idx], []).append(plate_crop.copy())

        return {
            tid: select_burst_window(crops, max_frames)
            for tid, crops in buckets.items()
            if len(crops) >= min_frames
        }

    def count_vehicles(self, frame: np.ndarray) -> int:
        """Count vehicles in one image without touching tracker state.

        Args:
            frame: BGR image.

        Returns:
            Number of vehicle boxes at the configured vehicle confidence.
        """
        if frame is None or frame.size == 0:
            return 0
        det = self.vehicle_detector(
            frame,
            verbose=False,
            imgsz=640,
            device=self.opts.device,
            conf=self.opts.vconf,
        )[0]
        return len(det.boxes)

    def detect_plates_dual_ocr(self, frame: np.ndarray) -> list:
        """Detect plates and run FPO + PPOCRv6-medium on each crop.

        Args:
            frame: BGR image.

        Returns:
            One dict per plate with its bbox and both OCR results.
        """
        if frame is None or frame.size == 0:
            return []
        detection = self.plate_detector(
            frame,
            verbose=False,
            imgsz=getattr(self.opts, "plate_imgsz", DEFAULT_PLATE_IMGSZ),
            device=self.opts.device,
            conf=self.opts.pconf,
        )[0]
        results = []
        for box in detection.boxes:
            xyxy = box.xyxy[0].cpu().numpy().astype(int)
            x1, y1, x2, y2 = xyxy
            conf = float(box.conf[0])
            crop = frame[max(0, y1) : y2, max(0, x1) : x2]
            if crop.size == 0:
                continue
            fpo_text, fpo_conf = self._ocr_plates_fpo(crop)
            ppocr_text, ppocr_conf = self._ocr_plates_ppocr(crop)
            results.append(
                {
                    "bbox": {
                        "x1": int(x1),
                        "y1": int(y1),
                        "x2": int(x2),
                        "y2": int(y2),
                    },
                    "confidence": conf,
                    "fpo": {"text": fpo_text, "confidence": fpo_conf},
                    "ppocr": {"text": ppocr_text, "confidence": ppocr_conf},
                }
            )
        return results
