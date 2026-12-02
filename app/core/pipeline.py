"""Ghép ba bước: tìm tờ (note_detector) -> nắn phẳng (rectify) -> phân loại (classifier), kèm lọc và tiết kiệm CPU.

Hợp đồng:
    process(frame_bgr) -> (list[Detection], timings)
    Detection: note (NoteDetection), rect (RectifiedNote),
               result (ClassifyResult | None: None nếu tờ quá nhỏ hoặc khung này bỏ qua phân loại),
               reasons (lý do chất lượng, lấy từ rect)
    timings: {'detect_ms', 'rectify_ms', 'classify_ms', 'hidden'} để hiện trên thanh trạng thái
             ('hidden' = số vật bị ẩn vì bộ phân loại xác nhận không phải tiền)
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from app import config
from app.core.classifier import ClassifyResult
from app.core.note_detector import (
    ClassicNoteDetector,
    ClassicParams,
    NoteDetection,
    YoloNoteDetector,
    create_detector,
)
from app.core.rectify import RectifiedNote, rectify


@dataclass(frozen=True)
class Detection:
    note: NoteDetection
    rect: RectifiedNote
    result: ClassifyResult | None          # None nếu tờ quá nhỏ nên không phân loại

    @property
    def reasons(self) -> tuple[str, ...]:
        return self.rect.reasons

    @property
    def box(self) -> tuple[float, float, float, float]:
        return self.note.box

    @property
    def corners(self) -> np.ndarray:
        return self.note.corners


def roi_rect(w: int, h: int, roi_box: tuple[float, float, float, float] = config.ROI_BOX) -> tuple[int, int, int, int]:
    """Chuyển ROI chuẩn hoá (0..1) sang toạ độ pixel (x1, y1, x2, y2) hợp lệ."""
    x1 = max(0, min(w - 1, int(round(roi_box[0] * w))))
    y1 = max(0, min(h - 1, int(round(roi_box[1] * h))))
    x2 = max(x1 + 1, min(w, int(round(roi_box[2] * w))))
    y2 = max(y1 + 1, min(h, int(round(roi_box[3] * h))))
    if x2 - x1 < 32 or y2 - y1 < 32:
        return 0, 0, w, h
    return x1, y1, x2, y2


def _shift_detection(det: NoteDetection, dx: int, dy: int) -> NoteDetection:
    if dx == 0 and dy == 0:
        return det
    x1, y1, x2, y2 = det.box
    return NoteDetection(
        box=(x1 + dx, y1 + dy, x2 + dx, y2 + dy),
        corners=det.corners + np.array([dx, dy], dtype=np.float32),
        corner_conf=det.corner_conf,
        score=det.score,
        hand_contact=det.hand_contact,
        source=det.source,
        cls_id=det.cls_id,
        cls_name=det.cls_name,
        in_face=det.in_face,
    )


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0.0 else 0.0


def _yolo9_classify_result(label: str, score: float) -> ClassifyResult:
    conf = float(score)
    if label == config.NOT_MONEY_CLASS:
        status = "not_money"
    elif conf >= config.YOLO9_OK_CONF:
        status = "ok"
    else:
        status = "uncertain"
    value = config.class_to_value(label) if status == "ok" else 0
    return ClassifyResult(
        label=label,
        confidence=conf,
        status=status,
        value=value,
        runner_up=("", 0.0),
        probs=np.empty(0, dtype=np.float32),
    )


def _crosscheck(yres: ClassifyResult, cres: ClassifyResult) -> ClassifyResult:
    """Đối chiếu nhãn YOLO9 (tờ chồng) với Classifier nhìn lại đúng khung đó.

    - Classifier chắc là "không phải tiền" -> bác khung (bàn tay/áo/nền bị YOLO9 gán mệnh giá).
    - Classifier chắc một mệnh giá KHÁC -> hạ thành "chưa chắc" (giữ nhãn YOLO làm gợi ý, KHÔNG cộng tiền).
    - Còn lại giữ nguyên nhãn YOLO9 (crop tờ bị che thường làm Classifier kém tin cậy, không đủ để bác).
    """
    if cres.status == "not_money" and cres.confidence >= config.CROSSCHECK_NOT_MONEY_CONF:
        return ClassifyResult(config.NOT_MONEY_CLASS, cres.confidence, "not_money", 0, (yres.label, yres.confidence),
                              np.empty(0, dtype=np.float32))
    if (cres.status == "ok" and cres.label != yres.label and cres.confidence >= config.CROSSCHECK_CONTRADICT_CONF
            and yres.status == "ok"):
        return ClassifyResult(yres.label, min(yres.confidence, 1.0 - cres.confidence), "uncertain", 0,
                              (cres.label, cres.confidence), np.empty(0, dtype=np.float32))
    return yres


def _update_verdict(v: _Verdict, res: ClassifyResult, reasons: tuple[str, ...], note: NoteDetection | None = None) -> None:
    v.n += 1
    sure_not_money = (
        res.status == "not_money"
        and res.confidence >= config.HIDE_NOT_MONEY_CONF
        and not (res.runner_up[1] >= 0.25 and res.confidence < 0.70)
    )
    if note is not None and note.in_face >= config.FACE_OVERLAP \
            and not (res.status == "ok" and res.confidence >= config.FACE_MIN_CONF):
        sure_not_money = True            # nằm trong KHUÔN MẶT: chỉ nhận khi Classifier rất chắc (tờ thật cầm sát mặt vẫn qua)
    v.nm = v.nm + 1 if sure_not_money else 0
    if note is not None and note.source == "classic":      # bộ tìm classic sinh nhiều vật rác; YOLO có điểm tin cậy riêng nên không áp dụng
        v.low = v.low + 1 if res.confidence < config.LOWCONF_HIDE else 0
    votable = not any(r in config.NO_VOTE_REASONS for r in reasons)   # khung bị bỏ phiếu thì không tính
    if res.status == "ok" and res.confidence >= config.SETTLE_CONF and votable:
        v.streak = v.streak + 1 if res.label == v.label else 1
        v.label = res.label
    else:
        v.streak, v.label = 0, ""


def _quad_iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    inter, _ = cv2.intersectConvexConvex(a, b)
    union = cv2.contourArea(a) + cv2.contourArea(b) - inter
    return float(inter / union) if union > 0 else 0.0


class _MotionGate:
    """Camera cố định: khung hình gần như không đổi so với nền thì khỏi chạy bộ tìm tờ (bước tốn nhất)."""

    def __init__(self) -> None:
        self._bg: np.ndarray | None = None

    def moving(self, frame_bgr: np.ndarray) -> bool:
        step = config.GATE_STEP
        g = cv2.GaussianBlur(cv2.cvtColor(frame_bgr[::step, ::step], cv2.COLOR_BGR2GRAY), (5, 5), 0)   # lấy mẫu thưa: gần như miễn phí
        if self._bg is None or self._bg.shape != g.shape:
            self._bg = g.astype(np.float32)
            return True
        changed = float((cv2.absdiff(g, cv2.convertScaleAbs(self._bg)) > config.GATE_DIFF).mean())
        cv2.accumulateWeighted(g, self._bg, config.GATE_ALPHA)        # nền trôi chậm theo ánh sáng
        return changed > config.GATE_AREA


@dataclass
class _Verdict:
    """Trí nhớ ngắn về một vật mà bộ tìm đưa ra: bộ phân loại đã nói gì về nó qua các lần phân loại."""
    quad: np.ndarray
    n: int = 0              # số lần đã phân loại
    nm: int = 0             # số lần phân loại liền nhau cho kết quả "không phải tiền" (đủ chắc)
    low: int = 0            # số lần liền Classifier không chắc là mệnh giá nào (chỉ bộ tìm classic)
    label: str = ""         # nhãn chắc chắn gần nhất
    streak: int = 0         # số lần liên tiếp cùng nhãn chắc chắn
    last: int = 0           # số thứ tự khung lần cuối thấy

    @property
    def rejected(self) -> bool:
        return self.nm >= config.NOT_MONEY_CONFIRM or self.low >= config.LOWCONF_CONFIRM

    @property
    def settled(self) -> bool:
        return self.streak >= config.SETTLE_STREAK


class Pipeline:
    """tìm tờ -> nắn phẳng -> phân loại, kèm LỌC bằng bộ phân loại và các cách tiết kiệm CPU.

    Bộ tìm chỉ dựa vào hình học nên đưa ra cả hộp, màn hình, sách phía sau. Bộ phân loại (học từ ảnh tiền thật) biết
    đâu là tiền: vật nào được xác nhận là "khong_phai_tien" vài lần liền sẽ bị ẩn (không vào bộ đếm, không vẽ lên video).
    Tiết kiệm CPU: (1) cảnh tĩnh và chưa có tờ -> bộ tìm chỉ chạy thưa; (2) vật đã được xác nhận cùng một mệnh giá
    nhiều lần liền chỉ cần kiểm tra lại thỉnh thoảng; (3) vật đã ẩn cũng chỉ kiểm tra lại thỉnh thoảng.
    """

    def __init__(self, classifier, detector=None, max_notes: int = config.MAX_NOTES,
                 classify_every: int = config.CLASSIFY_EVERY,
                 overlap_mode: bool = config.OVERLAP_MODE_DEFAULT):
        self.classifier = classifier
        self.max_notes = max_notes
        if detector is None:
            detector = self.build_detector(max_notes=max_notes, overlap_mode=overlap_mode)
        self.detector = detector
        self.detector_kind = self._kind_of(self.detector)
        self.classify_every = max(1, int(classify_every))
        self.hide_not_money = config.HIDE_NOT_MONEY
        self.use_roi = False if self.detector_kind in ("yolo", "yolo9") else config.USE_ROI
        self.roi_box = config.ROI_BOX
        self._gate = _MotionGate()
        self._last_n = 0                   # số vật bộ tìm trả về ở khung trước (0 = đang rảnh)
        self._frame_no = 0
        self._verdicts: list[_Verdict] = []
        self.debug: list[dict] = []        # ứng viên khung gần nhất (kể cả bị ẩn) — cho tools/debug_detect.py

    @staticmethod
    def _kind_of(detector) -> str:
        if isinstance(detector, YoloNoteDetector) and getattr(detector, "multiclass", False):
            return "yolo9"
        if isinstance(detector, YoloNoteDetector):
            return "yolo"
        return "classic"

    @staticmethod
    def build_detector(max_notes: int = config.MAX_NOTES, overlap_mode: bool = config.OVERLAP_MODE_DEFAULT):
        params = ClassicParams(
            max_notes=max_notes + config.DETECT_EXTRA,
            work_width=config.DETECT_WORK_WIDTH,
            refine=config.DETECT_REFINE,
            temporal=config.DETECT_TEMPORAL,
            full_every=config.DETECT_FULL_EVERY,
            n_thresholds=config.DETECT_N_THRESHOLDS,
            smooth_alpha=config.DETECT_SMOOTH_ALPHA,
            fast_px=config.DETECT_FAST_PX,
        )
        return create_detector(
            config.DETECTOR_KIND,
            overlap_mode=overlap_mode,
            params=params,
            max_notes=max_notes + config.DETECT_EXTRA,
        )

    def set_detector(self, detector) -> str:
        """Thay bộ tìm tờ (chuyển nóng giữa v2 chuẩn và YOLO 9 lớp thử nghiệm) rồi làm mới trạng thái."""
        self.detector = detector
        self.detector_kind = self._kind_of(detector)
        self.reset()
        return self.detector_kind

    def reset(self) -> None:
        self._verdicts = []
        self._frame_no = 0
        self._last_n = 0
        self._gate = _MotionGate()
        if hasattr(self.detector, "reset"):
            self.detector.reset()

    def _verdict_for(self, corners: np.ndarray) -> _Verdict:
        best, best_iou = None, 0.5
        for v in self._verdicts:
            if self._frame_no - v.last > config.VERDICT_GAP:      # vắng mặt quá lâu: coi là vật khác
                continue
            iou = _quad_iou(corners, v.quad)
            if iou > best_iou:
                best, best_iou = v, iou
        if best is None:
            best = _Verdict(corners.copy())
            self._verdicts.append(best)
        best.quad, best.last = corners.copy(), self._frame_no
        return best

    def process(self, frame_bgr: np.ndarray) -> tuple[list[Detection], dict]:
        t0 = time.perf_counter()
        h0, w0 = frame_bgr.shape[:2]
        if self.use_roi:
            rx1, ry1, rx2, ry2 = roi_rect(w0, h0, self.roi_box)
            det_frame = frame_bgr[ry1:ry2, rx1:rx2]
            off_x, off_y = rx1, ry1
            bounds = (rx1, ry1, rx2, ry2)
        else:
            det_frame = frame_bgr
            off_x, off_y = 0, 0
            bounds = None
        if isinstance(self.detector, ClassicNoteDetector):
            self.detector.p.max_area_ratio = 0.80 if self.use_roi else 0.60
            self.detector.p.area_best = 0.45 if self.use_roi else 0.30
        # Đang rảnh (khung trước không có vật nào) và cảnh không đổi -> bộ tìm chỉ chạy thưa, không chạy mọi khung.
        moving = self._gate.moving(det_frame)
        run = self._last_n > 0 or moving or self._frame_no % config.IDLE_DETECT_EVERY == 0
        raw_notes = self.detector.detect(det_frame) if run else []
        notes = [_shift_detection(n, off_x, off_y) for n in raw_notes] if (off_x or off_y) else raw_notes
        self._last_n = len(notes)
        t1 = time.perf_counter()
        rects = [rectify(frame_bgr, n, bounds=bounds) for n in notes]
        t2 = time.perf_counter()

        regular = self._frame_no % self.classify_every == 0
        self._frame_no += 1
        step = self._frame_no // self.classify_every
        verdicts = [self._verdict_for(n.corners) for n in notes]
        self._verdicts = [v for v in self._verdicts if self._frame_no - v.last <= 15]

        # Phân loại:
        # - Chế độ Smart Hybrid (YOLO9 + Classifier v2): tờ ĐANG CHỒNG/XÒE (IoU >= YOLO9_OVERLAP_IOU với tờ khác)
        #   dùng trực tiếp nhãn YOLO9 1 tầng để không bị dính ảnh tờ bên cạnh; tờ ĐỨNG RIÊNG dùng Classifier v2
        #   (chính xác 92.9% tiền lẻ và lọc 0% báo giả trên nền).
        results: list[ClassifyResult | None] = [None] * len(notes)
        overlapped = [
            any(
                j != i and _box_iou(notes[i].box, notes[j].box) >= config.YOLO9_OVERLAP_IOU
                for j in range(len(notes))
            )
            for i in range(len(notes))
        ]
        to_classify = []
        yolo_pending: dict[int, ClassifyResult] = {}     # tờ chồng đang chờ Classifier đối chiếu nhãn YOLO9
        for i, (note, r, v) in enumerate(zip(notes, rects, verdicts)):
            if "too_small" in r.reasons:
                continue
            if note.cls_name is not None and (overlapped[i] or self.classifier is None):
                yres = _yolo9_classify_result(note.cls_name, note.score)
                if config.CROSSCHECK_OVERLAP and self.classifier is not None:
                    due = (regular and step % config.REJECT_RECHECK == 0) if v.rejected else (regular or v.n < config.FAST_START_CLASSIFY)
                    if due:
                        yolo_pending[i] = yres
                        to_classify.append(i)
                        continue
                    if v.rejected:
                        continue                          # đã bị bác: giữ ẩn, không để nhãn YOLO9 làm nó "sống lại" ở khung không kiểm tra
                results[i] = yres
                _update_verdict(v, yres, r.reasons, note)
                continue
            if v.rejected:
                due = regular and step % config.REJECT_RECHECK == 0
            elif v.settled:
                due = regular and step % config.SETTLE_RECHECK == 0
            else:
                due = regular or v.n < config.FAST_START_CLASSIFY
            if due:
                to_classify.append(i)
        if to_classify:
            out = self.classifier.predict_batch([rects[i].image for i in to_classify])
            for i, res in zip(to_classify, out):
                if i in yolo_pending:
                    res = _crosscheck(yolo_pending[i], res)
                results[i] = res
                _update_verdict(verdicts[i], res, rects[i].reasons, notes[i])
            for i, yres in yolo_pending.items():          # Classifier không trả đủ kết quả: giữ nhãn YOLO9, không để tờ mất kết quả
                if results[i] is None:
                    results[i] = yres
                    _update_verdict(verdicts[i], yres, rects[i].reasons, notes[i])
        t3 = time.perf_counter()

        keep = [i for i in range(len(notes))
                if not (self.hide_not_money and verdicts[i].rejected)][: self.max_notes]
        self.debug = [dict(corners=notes[i].corners, score=notes[i].score,
                           label=results[i].label if results[i] else None,
                           conf=results[i].confidence if results[i] else None,
                           hidden=i not in keep) for i in range(len(notes))]
        dets = [Detection(notes[i], rects[i], results[i]) for i in keep]
        timings = {
            "detect_ms": (t1 - t0) * 1000.0,
            "rectify_ms": (t2 - t1) * 1000.0,
            "classify_ms": (t3 - t2) * 1000.0,
            "hidden": len(notes) - len(keep),
        }
        return dets, timings