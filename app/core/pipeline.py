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
    )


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
    label: str = ""         # nhãn chắc chắn gần nhất
    streak: int = 0         # số lần liên tiếp cùng nhãn chắc chắn
    last: int = 0           # số thứ tự khung lần cuối thấy

    @property
    def rejected(self) -> bool:
        return self.nm >= config.NOT_MONEY_CONFIRM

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
                 classify_every: int = config.CLASSIFY_EVERY):
        self.classifier = classifier
        self.max_notes = max_notes
        if detector is None:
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
            detector = create_detector(config.DETECTOR_KIND, params=params, max_notes=max_notes + config.DETECT_EXTRA)
        self.detector = detector
        self.detector_kind = "yolo" if isinstance(self.detector, YoloNoteDetector) else "classic"
        self.classify_every = max(1, int(classify_every))
        self.hide_not_money = config.HIDE_NOT_MONEY
        self.use_roi = False if self.detector_kind == "yolo" else config.USE_ROI
        self.roi_box = config.ROI_BOX
        self._gate = _MotionGate()
        self._last_n = 0                   # số vật bộ tìm trả về ở khung trước (0 = đang rảnh)
        self._frame_no = 0
        self._verdicts: list[_Verdict] = []
        self.debug: list[dict] = []        # ứng viên khung gần nhất (kể cả bị ẩn) — cho tools/debug_detect.py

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

        # Phân loại: tới lượt, hoặc vật còn mới (cần kết quả nhanh). Vật đã ẩn / đã chắc chắn chỉ kiểm tra lại thưa.
        to_classify = []
        for i, (r, v) in enumerate(zip(rects, verdicts)):
            if "too_small" in r.reasons:
                continue
            if v.rejected:
                due = regular and step % config.REJECT_RECHECK == 0
            elif v.settled:
                due = regular and step % config.SETTLE_RECHECK == 0
            else:
                due = regular or v.n < config.FAST_START_CLASSIFY
            if due:
                to_classify.append(i)
        results: list[ClassifyResult | None] = [None] * len(notes)
        if to_classify:
            out = self.classifier.predict_batch([rects[i].image for i in to_classify])
            for i, res in zip(to_classify, out):
                results[i] = res
                v = verdicts[i]
                v.n += 1
                sure_not_money = (
                    res.status == "not_money"
                    and res.confidence >= config.HIDE_NOT_MONEY_CONF
                    and not (res.runner_up[1] >= 0.25 and res.confidence < 0.70)
                )
                v.nm = v.nm + 1 if sure_not_money else 0
                votable = not any(r in config.NO_VOTE_REASONS for r in rects[i].reasons)   # khung bị bỏ phiếu thì không tính
                if res.status == "ok" and res.confidence >= config.SETTLE_CONF and votable:
                    v.streak = v.streak + 1 if res.label == v.label else 1
                    v.label = res.label
                else:
                    v.streak, v.label = 0, ""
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