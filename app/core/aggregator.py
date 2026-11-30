"""Theo dõi từng tờ qua các khung hình, bỏ phiếu mệnh giá, chống nhảy số, chốt lượt đóng góp khi tờ vào khe.

Hợp đồng:
    update(list[Detection], frame) -> FrameState
    FrameState.tracks: list[TrackView] (trái -> phải) với status:
        'stable'    mệnh giá đã chốt bằng bỏ phiếu
        'uncertain' chưa chốt được
        'warning'   đang có cảnh báo (sát mép), chưa chốt
    FrameState.donated_total / donation_count: tổng quyên góp tích luỹ (chỉ cộng khi tờ vào khe).
    FrameState.n_waiting: số tờ đã nhận diện, đang chờ bỏ vào khe.
Tờ mất tạm thời <= MAX_MISSED_FRAMES khung vẫn được giữ.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np

from app import config
from app.core.pipeline import Detection

UNCERTAIN_KEY = "?"
STATUS_STABLE = "stable"
STATUS_NOT_MONEY = "not_money"
STATUS_UNCERTAIN = "uncertain"
STATUS_WARNING = "warning"
COUNTED = (STATUS_STABLE,)


@dataclass(frozen=True)
class Donation:
    seq: int
    track_id: int
    label: str | None          # None = lúc vào khe chưa nhận diện được (cần người kiểm tra)
    value: int                 # 0 nếu label là None
    confidence: float
    t: float                   # time.time() lúc vào khe
    total_after: int           # tổng quyên góp tích luỹ sau lượt này
    review: bool               # True = cần nhân viên kiểm tra
    corners: np.ndarray = field(repr=False, compare=False)
    snapshot: np.ndarray | None = field(default=None, repr=False, compare=False)
    snapshot_file: str = ""


@dataclass
class _Track:
    id: int
    box: tuple[float, float, float, float]
    corners: np.ndarray
    reasons: tuple[str, ...] = ()
    history: deque = field(default_factory=lambda: deque(maxlen=config.HISTORY_LEN))
    missed: int = 0
    age: int = 1
    guess: str | None = None        # nhãn dự đoán của khung gần nhất (để hiển thị gợi ý)
    guess_conf: float = 0.0
    locked: str | None = None       # nhãn đã khoá, giữ suốt lượt
    conflict: int = 0               # số phiếu liên tiếp trái với nhãn đã khoá
    angle: float | None = None      # hướng cạnh dài ở khung trước (độ, mod 180)
    in_slot: int = 0                # số khung liên tiếp tâm tờ nằm trong khe
    last_in: bool = False           # khung thấy gần nhất có nằm trong khe không
    counted: bool = False           # đã cộng vào quyên góp (mỗi tờ một lần)
    snap: np.ndarray | None = None  # khung hình gần nhất thấy tờ (để chụp ảnh nhật ký)


@dataclass(frozen=True)
class TrackView:
    id: int
    box: tuple[float, float, float, float]
    corners: np.ndarray = field(repr=False, compare=False)
    label: str | None          # nhãn đã chốt; None nếu chưa chốt
    value: int                 # mệnh giá (0 nếu chưa chốt)
    status: str
    confidence: float          # tỉ lệ đồng thuận trong cửa sổ bỏ phiếu (0..1)
    reasons: tuple[str, ...]
    visible: bool              # False = đang mất tạm thời
    guess: str | None
    guess_conf: float
    donated: bool = False      # đã cộng vào quyên góp


@dataclass(frozen=True)
class FrameState:
    tracks: list[TrackView]
    n_waiting: int             # số tờ đã chốt mệnh giá, chưa bỏ vào khe
    donated_total: int = 0     # TỔNG QUYÊN GÓP tích luỹ
    donation_count: int = 0
    new_donations: tuple = ()  # các lượt vừa chốt ở khung này


def _poly_iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float32), b.astype(np.float32)
    inter, _ = cv2.intersectConvexConvex(a, b)
    union = cv2.contourArea(a) + cv2.contourArea(b) - inter
    return float(inter / union) if union > 0 else 0.0


class Aggregator:
    def __init__(self):
        self._tracks: list[_Track] = []
        self._next_id = 1
        self._slot: np.ndarray | None = None   # vùng khe (khoá sau lần đặt đầu tiên)
        self._donated_total = 0                # KHÔNG xoá trong reset()
        self._donation_count = 0
        self.state: FrameState = self._build_state()

    # ------------------------------------------------------------------ API
    def update(self, detections: Sequence[Detection], frame: np.ndarray | None = None) -> FrameState:
        matches = self._match(detections)
        matched_t = {ti for ti, _ in matches}
        matched_d = {di for _, di in matches}

        for ti, di in matches:
            t = self._tracks[ti]
            t.missed = 0
            t.age += 1
            self._apply(t, detections[di])
            t.snap = frame
        for ti, t in enumerate(self._tracks):
            if ti not in matched_t:
                t.missed += 1
        # tờ đã cộng mà mất dấu thì bỏ ngay: không để dính sang tờ kế tiếp
        self._tracks = [t for t in self._tracks
                        if t.missed <= (config.MAX_MISSED_LOCKED if t.locked else config.MAX_MISSED_FRAMES)
                        and not (t.counted and t.missed)]
        for di, d in enumerate(detections):
            if di not in matched_d:
                t = _Track(self._next_id, d.box, d.corners)
                self._next_id += 1
                self._apply(t, d)
                t.snap = frame
                self._tracks.append(t)

        self.state = self._build_state(self._check_slot())
        return self.state

    def reset(self) -> None:
        """Xoá các track đang theo dõi. KHÔNG xoá tổng quyên góp và vùng khe."""
        self._tracks = []
        self.state = self._build_state()

    # ------------------------------------------------------------ khe quyên góp
    @property
    def slot(self) -> np.ndarray | None:
        return self._slot

    def set_slot(self, points) -> None:
        """Đặt vùng khe (>= 3 điểm, pixel của khung gốc). Chỉ đặt được MỘT lần, khoá tới khi chạy lại chương trình."""
        if self._slot is not None:
            raise RuntimeError("Vùng khe đã khoá; muốn đổi phải chạy lại chương trình")
        pts = np.asarray(points, np.float32).reshape(-1, 2)
        if len(pts) < 3 or cv2.contourArea(pts) <= 0:
            raise ValueError("Vùng khe cần ít nhất 3 điểm không thẳng hàng")
        self._slot = pts

    def _in_slot(self, corners: np.ndarray) -> bool:
        c = np.asarray(corners, np.float32).mean(axis=0)
        return cv2.pointPolygonTest(self._slot, (float(c[0]), float(c[1])), True) >= -config.SLOT_MARGIN_PX

    def _check_slot(self) -> tuple[Donation, ...]:
        """Tờ nào vừa được bỏ vào khe thì chốt một lượt. Mỗi track chỉ cộng một lần."""
        if self._slot is None:
            return ()
        out = []
        for t in self._tracks:
            if t.counted:
                continue
            if t.missed == 0:
                t.last_in = self._in_slot(t.corners)
                t.in_slot = t.in_slot + 1 if t.last_in else 0
            if t.age < config.SLOT_MIN_AGE:
                continue
            if config.SLOT_MODE == "tray":           # tờ nằm trong vùng khay đủ lâu
                hit = t.in_slot >= config.SLOT_DWELL_FRAMES
            else:                                    # "drop": tờ biến mất ngay tại khe = đã rơi xuống thùng
                hit = t.missed == config.SLOT_LOST_FRAMES and t.last_in
            if not hit:
                continue
            v = self._view(t)
            known = v.status in COUNTED
            if v.status == STATUS_NOT_MONEY or (not known and config.SLOT_MODE == "tray"):
                continue                             # vật lạ không tính; (tray) chưa chốt nhãn thì chờ tiếp
            out.append(self._commit(t, v, known))
        return tuple(out)

    def _commit(self, t: _Track, v: TrackView, known: bool) -> Donation:
        t.counted = True
        value = v.value if known else 0              # chưa nhận diện: vẫn ghi lượt, value 0, đánh dấu review
        self._donated_total += value
        self._donation_count += 1
        return Donation(self._donation_count, t.id, v.label if known else None, value, v.confidence,
                        time.time(), self._donated_total, not known, t.corners.copy(), t.snap)

    # ------------------------------------------------------------ nội bộ
    def _apply(self, t: _Track, d: Detection) -> None:
        v = d.corners[1] - d.corners[0]
        ang = float(np.degrees(np.arctan2(v[1], v[0]))) % 180.0
        fast = False
        if t.angle is not None:
            da = abs(ang - t.angle)
            fast = min(da, 180.0 - da) > config.ROT_SKIP_DEG
        t.angle = ang
        t.box, t.corners, t.reasons = d.box, d.corners, d.reasons
        res = d.result
        if res is not None:
            t.guess, t.guess_conf = res.label, res.confidence
        if res is None or fast or any(r in config.NO_VOTE_REASONS for r in d.reasons):
            return
        key = res.label if res.status in ("ok", "not_money") else UNCERTAIN_KEY
        t.history.append((key, max(config.VOTE_WEIGHT_MIN, d.rect.quality)))
        label, share = self._decide(t)
        if label is None or share < config.LOCK_RATIO:
            return
        if t.locked is None:
            t.locked = label
        elif label == t.locked:
            t.conflict = 0
        else:
            t.conflict += 1
            if t.conflict >= config.LOCK_OVERRIDE_VOTES:
                t.locked, t.conflict = label, 0

    def _match(self, dets: Sequence[Detection]) -> list[tuple[int, int]]:
        pairs = []
        for ti, t in enumerate(self._tracks):
            if t.counted and t.missed:                      # tờ đã cộng và đang mất dấu: không ghép với tờ mới
                continue
            long_side = max(t.box[2] - t.box[0], t.box[3] - t.box[1], 1.0)
            tc = np.array([(t.box[0] + t.box[2]) / 2, (t.box[1] + t.box[3]) / 2])
            t_area = cv2.contourArea(t.corners.astype(np.float32))
            max_dist = (config.TRACK_MAX_CENTER_DIST_LOST if t.locked and t.missed > 0
                        else config.TRACK_MAX_CENTER_DIST)
            for di, d in enumerate(dets):
                iou = _poly_iou(t.corners, d.corners)
                if iou >= config.TRACK_MIN_IOU:
                    pairs.append((1.0 + iou, ti, di))
                    continue
                d_area = cv2.contourArea(d.corners.astype(np.float32))
                if not (0.5 <= d_area / max(t_area, 1.0) <= 2.0):       # cùng cỡ mới ghép
                    continue
                dc = np.array([(d.box[0] + d.box[2]) / 2, (d.box[1] + d.box[3]) / 2])
                dist = float(np.linalg.norm(tc - dc)) / long_side
                if dist <= max_dist:
                    pairs.append((1.0 - dist / max_dist, ti, di))
        pairs.sort(key=lambda p: -p[0])
        used_t, used_d, out = set(), set(), []
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            out.append((ti, di))
        return out

    @staticmethod
    def _decide(t: _Track) -> tuple[str | None, float]:
        if len(t.history) < config.MIN_VOTES:
            return None, 0.0
        weights: dict[str, float] = {}
        for key, w in t.history:
            weights[key] = weights.get(key, 0.0) + w
        total = sum(weights.values())
        key, w = max(weights.items(), key=lambda kv: kv[1])
        share = w / total if total > 0 else 0.0
        if key == UNCERTAIN_KEY or share < config.CONSENSUS_RATIO:
            return None, share
        return key, share

    def _view(self, t: _Track) -> TrackView:
        warnings = [r for r in t.reasons if r in config.WARNING_REASONS]
        label, share = self._decide(t)
        if t.locked:
            label, share, warnings = t.locked, max(share, config.LOCK_RATIO), []
        if warnings:
            status, value = STATUS_WARNING, 0
        elif label is None:
            status, value = STATUS_UNCERTAIN, 0
        elif label == config.NOT_MONEY_CLASS:
            status, value = STATUS_NOT_MONEY, 0
        else:
            status, value = STATUS_STABLE, config.class_to_value(label)
        return TrackView(t.id, t.box, t.corners, label, value, status, share, t.reasons,
                         t.missed == 0, t.guess, t.guess_conf, t.counted)

    def _build_state(self, new: tuple = ()) -> FrameState:
        views = sorted((self._view(t) for t in self._tracks), key=lambda v: v.box[0])
        views = [v for v in views if v.status != STATUS_NOT_MONEY]      # không đưa vật "không phải tiền" ra giao diện
        waiting = [v for v in views if v.status in COUNTED and not v.donated]
        return FrameState(views, len(waiting), self._donated_total, self._donation_count, new)