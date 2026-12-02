"""Theo dõi từng tờ qua các khung hình, bỏ phiếu mệnh giá, chống nhảy số, và ghi "lượt" mỗi lần khách đưa tiền.

Hợp đồng:
    update(list[Detection], frame) -> FrameState
    FrameState.tracks: list[TrackView] (trái -> phải) với status:
        'stable'    mệnh giá đã chốt bằng bỏ phiếu
        'uncertain' chưa chốt được
        'warning'   đang có cảnh báo (sát mép), chưa chốt
    FrameState.total: tổng tiền các tờ 'stable' đang trong khung.
    FrameState.new_turns: các lượt vừa được ghi ở khung này.

Lượt = một lần khách đưa tiền:
    - Tập tờ trong khung giữ nguyên TOTAL_STABLE_FRAMES khung -> ghi một lượt kèm khung hình lúc đó
      (có tờ chưa chắc thì chờ lâu hơn, UNSURE_STABLE_FRAMES, rồi ghi lượt với cờ "cần kiểm tra").
    - Trong cùng lượt mà có THÊM tờ (tập tờ lớn dần) -> ghi bản cập nhật rev+1 của CÙNG lượt.
      Tờ chỉ rời đi thì không ghi gì.
    - Không còn tờ nào trong khung RELEASE_FRAMES khung -> lượt kết thúc, bỏ mọi track còn giữ lại
      (để tờ của khách sau không bị dính vào nhãn của khách trước).
Tờ mất tạm thời <= MAX_MISSED_FRAMES khung vẫn được giữ nên tổng không nhảy.

Tờ CÒN hay ĐÃ BỎ RA (khi bộ tìm không thấy tờ nữa):
    Mỗi tờ lưu một ảnh thu nhỏ lúc còn thấy rõ. Khi mất dấu, so ảnh đó với ĐÚNG vùng cũ trên khung mới (NCC):
      - còn khớp   -> tờ vẫn ở đó (bị ngón tay che / bộ tìm chớp tắt): giữ, vẫn cộng tiền          (presence = "covered")
      - không khớp -> tay đã rút tờ đi / tờ đã bỏ ra: sau GONE_FRAMES khung thì xoá khỏi tổng ngay    (FrameState.released)
    Khi tờ đang được thấy: presence = "held" (có tay / đang di chuyển) hoặc "placed" (nằm yên, không có tay).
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
class TurnNote:
    value: int                 # 0 = tờ chưa chắc
    confidence: float
    corners: np.ndarray = field(repr=False, compare=False)


@dataclass(frozen=True)
class Turn:
    turn: int                  # số lượt (mỗi lần khách đưa tiền)
    rev: int                   # bản cập nhật trong cùng lượt (1 = lần đầu)
    notes: tuple[TurnNote, ...]
    total: int                 # tổng các tờ đã chắc ở bản này
    t: float                   # time.time()
    snapshot: np.ndarray | None = field(default=None, repr=False, compare=False)
    snapshot_file: str = ""

    @property
    def n_unsure(self) -> int:
        return sum(1 for n in self.notes if n.value == 0)

    @property
    def review(self) -> bool:  # có tờ chưa chắc: quản lý nên xem ảnh
        return self.n_unsure > 0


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
    source: str = "classic"         # nguồn detector ("classic" | "yolo" | "yolo9")
    thumb: np.ndarray | None = field(default=None, repr=False)   # ảnh thu nhỏ đã chuẩn hoá lúc còn thấy rõ (kiểm tra tờ còn ở đó không)
    verified: bool = False          # đang mất dấu nhưng ảnh vùng cũ vẫn khớp -> tờ vẫn ở đó
    gone: int = 0                   # số khung liên tiếp mất dấu VÀ ảnh vùng cũ không còn khớp
    contact: float = 0.0            # độ tiếp xúc tay (trung bình trượt)
    speed: float = 0.0              # tốc độ tâm tờ (px/khung, trung bình trượt)
    held: bool = False              # đang được cầm (có tay hoặc đang di chuyển)


@dataclass
class _OpenTurn:
    no: int
    ids: frozenset                  # các track đã thuộc lượt (bản lớn nhất)
    rev: int
    sig: tuple                      # chữ ký của bản đã ghi gần nhất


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
    disputed: bool = False     # đã khoá nhãn nhưng đang có phiếu trái chiều (chưa nên tin)
    presence: str = "placed"   # "held" đang cầm | "placed" nằm yên | "covered" mất dấu nhưng vẫn ở đó | "lost" mất dấu chưa rõ
    held: bool = False         # đang được cầm trên tay


@dataclass(frozen=True)
class FrameState:
    tracks: list[TrackView]
    total: int                 # tổng các tờ 'stable' đang trong khung
    n_sure: int                # số tờ đã chắc
    n_unsure: int              # số tờ chưa chắc (uncertain / warning / đang bị nghi nhầm)
    stable: bool               # tập tờ đã giữ nguyên đủ số khung (lượt đã được ghi)
    turn_no: int = 0           # số lượt đang mở (0 = chưa có)
    turn_count: int = 0        # số lượt đã ghi kể từ lúc mở app
    session_total: int = 0     # tổng các lượt đã ghi (mỗi lượt lấy bản cập nhật mới nhất)
    new_turns: tuple = ()      # các lượt vừa ghi ở khung này
    released: tuple = ()       # id các tờ vừa ĐƯỢC BỎ RA / rút khỏi khung ở khung này (đã xoá khỏi tổng)
    n_held: int = 0            # số tờ đang được cầm trên tay


def _poly_iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float32), b.astype(np.float32)
    inter, _ = cv2.intersectConvexConvex(a, b)
    union = cv2.contourArea(a) + cv2.contourArea(b) - inter
    return float(inter / union) if union > 0 else 0.0


def _box_iou_ios(
    a: tuple[float, float, float, float], b: tuple[float, float, float, float]
) -> tuple[float, float]:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0, 0.0
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = aa + ab - inter
    min_area = min(aa, ab)
    return (float(inter / union) if union > 0.0 else 0.0), (float(inter / min_area) if min_area > 0.0 else 0.0)


_THUMB = 32


def _thumb(frame: np.ndarray, corners: np.ndarray) -> np.ndarray | None:
    """Ảnh xám 32x32 nắn theo 4 góc, đã trừ trung bình và chia chuẩn (để NCC = tích vô hướng)."""
    try:
        dst = np.array([[0, 0], [2 * _THUMB - 1, 0], [2 * _THUMB - 1, 2 * _THUMB - 1], [0, 2 * _THUMB - 1]], np.float32)
        m = cv2.getPerspectiveTransform(np.asarray(corners, np.float32), dst)
        big = cv2.warpPerspective(frame, m, (2 * _THUMB, 2 * _THUMB), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        g = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, (_THUMB, _THUMB), interpolation=cv2.INTER_AREA).astype(np.float32)
    except cv2.error:
        return None
    g -= g.mean()
    n = float(np.linalg.norm(g))
    return None if n < 1e-3 else (g / n).ravel()          # vùng phẳng (không hoa văn) -> không dùng để so


class Aggregator:
    def __init__(self):
        self._tracks: list[_Track] = []
        self._next_id = 1
        self._empty_frames = 0
        self._stable_frames = 0
        self._last_sig: tuple | None = None
        self._stable = False
        self._turn: _OpenTurn | None = None
        self._turn_no = 0
        self._turn_totals: dict[int, int] = {}       # số lượt -> tổng của bản mới nhất (KHÔNG xoá trong reset())
        self.state: FrameState = self._build_state([], ())

    # ------------------------------------------------------------------ API
    def update(self, detections: Sequence[Detection], frame: np.ndarray | None = None) -> FrameState:
        matches = self._match(detections)
        matched_t = {ti for ti, _ in matches}
        matched_d = {di for _, di in matches}

        for ti, di in matches:
            t = self._tracks[ti]
            t.missed = 0
            t.verified, t.gone = False, 0
            t.age += 1
            self._apply(t, detections[di])
            self._save_thumb(t, detections[di], frame)
        for ti, t in enumerate(self._tracks):
            if ti not in matched_t:
                t.missed += 1
                self._check_presence(t, frame)
        released = tuple(t.id for t in self._tracks if self._expired(t) and t.gone >= config.GONE_FRAMES)
        self._tracks = [t for t in self._tracks if not self._expired(t)]
        for di, d in enumerate(detections):
            if di not in matched_d:
                t = _Track(self._next_id, d.box, d.corners)
                self._next_id += 1
                self._apply(t, d)
                self._save_thumb(t, d, frame)
                self._tracks.append(t)

        self._dedupe_tracks()

        visible = any(t.missed == 0 or t.verified for t in self._tracks)
        self._empty_frames = 0 if visible else self._empty_frames + 1
        if self._empty_frames >= config.RELEASE_FRAMES:    # tiền đã rời khung: hết lượt
            self._tracks, self._turn = [], None
            self._stable_frames, self._last_sig, self._stable = 0, None, False
        views = self._views()
        new = self._advance(views, frame)
        self.state = self._build_state(views, new, released)
        return self.state

    def reset(self) -> None:
        """Xoá các track đang theo dõi và lượt đang mở. KHÔNG xoá các lượt đã ghi (tổng của phiên)."""
        self._tracks, self._turn = [], None
        self._empty_frames, self._stable_frames, self._last_sig, self._stable = 0, 0, None, False
        self.state = self._build_state([], ())

    # ------------------------------------------------------------ tờ còn hay đã bỏ ra
    @staticmethod
    def _save_thumb(t: _Track, d: Detection, frame: np.ndarray | None) -> None:
        """Lưu ảnh mẫu của tờ khi nó rõ và ít bị che (ảnh mẫu bị che sẽ làm phép so sai)."""
        if frame is None or not config.PRESENCE_CHECK or d.rect.occlusion >= 0.5 or "blur" in d.reasons:
            return
        th = _thumb(frame, t.corners)
        if th is not None:
            t.thumb = th

    @staticmethod
    def _check_presence(t: _Track, frame: np.ndarray | None) -> None:
        """Tờ đang mất dấu: so ảnh mẫu với đúng vùng cũ để biết tờ vẫn ở đó hay đã bị bỏ ra."""
        t.verified = False
        if frame is None or not config.PRESENCE_CHECK or t.thumb is None:
            return
        cur = _thumb(frame, t.corners)
        if cur is None:                                   # vùng cũ giờ trơn phẳng (nền/tường): không còn hoa văn tờ tiền
            t.gone += 1
            return
        ncc = float(np.dot(cur, t.thumb))
        if ncc >= config.PRESENT_NCC:
            t.verified, t.gone = True, 0
        elif ncc < config.GONE_NCC:
            t.gone += 1                                   # vùng đã đổi: tay rút tờ đi / tờ đã bỏ ra
        # khoảng giữa: chưa rõ, không đổi bộ đếm

    @staticmethod
    def _expired(t: _Track) -> bool:
        if t.missed == 0:
            return False
        legacy = t.missed > (config.MAX_MISSED_LOCKED if t.locked else config.MAX_MISSED_FRAMES)
        if config.PRESENCE_CHECK and t.thumb is not None:
            if t.verified:                                # vẫn ở đó (bị che): giữ lâu, chặn trên bằng 2 lần MAX_MISSED_LOCKED
                return t.missed > 2 * config.MAX_MISSED_LOCKED
            if t.gone >= config.GONE_FRAMES:              # ảnh không còn khớp: ĐÃ BỎ RA
                return True
        return legacy

    # ------------------------------------------------------------ lượt
    def _advance(self, views: list[TrackView], frame: np.ndarray | None) -> tuple[Turn, ...]:
        """Cập nhật bộ đếm ổn định; ghi lượt khi tập tờ vừa đủ ổn định."""
        grace = {t.id for t in self._tracks if t.missed <= config.PRESENT_GRACE_FRAMES or t.verified}
        present = [v for v in views if v.id in grace]       # tờ đang có mặt (cho phép chớp tắt vài khung)
        sure_ids = {v.id for v in present if v.status in COUNTED and not v.disputed}
        n_unsure = len(present) - len(sure_ids)
        sig = (tuple(sorted(v.value for v in present if v.id in sure_ids)), n_unsure)
        if present:
            self._stable_frames = self._stable_frames + 1 if sig == self._last_sig else 1
        else:
            self._stable_frames = 0
        self._last_sig = sig
        total_preview = sum(v.value for v in present if v.id in sure_ids)
        need = config.UNSURE_STABLE_FRAMES if n_unsure else config.TOTAL_STABLE_FRAMES
        allow_log = total_preview > 0 or config.LOG_ZERO_TURNS
        self._stable = bool(present) and self._stable_frames >= need and allow_log
        if not present or self._stable_frames != need or not allow_log:
            return ()

        ids = frozenset(v.id for v in present)
        cur = self._turn
        if cur is not None and ids < cur.ids:                # chỉ có tờ rời đi: không phải sự kiện mới
            return ()
        if cur is not None and ids >= cur.ids:               # thêm tờ (hoặc đổi nội dung) trong cùng lượt
            if ids == cur.ids and sig == cur.sig:            # chớp tắt rồi quay lại y nguyên: không ghi lại
                return ()
            no, rev = cur.no, cur.rev + 1
        else:                                                # lượt mới
            self._turn_no += 1
            no, rev = self._turn_no, 1
        self._turn = _OpenTurn(no, ids, rev, sig)
        notes = tuple(TurnNote(v.value if v.id in sure_ids else 0, v.confidence, v.corners.copy()) for v in present)
        total = sum(n.value for n in notes)
        self._turn_totals[no] = total
        return (Turn(no, rev, notes, total, time.time(), frame),)

    # ------------------------------------------------------------ nội bộ
    def _apply(self, t: _Track, d: Detection) -> None:
        v = d.corners[1] - d.corners[0]
        ang = float(np.degrees(np.arctan2(v[1], v[0]))) % 180.0
        fast = False
        if t.angle is not None:
            da = abs(ang - t.angle)
            fast = min(da, 180.0 - da) > config.ROT_SKIP_DEG
        t.angle = ang
        dist = float(np.hypot((d.box[0] + d.box[2]) / 2 - (t.box[0] + t.box[2]) / 2,
                              (d.box[1] + d.box[3]) / 2 - (t.box[1] + t.box[3]) / 2)) if t.age > 1 else 0.0
        t.speed = 0.5 * t.speed + 0.5 * dist
        t.contact = 0.6 * t.contact + 0.4 * float(d.note.hand_contact)
        t.held = t.contact >= config.HELD_CONTACT or t.speed >= config.HELD_MOTION_PX
        t.box, t.corners, t.reasons = d.box, d.corners, d.reasons
        t.source = d.note.source
        res = d.result
        if res is not None:
            t.guess, t.guess_conf = res.label, res.confidence
        if res is None or fast or any(r in config.NO_VOTE_REASONS for r in d.reasons):
            return
        if t.locked is not None and res.status == "not_money" and res.confidence >= config.HIDE_NOT_MONEY_CONF:
            t.conflict += 2
            if t.conflict >= config.LOCK_OVERRIDE_VOTES:
                t.locked, t.conflict = None, 0
                t.history.clear()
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
            long_side = max(t.box[2] - t.box[0], t.box[3] - t.box[1], 1.0)
            tc = np.array([(t.box[0] + t.box[2]) / 2, (t.box[1] + t.box[3]) / 2])
            t_area = cv2.contourArea(t.corners.astype(np.float32))
            max_dist = (config.TRACK_MAX_CENTER_DIST_LOST if t.locked and t.missed > 0
                        else config.TRACK_MAX_CENTER_DIST)
            for di, d in enumerate(dets):
                iou = _poly_iou(t.corners, d.corners)
                # Tránh tờ mới khác mệnh giá (YOLO9 chắc chắn) bị ghép nhầm vào track đã khóa cũ vừa dời đi
                if (
                    t.locked is not None
                    and d.note.cls_name is not None
                    and d.note.cls_name != t.locked
                    and d.note.score >= 0.55
                    and iou < 0.45
                ):
                    continue
                cls_bonus = 0.15 if (d.note.cls_name is not None and (t.locked or t.guess) == d.note.cls_name) else 0.0
                if iou >= config.TRACK_MIN_IOU:
                    pairs.append((1.0 + iou + cls_bonus, ti, di))
                    continue
                if t.locked and d.result is not None and d.result.label != t.locked \
                        and d.result.status in ("ok", "not_money") and d.result.confidence >= config.LOCK_REMATCH_CONF:
                    continue                                            # vật mới được phân loại KHÁC nhãn đã khoá: không phải tờ này
                d_area = cv2.contourArea(d.corners.astype(np.float32))
                area_lo, area_hi = (0.50, 2.0) if (t.locked and t.missed == 0) else ((0.65, 1.55) if t.locked else (0.5, 2.0))
                if not (area_lo <= d_area / max(t_area, 1.0) <= area_hi):       # cùng cỡ mới ghép
                    continue
                dc = np.array([(d.box[0] + d.box[2]) / 2, (d.box[1] + d.box[3]) / 2])
                dist = float(np.linalg.norm(tc - dc)) / long_side
                if dist <= max_dist:
                    pairs.append((1.0 - dist / max_dist + cls_bonus, ti, di))
        pairs.sort(key=lambda p: -p[0])
        used_t, used_d, out = set(), set(), []
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            out.append((ti, di))
        return out

    def _dedupe_tracks(self) -> None:
        """Loại bỏ track bóng ma (đã mất nhưng đè lên track đang thấy) và track đúp trùng cùng 1 tờ tiền."""
        if len(self._tracks) < 2:
            return
        ordered = sorted(
            self._tracks,
            key=lambda t: (t.missed > 0, t.locked is None, -t.age, t.id),
        )
        kept: list[_Track] = []
        for t in ordered:
            t_lbl = t.locked or t.guess
            if t_lbl == config.NOT_MONEY_CLASS:
                t_lbl = None
            dup = False
            for k in kept:
                iou, ios = _box_iou_ios(t.box, k.box)
                if k.missed == 0 and t.missed > 0 and (iou >= 0.35 or ios >= 0.72):
                    dup = True
                    break
                if k.source == "yolo9" and t.source == "yolo9":
                    k_lbl = k.locked or k.guess
                    if k_lbl == config.NOT_MONEY_CLASS:
                        k_lbl = None
                    same_lbl = bool(t_lbl and k_lbl and t_lbl == k_lbl)
                    if iou >= config.YOLO9_CROSS_CLASS_IOU or (
                        same_lbl and (iou >= config.YOLO9_IOU or ios >= config.YOLO9_SAME_CLASS_IOS)
                    ):
                        dup = True
                        break
            if not dup:
                kept.append(t)
        self._tracks = kept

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
        conf_out = (
            (float(t.guess_conf) if (t.guess and t.guess != config.NOT_MONEY_CLASS) else 0.0)
            if status in (STATUS_UNCERTAIN, STATUS_WARNING)
            else share
        )
        if t.missed == 0:
            presence = "held" if t.held else "placed"
        else:
            presence = "covered" if t.verified else "lost"
        return TrackView(t.id, t.box, t.corners, label, value, status, conf_out, t.reasons,
                         t.missed == 0, t.guess, t.guess_conf, bool(t.locked and t.conflict),
                         presence, bool(t.held and t.missed == 0))

    def _views(self) -> list[TrackView]:
        views = sorted((self._view(t) for t in self._tracks), key=lambda v: v.box[0])
        return [v for v in views if v.status != STATUS_NOT_MONEY]      # không đưa vật "không phải tiền" ra giao diện

    def _build_state(self, views: list[TrackView], new: tuple, released: tuple = ()) -> FrameState:
        sure = [v for v in views if v.status in COUNTED]
        return FrameState(views, sum(v.value for v in sure), len(sure), len(views) - len(sure), self._stable,
                          self._turn.no if self._turn else 0, len(self._turn_totals),
                          sum(self._turn_totals.values()), new, released, sum(1 for v in views if v.held))