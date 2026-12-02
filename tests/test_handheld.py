"""Kiểm thử các sửa cho cảnh CẦM NHIỀU TỜ trên tay (xem docs/HANDHELD_FIX.md).

Chạy:  python -m pytest tests/test_handheld.py    (hoặc import và gọi từng hàm test_*)
Các test hồi quy trên ảnh thật (tests/data/handheld_*.jpg) dùng model trong models/ và tự bỏ qua nếu thiếu model.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from app import config
from app.core.aggregator import Aggregator
from app.core.classifier import ClassifyResult
from app.core.note_detector import ClassicNoteDetector, ClassicParams, NoteDetection
from app.core.pipeline import Detection, Pipeline, _crosscheck
from app.core.rectify import RectifiedNote

DATA = Path(__file__).parent / "data"
W, H = 640, 360
_rng = np.random.default_rng(1)
NOTE_TEX = cv2.GaussianBlur(_rng.integers(0, 255, (60, 120, 3)).astype(np.uint8), (0, 0), 1.2)


# ----------------------------------------------------------------------------- dựng cảnh / phát hiện giả
def _scene(show: bool, x: int = 200, y: int = 120) -> np.ndarray:
    bg = np.full((H, W, 3), 170, np.uint8)
    if show:
        bg[y:y + 120, x:x + 240] = cv2.resize(NOTE_TEX, (240, 120), interpolation=cv2.INTER_LINEAR)
    return bg


def _det(x: int, y: int, label="50000", conf=0.95, source="yolo", cls_name=None, in_face=0.0) -> Detection:
    x1, y1, x2, y2 = x, y, x + 239, y + 119
    corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
    note = NoteDetection((x1, y1, x2, y2), corners, np.ones(4, np.float32), 0.9, 0.0, source, None, cls_name, in_face)
    rect = RectifiedNote(np.zeros((224, 224, 3), np.uint8), 100.0, 0.15, 0.0, (), 0.9)
    status = "not_money" if label == config.NOT_MONEY_CLASS else ("ok" if conf >= config.CONF_THRESHOLD else "uncertain")
    value = config.class_to_value(label) if status == "ok" else 0
    return Detection(note, rect, ClassifyResult(label, conf, status, value, ("10000", 0.02), np.zeros(10, np.float32)))


def _run(frames):
    agg = Aggregator()
    totals, released = [], []
    for frame, dets in frames:
        st = agg.update(dets, frame)
        totals.append(st.total)
        released += list(st.released)
    return agg, totals, released, st


# ----------------------------------------------------------------------------- tờ còn hay đã bỏ ra
def test_note_removed_clears_total_within_few_frames():
    frames = [(_scene(True), [_det(200, 120)]) for _ in range(25)] + [(_scene(False), []) for _ in range(30)]
    _, totals, released, _ = _run(frames)
    assert totals[24] == 50000
    assert totals[25 + config.GONE_FRAMES + 1] == 0, "tờ đã rút đi phải biến khỏi tổng trong vài khung"
    assert len(released) == 1


def test_finger_covering_keeps_total_when_note_is_still_there():
    frames = [(_scene(True), [_det(200, 120)]) for _ in range(25)]
    frames += [(_scene(True), []) for _ in range(12)]                    # bộ tìm mất nhưng tờ vẫn nằm đó
    frames += [(_scene(True), [_det(200, 120)]) for _ in range(5)]
    agg, totals, released, st = _run(frames)
    assert all(v == 50000 for v in totals[24:]), "tờ bị che nhưng còn đó: tổng không được nhảy"
    assert not released


def test_covered_presence_state_is_exposed():
    frames = [(_scene(True), [_det(200, 120)]) for _ in range(25)] + [(_scene(True), []) for _ in range(5)]
    _, _, _, st = _run(frames)
    assert st.tracks[0].presence == "covered" and not st.tracks[0].visible


def test_moving_note_is_marked_held():
    frames = [(_scene(True, 150 + i * 6), [_det(150 + i * 6, 120)]) for i in range(20)]
    _, _, _, st = _run(frames)
    assert st.n_held == 1 and st.tracks[0].presence == "held" and st.tracks[0].held


def test_locked_note_does_not_hijack_a_different_object():
    """Tờ 50000 đã khoá rời đi; vật khác hiện đúng chỗ đó và bị phân loại 'không phải tiền' -> không thừa hưởng 50.000."""
    frames = [(_scene(True), [_det(200, 120)]) for _ in range(25)]
    frames += [(_scene(False), []) for _ in range(2)]
    frames += [(_scene(True), [_det(215, 130, config.NOT_MONEY_CLASS, 0.95)]) for _ in range(20)]
    _, totals, _, _ = _run(frames)
    assert totals[-1] == 0


# ----------------------------------------------------------------------------- đối chiếu 2 tầng
def _res(label, conf, status):
    return ClassifyResult(label, conf, status, config.class_to_value(label) if status == "ok" else 0, ("", 0.0),
                          np.empty(0, np.float32))


def test_crosscheck_rejects_hand_box_labelled_as_money():
    y = _res("50000", 0.75, "ok")
    out = _crosscheck(y, _res(config.NOT_MONEY_CLASS, 0.98, "not_money"))
    assert out.status == "not_money"


def test_crosscheck_downgrades_confident_contradiction_but_keeps_hint():
    out = _crosscheck(_res("200000", 0.80, "ok"), _res("10000", 0.90, "ok"))
    assert out.status == "uncertain" and out.value == 0 and out.label == "200000" and out.runner_up[0] == "10000"


def test_crosscheck_keeps_yolo_label_when_classifier_is_unsure():
    y = _res("10000", 0.70, "ok")
    assert _crosscheck(y, _res("50000", 0.41, "uncertain")) is y
    assert _crosscheck(y, _res(config.NOT_MONEY_CLASS, 0.60, "not_money")) is y       # chưa đủ chắc để bác


class _FakeDet:
    def __init__(self, notes): self.notes = notes
    def detect(self, frame): return list(self.notes)
    def reset(self): pass


class _FakeClf:
    def __init__(self, fn): self.fn, self.calls = fn, 0
    def predict_batch(self, images, bgr=False):
        self.calls += 1
        return [self.fn(i) for i in range(len(images))]


def _y9(x1, y1, x2, y2, name, score):
    c = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
    return NoteDetection((x1, y1, x2, y2), c, np.ones(4, np.float32), score, 0.0, "yolo9", config.MONEY_CLASSES.index(name)
                         if hasattr(config, "MONEY_CLASSES") else 0, name)


def test_pipeline_overlap_crosscheck_hides_hand_and_keeps_fan_note():
    notes = [_y9(100, 100, 300, 260, "10000", 0.80), _y9(250, 120, 450, 280, "50000", 0.75)]   # IoU>0.05: đang chồng nhau
    answers = [_res("10000", 0.30, "uncertain"), _res(config.NOT_MONEY_CLASS, 0.98, "not_money")]
    pipe = Pipeline(_FakeClf(lambda i: answers[i]), detector=_FakeDet(notes))
    pipe.use_roi = False
    frame = np.full((400, 640, 3), 120, np.uint8)
    for _ in range(6):
        dets, tm = pipe.process(frame)
    assert [d.note.cls_name for d in dets] == ["10000"]            # khung bàn tay (gán 50000) đã bị bác
    assert tm["hidden"] == 1


def test_pipeline_overlap_crosscheck_can_be_disabled(monkeypatch):
    monkeypatch.setattr(config, "CROSSCHECK_OVERLAP", False)
    notes = [_y9(100, 100, 300, 260, "10000", 0.80), _y9(250, 120, 450, 280, "50000", 0.75)]
    clf = _FakeClf(lambda i: _res(config.NOT_MONEY_CLASS, 0.98, "not_money"))
    pipe = Pipeline(clf, detector=_FakeDet(notes))
    pipe.use_roi = False
    dets, _ = pipe.process(np.full((400, 640, 3), 120, np.uint8))
    assert clf.calls == 0 and len(dets) == 2


# ----------------------------------------------------------------------------- chặn mặt / vật rác (bộ tìm classic)
def test_face_flag_marks_quad_inside_face_box():
    d = ClassicNoteDetector(ClassicParams())
    d._faces = [(0.0, 0.0, 400.0, 400.0)]
    det = _det(100, 100).note
    assert d._flag_face(det).in_face >= 0.99
    far = _det(450, 100).note
    assert d._flag_face(far).in_face == 0.0


def _classic_pipe(res_fn, in_face=0.0, source="classic"):
    det = _det(200, 100, source=source, in_face=in_face).note
    pipe = Pipeline(_FakeClf(res_fn), detector=_FakeDet([det]))
    pipe.use_roi = False
    return pipe


def test_classic_in_face_quad_is_hidden_unless_classifier_is_very_sure():
    frame = np.full((400, 640, 3), 120, np.uint8)
    p1 = _classic_pipe(lambda i: _res("50000", 0.70, "ok"), in_face=0.9)
    for _ in range(6):
        d1, _ = p1.process(frame)
    assert d1 == []                                              # trán/mắt bị gán 50000 @0.70: ẩn
    p2 = _classic_pipe(lambda i: _res("50000", 0.97, "ok"), in_face=0.9)
    for _ in range(6):
        d2, _ = p2.process(frame)
    assert len(d2) == 1                                          # tờ thật cầm sát mặt (rất chắc): giữ


def test_classic_lowconf_junk_is_hidden_but_yolo_source_is_not():
    frame = np.full((400, 640, 3), 120, np.uint8)
    pc = _classic_pipe(lambda i: _res("50000", 0.20, "uncertain"))
    for _ in range(10):
        dc, _ = pc.process(frame)
    assert dc == []
    py = _classic_pipe(lambda i: _res("50000", 0.20, "uncertain"), source="yolo")
    for _ in range(10):
        dy, _ = py.process(frame)
    assert len(dy) == 1                                          # YOLO có điểm riêng: vẫn hiện "?" để người dùng thấy


# ----------------------------------------------------------------------------- hồi quy trên ảnh thật
def _real_pipeline(overlap: bool):
    from app.core.classifier import CurrencyClassifier
    if not (config.YOLO_DETECTOR_PATH.exists() and config.YOLO9_OVERLAP_PATH.exists()):
        return None
    return Pipeline(CurrencyClassifier(), overlap_mode=overlap)


def test_real_handheld_frames_never_produce_a_wrong_total():
    """Cầm 2-3 tờ 10.000 trong webcam tối: dù bộ tìm sót/gộp, KHÔNG được cộng tiền sai (đếm sai tệ hơn là báo 'chưa chắc')."""
    for overlap in (False, True):
        pipe = _real_pipeline(overlap)
        if pipe is None:
            return
        for n in (1, 2, 3):
            img = cv2.imread(str(DATA / f"handheld_{n}.jpg"))
            pipe.reset()
            agg = Aggregator()
            for _ in range(14):
                dets, _ = pipe.process(img)
                st = agg.update(dets, img)
            assert st.total == 0, f"ảnh {n}, overlap={overlap}: tổng {st.total} (phải 0)"


def test_real_frame3_hand_box_stays_hidden():
    """Khung bàn tay mà YOLO9 gán '50000' phải không hiện ra / không được đếm. (Khung này đứng riêng nên đã đi qua Classifier
    từ bản v3; test chỉ giữ cho khỏi hồi quy, KHÔNG phải bằng chứng cho đối chiếu tờ chồng - cái đó do test dùng detector giả.)"""
    pipe = _real_pipeline(True)
    if pipe is None:
        return
    img = cv2.imread(str(DATA / "handheld_3.jpg"))
    for _ in range(14):
        dets, _ = pipe.process(img)
    hand = [d for d in dets if d.box[1] > 340 and d.note.cls_name == "50000"]      # khung bàn tay YOLO9 gán 50000
    assert not hand


def test_yolo9_nms_keeps_partially_visible_same_class_notes():
    """Hai tờ cùng mệnh giá chồng một phần không bị loại chỉ vì IoS cao vừa phải."""
    from app.core.note_detector import YoloNoteDetector

    detector = YoloNoteDetector.__new__(YoloNoteDetector)
    detector.multiclass = True
    detector.iou_threshold = 0.55
    detector.cross_class_iou = config.YOLO9_CROSS_CLASS_IOU
    detector.same_class_ios = 0.90
    # Hộp thứ hai nhô ra khỏi hộp lớn: IoS khoảng 83%, chưa phải hộp trùng.
    preds = [(100.0, 100.0, 400.0, 260.0, 0.82, 2),
             (250.0, 120.0, 430.0, 250.0, 0.78, 2)]
    kept = detector._suppress_cross_class(preds)
    assert len(kept) == 2


def test_yolo9_nms_still_removes_near_duplicate_same_class_boxes():
    from app.core.note_detector import YoloNoteDetector

    detector = YoloNoteDetector.__new__(YoloNoteDetector)
    detector.multiclass = True
    detector.iou_threshold = 0.55
    detector.cross_class_iou = config.YOLO9_CROSS_CLASS_IOU
    detector.same_class_ios = 0.90
    preds = [(100.0, 100.0, 400.0, 260.0, 0.82, 2),
             (105.0, 104.0, 395.0, 256.0, 0.78, 2)]
    kept = detector._suppress_cross_class(preds)
    assert len(kept) == 1
