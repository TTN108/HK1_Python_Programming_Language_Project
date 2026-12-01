"""Unit tests for P0/P1 stability fixes, YoloNoteDetector, ROI pipeline, and AuditLog Excel/SQLite."""
from __future__ import annotations

import json

import numpy as np
from openpyxl import load_workbook

from app import config
from app.core import model_registry
from app.core.aggregator import Aggregator
from app.core.classifier import ClassifyResult
from app.core.note_detector import (
    ClassicNoteDetector,
    NoteDetection,
    YoloNoteDetector,
    create_detector,
)
from app.core.pipeline import Detection, Pipeline, roi_rect
from app.core.rectify import RectifiedNote
from app.services.storage import AuditLog
from src.storage.sqlite_db import StorageDB


def _det(x1: float, y1: float, x2: float, y2: float, label: str, conf: float, reasons: tuple[str, ...] = ()) -> Detection:
    corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
    note = NoteDetection((x1, y1, x2, y2), corners, np.ones(4, np.float32), 0.9, 0.0)
    rect = RectifiedNote(np.zeros((224, 224, 3), np.uint8), 100.0, 0.15, 0.0, reasons, 0.9)
    val = config.class_to_value(label)
    status = "not_money" if label == config.NOT_MONEY_CLASS else ("ok" if conf >= config.CONF_THRESHOLD else "uncertain")
    res = ClassifyResult(label, conf, status, val if status == "ok" else 0, ("10000", 0.02), np.zeros(10, np.float32))
    return Detection(note, rect, res)


def test_aggregator_blocks_zero_junk_turns_and_fixes_confidence():
    agg = Aggregator()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # 1. Pure uncertain/blur/unclassified background should NOT auto-log a 0 VND turn
    uncertain = _det(50, 50, 250, 150, "50000", 0.45)
    unclassified = Detection(
        NoteDetection((300.0, 50.0, 500.0, 150.0), np.array([[300, 50], [500, 50], [500, 150], [300, 150]], np.float32),
                      np.ones(4, np.float32), 0.9, 0.0),
        RectifiedNote(np.zeros((224, 224, 3), np.uint8), 5.0, 0.15, 0.0, ("blur",), 0.2),
        None,
    )
    logged = []
    for _ in range(config.UNSURE_STABLE_FRAMES + 6):
        st = agg.update([uncertain, unclassified], frame)
        logged.extend(st.new_turns)
    assert logged == []
    assert st.turn_count == 0
    assert st.stable is False
    # Confidence of uncertain/value=0 tracks must never be inflated to 1.0 by "?" vote share
    assert abs(st.tracks[0].confidence - 0.45) < 1e-4
    assert st.tracks[1].confidence == 0.0

    # 2. Mixed turn (one valid 50k + one uncertain) SHOULD log with review=True and total=50000
    agg.reset()
    valid = _det(50, 50, 250, 150, "50000", 0.95)
    for _ in range(config.MIN_VOTES + config.UNSURE_STABLE_FRAMES + 2):
        st = agg.update([valid, uncertain], frame)
        logged.extend(st.new_turns)
    assert len(logged) == 1
    turn = logged[0]
    assert turn.total == 50000
    assert turn.review is True
    zero_notes = [n for n in turn.notes if n.value == 0]
    assert len(zero_notes) == 1 and zero_notes[0].confidence < 0.70


def test_aggregator_unlocks_when_locked_track_becomes_not_money():
    agg = Aggregator()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    valid = _det(100, 100, 320, 220, "50000", 0.95)
    for _ in range(config.MIN_VOTES + 2):
        st = agg.update([valid], frame)
    assert st.tracks[0].label == "50000"

    not_money = _det(100, 100, 320, 220, config.NOT_MONEY_CLASS, 0.85)
    for _ in range(config.LOCK_OVERRIDE_VOTES + config.MIN_VOTES):
        st = agg.update([not_money], frame)
    assert all(t.label != "50000" for t in st.tracks)


def test_pipeline_roi_mapping_and_hide_not_money():
    class StubClassifier:
        def __init__(self, probs_fn):
            self.probs_fn = probs_fn

        def predict_batch(self, images, bgr=False):
            return [self.probs_fn(im) for im in images]

    class StubDetector:
        def __init__(self):
            self.last_shape = None

        def reset(self):
            pass

        def detect(self, frame):
            self.last_shape = frame.shape[:2]
            h, w = self.last_shape
            corners = np.array([[10, 10], [w - 10, 10], [w - 10, h - 10], [10, h - 10]], dtype=np.float32)
            return [NoteDetection((10.0, 10.0, float(w - 10), float(h - 10)), corners, np.ones(4, np.float32), 0.9, 0.0)]

    # Ambiguous not_money (0.58 with runner_up 0.35) should NOT be hidden, while clear not_money (0.62, runner_up 0.15) SHOULD
    mode = {"clear": False}

    def classify(_img):
        if mode["clear"]:
            return ClassifyResult(config.NOT_MONEY_CLASS, 0.62, "not_money", 0, ("10000", 0.15), np.zeros(10, np.float32))
        return ClassifyResult(config.NOT_MONEY_CLASS, 0.58, "not_money", 0, ("10000", 0.35), np.zeros(10, np.float32))

    det = StubDetector()
    pipe = Pipeline(StubClassifier(classify), detector=det, classify_every=1)
    pipe.use_roi = True
    frame = np.zeros((500, 1000, 3), dtype=np.uint8)
    rx1, ry1, rx2, ry2 = roi_rect(1000, 500, pipe.roi_box)

    dets, _ = pipe.process(frame)
    assert det.last_shape == (ry2 - ry1, rx2 - rx1)
    assert len(dets) == 1
    assert dets[0].box[0] == rx1 + 10.0 and dets[0].box[1] == ry1 + 10.0

    # Ambiguous not_money must stay visible even after NOT_MONEY_CONFIRM frames
    for _ in range(config.NOT_MONEY_CONFIRM + 1):
        dets, _ = pipe.process(frame)
    assert len(dets) == 1

    # Clear not_money (>= 0.55 with low runner-up) must get hidden after NOT_MONEY_CONFIRM frames
    mode["clear"] = True
    for _ in range(config.NOT_MONEY_CONFIRM):
        dets, _ = pipe.process(frame)
    assert len(dets) == 0


def test_yolo_detector_parses_both_output_formats_and_auto_fallback(monkeypatch, tmp_path):
    # 1. Auto fallback to ClassicNoteDetector when YOLO file doesn't exist
    det_fb = create_detector("auto", yolo_path=tmp_path / "missing.onnx")
    assert isinstance(det_fb, ClassicNoteDetector)

    # 2. Mock onnxruntime.InferenceSession to test both (1, 5, N) and (1, N, 6) output shapes
    fake_onnx = tmp_path / "note_detector_yolo.onnx"
    fake_onnx.write_bytes(b"dummy")

    class FakeIO:
        def __init__(self, name, shape, dtype="tensor(float)"):
            self.name = name
            self.shape = shape
            self.type = dtype

    output_holder = {"arr": None}

    class FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        def get_inputs(self):
            return [FakeIO("images", [1, 3, 640, 640])]

        def run(self, _out, _inp):
            return [output_holder["arr"]]

    import onnxruntime as ort
    monkeypatch.setattr(ort, "InferenceSession", FakeSession)

    yolo = YoloNoteDetector(fake_onnx, conf_threshold=0.35, iou_threshold=0.45, input_size=640)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    # Format A: (1, 5, 2) -> [cx, cy, w, h, conf] in 640x640 letterbox space (pad_top=80 for 640x480)
    arr_a = np.zeros((1, 5, 2), dtype=np.float32)
    arr_a[0, :, 0] = [320.0, 320.0, 200.0, 100.0, 0.92]
    arr_a[0, :, 1] = [100.0, 100.0, 50.0, 30.0, 0.10]  # below conf
    output_holder["arr"] = arr_a
    dets_a = yolo.detect(frame)
    assert len(dets_a) == 1
    assert dets_a[0].source == "yolo"
    x1, y1, x2, y2 = dets_a[0].box
    assert 215 <= x1 <= 225 and 185 <= y1 <= 195 and 415 <= x2 <= 425 and 285 <= y2 <= 295

    # Format B: (1, 2, 6) nms=True -> [x1, y1, x2, y2, conf, cls]
    arr_b = np.array([[[120.0, 180.0, 520.0, 380.0, 0.88, 0.0], [10.0, 10.0, 30.0, 30.0, 0.15, 0.0]]], dtype=np.float32)
    output_holder["arr"] = arr_b
    dets_b = yolo.detect(frame)
    assert len(dets_b) == 1
    assert abs(dets_b[0].score - 0.88) < 1e-4

    # Format C: (1, 5, 6) edge case with nms=True -> 5 rows, 6 cols
    arr_c = np.zeros((1, 5, 6), dtype=np.float32)
    arr_c[0, 0] = [120.0, 180.0, 520.0, 380.0, 0.91, 0.0]
    output_holder["arr"] = arr_c
    dets_c = yolo.detect(frame)
    assert len(dets_c) == 1
    assert abs(dets_c[0].score - 0.91) < 1e-4


def test_audit_log_mirrors_sqlite_and_exports_excel_and_csv(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "AUDIT_LOG_PATH", tmp_path / "nhat_ky.jsonl")
    monkeypatch.setattr(config, "SNAPSHOT_DIR", tmp_path / "snapshots")
    monkeypatch.setattr(config, "EXPORT_DIR", tmp_path / "exports")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "kiem_dem.db")

    agg = Aggregator()
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    d1 = _det(100, 80, 320, 220, "50000", 0.96)
    d2 = _det(350, 80, 560, 220, "100000", 0.95)
    turns = []
    for _ in range(config.MIN_VOTES + config.TOTAL_STABLE_FRAMES):
        st = agg.update([d1], frame)
        turns.extend(st.new_turns)
    for _ in range(config.MIN_VOTES + config.TOTAL_STABLE_FRAMES):
        st = agg.update([d1, d2], frame)
        turns.extend(st.new_turns)
    assert len(turns) == 2 and turns[1].rev == 2 and turns[1].total == 150000

    audit = AuditLog(session="20261201_pytest")
    light1 = audit.log(turns[0], ca="Sáng - Test")
    light2 = audit.log(turns[1], ca="Sáng - Test")
    assert audit.error is None
    assert (config.SNAPSHOT_DIR / light1.snapshot_file).exists()
    assert (config.SNAPSHOT_DIR / light2.snapshot_file).exists()
    assert config.DB_PATH.exists()

    # Check SQLite mirror replaces rev=1 with rev=2 (no double-counting!)
    db = StorageDB(str(config.DB_PATH))
    sessions = db.list_sessions()
    assert len(sessions) == 1
    assert db.get_session_summary(sessions[0]["id"]).total_amount == 150000

    # Check Excel export
    xlsx = tmp_path / "out.xlsx"
    audit.export_excel(xlsx)
    wb = load_workbook(xlsx)
    assert wb.sheetnames == ["Tổng hợp", "Chi tiết"]
    assert wb["Chi tiết"].max_row == 2
    assert wb["Chi tiết"].cell(2, 7).value == 150000

    # Check CSV export
    csv_file = tmp_path / "out.csv"
    audit.export_csv(csv_file)
    assert csv_file.exists()


def test_pipeline_roi_border_triggers_cut_by_edge():
    class StubClassifier:
        def predict_batch(self, images, bgr=False):
            return [ClassifyResult("50000", 0.95, "ok", 50000, ("10000", 0.02), np.zeros(10, np.float32)) for _ in images]

    class EdgeDetector:
        def reset(self):
            pass

        def detect(self, frame):
            # Detection touches left edge (x=0) of the ROI crop -> sliced by ROI border
            corners = np.array([[0.0, 50.0], [200.0, 50.0], [200.0, 150.0], [0.0, 150.0]], dtype=np.float32)
            return [NoteDetection((0.0, 50.0, 200.0, 150.0), corners, np.ones(4, np.float32), 0.9, 0.0)]

    pipe = Pipeline(StubClassifier(), detector=EdgeDetector(), classify_every=1)
    pipe.use_roi = True
    frame = np.zeros((500, 1000, 3), dtype=np.uint8)
    dets, _ = pipe.process(frame)
    assert len(dets) == 1
    assert "cut_by_edge" in dets[0].reasons


def test_total_card_hint_for_unsure_only_and_mixed():
    import customtkinter as ctk
    from app.core.aggregator import FrameState, TrackView
    from app.ui import texts
    from app.ui.widgets.total_card import TotalCard

    root = ctk.CTk()
    try:
        card = TotalCard(root)
        tr_unsure = TrackView(1, (0, 0, 100, 50), np.zeros((4, 2), np.float32), None, 0, "uncertain", 0.45, (), True, "50000", 0.45)
        card.update_state(FrameState([tr_unsure], total=0, n_sure=0, n_unsure=1, stable=False))
        assert card._hint.cget("text") == texts.HINT_UNSURE_ONLY

        tr_sure = TrackView(2, (120, 0, 220, 50), np.zeros((4, 2), np.float32), "50000", 50000, "stable", 1.0, (), True, "50000", 0.95)
        card.update_state(FrameState([tr_sure, tr_unsure], total=50000, n_sure=1, n_unsure=1, stable=True, turn_no=1))
        assert card._hint.cget("text") == texts.HINT_UNSURE
    finally:
        root.destroy()


def test_default_classifier_path_prefers_v2_and_falls_back_to_v1(tmp_path):
    # Chưa có v2 -> fallback về v1
    assert config.default_classifier_path(tmp_path) == tmp_path / "currency_classifier_v1.onnx"

    # File v2 rỗng (0 byte) -> vẫn fallback về v1
    v1 = tmp_path / "currency_classifier_v1.onnx"
    v2 = tmp_path / "currency_classifier_v2.onnx"
    v1.write_bytes(b"v1-dummy")
    v2.write_bytes(b"")
    assert config.default_classifier_path(tmp_path) == v1

    # File v2 hợp lệ (khác rỗng) -> tự động chọn v2
    v2.write_bytes(b"v2-dummy")
    assert config.default_classifier_path(tmp_path) == v2
    assert config.ROI_BOX == (0.10, 0.22, 0.90, 0.90)
    assert config.USE_TTA is True


def test_model_registry_discover_skips_yolo_detector_and_prioritizes_v2(monkeypatch, tmp_path):
    classes = ["1000", "2000", "5000", "10000", "20000", "50000", "100000", "200000", "500000", "khong_phai_tien"]

    v1 = tmp_path / "currency_classifier_v1.onnx"
    v2 = tmp_path / "currency_classifier_v2.onnx"
    yolo_default = tmp_path / "note_detector_yolo.onnx"
    custom_detector = tmp_path / "custom_note_detector.onnx"
    custom_yolo_alias = tmp_path / "banknote_finder.onnx"

    for p in (v1, v2, yolo_default, custom_detector, custom_yolo_alias):
        p.write_bytes(b"dummy-onnx")
    v1.with_suffix(".classes.json").write_text(json.dumps(classes), encoding="utf-8")
    v2.with_suffix(".classes.json").write_text(json.dumps({"classes": classes}), encoding="utf-8")

    monkeypatch.setattr(config, "YOLO_DETECTOR_PATH", custom_yolo_alias)
    monkeypatch.setattr(config, "CLASSES_JSON", tmp_path / "missing_shared_classes.json")

    discovered = model_registry.discover(tmp_path)
    names = [m.name for m in discovered]
    assert names == ["currency_classifier_v2", "currency_classifier_v1"]
    assert discovered[0].trusted is True
    assert list(discovered[0].classes) == classes


def test_yolo_folded_square_box_keeps_axis_aligned_corners(monkeypatch, tmp_path):
    """Tờ gấp gần vuông (w ≈ h) không được nhảy góc 90° giữa các khung gây hủy phiếu."""
    fake_onnx = tmp_path / "note_detector_yolo.onnx"
    fake_onnx.write_bytes(b"dummy")

    class FakeIO:
        def __init__(self):
            self.name = "images"
            self.shape = [1, 3, 640, 640]
            self.type = "tensor(float)"

    holder = {"arr": None}

    class FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        def get_inputs(self):
            return [FakeIO()]

        def run(self, _out, _inp):
            return [holder["arr"]]

    import onnxruntime as ort
    monkeypatch.setattr(ort, "InferenceSession", FakeSession)

    yolo = YoloNoteDetector(fake_onnx, conf_threshold=0.22, iou_threshold=0.45, input_size=640)
    frame = np.zeros((640, 640, 3), dtype=np.uint8)

    # Khung 1: hơi ngang (102x100); Khung 2: hơi dọc (98x100)
    holder["arr"] = np.array([[[200.0, 200.0, 302.0, 300.0, 0.85, 0.0]]], dtype=np.float32)
    d1 = yolo.detect(frame)[0]
    holder["arr"] = np.array([[[200.0, 200.0, 298.0, 300.0, 0.85, 0.0]]], dtype=np.float32)
    d2 = yolo.detect(frame)[0]

    v1 = d1.corners[1] - d1.corners[0]
    v2 = d2.corners[1] - d2.corners[0]
    ang1 = float(np.degrees(np.arctan2(v1[1], v1[0])))
    ang2 = float(np.degrees(np.arctan2(v2[1], v2[0])))
    assert abs(ang1) < 1e-3 and abs(ang2) < 1e-3


def test_pipeline_disables_roi_by_default_for_yolo(monkeypatch, tmp_path):
    fake_onnx = tmp_path / "note_detector_yolo.onnx"
    fake_onnx.write_bytes(b"dummy")

    class FakeIO:
        name = "images"
        shape = [1, 3, 640, 640]
        type = "tensor(float)"

    class FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        def get_inputs(self):
            return [FakeIO()]

    import onnxruntime as ort
    monkeypatch.setattr(ort, "InferenceSession", FakeSession)

    class DummyClf:
        def predict_batch(self, imgs, bgr=False):
            return []

    yolo_pipe = Pipeline(DummyClf(), detector=YoloNoteDetector(fake_onnx))
    classic_pipe = Pipeline(DummyClf(), detector=ClassicNoteDetector())
    assert yolo_pipe.detector_kind == "yolo"
    assert yolo_pipe.use_roi is False
    assert classic_pipe.use_roi is config.USE_ROI


def test_classifier_confusable_color_pair_guard_and_hflip_tta(monkeypatch, tmp_path):
    from app.core.classifier import CurrencyClassifier

    fake_onnx = tmp_path / "currency_classifier_v2.onnx"
    fake_onnx.write_bytes(b"dummy")
    classes = ["1000", "2000", "5000", "10000", "20000", "50000", "100000", "200000", "500000", "khong_phai_tien"]
    fake_onnx.with_suffix(".classes.json").write_text(json.dumps({"classes": classes}), encoding="utf-8")

    class FakeIO:
        def __init__(self, name, shape):
            self.name = name
            self.shape = shape
            self.type = "tensor(float)"

    calls = {"n": 0, "seq": []}

    class FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        def get_inputs(self):
            return [FakeIO("input", ["batch", 3, 224, 224])]

        def get_outputs(self):
            return [FakeIO("output", ["batch", 10])]

        def run(self, _out, _inp):
            idx = min(calls["n"], len(calls["seq"]) - 1)
            calls["n"] += 1
            return [calls["seq"][idx]]

    import onnxruntime as ort
    monkeypatch.setattr(ort, "InferenceSession", FakeSession)

    clf = CurrencyClassifier(fake_onnx, conf_threshold=0.70, use_tta=True, tta_skip_conf=0.90)
    img = np.zeros((224, 224, 3), dtype=np.uint8)

    # Case 1: 10k vs 200k nhập nhằng (0.74 vs 0.22) -> chạy đủ 3 lượt TTA (gốc + rot180 + hflip) và trả uncertain
    p_ambig = np.array([[0.005, 0.005, 0.005, 0.74, 0.005, 0.005, 0.005, 0.22, 0.005, 0.005]], dtype=np.float32)
    calls["n"], calls["seq"] = 0, [p_ambig, p_ambig, p_ambig]
    res1 = clf.predict(img)
    assert calls["n"] == 3
    assert res1.label == "10000"
    assert res1.status == "uncertain" and res1.value == 0

    # Case 2: 10k rõ ràng (0.91 vs 0.04) -> vượt ngưỡng cặp cùng màu, chốt ok
    p_clear = np.array([[0.005, 0.005, 0.005, 0.91, 0.005, 0.005, 0.005, 0.04, 0.01, 0.01]], dtype=np.float32)
    calls["n"], calls["seq"] = 0, [p_clear]
    res2 = clf.predict(img)
    assert calls["n"] == 1
    assert res2.status == "ok" and res2.value == 10000
