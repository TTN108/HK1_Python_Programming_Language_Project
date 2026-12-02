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
    from app.ui.widgets.settings_panel import SettingsPanel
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

        # Kiểm tra nút gạt Tiền chồng (thử nghiệm) trên SettingsPanel (dùng chung 1 cửa sổ Tk gốc)
        sp_off = SettingsPanel(
            root, conf=0.7, sound=True, tta=True,
            on_conf=lambda _: None, on_sound=lambda _: None, on_tta=lambda _: None,
            overlap_mode=False, overlap_available=False, on_overlap=lambda _: None,
        )
        assert sp_off._overlap.cget("state") == "disabled"
        assert bool(sp_off._overlap.get()) is False

        sp_on = SettingsPanel(
            root, conf=0.7, sound=True, tta=True,
            on_conf=lambda _: None, on_sound=lambda _: None, on_tta=lambda _: None,
            overlap_mode=False, overlap_available=True, on_overlap=lambda _: None,
        )
        assert sp_on._overlap.cget("state") == "normal"
        sp_on.set_overlap(True)
        assert bool(sp_on._overlap.get()) is True
        sp_on.set_overlap(False)
        assert bool(sp_on._overlap.get()) is False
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


def test_yolo9_multiclass_class_aware_nms_and_cross_class_dedup(monkeypatch, tmp_path):
    classes = ["1000", "2000", "5000", "10000", "20000", "50000", "100000", "200000", "500000"]
    fake_onnx = tmp_path / "money_yolo9_overlap.onnx"
    fake_onnx.write_bytes(b"dummy")
    fake_onnx.with_suffix(".classes.json").write_text(json.dumps({"classes": classes}), encoding="utf-8")

    class FakeIO:
        name = "images"
        shape = [1, 3, 640, 640]
        type = "tensor(float)"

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

    yolo9 = YoloNoteDetector(fake_onnx, max_notes=8, input_size=640)
    assert yolo9.multiclass is True
    assert yolo9.classes == tuple(classes)

    # Shape (1, 13, 6): 4 box coords + 9 class scores, N=6 candidates (must NOT be misread as nms=True (N, 6))
    arr = np.zeros((1, 13, 6), dtype=np.float32)
    # 0: 50000 at [150, 200, 350, 300] (cx=250, cy=250, w=200, h=100), score 0.88
    arr[0, :4, 0] = [250.0, 250.0, 200.0, 100.0]
    arr[0, 4 + 5, 0] = 0.88
    # 1: 50000 duplicate (same class, IoU ~0.94), lower score 0.70 -> suppressed by class-aware NMS
    arr[0, :4, 1] = [252.0, 252.0, 200.0, 100.0]
    arr[0, 4 + 5, 1] = 0.70
    # 2: 100000 overlapping X-cross [195, 220, 395, 320] (cx=295, cy=270, w=200, h=100), IoU ~0.45 -> KEPT
    arr[0, :4, 2] = [295.0, 270.0, 200.0, 100.0]
    arr[0, 4 + 6, 2] = 0.82
    # 3: 10000 [420, 440, 580, 520] (cx=500, cy=480, w=160, h=80), score 0.85 -> KEPT
    arr[0, :4, 3] = [500.0, 480.0, 160.0, 80.0]
    arr[0, 4 + 3, 3] = 0.85
    # 4: 200000 same box [424, 442, 584, 522] (cx=504, cy=482, w=160, h=80), IoU ~0.91, score 0.42 -> SUPPRESSED
    arr[0, :4, 4] = [504.0, 482.0, 160.0, 80.0]
    arr[0, 4 + 7, 4] = 0.42
    # 5: below conf threshold
    arr[0, :4, 5] = [100.0, 100.0, 80.0, 40.0]
    arr[0, 4 + 0, 5] = 0.10

    holder["arr"] = arr
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    dets = yolo9.detect(frame)

    assert yolo9.last_info["mode"] == "yolo9"
    assert all(d.source == "yolo9" for d in dets)
    labels = sorted(d.cls_name for d in dets)
    assert labels == ["10000", "100000", "50000"]


def test_pipeline_yolo9_one_stage_skips_classifier_and_shifts_roi(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CROSSCHECK_OVERLAP", False)   # test này kiểm thiết kế 1 tầng gốc; đối chiếu 2 tầng có test riêng (test_handheld.py)
    classes = ["1000", "2000", "5000", "10000", "20000", "50000", "100000", "200000", "500000"]
    fake_onnx = tmp_path / "money_yolo9_overlap.onnx"
    fake_onnx.write_bytes(b"dummy")
    fake_onnx.with_suffix(".classes.json").write_text(json.dumps(classes), encoding="utf-8")

    class FakeIO:
        name = "images"
        shape = [1, 3, 640, 640]
        type = "tensor(float)"

    class FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        def get_inputs(self):
            return [FakeIO()]

        def run(self, _out, _inp):
            # 3 fanned bills in 640x640: 50k (0.90), 100k (0.85), 200k (0.80)
            arr = np.zeros((1, 13, 3), dtype=np.float32)
            arr[0, :4, 0] = [200.0, 260.0, 180.0, 90.0]
            arr[0, 4 + 5, 0] = 0.90
            arr[0, :4, 1] = [260.0, 300.0, 180.0, 90.0]
            arr[0, 4 + 6, 1] = 0.85
            arr[0, :4, 2] = [320.0, 340.0, 180.0, 90.0]
            arr[0, 4 + 7, 2] = 0.80
            return [arr]

    import onnxruntime as ort
    monkeypatch.setattr(ort, "InferenceSession", FakeSession)

    class SpyClassifier:
        def __init__(self):
            self.calls = 0

        def predict_batch(self, images, bgr=False):
            self.calls += 1
            return []

    clf = SpyClassifier()
    det = YoloNoteDetector(fake_onnx, max_notes=8, input_size=640)
    pipe = Pipeline(clf, detector=det, classify_every=2)
    assert pipe.detector_kind == "yolo9"
    assert pipe.use_roi is False

    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    dets, _ = pipe.process(frame)
    assert clf.calls == 0
    assert len(dets) == 3
    assert sum(d.result.value for d in dets if d.result and d.result.status == "ok") == 350000

    # Force use_roi=True and verify _shift_detection preserves cls_id and cls_name
    pipe.use_roi = True
    dets_roi, _ = pipe.process(frame)
    assert clf.calls == 0
    assert len(dets_roi) == 3
    assert sorted(d.note.cls_name for d in dets_roi) == ["100000", "200000", "50000"]
    assert all(d.note.cls_id is not None for d in dets_roi)


def test_create_detector_auto_priority_yolo9_then_yolo_then_classic(monkeypatch, tmp_path):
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

    yolo_p = tmp_path / "note_detector_yolo.onnx"
    yolo9_p = tmp_path / "money_yolo9_overlap.onnx"

    # 1. Both missing -> classic
    d_classic = create_detector("auto", yolo_path=yolo_p, yolo9_path=yolo9_p)
    assert isinstance(d_classic, ClassicNoteDetector)

    # 2. Default overlap mode prioritizes YOLO 9 lớp for handheld/fanned notes.
    yolo_p.write_bytes(b"yolo")
    yolo9_p.write_bytes(b"yolo9")
    yolo9_p.with_suffix(".classes.json").write_text(json.dumps(["50000", "100000"]), encoding="utf-8")
    d_default = create_detector("auto", yolo_path=yolo_p, yolo9_path=yolo9_p)
    assert isinstance(d_default, YoloNoteDetector) and d_default.multiclass is True

    # 3. User can still explicitly switch back to the stable 1-class detector.
    d_stable = create_detector("auto", overlap_mode=False, yolo_path=yolo_p, yolo9_path=yolo9_p)
    assert isinstance(d_stable, YoloNoteDetector) and d_stable.multiclass is False

    # 4. Explicit overlap_mode=True also prioritizes YOLO9.
    d_yolo9 = create_detector("auto", overlap_mode=True, yolo_path=yolo_p, yolo9_path=yolo9_p)
    assert isinstance(d_yolo9, YoloNoteDetector) and d_yolo9.multiclass is True

    # 5. overlap_mode=True WITHOUT sidecar .classes.json falls back safely to 1-class yolo
    yolo9_p.with_suffix(".classes.json").unlink()
    d_yolo_fb = create_detector("auto", overlap_mode=True, yolo_path=yolo_p, yolo9_path=yolo9_p)
    assert isinstance(d_yolo_fb, YoloNoteDetector) and d_yolo_fb.multiclass is False

    # 6. Explicit yolo_path=missing must return ClassicNoteDetector even when global YOLO9_OVERLAP_PATH is ready
    yolo9_p.with_suffix(".classes.json").write_text(json.dumps(["50000", "100000"]), encoding="utf-8")
    monkeypatch.setattr(config, "YOLO9_OVERLAP_PATH", yolo9_p)
    d_explicit_missing = create_detector("auto", overlap_mode=True, yolo_path=tmp_path / "missing.onnx")
    assert isinstance(d_explicit_missing, ClassicNoteDetector)


def test_aggregator_tracks_three_overlapping_fanned_bills():
    agg = Aggregator()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def _yolo9_det(x1: float, y1: float, x2: float, y2: float, label: str, cid: int, conf: float) -> Detection:
        corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
        note = NoteDetection((x1, y1, x2, y2), corners, np.ones(4, np.float32), conf, 0.0,
                             source="yolo9", cls_id=cid, cls_name=label)
        rect = RectifiedNote(np.zeros((224, 224, 3), np.uint8), 100.0, 0.15, 0.0, (), 0.9)
        res = ClassifyResult(label, conf, "ok", config.class_to_value(label), ("", 0.0), np.empty(0, np.float32))
        return Detection(note, rect, res)

    turns = []
    for k in range(config.MIN_VOTES + config.TOTAL_STABLE_FRAMES + 2):
        dx = float((k % 3) - 1) * 2.0
        d50 = _yolo9_det(100 + dx, 120, 300 + dx, 220, "50000", 5, 0.90)
        d100 = _yolo9_det(160 + dx, 145, 360 + dx, 245, "100000", 6, 0.88)
        d200 = _yolo9_det(220 + dx, 170, 420 + dx, 270, "200000", 7, 0.86)
        st = agg.update([d50, d100, d200], frame)
        turns.extend(st.new_turns)

    assert len(turns) == 1
    assert turns[0].total == 350000
    assert st.total == 350000
    assert sorted(t.label for t in st.tracks) == ["100000", "200000", "50000"]


def test_pipeline_smart_hybrid_routes_isolated_to_classifier_and_overlapped_to_yolo9(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CROSSCHECK_OVERLAP", False)   # test này kiểm thiết kế 1 tầng gốc; đối chiếu 2 tầng có test riêng (test_handheld.py)
    classes = ["1000", "2000", "5000", "10000", "20000", "50000", "100000", "200000", "500000"]
    fake_onnx = tmp_path / "money_yolo9_overlap.onnx"
    fake_onnx.write_bytes(b"dummy")
    fake_onnx.with_suffix(".classes.json").write_text(json.dumps(classes), encoding="utf-8")

    class FakeIO:
        name = "images"
        shape = [1, 3, 640, 640]
        type = "tensor(float)"

    class FakeSession:
        def __init__(self, *args, **kwargs):
            pass

        def get_inputs(self):
            return [FakeIO()]

        def run(self, _out, _inp):
            # 2 overlapped bills on the left (50k + 100k) AND 1 isolated bill on the right (YOLO9 says 10k, Clf v2 corrects to 1000)
            arr = np.zeros((1, 13, 3), dtype=np.float32)
            arr[0, :4, 0] = [140.0, 260.0, 160.0, 80.0]   # 50k overlapped
            arr[0, 4 + 5, 0] = 0.85
            arr[0, :4, 1] = [190.0, 290.0, 160.0, 80.0]   # 100k overlapped
            arr[0, 4 + 6, 1] = 0.80
            arr[0, :4, 2] = [520.0, 500.0, 140.0, 70.0]   # isolated bill (IoU=0 with others)
            arr[0, 4 + 3, 2] = 0.55
            return [arr]

    import onnxruntime as ort
    monkeypatch.setattr(ort, "InferenceSession", FakeSession)

    class SpyClassifier:
        def __init__(self):
            self.batch_sizes: list[int] = []

        def predict_batch(self, images, bgr=False):
            self.batch_sizes.append(len(images))
            return [
                ClassifyResult("1000", 0.96, "ok", 1000, ("2000", 0.02), np.zeros(10, np.float32))
                for _ in images
            ]

    clf = SpyClassifier()
    det = YoloNoteDetector(fake_onnx, max_notes=8, input_size=640)
    pipe = Pipeline(clf, detector=det, classify_every=1)
    frame = np.zeros((640, 640, 3), dtype=np.uint8)
    dets, _ = pipe.process(frame)

    # Classifier v2 MUST be called ONLY for the 1 isolated bill (not the 2 overlapped bills!)
    assert clf.batch_sizes == [1]
    assert len(dets) == 3
    assert sorted(d.result.label for d in dets if d.result) == ["1000", "100000", "50000"]
    assert sum(d.result.value for d in dets if d.result and d.result.status == "ok") == 151000


def test_yolo9_suppresses_nested_same_class_and_mid_iou_cross_class(monkeypatch, tmp_path):
    classes = ["1000", "2000", "5000", "10000", "20000", "50000", "100000", "200000", "500000"]
    fake_onnx = tmp_path / "money_yolo9_overlap.onnx"
    fake_onnx.write_bytes(b"dummy")
    fake_onnx.with_suffix(".classes.json").write_text(json.dumps(classes), encoding="utf-8")

    class FakeIO:
        name = "images"
        shape = [1, 3, 640, 640]
        type = "tensor(float)"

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

    yolo9 = YoloNoteDetector(fake_onnx, max_notes=8, input_size=640)
    arr = np.zeros((1, 13, 4), dtype=np.float32)
    # 0: big 100k [100, 100, 300, 300] (200x200)
    arr[0, :4, 0] = [200.0, 200.0, 200.0, 200.0]
    arr[0, 4 + 6, 0] = 0.85
    # 1: nested inner 100k [120, 120, 240, 240] (120x120 -> IoU=0.36 < 0.38, but IoS=1.00 >= 0.68 -> MUST suppress!)
    arr[0, :4, 1] = [180.0, 180.0, 120.0, 120.0]
    arr[0, 4 + 6, 1] = 0.62
    # 2: 20k [400, 350, 560, 510] (160x160)
    arr[0, :4, 2] = [480.0, 430.0, 160.0, 160.0]
    arr[0, 4 + 4, 2] = 0.82
    # 3: 500k duplicate on same bill [400, 350, 610, 510] (IoU=0.64 >= 0.52 -> MUST suppress!)
    arr[0, :4, 3] = [505.0, 430.0, 210.0, 160.0]
    arr[0, 4 + 8, 3] = 0.48

    holder["arr"] = arr
    dets = yolo9.detect(np.zeros((640, 640, 3), dtype=np.uint8))
    assert sorted(d.cls_name for d in dets) == ["100000", "20000"]


def test_aggregator_dedupes_stale_ghost_nested_track_and_prevents_class_hijack():
    agg = Aggregator()
    frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def _y9(x1, y1, x2, y2, label, cid, conf):
        corners = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
        note = NoteDetection((x1, y1, x2, y2), corners, np.ones(4, np.float32), conf, 0.0,
                             source="yolo9", cls_id=cid, cls_name=label)
        rect = RectifiedNote(np.zeros((224, 224, 3), np.uint8), 100.0, 0.15, 0.0, (), 0.9)
        res = ClassifyResult(label, conf, "ok", config.class_to_value(label), ("", 0.0), np.empty(0, np.float32))
        return Detection(note, rect, res)

    # Lock a big 100k track
    for _ in range(config.MIN_VOTES + 2):
        st = agg.update([_y9(200, 100, 420, 420, "100000", 6, 0.90)], frame)
    assert len(st.tracks) == 1 and st.tracks[0].label == "100000"

    # Simulate a nested smaller 100k track appearing while old big track misses 1 frame -> must NOT double-count!
    agg.update([], frame)  # old track now missed=1
    st = agg.update([_y9(210, 110, 380, 310, "100000", 6, 0.86)], frame)
    assert len(st.tracks) == 1
    assert st.total == 100000

    # Different bill (20k, high conf 0.85) moves slightly overlapping departed 100k spot (low IoU ~0.25) -> must NOT inherit 100k!
    agg.update([], frame)
    for _ in range(config.MIN_VOTES + 1):
        st = agg.update([_y9(100, 100, 260, 320, "20000", 4, 0.85)], frame)
    assert any(t.label == "20000" for t in st.tracks)


def test_pipeline_hot_swap_yolo_and_yolo9(monkeypatch, tmp_path):
    # Verify Pipeline.set_detector hot-swaps between yolo and yolo9 cleanly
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

    yolo_p = tmp_path / "note_detector_yolo.onnx"
    yolo9_p = tmp_path / "money_yolo9_overlap.onnx"
    yolo_p.write_bytes(b"yolo")
    yolo9_p.write_bytes(b"yolo9")
    yolo9_p.with_suffix(".classes.json").write_text(json.dumps(["10000", "50000"]), encoding="utf-8")

    class DummyClf:
        def predict_batch(self, imgs, bgr=False):
            return []

    pipe = Pipeline(DummyClf(), detector=YoloNoteDetector(yolo_p))
    assert pipe.detector_kind == "yolo"
    assert pipe.set_detector(YoloNoteDetector(yolo9_p)) == "yolo9"
    assert pipe.detector_kind == "yolo9"
    assert pipe.set_detector(YoloNoteDetector(yolo_p)) == "yolo"
    assert pipe.detector_kind == "yolo"
