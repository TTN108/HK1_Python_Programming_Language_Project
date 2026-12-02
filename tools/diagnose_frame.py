"""Chẩn đoán MỘT khung hình: từng tầng (YOLO 1 lớp, YOLO 9 lớp, Classifier, pipeline) nói gì -> biết tầng nào hỏng.

    python -m tools.diagnose_frame anh.jpg [--out vis.png] [--frames 12]

In ra: điểm cao nhất thô của YOLO 1 lớp; các khung YOLO 9 lớp (ngưỡng thấp) kèm Classifier nhìn lại đúng khung đó;
kết quả pipeline sau N khung ở cả hai chế độ. Lưu ảnh vẽ khung nếu có --out.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import config                                         # noqa: E402
from app.core.aggregator import Aggregator                      # noqa: E402
from app.core.classifier import CurrencyClassifier              # noqa: E402
from app.core.note_detector import NoteDetection, YoloNoteDetector  # noqa: E402
from app.core.pipeline import Pipeline                          # noqa: E402
from app.core.rectify import rectify                            # noqa: E402


def diagnose(img: np.ndarray, frames: int = 12, low_conf1: float = 0.05, low_conf9: float = 0.10) -> dict:
    out: dict = {"shape": img.shape[:2], "yolo1": None, "yolo9": [], "pipeline": {}}
    clf = CurrencyClassifier()
    if config.YOLO_DETECTOR_PATH.exists():
        d1 = YoloNoteDetector(config.YOLO_DETECTOR_PATH, conf_threshold=low_conf1, max_notes=8)
        blob, *_ = d1._preprocess(img)
        raw = d1.session.run(None, {d1._input_name: blob})[0]
        raw = np.asarray(raw)[0]
        top = float(raw[4].max()) if raw.ndim == 2 and raw.shape[0] == 5 else None
        out["yolo1"] = {"max_score": top, "boxes": [(tuple(int(v) for v in o.box), round(o.score, 2)) for o in d1.detect(img)]}
    if config.YOLO9_OVERLAP_PATH.exists():
        d9 = YoloNoteDetector(config.YOLO9_OVERLAP_PATH, conf_threshold=low_conf9, max_notes=8)
        for o in d9.detect(img):
            res = clf.predict_batch([rectify(img, o).image])[0]
            out["yolo9"].append({"box": tuple(int(v) for v in o.box), "label": o.cls_name, "score": round(o.score, 2),
                                 "clf": res.label, "clf_conf": round(res.confidence, 2), "clf_status": res.status})
    for name, overlap in (("chuan(v2)", False), ("overlap(yolo9)", True)):
        try:
            pipe, agg = Pipeline(clf, overlap_mode=overlap), Aggregator()
            for _ in range(frames):
                dets, tm = pipe.process(img)
                st = agg.update(dets, img)
            out["pipeline"][name] = {"kind": pipe.detector_kind, "detections": len(dets), "hidden": tm["hidden"], "total": st.total,
                                     "tracks": [(v.label, v.status, round(v.guess_conf, 2), v.presence) for v in st.tracks]}
        except FileNotFoundError as e:
            out["pipeline"][name] = {"error": str(e)}
    return out


def draw(img: np.ndarray, info: dict) -> np.ndarray:
    vis = img.copy()
    for b, sc in (info["yolo1"] or {}).get("boxes", []):
        cv2.rectangle(vis, b[:2], b[2:], (255, 128, 0), 2)
        cv2.putText(vis, f"1cls {sc}", (b[0] + 3, b[1] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 128, 0), 1)
    for d in info["yolo9"]:
        b = d["box"]
        cv2.rectangle(vis, b[:2], b[2:], (0, 220, 0), 2)
        cv2.putText(vis, f"9cls {d['label']}@{d['score']} | clf {d['clf']}@{d['clf_conf']}", (b[0] + 3, max(14, b[1] - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return vis


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--out", default=None)
    ap.add_argument("--frames", type=int, default=12)
    a = ap.parse_args()
    img = cv2.imread(a.image)
    if img is None:
        raise SystemExit(f"Không đọc được ảnh: {a.image}")
    info = diagnose(img, a.frames)
    print(f"Ảnh {a.image} {info['shape'][1]}x{info['shape'][0]}")
    y1 = info["yolo1"]
    if y1 is None:
        print("  YOLO 1 lớp : (không có file mô hình)")
    else:
        print(f"  YOLO 1 lớp : điểm cao nhất thô = {y1['max_score']:.3f}; khung >= 0.05: {y1['boxes']}")
        if y1["max_score"] is not None and y1["max_score"] < 0.1:
            print("               -> gần như KHÔNG thấy tờ nào: tầng tìm tờ là chỗ hỏng (cần thêm dữ liệu cảnh này)")
    for d in info["yolo9"]:
        print(f"  YOLO 9 lớp : {d['box']} {d['label']}@{d['score']} | Classifier nhìn lại: {d['clf']}@{d['clf_conf']} ({d['clf_status']})")
    if not info["yolo9"]:
        print("  YOLO 9 lớp : không có khung nào >= 0.10")
    for name, r in info["pipeline"].items():
        print(f"  Pipeline {name}: {r}")
    if a.out:
        cv2.imwrite(a.out, draw(img, info))
        print("Đã lưu", a.out)


if __name__ == "__main__":
    main()
