"""Thu các khung KHÓ từ camera/video để gắn nhãn và train lại (đây là cách sửa gốc lỗi cầm nhiều tờ).

    python -m tools.harvest_hard_frames --cam 0 --out hard_frames          # camera, xem trực tiếp
    python -m tools.harvest_hard_frames --video clip.mp4 --out hard_frames --headless

Một khung được lưu khi (tối đa 1 khung/--gap giây):
  - bạn bấm SPACE (thủ công), hoặc
  - YOLO 1 lớp KHÔNG thấy gì nhưng YOLO 9 lớp thấy vật giống tiền (khung bị sót), hoặc
  - YOLO 1 lớp và YOLO 9 lớp bất đồng về SỐ tờ, hoặc
  - mọi khung YOLO đều bị Classifier cho là "chưa chắc" (nhãn mơ hồ).
Mỗi ảnh đi kèm:  <tên>.txt  nhãn YOLO GỢI Ý (9 lớp, từ YOLO 9 ngưỡng thấp: CHỈ để sửa tay cho nhanh, đừng tin) và <tên>.json (lý do).
Gắn nhãn: mở ảnh trong tools/quick_label.py (chế độ --overlap) hoặc Roboflow/CVAT, bao phần NHÌN THẤY của MỖI tờ.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import config                                         # noqa: E402
from app.core.classifier import CurrencyClassifier              # noqa: E402
from app.core.note_detector import YoloNoteDetector             # noqa: E402
from app.core.rectify import rectify                            # noqa: E402


def hard_reasons(img: np.ndarray, d1: YoloNoteDetector, d9: YoloNoteDetector, clf) -> tuple[list[str], list]:
    """Trả (các lý do khung này khó, danh sách khung YOLO9 gợi ý)."""
    n1 = d1.detect(img)
    boxes9 = d9.detect(img)
    reasons: list[str] = []
    if not n1 and boxes9:
        reasons.append("yolo1_khong_thay_nhung_yolo9_thay")
    elif n1 and boxes9 and len(n1) != len(boxes9):
        reasons.append(f"bat_dong_so_to_{len(n1)}_vs_{len(boxes9)}")
    if boxes9:
        res = clf.predict_batch([rectify(img, b).image for b in boxes9])
        if all(r.status != "ok" for r in res):
            reasons.append("classifier_khong_chac_voi_moi_khung")
    return reasons, boxes9


def save_frame(img: np.ndarray, boxes9, reasons: list[str], out: Path, stem: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"{stem}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    h, w = img.shape[:2]
    lines = []
    for b in boxes9:
        x1, y1, x2, y2 = b.box
        cid = b.cls_id if b.cls_id is not None else 0
        lines.append(f"{cid} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
    (out / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    (out / f"{stem}.json").write_text(json.dumps({"reasons": reasons, "n_suggested": len(boxes9)}, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--cam", default="0")
    src.add_argument("--video", default=None)
    ap.add_argument("--out", default="hard_frames")
    ap.add_argument("--gap", type=float, default=1.0, help="giây tối thiểu giữa hai lần lưu tự động")
    ap.add_argument("--every", type=int, default=3, help="chỉ xét 1 trong mỗi N khung (đỡ tốn CPU)")
    ap.add_argument("--max", type=int, default=400)
    ap.add_argument("--headless", action="store_true", help="không mở cửa sổ (chạy trên video)")
    a = ap.parse_args()

    for p in (config.YOLO_DETECTOR_PATH, config.YOLO9_OVERLAP_PATH):
        if not p.exists():
            raise SystemExit(f"Thiếu mô hình {p}")
    d1 = YoloNoteDetector(config.YOLO_DETECTOR_PATH, max_notes=8)
    d9 = YoloNoteDetector(config.YOLO9_OVERLAP_PATH, conf_threshold=0.10, max_notes=8)
    clf = CurrencyClassifier()
    cap = cv2.VideoCapture(a.video if a.video else (int(a.cam) if a.cam.isdigit() else a.cam))
    out, saved, last, i = Path(a.out), 0, 0.0, 0
    while saved < a.max:
        ok, frame = cap.read()
        if not ok:
            break
        i += 1
        manual = False
        if not a.headless:
            view = frame.copy()
            cv2.putText(view, f"SPACE: luu khung nay | da luu {saved} | q: thoat", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("harvest", view)
            k = cv2.waitKey(1) & 0xFF
            if k == ord("q"):
                break
            manual = k == ord(" ")
        if not manual and i % max(1, a.every):
            continue
        reasons, boxes9 = hard_reasons(frame, d1, d9, clf)
        if manual:
            reasons.append("thu_cong")
        now = time.time()
        if reasons and (manual or now - last >= a.gap):
            save_frame(frame, boxes9, reasons, out, f"{time.strftime('%Y%m%d_%H%M%S')}_{saved:04d}")
            saved, last = saved + 1, now
            print(f"[{saved}] đã lưu ({', '.join(reasons)})")
    cap.release()
    cv2.destroyAllWindows()
    print(f"Xong: {saved} khung khó -> {out}/")


if __name__ == "__main__":
    main()
