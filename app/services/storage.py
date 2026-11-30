"""Lưu trữ nhật ký quyên góp: mỗi lượt một dòng JSON Lines (chỉ ghi thêm) + một ảnh chụp, và xuất CSV.

    audit = AuditLog(session="20261129_083000")
    light = audit.log(donation, slot)        # lưu ảnh + ghi nhật ký; trả bản Donation nhẹ (không giữ ảnh)
    audit.error                              # lỗi ghi gần nhất (None = ổn)
    audit.export_csv("quyen_gop.csv")        # đọc lại toàn bộ nhật ký, ghi ra CSV (Excel đọc được tiếng Việt)

Thư mục và đường dẫn lấy từ app/config.py (AUDIT_LOG_PATH, SNAPSHOT_DIR, SNAPSHOT_*).
Nhật ký KHÔNG bao giờ bị sửa hoặc xoá dòng cũ; sửa sai = ghi thêm dòng mới.
"""
from __future__ import annotations

import csv
import json
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from app import config
from app.core.aggregator import Donation

CSV_FIELDS = ["session", "seq", "time", "label", "value", "confidence", "total_after", "review", "snapshot"]


class AuditLog:
    def __init__(self, session: str) -> None:
        self.session = session
        self.error: str | None = None

    def log(self, d: Donation, slot: np.ndarray | None = None) -> Donation:
        """Lưu ảnh chụp + một dòng nhật ký cho lượt `d`. Lỗi ghi không làm dừng việc đếm (xem self.error)."""
        self.error = None
        name = self._save_snapshot(d, slot)
        rec = dict(session=self.session, seq=d.seq,
                   time=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(d.t)),
                   label=d.label, value=d.value, confidence=round(d.confidence, 3),
                   total_after=d.total_after, review=d.review, snapshot=name)
        try:
            config.AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(config.AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError as exc:
            self.error = f"nhật ký: {type(exc).__name__}: {exc}"
        return replace(d, snapshot=None, snapshot_file=name)

    def export_csv(self, path: str | Path) -> str:
        """Xuất toàn bộ nhật ký (mọi phiên) ra CSV. Ném OSError nếu chưa có nhật ký hoặc không ghi được."""
        with open(config.AUDIT_LOG_PATH, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        with open(path, "w", newline="", encoding="utf-8-sig") as f:     # utf-8-sig: Excel đọc đúng tiếng Việt
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        return str(path)

    # ------------------------------------------------------------------ nội bộ
    def _save_snapshot(self, d: Donation, slot: np.ndarray | None) -> str:
        """Lưu ảnh chụp (vẽ khung tờ + số tiền, cắt quanh khe + tờ); trả tên file, '' nếu lỗi."""
        if d.snapshot is None:
            return ""
        try:
            img = d.snapshot.copy()
            cv2.polylines(img, [np.round(d.corners).astype(np.int32)], True, (0, 255, 0), 3, cv2.LINE_AA)
            if config.SNAPSHOT_CROP and slot is not None:
                pts = np.vstack([d.corners, slot]).astype(np.int32)
                x1, y1 = np.maximum(pts.min(axis=0) - config.SNAPSHOT_PAD_PX, 0)
                x2, y2 = pts.max(axis=0) + config.SNAPSHOT_PAD_PX
                img = img[y1:y2, x1:x2]
            cv2.putText(img, f"#{d.seq} {d.value} VND  total {d.total_after}", (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, config.SNAPSHOT_QUALITY])
            if not ok:
                return ""
            config.SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
            name = f"{self.session}_{d.seq:05d}_{d.value}.jpg"
            buf.tofile(str(config.SNAPSHOT_DIR / name))       # ghi được cả đường dẫn có dấu
            return name
        except Exception as exc:  # noqa: BLE001
            self.error = f"ảnh chụp: {type(exc).__name__}: {exc}"
            return ""