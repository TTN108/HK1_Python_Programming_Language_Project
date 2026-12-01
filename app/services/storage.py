"""Nhật ký thu ngân: mỗi LƯỢT (một lần khách đưa tiền) một dòng JSON Lines (chỉ ghi thêm) + một ảnh chụp.

    audit = AuditLog(session="20261130_083000")
    light = audit.log(turn, ca="Sáng - An")  # lưu ảnh + ghi nhật ký; trả bản Turn nhẹ (không giữ ảnh)
    rows = audit.load()                      # đọc lại toàn bộ nhật ký (danh sách dict)
    AuditLog.filter_rows(rows, date, ca)     # lọc theo ngày / ca
    AuditLog.latest(rows)                    # mỗi lượt lấy bản cập nhật (rev) mới nhất
    AuditLog.summary(rows)                   # tổng theo ca: {ca: {"turns", "total", "by_value"}}
    audit.export_csv("thu_ngan.csv")         # CSV (Excel đọc được tiếng Việt) + tổng theo ca

Đường dẫn lấy từ app/config.py (AUDIT_LOG_PATH, SNAPSHOT_DIR, SNAPSHOT_QUALITY).
Nhật ký KHÔNG bao giờ bị sửa hoặc xoá dòng cũ; trong cùng lượt, bản cập nhật là một dòng mới (rev + 1).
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
from app.core.aggregator import Turn

NO_CA = "(chưa nhập ca)"
GREEN, AMBER = (96, 214, 53), (74, 185, 245)       # BGR: tờ đã chắc / tờ chưa chắc


class AuditLog:
    def __init__(self, session: str) -> None:
        self.session = session
        self.error: str | None = None

    # ------------------------------------------------------------------ ghi
    def log(self, turn: Turn, ca: str = "") -> Turn:
        """Lưu ảnh chụp + một dòng nhật ký cho lượt `turn`. Lỗi ghi không làm dừng việc đếm (xem self.error)."""
        self.error = None
        name = self._save_snapshot(turn)
        rec = dict(session=self.session, turn=turn.turn, rev=turn.rev,
                   time=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(turn.t)), ca=ca,
                   notes=[dict(value=n.value, confidence=round(n.confidence, 3)) for n in turn.notes],
                   total=turn.total, review=turn.review, snapshot=name)
        try:
            config.AUDIT_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(config.AUDIT_LOG_PATH, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except OSError as exc:
            self.error = f"nhật ký: {type(exc).__name__}: {exc}"
        return replace(turn, snapshot=None, snapshot_file=name)

    # ------------------------------------------------------------------ đọc / tổng hợp
    @staticmethod
    def load() -> list[dict]:
        """Toàn bộ nhật ký, theo thứ tự ghi. File chưa có thì trả danh sách rỗng; dòng hỏng bị bỏ qua."""
        try:
            with open(config.AUDIT_LOG_PATH, encoding="utf-8") as f:
                lines = f.readlines()
        except OSError:
            return []
        rows = []
        for line in lines:
            try:
                rows.append(json.loads(line))
            except ValueError:
                continue
        return rows

    @staticmethod
    def filter_rows(rows: list[dict], date: str = "", ca: str = "") -> list[dict]:
        """Lọc theo ngày (tiền tố của 'time', ví dụ '2026-11-30') và ca (chứa chuỗi, không phân biệt hoa thường)."""
        date, ca = date.strip(), ca.strip().lower()
        return [r for r in rows if str(r.get("time", "")).startswith(date) and ca in str(r.get("ca") or "").lower()]

    @staticmethod
    def latest(rows: list[dict]) -> list[dict]:
        """Mỗi lượt (session, turn) chỉ lấy bản có rev lớn nhất, giữ thứ tự xuất hiện."""
        best: dict[tuple, dict] = {}
        for r in rows:
            key = (r.get("session"), r.get("turn"))
            if key not in best or r.get("rev", 1) >= best[key].get("rev", 1):
                best[key] = r
        return list(best.values())

    @staticmethod
    def summary(rows: list[dict]) -> dict[str, dict]:
        """Tổng theo ca (dùng bản mới nhất của từng lượt): số lượt, tổng tiền, số tờ theo mệnh giá."""
        out: dict[str, dict] = {}
        for r in AuditLog.latest(rows):
            s = out.setdefault(r.get("ca") or NO_CA, {"turns": 0, "total": 0, "by_value": {}})
            s["turns"] += 1
            s["total"] += int(r.get("total", 0))
            for n in r.get("notes", []):
                if n.get("value"):
                    s["by_value"][n["value"]] = s["by_value"].get(n["value"], 0) + 1
        return out

    @staticmethod
    def breakdown(notes: list[dict]) -> str:
        """[{'value': 50000}, {'value': 50000}, {'value': 20000}] -> '2x50000; 1x20000' (tờ chưa chắc: '?')."""
        counts: dict[int, int] = {}
        for n in notes:
            counts[n.get("value", 0)] = counts.get(n.get("value", 0), 0) + 1
        return "; ".join(f"{c}x{v or '?'}" for v, c in sorted(counts.items(), reverse=True))

    def export_csv(self, path: str | Path) -> str:
        """Xuất CSV: bảng các lượt (bản mới nhất) rồi tổng theo ca. Ném OSError nếu chưa có nhật ký hoặc không ghi được."""
        if not config.AUDIT_LOG_PATH.exists():
            raise FileNotFoundError("Chưa có nhật ký")
        rows = self.load()
        with open(path, "w", newline="", encoding="utf-8-sig") as f:     # utf-8-sig: Excel đọc đúng tiếng Việt
            w = csv.writer(f)
            w.writerow(["phien", "luot", "ban", "thoi_gian", "ca", "so_to", "tong_tien", "chi_tiet", "can_kiem_tra", "anh"])
            for r in self.latest(rows):
                notes = r.get("notes", [])
                w.writerow([r.get("session"), r.get("turn"), r.get("rev"), r.get("time"), r.get("ca", ""),
                            len(notes), r.get("total", 0), self.breakdown(notes), "co" if r.get("review") else "", r.get("snapshot", "")])
            w.writerow([])
            w.writerow(["TONG THEO CA", "so_luot", "tong_tien", "chi_tiet"])
            for ca, s in self.summary(rows).items():
                detail = "; ".join(f"{c}x{v}" for v, c in sorted(s["by_value"].items(), reverse=True))
                w.writerow([ca, s["turns"], s["total"], detail])
        return str(path)

    # ------------------------------------------------------------------ nội bộ
    def _save_snapshot(self, turn: Turn) -> str:
        """Lưu ảnh nguyên khung (thấy cả tay và các tờ), vẽ khung từng tờ + mệnh giá; trả tên file, '' nếu lỗi."""
        if turn.snapshot is None:
            return ""
        try:
            img = turn.snapshot.copy()
            for n in turn.notes:
                color = GREEN if n.value else AMBER
                pts = np.round(n.corners).astype(np.int32)
                cv2.polylines(img, [pts], True, color, 3, cv2.LINE_AA)
                x, y = int(pts[:, 0].min()), max(int(pts[:, 1].min()) - 8, 40)
                cv2.putText(img, str(n.value) if n.value else "?", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            color, 2, cv2.LINE_AA)
            cap = f"#{turn.turn}.{turn.rev}  {turn.total} VND  {time.strftime('%H:%M:%S', time.localtime(turn.t))}"
            cv2.putText(img, cap, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, config.SNAPSHOT_QUALITY])
            if not ok:
                return ""
            config.SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
            name = f"{self.session}_{turn.turn:04d}_{turn.rev}_{turn.total}.jpg"
            buf.tofile(str(config.SNAPSHOT_DIR / name))       # ghi được cả đường dẫn có dấu
            return name
        except Exception as exc:  # noqa: BLE001
            self.error = f"ảnh chụp: {type(exc).__name__}: {exc}"
            return ""