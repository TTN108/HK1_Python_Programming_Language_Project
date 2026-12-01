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
        self._db = None
        self._db_session_id: int | None = None
        self._db_batch_ids: dict[int, int] = {}
        self._db_last_ca: str = ""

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
        self._mirror_sqlite(turn, ca, name)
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

    def export_excel(self, path: str | Path) -> str:
        """Xuất báo cáo Excel (.xlsx) 2 sheet ('Tổng hợp' & 'Chi tiết') theo chuẩn TV4."""
        if not config.AUDIT_LOG_PATH.exists():
            raise FileNotFoundError("Chưa có nhật ký")
        try:
            from openpyxl import Workbook
            from openpyxl.styles import Alignment, Font, PatternFill
        except ImportError as exc:
            raise RuntimeError("Thiếu thư viện openpyxl. Chạy: pip install openpyxl") from exc

        rows = self.load()
        latest_rows = self.latest(rows)
        by_ca = self.summary(rows)

        wb = Workbook()
        header_font = Font(bold=True, color="FFFFFF")
        header_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
        bold_font = Font(bold=True)

        # --- Sheet 1: Tổng hợp ---
        ws_sum = wb.active
        ws_sum.title = "Tổng hợp"
        ws_sum.append(["Mệnh giá (VND)", "Số tờ", "Thành tiền (VND)"])
        for cell in ws_sum[1]:
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center")

        counts = {d: 0 for d in config.DEFAULT_DENOMINATIONS}
        for r in latest_rows:
            for n in r.get("notes", []):
                val = int(n.get("value", 0) or 0)
                if val > 0:
                    counts[val] = counts.get(val, 0) + 1
        grand_notes = sum(counts.values())
        grand_total = sum(d * c for d, c in counts.items())

        for denom in sorted(counts):
            c = counts[denom]
            ws_sum.append([denom, c, denom * c])
        ws_sum.append(["TỔNG CỘNG", grand_notes, grand_total])
        for cell in ws_sum[ws_sum.max_row]:
            cell.font = bold_font
        for row in ws_sum.iter_rows(min_row=2, max_row=ws_sum.max_row):
            if isinstance(row[0].value, int):
                row[0].number_format = "#,##0"
            row[2].number_format = "#,##0"

        ws_sum.append([])
        ca_header_row = ws_sum.max_row + 1
        ws_sum.append(["TỔNG THEO CA", "Số lượt", "Tổng tiền (VND)", "Chi tiết"])
        for cell in ws_sum[ca_header_row]:
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center")
        for ca, s in by_ca.items():
            detail = "; ".join(f"{c}x{v}" for v, c in sorted(s["by_value"].items(), reverse=True))
            ws_sum.append([ca, s["turns"], s["total"], detail])
            ws_sum.cell(row=ws_sum.max_row, column=3).number_format = "#,##0"

        for col, width in (("A", 24), ("B", 14), ("C", 22), ("D", 38)):
            ws_sum.column_dimensions[col].width = width

        # --- Sheet 2: Chi tiết ---
        ws_det = wb.create_sheet(title="Chi tiết")
        ws_det.append(["Phiên", "Lượt", "Bản", "Thời điểm", "Ca", "Số tờ", "Tổng tiền (VND)", "Chi tiết", "Cần kiểm tra", "Ảnh lưu vết"])
        for cell in ws_det[1]:
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center")
        for r in latest_rows:
            notes = r.get("notes", [])
            ws_det.append([
                r.get("session", ""),
                r.get("turn", 0),
                r.get("rev", 1),
                r.get("time", ""),
                r.get("ca") or NO_CA,
                len(notes),
                int(r.get("total", 0)),
                self.breakdown(notes),
                "Có" if r.get("review") else "Không",
                r.get("snapshot", ""),
            ])
            ws_det.cell(row=ws_det.max_row, column=7).number_format = "#,##0"
        for col, width in (("A", 18), ("B", 8), ("C", 8), ("D", 20), ("E", 18), ("F", 10), ("G", 18), ("H", 26), ("I", 14), ("J", 34)):
            ws_det.column_dimensions[col].width = width

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        wb.save(str(out))
        return str(out)

    # ------------------------------------------------------------------ nội bộ
    def _mirror_sqlite(self, turn: Turn, ca: str, snapshot_name: str) -> None:
        """Ghi song song vào SQLite của TV4 (best-effort, lỗi không làm gián đoạn việc đếm)."""
        try:
            from src.storage.sqlite_db import StorageDB
            from src.storage.totals import NoteRecord

            if self._db is None:
                self._db = StorageDB(str(config.DB_PATH))
                self._db_session_id = self._db.create_session(note=f"Ca: {ca or NO_CA}")
                self._db_last_ca = ca
            elif ca and ca != self._db_last_ca and self._db_session_id is not None:
                self._db.update_session_note(self._db_session_id, f"Ca: {ca}")
                self._db_last_ca = ca

            if turn.turn in self._db_batch_ids:
                self._db.delete_batch(self._db_batch_ids[turn.turn])

            records = [
                NoteRecord(
                    denomination=str(n.value) if n.value > 0 else "không chắc chắn",
                    confidence=float(n.confidence),
                    bbox=n.corners.round().astype(int).tolist() if n.corners is not None else None,
                )
                for n in turn.notes
            ]
            batch_id, _ = self._db.save_batch(self._db_session_id, records, image_path=snapshot_name)
            self._db_batch_ids[turn.turn] = batch_id
        except Exception:  # noqa: BLE001
            pass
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