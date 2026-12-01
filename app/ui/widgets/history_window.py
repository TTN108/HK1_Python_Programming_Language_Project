"""Cửa sổ "Nhật ký" cho quản lý: xem lại từng lượt kèm ảnh, lọc theo ngày / ca, xem tổng.

    HistoryWindow(parent)      # tự đọc nhật ký; bấm một dòng để xem ảnh chụp của lượt đó

Mỗi dòng là một bản ghi trong nhật ký (một lượt, hoặc bản cập nhật rev > 1 của lượt đó khi có thêm tờ).
Tổng ở góc phải tính theo bản mới nhất của từng lượt. Dòng màu vàng = lượt có tờ chưa chắc, nên xem ảnh.
"""
from __future__ import annotations

import os
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import cv2
import customtkinter as ctk
import numpy as np
from PIL import Image, ImageTk

from app import config
from app.services.storage import NO_CA, AuditLog
from app.ui import texts, theme
from app.ui.widgets.control_bar import make_button

_COLUMNS = (("time", 80, "center"), ("ca", 130, "w"), ("turn", 70, "center"),
            ("n", 60, "center"), ("total", 110, "e"), ("note", 110, "w"))


class HistoryWindow(ctk.CTkToplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.title(texts.HIST_TITLE)
        self.geometry("1180x680")
        self.minsize(900, 520)
        self.configure(fg_color=theme.BG)
        self.after(200, self.lift)
        self._rows: dict[str, dict] = {}         # iid -> dòng nhật ký
        self._photo: ImageTk.PhotoImage | None = None
        self._path: Path | None = None           # ảnh đang xem
        self._date = ctk.StringVar(value=time.strftime("%Y-%m-%d"))
        self._ca = ctk.StringVar()

        # --- thanh lọc ---------------------------------------------------------------
        bar = ctk.CTkFrame(self, fg_color="transparent")
        bar.pack(fill="x", padx=16, pady=(14, 8))
        ctk.CTkLabel(bar, text=texts.HIST_DATE, font=theme.font(12), text_color=theme.MUTED).pack(side="left")
        date = ctk.CTkEntry(bar, textvariable=self._date, width=110, height=32, fg_color=theme.PANEL, border_width=0)
        date.pack(side="left", padx=(6, 16))
        ctk.CTkLabel(bar, text=texts.HIST_CA, font=theme.font(12), text_color=theme.MUTED).pack(side="left")
        ca = ctk.CTkEntry(bar, textvariable=self._ca, width=170, height=32, fg_color=theme.PANEL, border_width=0)
        ca.pack(side="left", padx=(6, 12))
        for entry in (date, ca):
            entry.bind("<Return>", lambda _e: self.reload())
        make_button(bar, texts.HIST_RELOAD, self.reload, width=90).pack(side="left")
        self._summary = ctk.CTkLabel(bar, text="", font=theme.font(14, True), text_color=theme.GOOD)
        self._summary.pack(side="right")

        # --- thân: danh sách lượt (trái) | ảnh (phải) ------------------------------------
        body = ctk.CTkFrame(self, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=16, pady=(0, 14))
        body.grid_columnconfigure(0, weight=3)
        body.grid_columnconfigure(1, weight=4)
        body.grid_rowconfigure(0, weight=1)

        left = ctk.CTkFrame(body, fg_color=theme.PANEL, corner_radius=theme.RADIUS_SM)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(0, weight=1)
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("Hist.Treeview", background=theme.CARD, fieldbackground=theme.CARD, foreground=theme.TEXT,
                        rowheight=28, borderwidth=0, font=(theme.FONT_FAMILY, 11))
        style.configure("Hist.Treeview.Heading", background=theme.PANEL, foreground=theme.MUTED, relief="flat",
                        font=(theme.FONT_FAMILY, 11, "bold"))
        style.map("Hist.Treeview", background=[("selected", theme.ACCENT)], foreground=[("selected", theme.ON_ACCENT)])
        self._tree = ttk.Treeview(left, columns=[c for c, _, _ in _COLUMNS], show="headings",
                                  style="Hist.Treeview", selectmode="browse")
        for col, width, anchor in _COLUMNS:
            self._tree.heading(col, text=texts.HIST_COLUMNS[col])
            self._tree.column(col, width=width, anchor=anchor, stretch=col in ("ca", "note"))
        self._tree.tag_configure("review", foreground=theme.WARN)
        self._tree.grid(row=0, column=0, sticky="nsew", padx=(8, 0), pady=8)
        scroll = ttk.Scrollbar(left, orient="vertical", command=self._tree.yview)
        scroll.grid(row=0, column=1, sticky="ns", pady=8, padx=(0, 6))
        self._tree.configure(yscrollcommand=scroll.set)
        self._tree.bind("<<TreeviewSelect>>", self._on_select)

        right = ctk.CTkFrame(body, fg_color=theme.PANEL, corner_radius=theme.RADIUS_SM)
        right.grid(row=0, column=1, sticky="nsew")
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(0, weight=1)
        self._image_box = ctk.CTkFrame(right, fg_color=theme.VIDEO_BG, corner_radius=theme.RADIUS_SM)
        self._image_box.grid(row=0, column=0, sticky="nsew", padx=10, pady=(10, 6))
        self._image = tk.Label(self._image_box, text=texts.HIST_PICK, font=theme.font(14), fg=theme.MUTED,
                               bg=theme.VIDEO_BG, bd=0, highlightthickness=0)
        self._image.place(relx=0.5, rely=0.5, anchor="center")
        foot = ctk.CTkFrame(right, fg_color="transparent")
        foot.grid(row=1, column=0, sticky="ew", padx=10, pady=(0, 10))
        self._detail = ctk.CTkLabel(foot, text="", font=theme.font(12), text_color=theme.TEXT,
                                    anchor="w", justify="left")
        self._detail.pack(side="left")
        if hasattr(os, "startfile"):                              # Windows: mở ảnh bằng trình xem ảnh mặc định
            make_button(foot, texts.HIST_OPEN_IMAGE, self._open_image, width=90).pack(side="right")

        self.reload()

    # ------------------------------------------------------------------ dữ liệu
    def reload(self) -> None:
        """Đọc lại nhật ký và áp bộ lọc ngày / ca, giữ nguyên dòng đang chọn nếu còn."""
        sel = self._tree.selection()
        prev_row = self._rows.get(sel[0]) if sel else None
        prev_key = (prev_row.get("session"), prev_row.get("turn"), prev_row.get("rev")) if prev_row else None

        rows = AuditLog.filter_rows(AuditLog.load(), self._date.get(), self._ca.get())
        self._tree.delete(*self._tree.get_children())
        self._rows.clear()
        match_iid = None
        for r in reversed(rows):                                  # mới nhất ở trên
            iid = self._tree.insert("", "end", values=self._values(r), tags=("review",) if r.get("review") else ())
            self._rows[iid] = r
            if prev_key is not None and (r.get("session"), r.get("turn"), r.get("rev")) == prev_key:
                match_iid = iid
        summary = AuditLog.summary(rows)
        n = sum(s["turns"] for s in summary.values())
        total = sum(s["total"] for s in summary.values())
        self._summary.configure(text=texts.HIST_SUMMARY.format(n=n, total=texts.fmt_vnd(total)) if rows
                                else texts.HIST_EMPTY)
        if match_iid is not None:
            self._tree.selection_set(match_iid)
            self._tree.see(match_iid)
            self._on_select()
        else:
            self._detail.configure(text="")
            self._show_message(texts.HIST_PICK)

    @staticmethod
    def _values(r: dict) -> tuple:
        return (str(r.get("time", ""))[11:19], r.get("ca") or NO_CA, f"#{r.get('turn')}.{r.get('rev')}",
                len(r.get("notes", [])), texts.fmt_vnd(int(r.get("total", 0))),
                texts.HIST_REVIEW if r.get("review") else "")

    # ------------------------------------------------------------------ xem ảnh
    def _on_select(self, _event=None) -> None:
        sel = self._tree.selection()
        r = self._rows.get(sel[0]) if sel else None
        if r is None:
            return
        self._detail.configure(text=texts.HIST_DETAIL.format(
            turn=r.get("turn"), rev=r.get("rev"), time=r.get("time"), ca=r.get("ca") or NO_CA,
            detail=AuditLog.breakdown(r.get("notes", [])) or "-", total=texts.fmt_vnd(int(r.get("total", 0)))))
        name = r.get("snapshot") or ""
        path = config.SNAPSHOT_DIR / name if name else None
        if path is None or not path.exists():
            self._path = None
            self._show_message(texts.HIST_NO_IMAGE)
            return
        self._path = path
        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)    # đọc được đường dẫn có dấu
        if img is None:
            self._show_message(texts.HIST_NO_IMAGE)
            return
        h, w = img.shape[:2]
        scale = min(max(self._image_box.winfo_width() - 8, 200) / w, max(self._image_box.winfo_height() - 8, 150) / h)
        size = (max(int(w * scale), 1), max(int(h * scale), 1))
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        self._photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        self._image.configure(image=self._photo, text="")

    def _show_message(self, text: str) -> None:
        self._photo = None
        self._image.configure(image="", text=text)

    def _open_image(self) -> None:
        if self._path is not None and hasattr(os, "startfile"):
            os.startfile(str(self._path))                         # noqa: S606 - chỉ mở ảnh nhật ký của chính ứng dụng