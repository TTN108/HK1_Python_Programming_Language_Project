"""Danh sách các tờ đang trong khung (chỉ đọc).

Dựng sẵn MAX_NOTES dòng rồi cập nhật tại chỗ: không tạo/xoá widget khi tờ xuất hiện hay biến mất
(tạo widget CustomTkinter rất tốn, dễ làm giật hình trên máy yếu).

    note_list = NoteList(parent)
    note_list.update_state(state)
"""
from __future__ import annotations

import customtkinter as ctk

from app import config
from app.core.aggregator import COUNTED, FrameState, TrackView
from app.ui import texts, theme


class _Row(ctk.CTkFrame):
    def __init__(self, parent):
        super().__init__(parent, fg_color=theme.CARD, corner_radius=theme.RADIUS_SM)
        self._cache: tuple | None = None
        self.grid_columnconfigure(1, weight=1)
        self._bar = ctk.CTkFrame(self, width=6, height=44, corner_radius=3, fg_color=theme.MUTED)
        self._bar.grid(row=0, column=0, rowspan=2, padx=(10, 10), pady=8, sticky="ns")
        self._title = ctk.CTkLabel(self, text="", font=theme.font(16, True), text_color=theme.TEXT, anchor="w")
        self._title.grid(row=0, column=1, sticky="sw", pady=(8, 0))
        self._sub = ctk.CTkLabel(self, text="", font=theme.font(11), text_color=theme.MUTED, anchor="w")
        self._sub.grid(row=1, column=1, sticky="nw", pady=(0, 8))

    def refresh(self, v: TrackView) -> None:
        key = (v.status, v.value, v.guess, round(v.confidence, 2), v.visible, v.reasons, v.presence)
        if key == self._cache:
            return
        self._cache = key
        color = theme.STATUS_COLOR.get(v.status, theme.MUTED)
        if v.status in COUNTED:
            title = texts.fmt_vnd(v.value)
            color = theme.DENOM_COLOR.get(v.value, color)
        elif v.guess and v.guess != config.NOT_MONEY_CLASS:
            title = f"{texts.fmt_vnd(config.class_to_value(v.guess))} ?"
        else:
            title = "…"
        sub = texts.STATUS_TEXT.get(v.status, v.status)
        warn = [texts.REASON_TEXT.get(r, r) for r in v.reasons if r in config.WARNING_REASONS]
        if warn:
            sub += " (" + ", ".join(warn) + ")"
        elif v.status == "stable":
            sub += f" · {v.confidence:.0%}"
        sub += texts.PRESENCE_TEXT.get(v.presence, "")
        if not v.visible and v.presence != "covered":
            sub += texts.LOST_SUFFIX
        self._bar.configure(fg_color=color)
        self._title.configure(text=title, text_color=theme.TEXT if v.visible else theme.MUTED)
        self._sub.configure(text=sub)


class NoteList(ctk.CTkFrame):
    def __init__(self, parent):
        super().__init__(parent, fg_color="transparent")
        ctk.CTkLabel(self, text=texts.LIST_TITLE, font=theme.font(14, True), text_color=theme.TEXT,
                     anchor="w").pack(anchor="w", padx=6, pady=(0, 4))
        self._rows = [_Row(self) for _ in range(config.MAX_NOTES)]
        self._empty = ctk.CTkLabel(self, text=texts.LIST_EMPTY, font=theme.font(13), text_color=theme.MUTED)
        self._shown = -1

    def update_state(self, state: FrameState | None) -> None:
        tracks = state.tracks[: len(self._rows)] if state else []     # tracks đã sắp trái -> phải
        if len(tracks) != self._shown:                                # chỉ xếp lại khi số dòng đổi
            self._shown = len(tracks)
            self._empty.pack_forget()
            for row in self._rows:
                row.pack_forget()
            if not tracks:
                self._empty.pack(pady=28)
            for row in self._rows[: len(tracks)]:
                row.pack(fill="x", pady=3, padx=2)
        for row, v in zip(self._rows, tracks):
            row.refresh(v)