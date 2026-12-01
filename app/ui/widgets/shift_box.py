"""Ô nhập ca / nhân viên đang trực. Giá trị được ghi kèm mỗi lượt trong nhật ký.

    box = ShiftBox(parent, on_change=engine.set_ca)    # on_change(text) gọi mỗi khi gõ
"""
from __future__ import annotations

from typing import Callable

import customtkinter as ctk

from app.ui import texts, theme


class ShiftBox(ctk.CTkFrame):
    def __init__(self, parent, on_change: Callable[[str], None]):
        super().__init__(parent, fg_color=theme.CARD, corner_radius=theme.RADIUS_SM)
        self._var = ctk.StringVar()
        self._var.trace_add("write", lambda *_: on_change(self._var.get()))
        ctk.CTkLabel(self, text=texts.SHIFT_LABEL, font=theme.font(12), text_color=theme.MUTED,
                     anchor="w").pack(anchor="w", padx=14, pady=(10, 2))
        ctk.CTkEntry(self, textvariable=self._var, placeholder_text=texts.SHIFT_PLACEHOLDER, height=32,
                     font=theme.font(13), fg_color=theme.PANEL, border_width=0,
                     text_color=theme.TEXT).pack(fill="x", padx=14, pady=(0, 12))

    def text(self) -> str:
        return self._var.get().strip()