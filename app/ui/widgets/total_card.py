"""Thẻ lớn hiển thị TIỀN KHÁCH ĐƯA đang trong khung, số tờ và dòng gợi ý (đã ghi lượt chưa)."""
from __future__ import annotations

import customtkinter as ctk

from app import config
from app.core.aggregator import FrameState
from app.ui import texts, theme


class TotalCard(ctk.CTkFrame):
    def __init__(self, parent):
        super().__init__(parent, fg_color=theme.ACCENT, corner_radius=theme.RADIUS)
        self._cache: tuple | None = None
        self._title = ctk.CTkLabel(self, text=texts.TOTAL_TITLE, font=theme.font(12, True),
                                   text_color="#DDE6FF", anchor="w")
        self._title.pack(anchor="w", padx=18, pady=(10, 0))
        self._total = ctk.CTkLabel(self, text="0 ₫", font=theme.font(34, True),
                                   text_color=theme.ON_ACCENT, anchor="w")
        self._total.pack(anchor="w", padx=18)
        self._count = ctk.CTkLabel(self, text="", font=theme.font(13), text_color="#DDE6FF", anchor="w")
        self._count.pack(anchor="w", padx=18)
        self._hint = ctk.CTkLabel(self, text=texts.HINT_EMPTY, font=theme.font(12),
                                  text_color="#DDE6FF", anchor="w", justify="left", wraplength=340)
        self._hint.pack(anchor="w", padx=18, pady=(2, 10))

    def update_state(self, state: FrameState | None) -> None:
        if state is None or not state.tracks:
            self._set(0, "", texts.HINT_EMPTY, theme.ACCENT)
            return
        parts = [f"{state.n_sure} tờ được tính"]
        if state.n_unsure:
            parts.append(f"{state.n_unsure} chưa chắc")
        if state.n_unsure:
            hint = texts.HINT_UNSURE_ONLY if (state.n_sure == 0 and not config.LOG_ZERO_TURNS) else texts.HINT_UNSURE
            color = theme.WARN
        elif state.stable:
            hint, color = texts.HINT_STABLE.format(n=state.turn_no), theme.GOOD
        else:
            hint, color = texts.HINT_WORKING, theme.ACCENT
        self._set(state.total, "  ·  ".join(parts), hint, color)

    def _set(self, total: int, count: str, hint: str, color: str) -> None:
        key = (total, count, hint, color)
        if key == self._cache:                       # không đổi thì khỏi cấu hình lại widget (CustomTkinter vẽ lại rất tốn)
            return
        self._cache = key
        main, sub = (("#06261C", "#0B3D2E") if color == theme.GOOD else
                     ("#2B1D00", "#4A3300") if color == theme.WARN else
                     (theme.ON_ACCENT, "#DDE6FF"))
        self.configure(fg_color=color)
        self._title.configure(text_color=sub)
        self._total.configure(text=texts.fmt_vnd(total), text_color=main)
        self._count.configure(text=count, text_color=sub)
        self._hint.configure(text=hint, text_color=sub)