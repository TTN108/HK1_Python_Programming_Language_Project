"""Thanh thao tác (cuối cột phải): Chọn khe, Màn hình công khai, Làm mới theo dõi, Xuất CSV."""
from __future__ import annotations

from typing import Callable

import customtkinter as ctk

from app.ui import texts
from app.ui.widgets.control_bar import make_button


class ActionBar(ctk.CTkFrame):
    def __init__(self, parent, on_slot: Callable, on_dashboard: Callable, on_reset: Callable, on_export: Callable):
        super().__init__(parent, fg_color="transparent")
        self.grid_columnconfigure((0, 1), weight=1, uniform="a")
        self._btn_slot = make_button(self, texts.BTN_SLOT, on_slot, "primary")
        self._btn_slot.grid(row=0, column=0, sticky="ew", padx=(0, 4), pady=(0, 8))
        make_button(self, texts.BTN_DASHBOARD, on_dashboard, "good").grid(
            row=0, column=1, sticky="ew", padx=(4, 0), pady=(0, 8))
        make_button(self, texts.BTN_RESET, on_reset).grid(row=1, column=0, sticky="ew", padx=(0, 4))
        make_button(self, texts.BTN_EXPORT, on_export).grid(row=1, column=1, sticky="ew", padx=(4, 0))

    def set_slot_locked(self, locked: bool) -> None:
        self._btn_slot.configure(text=texts.BTN_SLOT_LOCKED if locked else texts.BTN_SLOT,
                                 state="disabled" if locked else "normal")