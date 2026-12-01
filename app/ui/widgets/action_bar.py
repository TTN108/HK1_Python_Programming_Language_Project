"""Thanh thao tác (cuối cột phải): Nhật ký (quản lý), Xuất CSV, Làm mới theo dõi."""
from __future__ import annotations

from typing import Callable

import customtkinter as ctk

from app.ui import texts
from app.ui.widgets.control_bar import make_button


class ActionBar(ctk.CTkFrame):
    def __init__(self, parent, on_history: Callable, on_reset: Callable, on_export: Callable):
        super().__init__(parent, fg_color="transparent")
        self.grid_columnconfigure((0, 1), weight=1, uniform="a")
        make_button(self, texts.BTN_HISTORY, on_history, "primary").grid(
            row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        make_button(self, texts.BTN_RESET, on_reset).grid(row=1, column=0, sticky="ew", padx=(0, 4))
        make_button(self, texts.BTN_EXPORT, on_export).grid(row=1, column=1, sticky="ew", padx=(4, 0))