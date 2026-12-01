"""Khung hiển thị video. Co khung gốc về vừa khung, vẽ lớp phủ trên ảnh ĐÃ CO rồi hiển thị.

    small, scale = panel.fit(frame_bgr)      # ảnh BGR đã co + tỉ lệ co
    draw_tracks(small, state, scale)         # vẽ lên ảnh nhỏ (rẻ hơn vẽ lên ảnh gốc)
    panel.show(small)
"""
from __future__ import annotations

import tkinter as tk

import cv2
import customtkinter as ctk
import numpy as np
from PIL import Image, ImageTk

from app.ui import texts, theme


class VideoPanel(ctk.CTkFrame):
    def __init__(self, parent):
        super().__init__(parent, fg_color=theme.VIDEO_BG, corner_radius=theme.RADIUS_SM)
        # tk.Label thuần + PhotoImage dùng lại: nhanh hơn nhiều so với CTkLabel + CTkImage dựng mới mỗi khung
        self._label = tk.Label(self, text=texts.VIDEO_PLACEHOLDER, font=theme.font(16), fg=theme.MUTED,
                               bg=theme.VIDEO_BG, bd=0, highlightthickness=0)
        self._label.place(relx=0.5, rely=0.5, anchor="center")   # place() không làm khung "phình" theo ảnh
        self._photo: ImageTk.PhotoImage | None = None

    def fit(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, float]:
        """Co khung về vừa khung hiển thị. Trả (ảnh BGR đã co, tỉ lệ co)."""
        h, w = frame_bgr.shape[:2]
        scale = min(max(self.winfo_width() - 8, 160) / w, max(self.winfo_height() - 8, 120) / h)
        size = (max(int(w * scale), 1), max(int(h * scale), 1))
        return cv2.resize(frame_bgr, size, interpolation=cv2.INTER_LINEAR), size[0] / w

    def show(self, small_bgr: np.ndarray) -> None:
        img = Image.fromarray(cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB))
        if self._photo is None or self._photo.width() != img.width or self._photo.height() != img.height:
            self._photo = ImageTk.PhotoImage(img)
            self._label.configure(image=self._photo, text="")
        else:
            self._photo.paste(img)                               # ghi đè lên PhotoImage cũ, không cấp phát mới

    def show_message(self, text: str) -> None:
        """Quay về màn hình chữ (chưa có video, hoặc báo lỗi)."""
        self._photo = None
        self._label.configure(image="", text=text)