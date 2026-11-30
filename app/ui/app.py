"""Cửa sổ chính: ghép các widget lại và nối với Engine / Speaker.

Muốn THÊM/BỚT/ĐỔI VỊ TRÍ một khối giao diện -> sửa hàm _build_layout() ở đây.
Muốn đổi NỘI DUNG một khối -> sửa file tương ứng trong app/ui/widgets/.
Logic xử lý ảnh không nằm ở đây (xem app/core/ và app/engine.py).
"""
from __future__ import annotations

import time

import customtkinter as ctk
import numpy as np

from app import config
from app.core import model_registry
from app.engine import Engine
from app.services.speech import Speaker
from app.ui import texts, theme
from app.ui.overlay import draw_slot, draw_tracks
from app.ui.widgets.action_bar import ActionBar
from app.ui.widgets.control_bar import ControlBar
from app.ui.widgets.dashboard_window import DashboardWindow
from app.ui.widgets.header import Header
from app.ui.widgets.note_list import NoteList
from app.ui.widgets.settings_panel import SettingsPanel
from app.ui.widgets.status_bar import StatusBar
from app.ui.widgets.total_card import TotalCard
from app.ui.widgets.video_panel import VideoPanel

TICK_MS = 33                         # ~30 lần/giây kiểm tra có khung mới
UI_PERIOD = 1.0 / config.UI_MAX_FPS  # nhưng chỉ VẼ video tối đa UI_MAX_FPS lần/giây (vẽ Tk là phần tốn nhất)
STAT_PERIOD = 0.5                    # FPS / thời gian từng bước cập nhật 2 lần/giây
SLOT_POINTS = 4


class App(ctk.CTk):
    def __init__(self, engine: Engine, speaker: Speaker, auto_source: str | None = None):
        theme.apply_global_theme()
        super().__init__()
        self.engine, self.speaker = engine, speaker
        self._last_state = None
        self._last_id = -1
        self._last_draw = 0.0
        self._last_stat = 0.0
        self._running_ui = False
        self._picking = False                          # đang chọn vùng khe
        self._need_slot = False                        # vừa mở nguồn mà chưa có khe -> tự vào chế độ chọn
        self._pick_pts: list[tuple[int, int]] = []     # điểm đã bấm (toạ độ khung gốc)
        self._slot_wh: tuple[int, int] | None = None   # kích thước khung lúc chọn khe
        self._size_warned = False
        self._dash: DashboardWindow | None = None
        self._dash_poll = 0.0

        self.title(texts.WINDOW_TITLE)
        self.geometry(theme.WINDOW_SIZE)
        self.minsize(*theme.WINDOW_MIN)
        self.configure(fg_color=theme.BG)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_layout()
        self._init_state()
        self.after(TICK_MS, self._tick)
        if auto_source is not None:
            self.after(300, lambda: self._start_source(auto_source))

    # ------------------------------------------------------------------ bố cục
    def _build_layout(self) -> None:
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        self.header = Header(self)
        self.header.grid(row=0, column=0, sticky="ew", padx=24, pady=(16, 8))

        body = ctk.CTkFrame(self, fg_color="transparent")
        body.grid(row=1, column=0, sticky="nsew", padx=24)
        body.grid_columnconfigure(0, weight=1)
        body.grid_rowconfigure(0, weight=1)

        # --- cột trái: video + điều khiển nguồn ---------------------------------
        left = ctk.CTkFrame(body, fg_color=theme.PANEL, corner_radius=theme.RADIUS)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        left.grid_columnconfigure(0, weight=1)
        left.grid_rowconfigure(0, weight=1)
        self.video = VideoPanel(left, on_click=self._on_video_click, on_undo=self._undo_pick)
        self.video.grid(row=0, column=0, sticky="nsew", padx=14, pady=(14, 10))
        self.controls = ControlBar(left, on_toggle=self._toggle, on_open=self._open_file)
        self.controls.grid(row=1, column=0, sticky="ew", padx=14, pady=(0, 14))

        # --- cột phải: kết quả ----------------------------------------------------
        right = ctk.CTkFrame(body, fg_color=theme.PANEL, corner_radius=theme.RADIUS, width=theme.SIDEBAR_WIDTH)
        right.grid(row=0, column=1, sticky="ns")
        right.grid_propagate(False)
        right.grid_columnconfigure(0, weight=1)
        right.grid_rowconfigure(1, weight=1)

        self.total_card = TotalCard(right)
        self.total_card.grid(row=0, column=0, sticky="ew", padx=14, pady=(14, 10))
        self.note_list = NoteList(right)
        self.note_list.grid(row=1, column=0, sticky="nsew", padx=10)
        conf = self.engine.classifier.conf_threshold if self.engine.classifier else config.CONF_THRESHOLD
        self.settings = SettingsPanel(right, conf=conf, sound=self.speaker.enabled, tta=config.USE_TTA,
                                      on_conf=self.engine.set_conf_threshold,
                                      on_sound=self._set_sound, on_tta=self.engine.set_tta,
                                      model_names=[m.name for m in self.engine.models],
                                      model_current=self.engine.classifier.name if self.engine.classifier else None,
                                      on_model=self._switch_model,
                                      hide=config.HIDE_NOT_MONEY, on_hide=self.engine.set_hide_not_money)
        self.settings.grid(row=2, column=0, sticky="ew", padx=14, pady=(8, 8))
        self.actions = ActionBar(right, on_slot=self._begin_pick, on_dashboard=self._open_dashboard,
                                 on_reset=self._reset, on_export=self._export)
        self.actions.grid(row=3, column=0, sticky="ew", padx=14, pady=(0, 14))

        self.status = StatusBar(self)
        self.status.grid(row=2, column=0, sticky="ew", padx=28, pady=(6, 10))

    def _init_state(self) -> None:
        if self.engine.ready:
            self._show_model(self.engine.current_model)
        else:
            self.header.set_model_status(False)
            self.video.show_message(
                "⚠ Chưa nạp được mô hình nhận diện\n\n"
                f"{self.engine.error}\n\n"
                f"Kiểm tra file {config.CLASSIFIER_PATH.name} trong thư mục models/ và gói onnxruntime.")

    # ------------------------------------------------------------------ mô hình
    def _show_model(self, info: model_registry.ModelInfo | None) -> None:
        """Cập nhật huy hiệu ở tiêu đề và dòng chú thích trong cài đặt theo mô hình đang dùng."""
        if info is None:
            return
        self.header.set_model_status(True, info.name)
        self.settings.set_model(info.name)
        if info.trusted:
            self.settings.set_model_note(texts.MODEL_INFO.format(
                n=len(info.classes), src=model_registry.SOURCE_TEXT[info.classes_source], mb=info.size_mb))
        else:
            self.settings.set_model_note(texts.MODEL_UNTRUSTED.format(name=info.name), warn=True)

    def _switch_model(self, name: str) -> None:
        info = next((m for m in self.engine.models if m.name == name), None)
        if info is None:
            return
        try:
            self.engine.load_model(info.path)
        except Exception as exc:  # noqa: BLE001 - lỗi nạp mô hình hiển thị nguyên văn, giữ mô hình cũ
            self.status.flash(texts.MODEL_SWITCH_FAILED.format(err=f"{type(exc).__name__}: {exc}"), theme.DANGER, 8.0)
            self._show_model(self.engine.current_model)       # trả ô chọn về mô hình đang dùng
            return
        self._show_model(info)
        self.status.flash(texts.MODEL_SWITCHED.format(name=name), theme.GOOD)

    # ------------------------------------------------------------------ vòng lặp cập nhật giao diện
    def _tick(self) -> None:
        now = time.perf_counter()
        out = self.engine.latest()
        if out.frame_id != self._last_id or out.state is not self._last_state:
            self._last_id, self._last_state = out.frame_id, out.state
            if out.frame is not None and now - self._last_draw >= UI_PERIOD:   # giới hạn tần suất VẼ video
                self._last_draw = now
                self._watch_slot(out.frame)
                self._render(out.frame, out.state)
            self.total_card.update_state(out.state, self.engine.slot_ready)
            self.note_list.update_state(out.state)
            if now - self._last_stat >= STAT_PERIOD:
                self._last_stat = now
                self.header.set_fps(out.fps, out.timings.get("cam_fps", 0.0))
                self.status.set_timings(out.timings)

        for d in self.engine.pop_donations():               # tờ vừa vào khe
            self._on_donation(d)
        self._poll_dashboard()

        if out.ended and not self.engine.running and self._running_ui:
            self._finish_source(out.message)
        self.after(TICK_MS, self._tick)

    def _render(self, frame: np.ndarray, state) -> None:
        """Co khung trước, vẽ lớp phủ lên ảnh đã co (nhỏ hơn nhiều so với vẽ lên khung gốc), rồi hiển thị."""
        img, s = self.video.fit(frame)
        draw_tracks(img, state, s)
        slot = self.engine.slot
        if slot is not None:
            draw_slot(img, slot * s, locked=True)
        elif self._pick_pts:
            draw_slot(img, np.asarray(self._pick_pts, np.float32) * s, locked=False)
        self.video.show(img)

    # ------------------------------------------------------------------ nguồn ảnh
    def _toggle(self) -> None:
        if self._running_ui:
            self._stop_source()
        else:
            self._start_source(self.controls.camera_index())

    def _start_source(self, source) -> None:
        try:
            self.engine.start_camera(source)
        except RuntimeError as exc:
            self.video.show_message(f"⚠ {exc}")
            self.status.flash(str(exc), theme.DANGER)
            return
        self._set_running(True)
        self._need_slot = True                              # chưa có khe thì tự vào chế độ chọn khe

    def _stop_source(self) -> None:
        self.engine.stop()
        self._set_running(False)

    def _finish_source(self, message: str) -> None:
        """Video hết hoặc luồng nền gặp lỗi."""
        self.engine.stop()
        self._set_running(False)
        self.status.flash(message or "Đã hết video", theme.WARN if not message else theme.DANGER, 6.0)

    def _set_running(self, running: bool) -> None:
        self._running_ui = running
        self.controls.set_running(running)

    def _open_file(self) -> None:
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            title="Chọn video", filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("Tất cả", "*.*")])
        if path:
            self._start_source(path)

    # ------------------------------------------------------------------ khe quyên góp
    def _watch_slot(self, frame: np.ndarray) -> None:
        """Mở nguồn mà chưa có khe -> tự vào chế độ chọn; cảnh báo nếu độ phân giải đổi sau khi chọn."""
        if self._need_slot and not self.engine.slot_ready:
            self._begin_pick()
        size = (frame.shape[1], frame.shape[0])
        if self._slot_wh and size != self._slot_wh and not self._size_warned:
            self._size_warned = True
            self.status.flash(texts.SLOT_SIZE_CHANGED, theme.DANGER, 10.0)

    def _begin_pick(self) -> None:
        if self.engine.slot_ready:
            self.status.flash(texts.SLOT_LOCKED_INFO, theme.WARN)
            return
        if self.engine.latest().frame is None:
            self.status.flash(texts.SLOT_NEED_VIDEO, theme.WARN)
            return
        self._need_slot, self._picking, self._pick_pts = False, True, []
        self.video.set_pickable(True)
        self.status.flash(texts.SLOT_PICK_HELP, theme.WARN, 600.0)

    def _undo_pick(self) -> None:
        if self._picking and self._pick_pts:
            self._pick_pts.pop()

    def _on_video_click(self, x: int, y: int) -> None:
        if not self._picking:
            return
        self._pick_pts.append((x, y))
        if len(self._pick_pts) < SLOT_POINTS:
            return
        from tkinter import messagebox
        pts = np.array(self._pick_pts, np.float32)
        c = pts.mean(axis=0)
        pts = pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]    # xếp theo vòng, tránh bị bắt chéo
        if not messagebox.askyesno(texts.SLOT_CONFIRM_TITLE, texts.SLOT_CONFIRM, parent=self):
            self._pick_pts = []                                                    # chọn lại từ đầu
            return
        try:
            self.engine.set_slot(pts)                                              # khoá: chỉ đổi được khi chạy lại chương trình
        except (RuntimeError, ValueError) as exc:
            self.status.flash(str(exc), theme.DANGER, 8.0)
            self._pick_pts = []
            return
        frame = self.engine.latest().frame
        self._slot_wh = (frame.shape[1], frame.shape[0]) if frame is not None else None
        self._picking, self._pick_pts = False, []
        self.video.set_pickable(False)
        self.actions.set_slot_locked(True)
        self.status.flash(texts.SLOT_LOCKED, theme.GOOD, 6.0)

    def _on_donation(self, d) -> None:
        """Một lượt quyên góp mới: âm thanh cảm ơn, thông báo, biểu ngữ trên Dashboard."""
        self.status.set_session(d.seq, texts.fmt_vnd(d.total_after))
        if d.value > 0:
            self.speaker.say_thanks(d.value, d.total_after)
            self.status.flash(texts.DONATION_FLASH.format(seq=d.seq, value=texts.fmt_vnd(d.value),
                                                          total=texts.fmt_vnd(d.total_after)), theme.GOOD, 5.0)
        else:
            self.status.flash(texts.DONATION_REVIEW.format(seq=d.seq), theme.WARN, 8.0)
        if self._dash is not None and self._dash.winfo_exists():
            self._dash.show_thanks(d)

    def _open_dashboard(self) -> None:
        if self._dash is not None and self._dash.winfo_exists():
            self._dash.focus()
            return
        self._dash = DashboardWindow(self)
        self._dash.update_data(self.engine.dashboard())

    def _poll_dashboard(self) -> None:
        if self._dash is None or not self._dash.winfo_exists():
            return
        now = time.time()
        if now - self._dash_poll >= 0.25:                 # 4 lần/giây là đủ cho màn hình công khai
            self._dash_poll = now
            self._dash.update_data(self.engine.dashboard())

    # ------------------------------------------------------------------ thao tác
    def _reset(self) -> None:
        self.engine.reset()
        self.status.flash(texts.RESET_DONE, theme.MUTED)

    def _export(self) -> None:
        if not config.AUDIT_LOG_PATH.exists():
            self.status.flash(texts.EXPORT_EMPTY, theme.WARN)
            return
        from tkinter import filedialog
        config.EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        path = filedialog.asksaveasfilename(
            title="Xuất nhật ký quyên góp", initialdir=str(config.EXPORT_DIR), defaultextension=".csv",
            initialfile="quyen_gop.csv", filetypes=[("CSV", "*.csv")])
        if not path:
            return
        try:
            self.status.flash(f"Đã xuất: {self.engine.export_csv(path)}", theme.GOOD)
        except OSError as exc:
            self.status.flash(f"Không xuất được: {exc}", theme.DANGER)

    def _set_sound(self, enabled: bool) -> None:
        self.speaker.enabled = enabled

    # ------------------------------------------------------------------ đóng cửa sổ
    def _on_close(self) -> None:
        self.engine.stop()
        self.speaker.close()
        self.destroy()


def run(source: str | None = None, sound: bool = True) -> None:
    engine = Engine()
    speaker = Speaker(enabled=sound and config.SOUND_ENABLED)
    App(engine, speaker, auto_source=source).mainloop()