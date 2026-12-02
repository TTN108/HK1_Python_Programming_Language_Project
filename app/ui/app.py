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
from app.ui.overlay import draw_roi, draw_tracks
from app.ui.widgets.action_bar import ActionBar
from app.ui.widgets.control_bar import ControlBar
from app.ui.widgets.header import Header
from app.ui.widgets.history_window import HistoryWindow
from app.ui.widgets.note_list import NoteList
from app.ui.widgets.settings_panel import SettingsPanel
from app.ui.widgets.shift_box import ShiftBox
from app.ui.widgets.status_bar import StatusBar
from app.ui.widgets.total_card import TotalCard
from app.ui.widgets.video_panel import VideoPanel

TICK_MS = 33                         # ~30 lần/giây kiểm tra có khung mới
UI_PERIOD = 1.0 / config.UI_MAX_FPS  # nhưng chỉ VẼ video tối đa UI_MAX_FPS lần/giây (vẽ Tk là phần tốn nhất)
STAT_PERIOD = 0.5                    # FPS / thời gian từng bước / số lượt cập nhật 2 lần/giây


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
        self._hist: HistoryWindow | None = None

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
        self.video = VideoPanel(left)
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
        self.total_card.grid(row=0, column=0, sticky="ew", padx=14, pady=(10, 6))
        self.note_list = NoteList(right)
        self.note_list.grid(row=1, column=0, sticky="nsew", padx=10)
        self.shift = ShiftBox(right, on_change=self.engine.set_ca)
        self.shift.grid(row=2, column=0, sticky="ew", padx=14, pady=(6, 0))
        conf = self.engine.classifier.conf_threshold if self.engine.classifier else config.CONF_THRESHOLD
        self.settings = SettingsPanel(right, conf=conf, sound=self.speaker.enabled, tta=config.USE_TTA,
                                      on_conf=self.engine.set_conf_threshold,
                                      on_sound=self._set_sound, on_tta=self.engine.set_tta,
                                      model_names=[m.name for m in self.engine.models],
                                      model_current=self.engine.classifier.name if self.engine.classifier else None,
                                      on_model=self._switch_model,
                                      hide=config.HIDE_NOT_MONEY, on_hide=self.engine.set_hide_not_money,
                                      use_roi=self.engine.use_roi, on_roi=self.engine.set_use_roi,
                                      overlap_mode=self.engine.overlap_mode,
                                      overlap_available=self.engine.overlap_available,
                                      on_overlap=self._set_overlap)
        self.settings.grid(row=3, column=0, sticky="ew", padx=14, pady=(6, 6))
        self.actions = ActionBar(right, on_history=self._open_history, on_reset=self._reset, on_export=self._export)
        self.actions.grid(row=4, column=0, sticky="ew", padx=14, pady=(0, 10))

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
        if self.engine.detector_kind == "yolo9":
            det_label = "YOLO 9 lớp · Chồng/Xòe"
            self.header.set_model_status(True, f"{info.name} · {det_label}")
            note_det = "YOLO 9 lớp (Smart Hybrid: chồng 1 tầng, lẻ 2 tầng)"
        else:
            det_label = "YOLO" if self.engine.detector_kind == "yolo" else "OpenCV"
            self.header.set_model_status(True, f"{info.name} · {det_label}")
            note_det = det_label
        self.settings.set_model(info.name)
        if info.trusted:
            self.settings.set_model_note(
                texts.MODEL_INFO.format(
                    n=len(info.classes), src=model_registry.SOURCE_TEXT[info.classes_source], mb=info.size_mb
                )
                + f" · tìm tờ: {note_det}"
            )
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

    def _set_overlap(self, enabled: bool) -> None:
        try:
            active = self.engine.set_overlap_mode(enabled)
        except Exception as exc:  # noqa: BLE001 - báo lỗi nạp mô hình tiền chồng và trả nút về trạng thái cũ
            self.settings.set_overlap(self.engine.overlap_mode)
            self.status.flash(texts.OVERLAP_SWITCH_FAILED.format(err=f"{type(exc).__name__}: {exc}"), theme.DANGER, 8.0)
            return
        self.settings.set_overlap(active)
        self._show_model(self.engine.current_model)
        if active:
            self.status.flash(texts.OVERLAP_ON_FLASH, theme.WARN, 6.0)
        else:
            self.status.flash(texts.OVERLAP_OFF_FLASH, theme.GOOD, 5.0)

    # ------------------------------------------------------------------ vòng lặp cập nhật giao diện
    def _tick(self) -> None:
        now = time.perf_counter()
        out = self.engine.latest()
        if out.frame_id != self._last_id or out.state is not self._last_state:
            self._last_id, self._last_state = out.frame_id, out.state
            if out.frame is not None and now - self._last_draw >= UI_PERIOD:   # giới hạn tần suất VẼ video
                self._last_draw = now
                self._render(out.frame, out.state)
            self.total_card.update_state(out.state)
            self.note_list.update_state(out.state)
            if now - self._last_stat >= STAT_PERIOD:
                self._last_stat = now
                self.header.set_fps(out.fps, out.timings.get("cam_fps", 0.0))
                self.status.set_timings(out.timings)
                self.status.set_session(out.state.turn_count, texts.fmt_vnd(out.state.session_total))

        for turn in self.engine.pop_turns():                # lượt vừa ghi
            self._on_turn(turn)

        if out.ended and not self.engine.running and self._running_ui:
            self._finish_source(out.message)
        self.after(TICK_MS, self._tick)

    def _render(self, frame: np.ndarray, state) -> None:
        """Co khung trước, vẽ lớp phủ lên ảnh đã co (nhỏ hơn nhiều so với vẽ lên khung gốc), rồi hiển thị."""
        img, s = self.video.fit(frame)
        if self.engine.use_roi:
            draw_roi(img, config.ROI_BOX)
        draw_tracks(img, state, s)
        self.video.show(img)

    def _on_turn(self, turn) -> None:
        """Một lượt vừa được ghi (hoặc cập nhật): thông báo, đọc to."""
        n = sum(1 for note in turn.notes if note.value)
        total = texts.fmt_vnd(turn.total)
        if turn.review:
            self.status.flash(texts.TURN_REVIEW_FLASH.format(turn=turn.turn), theme.WARN, 8.0)
        else:
            fmt = texts.TURN_FLASH if turn.rev == 1 else texts.TURN_UPDATE_FLASH
            self.status.flash(fmt.format(turn=turn.turn, total=total, n=n), theme.GOOD, 5.0)
            self.speaker.say_total(turn.total, n)
        if self._hist is not None and self._hist.winfo_exists():
            self._hist.reload()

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
        if not self.shift.text():
            self.status.flash(texts.SHIFT_REMIND, theme.WARN, 8.0)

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

    # ------------------------------------------------------------------ nhật ký (quản lý) và thao tác
    def _open_history(self) -> None:
        if config.MANAGER_PIN:                                  # chỉ quản lý được xem nhật ký và ảnh
            from tkinter import simpledialog
            pin = simpledialog.askstring(texts.PIN_TITLE, texts.PIN_PROMPT, show="*", parent=self)
            if pin is None:
                return
            if pin != config.MANAGER_PIN:
                self.status.flash(texts.PIN_WRONG, theme.DANGER)
                return
        if self._hist is not None and self._hist.winfo_exists():
            self._hist.reload()
            self._hist.focus()
            return
        self._hist = HistoryWindow(self)

    def _reset(self) -> None:
        self.engine.reset()
        self.status.flash(texts.RESET_DONE, theme.MUTED)

    def _export(self) -> None:
        if not config.AUDIT_LOG_PATH.exists():
            self.status.flash(texts.EXPORT_EMPTY, theme.WARN)
            return
        from tkinter import filedialog
        config.EXPORT_DIR.mkdir(parents=True, exist_ok=True)
        try:
            import openpyxl  # noqa: F401
            has_xlsx = True
        except ImportError:
            has_xlsx = False
        filetypes = [("Excel (*.xlsx)", "*.xlsx"), ("CSV (*.csv)", "*.csv")] if has_xlsx else [("CSV (*.csv)", "*.csv")]
        path = filedialog.asksaveasfilename(
            title="Xuất nhật ký thu ngân",
            initialdir=str(config.EXPORT_DIR),
            defaultextension=".xlsx" if has_xlsx else ".csv",
            initialfile="thu_ngan.xlsx" if has_xlsx else "thu_ngan.csv",
            filetypes=filetypes,
        )
        if not path:
            return
        try:
            if path.lower().endswith(".xlsx"):
                saved = self.engine.export_excel(path)
            else:
                saved = self.engine.export_csv(path)
            self.status.flash(f"Đã xuất: {saved}", theme.GOOD)
        except (OSError, RuntimeError) as exc:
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