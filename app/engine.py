"""Engine: cầu nối giữa lõi xử lý (app/core) và giao diện (app/ui).

Engine chạy camera -> Pipeline -> Aggregator ở MỘT LUỒNG NỀN, nên cửa sổ không bị đơ.
Giao diện chỉ cần:

    engine = Engine()
    engine.start_camera(0)            # hoặc start_camera("video.mp4")
    engine.set_slot(points)           # vùng khe bỏ tiền (pixel khung gốc), chỉ đặt được một lần
    out = engine.latest()             # Output mới nhất (gọi bao nhiêu lần cũng được)
    out.frame, out.state              # khung hình BGR và FrameState
    engine.pop_donations()            # các lượt đóng góp mới (âm thanh cảm ơn, thông báo)
    engine.dashboard()                # dữ liệu cho màn hình công khai
    engine.export_csv(path)           # xuất nhật ký quyên góp ra CSV
    engine.reset()                    # làm mới theo dõi tờ (KHÔNG xoá tổng quyên góp)
    engine.stop()

Muốn đổi cách tìm tờ / phân loại thì sửa trong app/core, không cần đụng file này.
"""
from __future__ import annotations

import queue
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from app import config
from app.core import model_registry
from app.core.aggregator import Aggregator, Donation, FrameState
from app.core.camera import Camera
from app.core.classifier import CurrencyClassifier
from app.core.pipeline import Pipeline
from app.services.storage import AuditLog


@dataclass(frozen=True)
class Output:
    """Một "ảnh chụp trạng thái" mà luồng nền đưa cho giao diện."""
    frame: np.ndarray | None          # khung BGR gốc (chưa vẽ gì lên)
    state: FrameState                 # kết quả tổng hợp: các tờ, tổng quyên góp...
    timings: dict = field(default_factory=dict)   # detect_ms / rectify_ms / classify_ms / cam_fps
    fps: float = 0.0                  # FPS XỬ LÝ thực tế (không phải FPS camera)
    frame_id: int = 0
    ended: bool = False               # video đã phát hết
    message: str = ""                 # lỗi/ghi chú từ luồng nền (nếu có)


class Engine:
    def __init__(self) -> None:
        self.error: str | None = None             # lỗi nạp mô hình (None = sẵn sàng)
        self.classifier: CurrencyClassifier | None = None
        self.pipeline: Pipeline | None = None
        self.aggregator = Aggregator()
        self.donations: "queue.SimpleQueue[Donation]" = queue.SimpleQueue()   # lượt mới cho giao diện
        self.recent: deque = deque(maxlen=config.DASHBOARD_RECENT)
        self._session = time.strftime("%Y%m%d_%H%M%S")
        self.audit = AuditLog(self._session)      # ảnh chụp + nhật ký từng lượt (xem app/services/storage.py)

        self._lock = threading.Lock()             # bảo vệ aggregator (luồng nền + giao diện cùng dùng)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._camera: Camera | None = None
        self._out = Output(None, self.aggregator.state)

        self.models: list[model_registry.ModelInfo] = model_registry.discover()
        try:
            self.classifier = CurrencyClassifier(self._default_model_path())
            self.classifier.warmup()
            self.pipeline = Pipeline(self.classifier)
        except Exception as exc:  # noqa: BLE001 - hiển thị nguyên văn lỗi cho người dùng
            self.error = f"{type(exc).__name__}: {exc}"

    # ------------------------------------------------------------------ trạng thái
    @property
    def ready(self) -> bool:
        return self.pipeline is not None

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def latest(self) -> Output:
        return self._out

    @property
    def slot(self):
        """Vùng khe (None nếu chưa chọn) để giao diện vẽ."""
        return self.aggregator.slot

    @property
    def slot_ready(self) -> bool:
        return self.aggregator.slot is not None

    @property
    def audit_error(self) -> str | None:
        """Lỗi ghi nhật ký / ảnh chụp gần nhất (None = ổn)."""
        return self.audit.error

    # ------------------------------------------------------------------ điều khiển nguồn
    def start_camera(self, source=0, loop_video: bool = False) -> None:
        """Mở webcam (số) hoặc file video (đường dẫn). Ném RuntimeError nếu không mở được."""
        self._require_ready()
        self.stop()
        cam = Camera(source=source, loop_video=loop_video).start()   # có thể ném RuntimeError
        self._camera = cam
        self._begin(cam)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        if self._camera is not None:
            self._camera.stop()
            self._camera = None

    # ------------------------------------------------------------------ khe & quyên góp
    def set_slot(self, points) -> None:
        """Đặt vùng khe (pixel khung gốc). Chỉ một lần, khoá tới khi chạy lại chương trình."""
        with self._lock:
            self.aggregator.set_slot(points)

    def pop_donations(self) -> list[Donation]:
        out = []
        while True:
            try:
                out.append(self.donations.get_nowait())
            except queue.Empty:
                return out

    def dashboard(self) -> dict:
        """Dữ liệu cho Live Dashboard công khai (chỉ có số, không có ảnh)."""
        with self._lock:
            st = self.aggregator.state
            recent = [dict(seq=d.seq, value=d.value, review=d.review,
                           time=time.strftime("%H:%M:%S", time.localtime(d.t))) for d in self.recent]
        return {"total": st.donated_total, "count": st.donation_count, "recent": recent,
                "slot_ready": self.slot_ready, "running": self.running, "session": self._session}

    def export_csv(self, path) -> str:
        """Xuất toàn bộ nhật ký quyên góp ra CSV. Trả đường dẫn đã ghi."""
        return self.audit.export_csv(path)

    def reset(self) -> None:
        """Làm mới theo dõi tờ. KHÔNG xoá tổng quyên góp và vùng khe."""
        with self._lock:
            self.aggregator.reset()
            self._out = Output(self._out.frame, self.aggregator.state, self._out.timings,
                               self._out.fps, self._out.frame_id)

    # ------------------------------------------------------------------ chọn mô hình
    def _default_model_path(self):
        """Mô hình mặc định trong config nếu có, không thì mô hình đầu tiên tìm được."""
        if config.CLASSIFIER_PATH.exists() or not self.models:
            return config.CLASSIFIER_PATH
        return self.models[0].path

    @property
    def current_model(self) -> model_registry.ModelInfo | None:
        if self.classifier is None:
            return None
        return model_registry.describe(self.classifier.model_path)

    def load_model(self, path) -> None:
        """Đổi sang mô hình khác khi đang chạy. Ném lỗi (giữ nguyên mô hình cũ) nếu nạp không được.

        Giữ ngưỡng tin cậy và TTA đang chọn; làm mới theo dõi (tổng quyên góp giữ nguyên).
        """
        old = self.classifier
        new = CurrencyClassifier(
            path,
            conf_threshold=old.conf_threshold if old else None,
            use_tta=old.use_tta if old else None,
        )
        new.warmup()
        with self._lock:
            self.classifier = new
            if self.pipeline is None:
                self.pipeline = Pipeline(new)
            else:
                self.pipeline.classifier = new
            self.error = None
            self.pipeline.reset()
            self.aggregator.reset()
            self._out = Output(self._out.frame, self.aggregator.state, self._out.timings,
                               self._out.fps, self._out.frame_id)

    # ------------------------------------------------------------------ tham số chỉnh lúc đang chạy
    def set_conf_threshold(self, value: float) -> None:
        if self.classifier is not None:
            self.classifier.conf_threshold = float(value)

    def set_hide_not_money(self, enabled: bool) -> None:
        """Bật/tắt việc ẩn vật mà bộ phân loại xác nhận không phải tiền."""
        if self.pipeline is not None:
            self.pipeline.hide_not_money = bool(enabled)

    def set_tta(self, enabled: bool) -> None:
        if self.classifier is not None:
            self.classifier.use_tta = bool(enabled)

    # ------------------------------------------------------------------ nội bộ
    def _require_ready(self) -> None:
        if not self.ready:
            raise RuntimeError(self.error or "Chưa nạp được mô hình")

    def _begin(self, cam: Camera) -> None:
        with self._lock:
            self.aggregator.reset()
            self.pipeline.reset()                 # quên các tờ đang theo dõi + kết luận cũ của nguồn trước
            self._out = Output(self._out.frame, self.aggregator.state)   # xoá cờ "đã hết video" của lượt trước
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, args=(cam,), daemon=True, name="engine")
        self._thread.start()

    def _run(self, cam: Camera) -> None:
        frame_id = 0
        stamps: deque = deque(maxlen=30)          # thời điểm các khung đã xử lý -> FPS xử lý thực tế
        try:
            while not self._stop.is_set():
                frame, _ = cam.read(timeout=0.5)
                if frame is None:
                    if cam.ended:
                        self._publish(frame_id, None, ended=True)
                        return
                    continue
                frame_id += 1
                stamps.append(time.perf_counter())
                fps = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 1 else 0.0
                detections, timings = self.pipeline.process(frame)
                timings["cam_fps"] = cam.fps
                with self._lock:
                    state = self.aggregator.update(detections, frame)
                for d in state.new_donations:
                    light = self.audit.log(d, self.aggregator.slot)
                    with self._lock:
                        self.recent.append(light)
                    self.donations.put(light)
                self._out = Output(frame, state, timings, fps, frame_id)
        except Exception as exc:  # noqa: BLE001
            self._publish(frame_id, f"{type(exc).__name__}: {exc}", ended=True)

    def _publish(self, frame_id: int, message: str | None, ended: bool) -> None:
        prev = self._out
        self._out = Output(prev.frame, prev.state, prev.timings, prev.fps, frame_id,
                           ended=ended, message=message or "")