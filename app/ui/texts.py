"""Mọi chữ hiển thị trên giao diện + hàm định dạng tiền. MUỐN ĐỔI CÂU CHỮ -> SỬA FILE NÀY."""
from __future__ import annotations

APP_TITLE = "Nhật ký thu ngân"
APP_SUBTITLE = "Nhận diện tiền khách đưa · ghi lượt kèm ảnh để đối soát"
WINDOW_TITLE = "Nhật ký thu ngân · Nhận diện tiền khách đưa bằng Computer Vision"

# --- video -----------------------------------------------------------------
VIDEO_PLACEHOLDER = "Nhấn  ▶ Bắt đầu  để mở camera\nhoặc  Mở tệp…  để thử với video"

# --- thẻ tổng tiền ------------------------------------------------------------
TOTAL_TITLE = "TIỀN KHÁCH ĐƯA"
HINT_EMPTY = "Đưa tờ tiền vào khung hình và giữ yên khoảng 0,5 giây"
HINT_WORKING = "Đang nhận diện…"
HINT_STABLE = "Đã ghi lượt #{n} ✓"
HINT_UNSURE = "⚠ Có tờ chưa chắc (xa / gấp / cùng màu) — đưa gần hơn hoặc mở nhẹ tờ"
HINT_UNSURE_ONLY = "⚠ Chưa chắc mệnh giá — đưa gần camera hơn hoặc mở phẳng nhẹ tờ tiền (không ghi lượt 0 đ)"

# --- danh sách tờ ---------------------------------------------------------------
LIST_TITLE = "Chi tiết từng tờ"
LIST_EMPTY = "Chưa phát hiện tờ tiền nào"
LOST_SUFFIX = " · mất dấu"
PRESENCE_TEXT = {                    # tờ còn hay đã bỏ ra (xem TrackView.presence)
    "held": " · đang cầm",
    "placed": " · đặt yên",
    "covered": " · bị che, vẫn còn",
    "lost": "",                      # mất dấu chưa rõ: đã có LOST_SUFFIX
}

STATUS_TEXT = {
    "stable": "Đã xác nhận",
    "uncertain": "Chưa chắc chắn",
    "warning": "Cảnh báo",
}
REASON_TEXT = {
    "cut_by_edge": "sát mép",
    "blur": "mờ",
    "too_small": "quá nhỏ",
}

# --- nút -------------------------------------------------------------------------
BTN_START = "▶  Bắt đầu"
BTN_STOP = "■  Dừng"
BTN_OPEN = "Mở tệp…"
BTN_HISTORY = "Nhật ký"
BTN_RESET = "↺  Làm mới theo dõi"
BTN_EXPORT = "⬇  Xuất Excel / CSV"

# --- cài đặt nhanh ------------------------------------------------------------------
SETTINGS_TITLE = "Cài đặt nhanh"
SETTING_MODEL = "Mô hình nhận diện"
SETTING_CONF = "Ngưỡng tin cậy"
SETTING_SOUND = "Đọc to"
SETTING_TTA = "TTA 180°"
SETTING_HIDE = "Ẩn vật lạ"
SETTING_ROI = "Khung ROI"
SETTING_OVERLAP = "Tiền chồng (thử nghiệm)"
OVERLAP_ON_FLASH = "Đã bật Tiền chồng (thử nghiệm · YOLO 9 lớp)"
OVERLAP_OFF_FLASH = "Đã về chế độ Chuẩn v2 (2 tầng YOLO + Classifier — ổn định)"
OVERLAP_SWITCH_FAILED = "Không bật được chế độ Tiền chồng: {err}"
STATUS_HIDDEN = "ẩn {n} vật không phải tiền"

# --- trạng thái mô hình ------------------------------------------------------------------
MODEL_OK = "Mô hình sẵn sàng"
MODEL_ERROR = "Chưa nạp được mô hình"
MODEL_INFO = "{n} lớp · {src} · {mb:.1f} MB"
MODEL_UNTRUSTED = ("⚠ Thiếu file {name}.classes.json: thứ tự lớp chỉ là suy đoán, "
                   "có thể nhận nhầm mệnh giá. Chạy lại export_onnx hoặc tạo file này.")
MODEL_NONE = "Không tìm thấy file .onnx nào trong models/"
MODEL_SWITCHED = "Đã đổi mô hình: {name} (theo dõi được làm mới, các lượt đã ghi giữ nguyên)"
MODEL_SWITCH_FAILED = "Không đổi được mô hình: {err}"

# --- ca, lượt, nhật ký -------------------------------------------------------------
SHIFT_LABEL = "Ca / nhân viên đang trực"
SHIFT_PLACEHOLDER = "Ví dụ: Sáng - An"
SHIFT_REMIND = "Hãy nhập ca / nhân viên đang trực (ghi kèm mỗi lượt)"
TURN_FLASH = "Đã ghi lượt #{turn}: {total} ({n} tờ)"
TURN_UPDATE_FLASH = "Cập nhật lượt #{turn}: {total} ({n} tờ)"
TURN_REVIEW_FLASH = "Lượt #{turn} có tờ chưa chắc — xem ảnh trong Nhật ký"
RESET_DONE = "Đã làm mới theo dõi tờ (các lượt đã ghi giữ nguyên)"
EXPORT_EMPTY = "Chưa có lượt nào để xuất"
PIN_TITLE = "Quản lý"
PIN_PROMPT = "Nhập mã quản lý để xem Nhật ký"
PIN_WRONG = "Sai mã quản lý"

HIST_TITLE = "Nhật ký thu ngân · xem lại ảnh từng lượt"
HIST_DATE = "Ngày (YYYY-MM-DD)"
HIST_CA = "Ca / nhân viên"
HIST_RELOAD = "Tải lại"
HIST_OPEN_IMAGE = "Mở ảnh"
HIST_COLUMNS = {"time": "Giờ", "ca": "Ca", "turn": "Lượt", "n": "Số tờ", "total": "Tổng tiền", "note": "Ghi chú"}
HIST_REVIEW = "Cần kiểm tra"
HIST_SUMMARY = "{n} lượt · tổng {total}"
HIST_EMPTY = "Chưa có lượt nào khớp bộ lọc"
HIST_PICK = "Chọn một lượt ở bên trái để xem ảnh"
HIST_NO_IMAGE = "Không thấy file ảnh của lượt này"
HIST_DETAIL = "Lượt #{turn}.{rev}  ·  {time}  ·  {ca}\n{detail}  ·  tổng {total}"


# ----------------------------------------------------------------------------
# Định dạng
# ----------------------------------------------------------------------------
def fmt_number(value: int) -> str:
    """50000 -> '50.000'"""
    return f"{value:,}".replace(",", ".")


def fmt_vnd(value: int) -> str:
    """50000 -> '50.000 ₫'"""
    return f"{fmt_number(value)} ₫"