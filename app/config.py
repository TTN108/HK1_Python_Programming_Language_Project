"""Toàn bộ hằng số & ngưỡng của ứng dụng nhận diện tiền VND, gộp trong một file.

Các nhóm: đường dẫn & thư mục dữ liệu | camera | tốc độ xử lý | số tờ mỗi lượt | nắn phẳng & chất lượng khung |
bộ phân loại | theo dõi & chống nhảy số | âm báo | trạm quyên góp | tiết kiệm CPU.
Ngưỡng là điểm khởi đầu, cần chỉnh lại bằng ảnh thật (tools/evaluate.py).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# ----------------------------------------------------------------------------
# Đường dẫn
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent   # thư mục gốc dự án (chứa main.py, models/)
if getattr(sys, "frozen", False):                   # dữ liệu ghi ra nằm cạnh file .exe khi đã đóng gói
    APP_DIR = Path(sys.executable).resolve().parent
else:
    APP_DIR = BASE_DIR

MODELS_DIR = BASE_DIR / "models"


def default_classifier_path(models_dir: Path = MODELS_DIR) -> Path:
    """Ưu tiên mô hình classifier v2 nếu tồn tại và không rỗng, ngược lại fallback về v1."""
    folder = Path(models_dir)
    v2_path = folder / "currency_classifier_v2.onnx"
    if v2_path.is_file() and v2_path.stat().st_size > 0:
        return v2_path
    return folder / "currency_classifier_v1.onnx"


CLASSIFIER_PATH = default_classifier_path()   # mô hình mở mặc định (đổi được trong giao diện)
CLASSES_JSON = MODELS_DIR / "classes.json"  # (tuỳ chọn) thứ tự lớp CHUNG, chỉ dùng khi mô hình không có file lớp riêng
# Mỗi mô hình nên có file lớp riêng cạnh nó: models/<tên>.classes.json (training.export_onnx tự ghi).

OUTPUT_DIR = APP_DIR / "outputs"
DB_PATH = OUTPUT_DIR / "kiem_dem.db"
SNAPSHOT_DIR = OUTPUT_DIR / "snapshots"
EXPORT_DIR = OUTPUT_DIR / "exports"

# ----------------------------------------------------------------------------
# Camera
# ----------------------------------------------------------------------------
CAMERA_SOURCE = 0
CAMERA_WIDTH = 1152          # 640x480 nhẹ hơn 1280x720 khoảng 3 lần ở mọi bước; máy mạnh có thể nâng lại
CAMERA_HEIGHT = 862
CAMERA_FPS = 30
LOCK_EXPOSURE = False       # khoá phơi sáng / cân bằng trắng (tuỳ hệ điều hành, bật bằng --lock-exposure)
FOCUS_VALUE = None          # số = tắt autofocus và khoá nét ở giá trị này (tuỳ driver; None = để camera tự lấy nét)
EXPOSURE_VALUE = None       # số = tắt tự phơi sáng và đặt thời gian phơi sáng (DirectShow thường là số âm, vd -6)

# ----------------------------------------------------------------------------
# Bộ tìm tờ (Detector) & Vùng quét (ROI)
# ----------------------------------------------------------------------------
DETECTOR_KIND = "auto"       # "auto" = dùng YOLO nếu có file models/note_detector_yolo.onnx, ngược lại dùng OpenCV ("classic")
YOLO_DETECTOR_PATH = MODELS_DIR / "note_detector_yolo.onnx"
YOLO_INPUT_SIZE = 640
YOLO_CONF = 0.22             # hạ nhẹ để bắt nhạy tờ cầm xa/gấp nhỏ (tầng 2 Classifier v2 đã lọc nền 99.6%)
YOLO_IOU = 0.45
YOLO9_OVERLAP_PATH = MODELS_DIR / "money_yolo9_overlap.onnx"
OVERLAP_MODE_DEFAULT = True   # mặc định dùng YOLO 9 lớp cho cảnh cầm chồng/xòe; có thể tắt trên UI để quay lại chế độ chuẩn
YOLO9_CONF = 0.25             # hạ nhẹ để giữ ứng viên tờ bị che một phần; Aggregator vẫn yêu cầu nhiều phiếu ổn định
YOLO9_OK_CONF = 0.40          # cân bằng nhạy tờ kẹp giữa quạt 3 tờ + lọc ổn định qua Aggregator (MIN_VOTES=3)
YOLO9_IOU = 0.55              # NMS thoáng hơn để không loại mất hai tờ cùng mệnh giá đang chồng một phần
YOLO9_SAME_CLASS_IOS = 0.90   # chỉ loại hộp gần như trùng/lồng hoàn toàn; tránh xoá tờ nhỏ lộ ra trong xấp tiền
YOLO9_CROSS_CLASS_IOU = 0.46  # loại trùng khác mệnh giá trên cùng 1 tờ (vừa trên max IoU thực tế 0.456, chặn đúp 5k+500k)
YOLO9_OVERLAP_IOU = 0.05      # IoU >= 0.05 với tờ khác -> dùng YOLO9 1 tầng trực tiếp; tờ đứng riêng -> dùng Classifier v2 (0% FP nền, 92.9% tiền lẻ)

USE_ROI = True               # chỉ tìm tờ trong vùng trung tâm (tránh bắt nhầm người/giá áo/rìa bàn); bật/tắt trên UI
ROI_BOX = (0.10, 0.22, 0.90, 0.90)   # (x1, y1, x2, y2) tỉ lệ khung hình (tránh chồng lên trán/kính)

# ----------------------------------------------------------------------------
# Tốc độ xử lý
# ----------------------------------------------------------------------------
DETECT_REFINE = True       # tinh chỉnh cạnh ở độ phân giải gốc (góc chính xác hơn, ít rung)
DETECT_TEMPORAL = True     # theo dõi tờ giữa các khung (mượt, nhanh hơn)
DETECT_FULL_EVERY = 6      # khi theo dõi: tìm thô toàn khung mỗi N khung (số nhỏ = nhạy hơn với tờ mới nhưng chậm hơn)
DETECT_WORK_WIDTH = 400     # bộ tìm tờ thu khung về rộng chừng này (số lớn chính xác hơn chút nhưng chậm hơn)
DETECT_SMOOTH_ALPHA = 0.55 # làm mượt vị trí 4 góc giữa các khung (giảm rung khung)
DETECT_FAST_PX = 10.0      # nới ngưỡng rung tay để không bị rớt theo dõi giữa chừng
CLASSIFY_EVERY = 2          # chỉ phân loại mỗi N khung (1 = mọi khung); khung bỏ qua vẫn theo dõi vị trí, chỉ không bỏ phiếu
DETECT_EXTRA = 2            # bộ tìm đưa thêm chừng này ứng viên ngoài MAX_NOTES để bộ phân loại LỌC (vật nền bị loại, tờ thật ở lại)
FAST_START_CLASSIFY = 3     # vật mới được phân loại MỌI khung cho tới khi đủ số lần này (hiện kết quả nhanh)

# Lọc vật không phải tiền bằng bộ phân loại (nhận ra màu/hoa văn tiền thật tốt hơn hình học thuần tuý)
HIDE_NOT_MONEY = True       # ẩn vật bị xác nhận "khong_phai_tien" (bật/tắt ngay trong giao diện)
HIDE_NOT_MONEY_CONF = 0.55  # hạ ngưỡng để lọc được nền/áo/giá đồ (thực nghiệm 0.49-0.61), vẫn giữ kẹp chống ẩn nhầm trong pipeline
NOT_MONEY_CONFIRM = 2       # số lần phân loại liên tiếp chắc chắn là "không phải tiền" mới ẩn (tránh ẩn nhầm tờ thật vì một khung xấu)
REJECT_RECHECK = 4          # vật đã ẩn chỉ được kiểm tra lại mỗi N lượt phân loại (đỡ tốn thời gian)

# --- Cầm nhiều tờ trên tay: đối chiếu 2 tầng + chặn vật bắt nhầm (xem docs/HANDHELD_FIX.md) ---
# Đo trên 3 ảnh webcam thật cầm 2-3 tờ 10.000: YOLO9 khoanh CẢ NẮM TIỀN thành 1 khung và gán sai mệnh giá (200000/50000), khung bàn tay
# bị gán "50000" @0.75. Tờ ĐỨNG RIÊNG đã đi qua Classifier (bác được khung bàn tay); riêng tờ CHỒNG nhau trước đây tin nhãn YOLO9
# hoàn toàn, nên có thể đếm sai. Đối chiếu bên dưới thêm một lớp bảo vệ cho trường hợp đó (đếm sai tệ hơn là báo "chưa chắc").
CROSSCHECK_OVERLAP = True           # tờ chồng/xoè (dùng nhãn YOLO9): cho Classifier nhìn lại khung đó và đối chiếu
CROSSCHECK_NOT_MONEY_CONF = 0.85    # Classifier chắc >= mức này là "không phải tiền" -> bác khung YOLO9 (bàn tay, áo, nền...)
CROSSCHECK_CONTRADICT_CONF = 0.80   # Classifier chắc >= mức này một mệnh giá KHÁC YOLO9 -> hạ thành "chưa chắc" (không cộng tiền)
FACE_OVERLAP = 0.50                 # tỉ lệ diện tích tờ nằm trong khung mặt để tính là "trong mặt" (bộ tìm classic)
FACE_MIN_CONF = 0.92                # tờ nằm TRONG khuôn mặt (bộ tìm classic) chỉ được nhận khi Classifier chắc >= mức này
LOWCONF_HIDE = 0.45                 # (chỉ bộ tìm classic) độ tin cậy cao nhất của Classifier thấp hơn mức này ...
LOWCONF_CONFIRM = 6                 # ... liên tiếp chừng này lần phân loại -> vật không giống tờ tiền nào, ẩn (tự hiện lại nếu tốt lên)

# ----------------------------------------------------------------------------
# Số tờ mỗi lượt
# ----------------------------------------------------------------------------
MAX_NOTES = 8               # số tờ tối đa theo dõi cùng lúc (hỗ trợ cầm xòe nhiều tờ); ít hơn = máy yếu nhẹ hơn

# ----------------------------------------------------------------------------
# Nắn phẳng & chất lượng khung
# ----------------------------------------------------------------------------
MIN_AREA_RATIO = 0      # tờ chiếm ít hơn tỉ lệ này của khung -> "too_small" (không phân loại)
MIN_SHARPNESS = 8.0         # phương sai Laplacian của ảnh nắn phẳng; hạ xuống 8 để không chặn nhầm tờ xa/phóng to
EDGE_MARGIN_PX = 0          # góc cách mép khung ít hơn số này -> "cut_by_edge"

# Các lý do chất lượng, chia hai nhóm:
WARNING_REASONS = ("cut_by_edge",)   # cảnh báo: chặn xác nhận, không cộng tiền
NO_VOTE_REASONS = WARNING_REASONS + ("blur", "too_small")  # khung có lý do này không được bỏ phiếu

# ----------------------------------------------------------------------------
# Bộ phân loại
# ----------------------------------------------------------------------------
WARP_SIZE = 224                 # ảnh tờ đưa vào bộ phân loại: 224x224, RGB
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

NOT_MONEY_CLASS = "khong_phai_tien"
CONF_THRESHOLD = 0.70           # dưới ngưỡng -> status "uncertain" (tham số --conf)
CONFUSABLE_COLOR_PAIRS = (frozenset({"10000", "200000"}), frozenset({"20000", "500000"}))
CONFUSABLE_MIN_CONF = 0.82      # siết ngưỡng cho cặp cùng màu (10k<->200k, 20k<->500k) tránh chốt sai khi gấp
CONFUSABLE_MIN_MARGIN = 0.20    # hiệu xác suất tối thiểu giữa top-1 và top-2 khi rơi vào cặp cùng màu
USE_TTA = True                  # chạy thêm lượt xoay 180° khi kết quả đầu < TTA_SKIP_CONF (0.85)
TTA_SKIP_CONF = 0.85            # cân bằng: bỏ lượt xoay khi dự đoán đã khá chắc, vẫn TTA cho ảnh khó
ONNX_THREADS = max(1, min(4, (os.cpu_count() or 4) // 2))   # chừa nhân CPU cho camera/giao diện/bộ tìm tờ; 0 = mặc định của onnxruntime

# Mệnh giá mặc định (đồng). Thêm bớt cho khớp mô hình đã train.
DEFAULT_DENOMINATIONS = [1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000, 500000]


def _read_classes(path: Path) -> list[str]:
    data = json.loads(path.read_text(encoding="utf-8"))
    classes = data["classes"] if isinstance(data, dict) else data
    classes = [str(c) for c in classes]
    if len(set(classes)) != len(classes) or classes.count(NOT_MONEY_CLASS) != 1:
        raise ValueError(f"{path.name}: danh sách lớp phải không trùng và có đúng một lớp '{NOT_MONEY_CLASS}'")
    return classes


def classes_for_model(model_path: Path | str | None = None) -> tuple[list[str], str]:
    """(danh sách lớp, nguồn) cho một mô hình — danh sách PHẢI đúng thứ tự đầu ra của mô hình đó.

    Nguồn: "sidecar" = file riêng models/<tên>.classes.json (đáng tin nhất)
           "shared"  = models/classes.json dùng chung (có thể sai nếu mô hình train theo thứ tự khác)
           "default" = thứ tự chuỗi tăng dần như torchvision ImageFolder ('1000', '10000', '100000', '2000', ...)
    """
    if model_path is not None:
        sidecar = Path(model_path).with_suffix(".classes.json")
        if sidecar.exists():
            return _read_classes(sidecar), "sidecar"
    if CLASSES_JSON.exists():
        return _read_classes(CLASSES_JSON), "shared"
    return sorted(str(d) for d in DEFAULT_DENOMINATIONS) + [NOT_MONEY_CLASS], "default"


def class_to_value(name: str) -> int:
    """Tên lớp -> số tiền (đồng). Lớp không phải tiền = 0.

    Hiểu các dạng '50000', '50.000', '50k', '500K'.
    """
    s = name.strip().lower().replace(".", "").replace(",", "").replace("_", "")
    if s.endswith("k") and s[:-1].isdigit():
        return int(s[:-1]) * 1000
    return int(s) if s.isdigit() else 0


# ----------------------------------------------------------------------------
# Theo dõi (track) & chống nhảy số
# ----------------------------------------------------------------------------
HISTORY_LEN = 7             # số khung dùng để bỏ phiếu
MIN_VOTES = 3               # số phiếu tối thiểu để chốt nhãn (đồng thuận vẫn phải >= CONSENSUS_RATIO)
CONSENSUS_RATIO = 0.60      # tỉ lệ đồng thuận tối thiểu
MAX_MISSED_FRAMES = 10      # mất tờ tạm thời tới số khung này vẫn giữ track (giảm nhấp nháy khung vàng khi nghiêng)
TRACK_MIN_IOU = 0.20        # ghép track theo IoU tối thiểu
TRACK_MAX_CENTER_DIST = 0.60  # hoặc khoảng cách tâm tối đa (tỉ lệ so với cạnh dài của tờ)
VOTE_WEIGHT_MIN = 0.20      # trọng số phiếu thấp nhất
LOCK_RATIO = 0.80           # đồng thuận ≥ mức này thì khoá nhãn của tờ trong cả lượt
MAX_MISSED_LOCKED = 18  # tờ đã khoá mất tạm thời tối đa ~0.6s (tránh dính nhãn cũ sang cổ/áo)
ROT_SKIP_DEG = 18.0              # tờ xoay quá số độ này giữa 2 khung -> khung đó không bỏ phiếu
LOCK_OVERRIDE_VOTES = 5          # cần chừng này phiếu LIÊN TIẾP nhãn khác mới đổi nhãn đã khoá
TRACK_MAX_CENTER_DIST_LOST = 0.55 # tờ đã khoá đang mất tạm thời: ghép lại chặt hơn để không nhảy sang nền

# ----------------------------------------------------------------------------
# Âm báo
# ----------------------------------------------------------------------------
SOUND_ENABLED = True


# ----------------------------------------------------------------------------
# Quầy thu ngân: ghi "lượt" mỗi lần khách đưa tiền
# ----------------------------------------------------------------------------
TOTAL_STABLE_FRAMES = 7      # tập tờ giữ nguyên chừng này khung -> ghi một lượt (~0,45 giây với YOLO 15 FPS)
UNSURE_STABLE_FRAMES = 16    # có tờ chưa chắc: chờ lâu hơn rồi vẫn ghi lượt, đánh dấu "cần kiểm tra" kèm ảnh
LOG_ZERO_TURNS = False       # False = không tự spam lượt rác 0 đ vào nhật ký (chỉ ghi khi có ít nhất 1 tờ hợp lệ)
RELEASE_FRAMES = 15          # không thấy tờ nào chừng này khung -> hết lượt (bỏ luôn các track còn giữ)
PRESENT_GRACE_FRAMES = 3     # tờ chớp tắt (mất) tới chừng này khung vẫn coi là còn trong lượt

# Tờ CÒN hay ĐÃ BỎ RA: tờ đang mất dấu được kiểm tra bằng ẢNH (so ảnh thu nhỏ lúc còn thấy với đúng vùng đó ở khung mới)
PRESENCE_CHECK = True       # tắt = quay về cách cũ (chỉ đếm khung mất)
PRESENT_NCC = 0.55          # tương quan chuẩn hoá >= mức này: tờ VẪN Ở ĐÓ (bị ngón tay che / bộ tìm chớp tắt) -> giữ, vẫn cộng tiền
GONE_NCC = 0.35             # < mức này: vùng đó đã đổi (tay rút tờ đi / tờ bị bỏ ra) -> đếm khung "đã bỏ"
GONE_FRAMES = 4             # mất dấu + ảnh không còn khớp chừng này khung liên tiếp -> tờ ĐÃ BỎ RA, xoá khỏi tổng ngay
HELD_CONTACT = 0.12         # tỉ lệ vùng da quanh tờ trên mức này (hoặc tờ đang chuyển động) -> coi là đang CẦM
HELD_MOTION_PX = 3.0        # tâm tờ dịch hơn chừng này px/khung -> coi là đang cầm/di chuyển
LOCK_REMATCH_CONF = 0.50    # ghép lại tờ đã khoá vào vật mới: bỏ qua nếu Classifier chắc >= mức này mà KHÁC nhãn đã khoá
SNAPSHOT_QUALITY = 90        # chất lượng ảnh chụp mỗi lượt (JPEG)
AUDIT_LOG_PATH = OUTPUT_DIR / "nhat_ky_thu_ngan.jsonl"   # nhật ký: mỗi dòng một lượt (chỉ ghi thêm)
MANAGER_PIN = ""             # mã quản lý để mở cửa sổ Nhật ký ("" = không hỏi mã)
CAMERA_RECONNECT_TRIES = 10  # webcam đứt: thử nối lại chừng này lần
CAMERA_RECONNECT_WAIT = 1.0  # giây giữa hai lần thử

# ----------------------------------------------------------------------------
# Tiết kiệm CPU (máy yếu)
# ----------------------------------------------------------------------------
DETECT_N_THRESHOLDS = 4      # số ngưỡng nhị phân mỗi kênh của bộ tìm (mặc định của bộ tìm là 6)
IDLE_DETECT_EVERY = 3        # đang rảnh + cảnh ít đổi: vẫn kiểm tra mỗi 3 khung để bắt kịp tờ nhỏ cầm xa
GATE_STEP = 4                # cổng chuyển động: lấy mẫu thưa mỗi N điểm ảnh
GATE_DIFF = 18               # chênh sáng (0-255) tính là "đổi"
GATE_AREA = 0.0015           # tỉ lệ điểm đổi tối thiểu để báo "có chuyển động" (nhạy hơn cho tờ xa/gấp)
GATE_ALPHA = 0.05            # tốc độ nền trôi theo ánh sáng
SETTLE_STREAK = 4            # nhãn chắc chắn liên tiếp chừng này lần -> chỉ kiểm tra lại thưa
SETTLE_CONF = 0.90           # độ tin cậy tối thiểu để tính là "chắc chắn"
SETTLE_RECHECK = 4           # (đã chắc) kiểm tra lại mỗi N lượt phân loại
VERDICT_GAP = 3              # vật vắng mặt quá chừng này khung thì coi là vật khác
UI_MAX_FPS = 20              # chỉ VẼ video tối đa chừng này lần/giây (thấp hơn = nhẹ hơn cho máy yếu)