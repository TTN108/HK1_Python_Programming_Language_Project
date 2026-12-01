# So sánh chi tiết Bản `test_v1` và Bản `test_v2`

Tài liệu này tổng hợp đầy đủ **mọi thay đổi, bổ sung và lý do kỹ thuật** giữa nhánh gốc **`test_v1`** (tách từ `feat/core1`, commit `19e5f83`) và nhánh hoàn thiện **`test_v2`**, giúp các thành viên trong nhóm dễ dàng đối chiếu khi kiểm thử, viết báo cáo và chuẩn bị bảo vệ đồ án.

---

## 1. Bức tranh tổng quan: `test_v1` vs `test_v2`

| Hạng mục | Bản `test_v1` (cũ) | Bản `test_v2` (mới — kiến trúc 1A) | Tác động thực tế |
| :--- | :--- | :--- | :--- |
| **Tầng 1 — Tìm tờ tiền (Detector)** | OpenCV cổ điển (`ClassicNoteDetector`: Canny + contour tứ giác) | **YOLO11n ONNX 1 lớp `banknote`** (`YoloNoteDetector`, tự động kích hoạt) | Hết nhảy khung loạn xạ; bắt được tờ **gấp đôi, nghiêng góc, cầm tay che mép**; không còn bắt nhầm mặt/kính/tủ quần áo. |
| **Tầng 2 — Phân loại mệnh giá (Classifier)** | `MobileNetV3-Small` v1 (`label_smoothing=0.1`, chỉ 291 ảnh nền góc bàn) | **`MobileNetV3-Large` v2** (`label_smoothing=0.03`, `CosineAnnealingLR`, ~1.830 ảnh nền thật + ảnh webcam gấp/lóa) | Hết lỗi mặt người/kính thành `100.000đ`; tờ `50.000đ` mặt trước bị lóa tăng từ `55,7%` → **`85,3%`**; chặn nền thật tăng từ `34,2%` → **`90,0%–99,6%`**. |
| **Thứ tự nhãn đầu ra** | Sắp chữ cái `ImageFolder` (`1000, 10000, 100000, 2000...`) | Thứ tự chuẩn số tăng dần (`1000, 2000, 5000, ..., khong_phai_tien`), tự xuất kèm `.classes.json` | Đồng bộ hoàn toàn giữa notebook Colab, `training/config.py` và `app/`. |
| **Chống nhầm cặp cùng màu** | Không có | **TTA xoay 180° + lật ngang (hflip)** + kẹp ngưỡng riêng cho `10k ↔ 200k` và `20k ↔ 500k` | Giảm mạnh tình trạng tờ `10.000đ` gấp đôi bị chốt nhầm thành `200.000đ`. |
| **Lưu trữ & Xuất báo cáo** | Chỉ JSONL + CSV (`src/storage/` của TV4 chưa tích hợp) | Tích hợp đầy đủ **`src/storage/`** (đồng bộ SQLite `kiem_dem.db` + xuất **Excel `.xlsx` 2 sheet** & CSV) | Đủ phần việc của cả 4 thành viên; tránh ghi lượt rác `0 đ` và không bị cộng dồn khi cập nhật `rev`. |
| **Kiểm thử tự động (`pytest`)** | Chưa có bộ test trong nhánh | **17 unit tests** (`tests/test_core_fixes.py`, `test_quick_label.py`, `test_storage.py`) | Đảm bảo sửa code không làm hỏng tính năng cũ (**17/17 passed**). |

---

## 2. Kết quả đo kiểm chứng thực tế (`test_v1` vs `test_v2`)

### 2.1. Chỉ số trên tập dữ liệu đánh giá & Benchmark Webcam thật
- **Tầng 1 — YOLO11n (`models/yolo_metrics.json`):**
  - Validation (903 ảnh): **`mAP50 = 98,95%`**, `mAP50-95 = 83,90%`, `Precision = 98,90%`, `Recall = 99,59%`.
  - Test (409 ảnh): **`mAP50 = 99,98%`**, `mAP50-95 = 83,79%`.
  - Sai lệch `.pt` ↔ `.onnx`: **`0,00000`**.
  - Holdout webcam thật (20% chưa từng thấy lúc train): bắt tiền cầm tay/gấp **`28/28` (`96,43%` ở IoU ≥ 0,50)**; báo giả trên ảnh mặt/người **`0/20` (`0,00%`)**.
- **Tầng 2 — Classifier v2 (`models/classifier_v2_metrics.json`):**
  - Validation Accuracy: **`97,87%`** (Selective Accuracy tại ngưỡng `0,70`: **`99,21%`**).
  - Sai lệch tối đa PyTorch ↔ ONNX: `4,05 × 10⁻⁶`.
  - Holdout webcam thật: tiền cầm tay/gấp **`26/28` (`92,86%`)** — riêng **`50.000đ` đạt `4/4` (`100%`, độ tin cậy TB `97,49%`)**; nền webcam thật (264 mẫu): nhận đúng `khong_phai_tien ≥ 0,55` **`263/264` (`99,62%`)**, ảo giác thành tiền `≥ 0,70` là **`0/264` (`0,00%`)**.

### 2.2. Đối chiếu trực tiếp trên các ca lỗi nặng ngoài đời thực (chạy trên CPU laptop)

| Ca kiểm thử thực tế | Kết quả ở `test_v1` | Kết quả ở `test_v2` |
| :--- | :--- | :--- |
| Vùng **trán + mắt kính** (`#266`) | ❌ `100.000đ` (`87,4%` [ok] — từng bị ghi thẳng vào nhật ký!) | ✅ `khong_phai_tien` (`98,0%`) |
| Tờ **`50.000đ` mặt trước bị lóa đèn** | ❌ `55,7%` [uncertain — không chốt] | ✅ **`50.000đ` (`85,3%` [ok])** |
| Tờ **`50.000đ` tăng sáng chói `1,25×`** | ❌ `49,3%` [uncertain] | ✅ **`50.000đ` (`86,7%` [ok])** |
| Tờ **`50.000đ` gấp nửa trái (50%)** | ❌ `36,8%` [uncertain] | ✅ **`50.000đ` (`91,1%` [ok])** |
| Tờ **`100.000đ` gấp nửa trái (50%)** | ❌ `64,5%` [uncertain] | ✅ **`100.000đ` (`95,8%` [ok])** |
| **120 mảnh nền phòng thật** (tường, quần áo, trần, áo) | ❌ Ẩn được `34,2%` • **Báo giả ≥70%: `12,5%`** | ✅ Ẩn **`90,0%`** • **Báo giả ≥70%: `0,0%`** |
| **300 ảnh nền đời thực** (`100` người + `200` vật) qua cả 2 tầng (`YOLO_CONF=0.22`) | *(không có YOLO)* | ✅ Báo giả thành tiền (`status=ok`): **`0/300` (`0,00%`)** |
| **Nhật ký chạy cam thực tế** (`outputs/nhat_ky_thu_ngan.jsonl`) | `22%–72%` lượt bị gắn *Cần kiểm tra*, nhiều lượt rác `0 đ` | Ca `test-v2`: **`32/32` lượt sạch (`review = 0`), `0` tờ rác `0 đ`**, đủ 9/9 mệnh giá |

---

## 3. Chi tiết các file ĐÃ THÊM MỚI (`Added`) và tác dụng

### 3.1. Bộ mô hình AI mới & Kết quả đánh giá (`models/`)
- `models/note_detector_yolo.onnx` (`10,2 MB`) & `models/best_yolo_banknote.pt` (`5,2 MB`): mô hình **YOLO11n 1 lớp `banknote`** tìm chính xác vùng tờ tiền (kể cả khi gấp đôi/nghiêng/cầm tay), chạy trực tiếp bằng `onnxruntime` trên CPU (~50–60 ms/khung), không cần cài PyTorch khi triển khai.
- `models/currency_classifier_v2.onnx` (`16,1 MB`), `models/currency_classifier_v2.classes.json`, `models/best_classifier_v2.pth` (`16,3 MB`): mô hình phân loại **MobileNetV3-Large v2** (10 lớp chuẩn kèm file thứ tự lớp riêng).
- `models/yolo_metrics.json`, `models/yolo_results.png`, `models/classifier_v2_metrics.json`, `models/confusion_matrix_v2.png`: toàn bộ số liệu và biểu đồ 300 DPI phục vụ trực tiếp cho báo cáo & slide thuyết trình.

### 3.2. Notebook huấn luyện Colab mới (`notebooks/`) & Công cụ dữ liệu (`tools/`)
- `notebooks/train_yolo_detector.ipynb`: notebook Google Colab tự động kết nối Google Drive, tải 2 bộ Roboflow + gộp bộ ảnh webcam thực tế (`137` ảnh tiền gấp/cầm tay + `300` ảnh người & đồ vật làm nền âm tính `.txt` rỗng), tự lọc ảnh mờ/box rác, oversample tập webcam, train YOLO11n và kiểm tra parity ONNX.
- `notebooks/train_classifier_v2.ipynb`: notebook Colab khắc phục trọn vẹn **6 lỗi gốc của Classifier v1**:
  1. Dựng lại lớp `khong_phai_tien` (~1.830 mẫu thật từ ảnh người, đồ vật, mảnh cắt ngẫu nhiên và vùng ngoài box tiền thay vì 291 mảnh góc bàn).
  2. Thay bộ augmentation yếu bằng bộ chuyên trị webcam (lật ngang khớp camera gương, xoay 180°/90°, `Perspective`, `RandomResizedCrop` mô phỏng tờ gấp, `CoarseDropout` che ngón tay, `BrightnessContrast ±0.35`, `HueSaturationValue`, `RandomSunFlare`/`RandomShadow` chống lóa đèn polymer).
  3. Lọc box lỗi và gom nhóm theo gốc ảnh trước `.rf.` để chống data leakage giữa `train/val/test`.
  4. Hạ `label_smoothing` từ `0.1 → 0.03` (bỏ hiệu ứng đè trần độ tin cậy quanh 91%), nâng backbone lên `mobilenet_v3_large`, thêm `CosineAnnealingLR`.
  5. Tự động xuất `currency_classifier_v2.classes.json` khớp chuẩn `training/config.py` (không phụ thuộc thứ tự chữ cái `ImageFolder`).
  6. Bổ sung cell **Benchmark Webcam Thật** đo trực tiếp độ chính xác holdout và tỉ lệ báo giả OOD trước khi lưu ra Drive.
- `tools/quick_label.py`: công cụ giao diện Tkinter chạy trên Windows (hỗ trợ đường dẫn tiếng Việt Unicode & xoay EXIF) giúp kéo khung bounding box nhanh cho bộ ảnh tự chụp và đóng gói file `.zip` đường dẫn chuẩn ASCII để đẩy lên Google Colab.

### 3.3. Tích hợp lưu trữ TV4 (`src/storage/`) & Bộ kiểm thử tự động (`tests/`)
- `src/storage/totals.py`, `src/storage/sqlite_db.py`, `src/storage/export_excel.py`: gộp đầy đủ module tính tổng, lưu cơ sở dữ liệu SQLite và xuất file Excel `.xlsx` (2 sheet *Tổng hợp* và *Chi tiết*) của TV4 vào sản phẩm chung.
- `tests/test_core_fixes.py`, `tests/test_quick_label.py`, `tests/test_storage.py`: 17 bài kiểm thử tự động bao phủ bộ lọc track, chặn lượt 0đ, `YoloNoteDetector`, chống lật góc 90° tờ gấp, kẹp bảo vệ cặp cùng màu, `model_registry`, công cụ gán nhãn và xuất SQLite/Excel/CSV.

---

## 4. Chi tiết các file ĐÃ SỬA ĐỔI (`Modified`) và tác dụng

### 4.1. Lõi xử lý thị giác (`app/core/`) & Cấu hình (`app/config.py`)
- **`app/core/note_detector.py`**:
  - Bổ sung hoàn chỉnh `YoloNoteDetector` (chạy ONNX Runtime, hỗ trợ cả đầu ra thô `(1, 4+nc, N)` lẫn đã NMS `(1, N, 6)`), và cập nhật `create_detector("auto")` tự động chuyển sang YOLO khi có `models/note_detector_yolo.onnx`.
  - **Sửa lỗi lật góc 90° trên tờ gấp đôi:** giữ cố định thứ tự 4 góc theo trục khung hình `(TL, TR, BR, BL)` trong `YoloNoteDetector` thay vì dùng `order_corners` xoay 90° qua lại khi hộp tờ gấp gần vuông (`w ≈ h`) — giúp `Aggregator` không còn bị hủy phiếu oan vì vượt `ROT_SKIP_DEG`, tờ gấp chốt nhanh hơn hẳn.
- **`app/core/pipeline.py`**:
  - Hỗ trợ vùng quét `ROI` tùy chọn; **tự động tắt ép cắt khung `use_roi = False` khi chạy YOLO** để YOLO nhìn trọn toàn khung hình (không bị cắt mất tờ tiền khi đưa cao/xa), vẫn cho phép bật lại trên giao diện khi cần.
  - Siết điều kiện ẩn vật không phải tiền (`HIDE_NOT_MONEY_CONF = 0.55` kèm kẹp chống ẩn nhầm khi lớp đứng thứ 2 có xác suất cao).
- **`app/core/rectify.py`**:
  - Hỗ trợ truyền `bounds` theo vùng ROI để kiểm tra `cut_by_edge` chính xác theo khung cắt thực tế.
- **`app/core/classifier.py`**:
  - Bổ sung **TTA lật ngang (`hflip`)** kết hợp xoay 180° khi kết quả rơi vào cặp dễ nhầm cùng màu (`10.000đ ↔ 200.000đ`, `20.000đ ↔ 500.000đ`) mà độ tự tin `< 88%`.
  - Thêm **kẹp an toàn cặp cùng màu** (`CONFUSABLE_MIN_CONF = 0.82`, `CONFUSABLE_MIN_MARGIN = 0.20`): khi phân vân giữa `10k` và `200k` trên tờ gấp, hệ thống giữ trạng thái `uncertain` kèm gợi ý mở nhẹ tờ thay vì chốt sai mệnh giá.
- **`app/core/model_registry.py`**:
  - Tự động **lọc bỏ các file YOLO/detector ONNX** (`note_detector_yolo.onnx`, tên chứa `yolo`/`detector`) khỏi danh sách chọn mô hình phân loại (tránh người dùng chọn nhầm làm crash app) và ưu tiên đặt `currency_classifier_v2` đứng đầu.
- **`app/core/aggregator.py`**:
  - Thêm tùy chọn `LOG_ZERO_TURNS = False` để **chặn ghi spam lượt rác `0 đ`** vào nhật ký.
  - Cho phép **mở khóa track** nếu một vật đã khóa nhãn bị đổi sang `khong_phai_tien` liên tiếp (tránh dính nhãn tiền cũ sang quần áo/tay).
  - Sửa logic tính độ tin cậy phiếu bầu chính xác hơn và tăng độ bền giữ track khi tay nghiêng.
- **`app/config.py`**:
  - Thêm hàm `default_classifier_path()` tự động ưu tiên `currency_classifier_v2.onnx` (fallback về v1 nếu chưa có v2).
  - Tinh chỉnh bộ tham số thực chiến cho YOLO + v2: `YOLO_CONF = 0.22` (bắt nhạy tờ cầm xa/gấp nhỏ), `MIN_SHARPNESS = 8.0` (không gắn nhầm `blur` cho tờ xa phóng to), `TOTAL_STABLE_FRAMES = 7` (~0,45 giây chốt mượt với YOLO ~15 FPS), `IDLE_DETECT_EVERY = 3` và `GATE_AREA = 0.0015` (cổng chuyển động nhạy hơn với tờ nhỏ ở xa), `USE_TTA = True`, `CONFUSABLE_COLOR_PAIRS`.

### 4.2. Động cơ chạy nền, Lưu trữ & Giao diện (`app/engine.py`, `app/services/`, `app/ui/`)
- **`app/engine.py` & `app/services/storage.py`**:
  - Đồng bộ nhật ký `nhat_ky_thu_ngan.jsonl` sang SQLite (`outputs/kiem_dem.db`) qua `src/storage/sqlite_db.py` (cập nhật đúng theo `turn/rev` không cộng dồn) và bổ sung xuất báo cáo **Excel `.xlsx`** song song CSV.
  - Bổ sung điều khiển bật/tắt `use_roi` và trạng thái `detector_kind` (`yolo` / `classic`) đồng bộ lên giao diện.
- **`app/ui/app.py`, `overlay.py`, `texts.py`, `widgets/*`**:
  - Hiển thị rõ chế độ bộ tìm tờ đang dùng trên tiêu đề (`currency_classifier_v2 · YOLO`).
  - Thêm công tắc **Khung ROI** trên `settings_panel.py`, đổi nút xuất thành **Xuất Excel / CSV**, vẽ khung ROI trực quan trên `overlay.py`.
  - Tối ưu khoảng đệm các widget (`action_bar`, `control_bar`, `shift_box`, `total_card`, `history_window`) khắc phục lỗi tràn/che nút trên màn hình laptop (`1120×700` và `1280×780`).
  - Cập nhật câu gợi ý hành động cụ thể trong `texts.py` khi gặp tờ xa/gấp/cùng màu (*"Đưa gần camera hơn hoặc mở phẳng nhẹ tờ tiền"*).
- **Khác (`requirements.txt`, `README.md`, `.gitignore`, `tools/debug_detect.py`)**:
  - Bổ sung `openpyxl` (xuất Excel) và `pytest` vào `requirements.txt`; cập nhật `README.md`, `.gitignore`, và đồng bộ `tools/debug_detect.py`.

---

## 5. Các file ĐÃ XÓA (`Deleted`) trên nhánh `test_v2`

Để nhánh `test_v2` gọn nhẹ và tránh nhầm lẫn với thứ tự nhãn cũ, 5 file mô hình v1 đã được gỡ khỏi `test_v2/models/` (toàn bộ bản gốc vẫn được giữ nguyên tại nhánh **`test_v1`**):
- `models/currency_classifier_v1.onnx`
- `models/currency_classifier_v1.classes.json`
- `models/best_mobilenetv3.pth`
- `models/confusion_matrix.png`
- `models/classes.json`

---

## 6. Hướng dẫn cả nhóm chạy so sánh nhanh `test_v1` và `test_v2`

```powershell
# 1. Lấy tất cả nhánh mới nhất về máy
git fetch origin

# 2. Chạy thử bản cũ (test_v1)
git checkout test_v1
python main.py

# 3. Chuyển sang bản mới (test_v2) để so sánh trực tiếp
git checkout test_v2
pip install -r requirements.txt
python tools/check_env.py
python -m pytest -v tests/
python main.py
```

> **Gợi ý để đạt độ ổn định >90% khi demo / ứng dụng quầy thu ngân:** Nên đặt camera hướng xuống mặt khay/bàn thu ngân (góc nhìn từ trên xuống hoặc nghiêng ~45°, cách mặt bàn 30–40 cm) thay vì chĩa ngang mặt người — khoảng cách cố định giúp tờ tiền phẳng hơn, hạn chế mờ do run tay và nhận đồng thời nhiều tờ cực nhanh.
