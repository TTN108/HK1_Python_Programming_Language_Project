# Money Counter — Nhật ký thu ngân & Kiểm đếm tiền VND bằng Computer Vision

Camera → (ROI) tìm từng tờ tiền (`YOLO ONNX` hoặc `OpenCV`) → nắn phẳng → phân loại mệnh giá (MobileNetV3-Small, ONNX) → bỏ phiếu qua nhiều khung hình → **tổng tiền ổn định**, tự động ghi lượt kèm ảnh đối soát, đọc to bằng tiếng Việt và xuất báo cáo Excel (`.xlsx`) / CSV.

## Chạy nhanh

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1          # Windows PowerShell   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python tools/check_env.py             # kiểm tra môi trường + nạp thử mô hình
python main.py                        # mở giao diện
python -m pytest -v tests/            # chạy bộ kiểm thử tự động
```

Tuỳ chọn: `python main.py --source 0` (tự bật webcam), `--source video.mp4`, `--no-sound`.
Yêu cầu Python 3.10+ (khuyến nghị 3.12; **không dùng 3.14**).

**Máy có GPU NVIDIA:** dùng file phụ thuộc GPU thay cho `requirements.txt` (không cài đồng thời runtime CPU và GPU):

```bash
pip install -r requirements-gpu.txt
python -c "import onnxruntime as ort; print(ort.get_available_providers())"
```

Kết quả cần có `CUDAExecutionProvider`; chạy `python tools/check_env.py` để kiểm tra provider mô hình đang dùng. CUDA/cuDNN phải tương thích với phiên bản ONNX Runtime GPU đã cài.


## Cấu trúc thư mục

```
money-counter/
├── main.py                  Điểm vào: python main.py
├── requirements.txt         Thư viện để CHẠY app (gồm openpyxl xuất Excel)
├── requirements-train.txt   Thư viện để HUẤN LUYỆN (torch, ...) — không cần khi chỉ chạy app
│
├── app/
│   ├── config.py            ★ Mọi hằng số & ngưỡng (detector/YOLO, ROI, độ tin cậy, bỏ phiếu, đường dẫn...)
│   ├── engine.py            Cầu nối: chạy lõi ở luồng nền, đưa kết quả cho giao diện
│   │
│   ├── core/                LÕI XỬ LÝ ẢNH — không biết gì về giao diện
│   │   ├── camera.py          đọc webcam / video ở luồng nền
│   │   ├── note_detector.py   tìm tờ tiền: ClassicNoteDetector (OpenCV) & YoloNoteDetector (ONNX)
│   │   ├── rectify.py         nắn phẳng 224×224, đo độ nét/che
│   │   ├── classifier.py      ONNX Runtime: mệnh giá + độ tin cậy
│   │   ├── model_registry.py  liệt kê các mô hình .onnx trong models/ + thứ tự lớp của từng mô hình
│   │   ├── pipeline.py        ghép: ROI → tìm → nắn → phân loại + lọc không phải tiền
│   │   └── aggregator.py      theo dõi từng tờ, bỏ phiếu, chống nhảy số, chốt lượt
│   │
│   ├── services/            Dịch vụ phụ, độc lập với giao diện
│   │   ├── speech.py          đọc to tổng tiền (pyttsx3, tiếng Việt)
│   │   └── storage.py         nhật ký JSONL + ảnh chụp + ghi song song SQLite + xuất Excel/CSV
│   │
│   └── ui/                  GIAO DIỆN (CustomTkinter)
│       ├── theme.py           ★ màu sắc, phông, kích thước — đổi diện mạo ở đây
│       ├── texts.py           ★ mọi câu chữ hiển thị + hàm định dạng tiền
│       ├── overlay.py         vẽ khung ROI và khung/nhãn từng tờ lên video
│       ├── app.py             cửa sổ chính: ghép widget, nối với engine
│       └── widgets/           mỗi khối giao diện một file nhỏ
│           ├── header.py        tiêu đề, trạng thái mô hình/detector, FPS
│           ├── video_panel.py   khung video
│           ├── control_bar.py   Bắt đầu/Dừng, Mở tệp…, chọn camera
│           ├── total_card.py    thẻ TIỀN KHÁCH ĐƯA
│           ├── note_list.py     chi tiết từng tờ đang trong khung
│           ├── shift_box.py     ô nhập Ca / nhân viên đang trực
│           ├── settings_panel.py  chọn mô hình, ngưỡng tin cậy, đọc to, TTA, ẩn vật lạ, ROI
│           ├── action_bar.py    Nhật ký, Làm mới theo dõi, Xuất Excel/CSV
│           ├── history_window.py  cửa sổ xem lại nhật ký theo ngày/ca + ảnh chụp đối soát
│           └── status_bar.py    thời gian xử lý, thông báo ngắn, tổng phiên
│
├── src/storage/             Module lưu trữ SQLite, tính tổng & xuất Excel/CSV (TV4)
├── tests/                   Bộ kiểm thử tự động pytest (test_storage.py, test_core_fixes.py)
├── training/                HUẤN LUYỆN bộ phân loại (TV2): prepare_data → train → export_onnx → evaluate
├── models/                  currency_classifier_v1.onnx (+ .classes.json); đặt thêm note_detector_yolo.onnx để tự bật YOLO
├── notebooks/               train_mobilenetv3.ipynb, train_yolo_detector.ipynb (Colab), test_models.ipynb
├── tools/check_env.py       kiểm tra môi trường
├── docs/                    MODEL_REPORT.md, TRAINING.md, CORE.md, PROJECT_CONTEXT.md
└── outputs/                 ảnh chụp, nhật ký JSONL/SQLite, file Excel/CSV xuất ra (không đẩy lên Git)
```

## Luồng dữ liệu

```
Camera ─► NoteDetector ─► rectify ─► CurrencyClassifier ─► Aggregator ─► FrameState
 (core)     (core)        (core)          (core)             (core)      tổng tiền, các tờ
                      └──────── Pipeline ────────┘                            │
                                                                              ▼
              Engine (luồng nền) ──► Output(frame, state) ──► UI: video + thẻ tổng + danh sách
                                  └─► StableEvent ─► Speaker đọc to một lần
```

Giao diện **chỉ** nói chuyện với `Engine` (`start_camera`, `latest`, `set_manual`, `reset`...). Nhờ vậy sửa giao diện không làm hỏng lõi và ngược lại.

## Muốn sửa gì thì mở file nào?

| Việc cần làm | File |
|---|---|
| Đổi màu, phông, bo góc, kích thước cửa sổ | `app/ui/theme.py` |
| Đổi câu chữ, nhãn nút, thông báo | `app/ui/texts.py` |
| Thêm/bớt/đổi vị trí một khối trên màn hình | `app/ui/app.py` → `_build_layout()` |
| Đổi hình dạng một khối (thẻ tổng, danh sách...) | file tương ứng trong `app/ui/widgets/` |
| Đổi cách vẽ khung/nhãn trên video | `app/ui/overlay.py` |
| Chỉnh ngưỡng tin cậy, số khung bỏ phiếu, độ khắt khe cảnh báo | `app/config.py` |
| Chỉnh camera (độ phân giải, khoá nét, phơi sáng) | `app/config.py` (nhóm Camera) |
| Cải thiện việc tìm tờ tiền | `app/core/note_detector.py` (3 tầng: tìm thô → tinh chỉnh cạnh ở độ phân giải gốc → theo dõi theo thời gian; tham số ở `ClassicParams` và `DETECT_*` trong `app/config.py`). Đo trước/sau: `python tools/benchmark_detector.py --compare <note_detector_cũ.py>` (dữ liệu tổng hợp, vẫn cần thử ảnh thật). Tờ cầm tay / vật nền nhận nhầm: xem `DETECT_EXTRA`, `HIDE_NOT_MONEY*`, `FAST_START_CLASSIFY` trong `app/config.py`; soi từng ứng viên bằng `python tools/debug_detect.py anh.jpg` |
| Thêm / đổi mô hình | chép `<tên>.onnx` + `<tên>.classes.json` vào `models/` (hoặc chạy `python -m training.export_onnx`), rồi chọn ở ô **Mô hình** trong giao diện. Mô hình mở mặc định: `CLASSIFIER_PATH` trong `app/config.py` |
| Đổi cách phân loại | `app/core/classifier.py` |
| Huấn luyện / xuất mô hình mới | `training/` (xem `docs/TRAINING.md`) |
| Đổi logic tính tổng, chống nhảy số | `app/core/aggregator.py` |
| Đổi câu đọc to | `app/services/speech.py` → `say_total()` |
| Đổi định dạng file CSV | `app/services/storage.py` |

## ⚠ Những điều dễ làm hỏng

1. **Thứ tự lớp là của TỪNG mô hình và bắt buộc đúng**. Mô hình cũ (`currency_classifier_v1`, notebook Colab) train theo thứ tự chuỗi `1000, 10000, 100000, 2000, ...`; mô hình của `training/` (TV2) train theo thứ tự số `1000, 2000, 5000, 10000, ...`. Hai thứ tự **khác nhau** nên mỗi mô hình phải có file `<tên>.classes.json` riêng (`export_onnx` tự ghi). Thiếu file này, giao diện hiện cảnh báo vàng dưới ô chọn mô hình vì mệnh giá có thể bị nhận nhầm mà không báo lỗi.
2. Ảnh đưa vào mô hình phải là **RGB 224×224, chuẩn hoá ImageNet** (đã làm sẵn trong `classifier.py`).
3. Nhãn trên video chỉ dùng chữ không dấu vì `cv2.putText` không vẽ được tiếng Việt; chữ có dấu nằm ở danh sách bên phải.
4. Một số ngưỡng trong `app/config.py` đang được nới rất rộng (`MIN_AREA_RATIO = 0`, `MAX_OCCLUSION = 10`, `EDGE_MARGIN_PX = 0` nghĩa là gần như tắt kiểm tra chất lượng). Nếu muốn app khắt khe hơn thì chỉnh lại các giá trị này bằng ảnh thật.
5. Đổi ngưỡng/hằng số trong `config.py` cần **chạy lại app** mới có hiệu lực (riêng ngưỡng tin cậy và TTA chỉnh được ngay trên giao diện).

## Gợi ý chia việc

- **Giao diện:** `app/ui/` (theme, texts, widgets) — không cần hiểu OpenCV.
- **Độ chính xác nhận diện:** `app/core/note_detector.py`, `app/config.py`, `notebooks/` — thử bằng ảnh thật.
- **Tính năng thêm:** `app/services/` (đọc to, lưu trữ, thống kê).
