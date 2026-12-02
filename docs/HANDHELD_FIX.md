# Cầm nhiều tờ trên tay: chẩn đoán, các sửa, và việc còn lại

## 1. Đo thực tế trên 3 ảnh webcam cầm 2–3 tờ 10.000 (`tests/data/handheld_*.jpg`)

| Tầng | Kết quả đo | Kết luận |
|---|---|---|
| YOLO 1 lớp (mặc định) | điểm cao nhất thô **0,000–0,007** trên cả 3 ảnh (lật ngang, tăng sáng, CLAHE, gray-world: vẫn ≤ 0,007) | **không thấy tờ nào** → app hiện 0 tờ |
| YOLO 9 lớp (chế độ overlap) | thấy được 1 khung quanh **cả nắm tiền** hoặc cả bàn tay; nhãn sai (`200000`, `50000` cho tờ 10.000) | không tách từng tờ, nhãn không đáng tin |
| Classifier v2 | tờ trước ảnh 2: `10000` @0,78 (đúng); các crop bị ngón tay che / tối: `không phải tiền` hoặc `chưa chắc` | tốt khi crop sạch, kém khi bị che |
| Bộ tìm hình học (classic) | phóng to nắm tiền 2,5×, nới mọi ngưỡng: chỉ ra quad rác | không giải được tờ xoè quạt |
| Quét cửa sổ trượt bằng Classifier | 353 cửa sổ ≈ 5 giây/khung, nhãn lộn xộn | không dùng được thời gian thực |

Ghi chú: YOLO 1 lớp bị thiên lệch "ảnh cận kín khung = tiền" (cắt riêng khuôn mặt ra vẫn cho 0,91), nên **zoom không phải lời giải**.
Số liệu trong `models/*_metrics.json` (mAP50 ≈ 0,99; recall webcam 96%) đo trên tập cùng phân phối với tập train (tờ đơn, cận) nên không phản ánh cảnh cầm nhiều tờ.
Mệnh giá 10.000 có AP thấp nhất ở YOLO 9 lớp (0,833), và cả 3 ảnh lỗi đều là 10.000 màu be, tối, nhiễu.

**Nguyên nhân gốc là dữ liệu, không phải code:** chưa có đủ ảnh webcam thật cầm nhiều tờ trong ánh sáng yếu, có ngón tay che.

## 2. Những gì đã sửa trong code (đã có test)

- **Đối chiếu 2 tầng cho tờ chồng** (`pipeline._crosscheck`, `config.CROSSCHECK_*`): trước đây tờ đang chồng nhau tin hoàn toàn nhãn YOLO 9. Nay Classifier nhìn lại đúng khung đó: chắc là "không phải tiền" → bác; chắc là mệnh giá khác → hạ "chưa chắc" (không cộng tiền). Tắt bằng `CROSSCHECK_OVERLAP = False`.
  *Lưu ý:* trên 3 ảnh thật, v3 gốc cũng đã cho tổng 0 (khung bàn tay đứng riêng nên đã qua Classifier). Đối chiếu chỉ là lớp bảo vệ cho trường hợp YOLO 9 tách được nhiều khung chồng nhau mà gán sai nhãn; được test bằng bộ tìm giả, chưa có ảnh thật nào kích hoạt nó.
- **Tờ còn hay đã bỏ ra** (`aggregator`, `config.PRESENCE_*`, `GONE_*`): khi mất dấu, so ảnh thu nhỏ của tờ với đúng vùng cũ. Còn khớp = bị che (giữ, vẫn cộng tiền, `presence="covered"`); không khớp = đã rút đi (xoá khỏi tổng sau `GONE_FRAMES` khung, id nằm trong `FrameState.released`). Mỗi tờ có `presence`: `held` / `placed` / `covered` / `lost`, hiện trên khung hình (`[tay]`, `[bi che]`) và danh sách.
  Mô phỏng: tờ bị rút đi → tổng về 0 sau 4–5 khung; tờ bị che 12 khung → tổng không nhảy.
- **Không ghép nhãn đã khoá vào vật khác** (`aggregator._match`): vật mới được Classifier chắc là nhãn khác thì không kế thừa nhãn cũ.
- **Chặn mặt/rác của bộ tìm classic** (`note_detector`, `pipeline`): dò khuôn mặt (Haar kèm opencv; thiếu file thì tự bỏ qua); quad nằm trong mặt chỉ nhận khi Classifier ≥ `FACE_MIN_CONF`; vật mà Classifier không chắc là mệnh giá nào `LOWCONF_CONFIRM` lần liền thì ẩn. Chỉ áp dụng cho nguồn classic (YOLO có điểm riêng nên vẫn hiện "?").
  *Chưa kiểm chứng với file Haar thật* (môi trường thử không có file đó); logic được test bằng khung mặt giả.

## 3. Công cụ mới để sửa gốc (cần bạn làm phần dữ liệu)

```bash
# 1) Xem tầng nào hỏng trên MỘT khung (in số liệu + lưu ảnh vẽ khung)
python -m tools.diagnose_frame anh.jpg --out vis.png

# 2) Tự thu khung khó từ webcam/video (kèm nhãn YOLO gợi ý để sửa tay cho nhanh)
python -m tools.harvest_hard_frames --cam 0 --out hard_frames
python -m tools.harvest_hard_frames --video clip.mp4 --out hard_frames --headless
```

Khung được lưu khi YOLO 1 lớp không thấy gì mà YOLO 9 thấy, hai model bất đồng số tờ, hoặc Classifier không chắc mọi khung (hoặc bạn bấm SPACE).

## 4. Công thức train lại (đề xuất, chưa chạy được ở đây vì thiếu GPU/dữ liệu)

1. **Dữ liệu:** 300–500 khung webcam THẬT cầm 2–4 tờ (xoè quạt, chồng, ngón tay che, tờ xa), đủ 9 mệnh giá, **ưu tiên 10.000, 20.000, 50.000**, ánh sáng yếu/ngược sáng, đúng loại webcam đang dùng. Gắn nhãn bao phần nhìn thấy của MỖI tờ (`tools/quick_label.py --overlap`).
2. **Ảnh âm tính:** mặt người sát camera, bàn tay không cầm tiền, áo, tường (đã có 160 + 320, nên thêm cảnh *mặt chiếm gần hết khung* để bỏ thiên lệch "cận kín khung = tiền").
3. **Quan trọng:** huấn luyện cả **YOLO 1 lớp** với dữ liệu quạt (hiện bản 1 lớp chưa từng thấy cảnh này); hoặc bỏ tầng 1 lớp, dùng YOLO 9 lớp làm bộ tìm duy nhất rồi để Classifier xác nhận.
4. **Tăng cường:** thu nhỏ tờ (`scale` 0,3–0,8, tờ cầm tay chỉ chiếm ~10–25% khung), giảm sáng + nhiễu + nén JPEG, mosaic.
5. **Đánh giá:** giữ riêng một tập webcam thật **tách theo cảnh/phiên quay** (không chia ngẫu nhiên các khung liền nhau), đo recall/precision **theo từng tờ** và tổng tiền đúng. Giữ 3 ảnh trong `tests/data/` làm tập khó cố định.
6. Lặp: chạy `harvest_hard_frames` với model mới → gắn nhãn khung còn sót → train lại.


## 5. Cập nhật cấu hình inference cho cảnh cầm chồng/xòe (v4.1)

- `app/config.py`: bật `OVERLAP_MODE_DEFAULT`, hạ `YOLO9_CONF` từ 0,30 xuống 0,25 để giữ ứng viên tờ lộ một phần; tăng `YOLO9_IOU` lên 0,55 và `YOLO9_SAME_CLASS_IOS` lên 0,90 để NMS không loại sớm các hộp cùng mệnh giá chồng một phần. Hộp gần trùng vẫn bị loại. Ngưỡng xác nhận cuối (`YOLO9_OK_CONF`, bỏ phiếu Aggregator) không hạ.
- `app/config.py`: `TTA_SKIP_CONF=0.85` giảm lượt xoay 180° không cần thiết ở các crop đã khá chắc; crop yếu vẫn được TTA.
- `app/core/classifier.py`, `app/core/note_detector.py`: bật tối ưu đồ thị ONNX và cấu hình CUDAExecutionProvider theo heuristic; `active_providers` cho biết provider thực tế của session. Nếu máy thiếu CUDAExecutionProvider, ONNX Runtime tự chạy CPU.
- `requirements-gpu.txt`: bộ phụ thuộc dành riêng cho máy NVIDIA, dùng thay cho `requirements.txt` để tránh cài đồng thời hai gói runtime CPU/GPU.

**Giới hạn:** đây là điều chỉnh inference, không phải huấn luyện lại. Nó có thể giữ lại thêm hộp tờ chồng một phần nếu mô hình đã dự đoán ra hộp, nhưng không thể tạo ra detection cho tờ mà mô hình hoàn toàn không nhìn thấy. Muốn cải thiện thực chất với ảnh tối, ngón tay che và xấp tiền thật, cần gắn nhãn từng tờ trong ảnh webcam rồi train lại YOLO 9 lớp. Giữ nguyên các ảnh `tests/data/handheld_*.jpg` làm tập kiểm tra cố định.

## 6. Kiểm tra GPU và mô hình

```bash
python -m pip install -r requirements-gpu.txt
python -c "import onnxruntime as ort; print('Available:', ort.get_available_providers())"
python tools/check_env.py
python -m pytest tests/test_handheld.py -q
python -m tools.diagnose_frame tests/data/handheld_1.jpg --out outputs/handheld_1_diagnosis.png
```

Trong danh sách provider cần có `CUDAExecutionProvider` để ONNX Runtime có thể dùng GPU. Có GPU NVIDIA nhưng không có provider này nghĩa là môi trường ONNX Runtime/CUDA chưa tương thích; ứng dụng sẽ fallback CPU.
