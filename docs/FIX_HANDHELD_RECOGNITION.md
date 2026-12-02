# Điều chỉnh nhận diện khi cầm tiền trên tay

## Thay đổi trong bản vá

- `app/ui/widgets/settings_panel.py`: giới hạn ngưỡng tin cậy trên giao diện ở 50–85%.
- Nếu ngưỡng cũ được truyền vào giao diện vượt 85%, ứng dụng tự đưa về 85% và cập nhật lại `Engine`.
- Ngưỡng mặc định trong `app/config.py` vẫn là 70%.

Lý do: ảnh tiền cầm tay thường bị nghiêng, che bởi ngón tay, rung hoặc thiếu sáng. Đặt 95% có thể khiến bộ phân loại liên tục trả `uncertain`, nên không cộng tiền dù đã tìm thấy vùng nghi là tờ tiền.

## Giới hạn quan trọng

Bản vá trên chỉ xử lý trường hợp **đã tìm được tờ nhưng bộ phân loại quá khắt khe**. Nó không thể tự khắc phục trường hợp YOLO không tìm ra tờ, hoặc chỉ tạo một khung lớn bao gồm cả bàn tay và nhiều tờ tiền.

Tài liệu `HANDHELD_FIX.md` ghi nhận chính dự án đã thử trên ba ảnh webcam cầm nhiều tờ: YOLO một lớp gần như không phát hiện, YOLO 9 lớp có lúc gộp cả nắm tiền/bàn tay và gán sai nhãn, còn Classifier v2 giảm độ tin cậy khi crop bị che/tối. Nguyên nhân chính được xác định là thiếu dữ liệu huấn luyện webcam thực tế cho cảnh cầm tiền, không đơn thuần là ngưỡng trong code.

## Cách kiểm tra đúng

1. Chạy ứng dụng, để ngưỡng tin cậy ở khoảng 70% trước; không tăng lên 95%.
2. Thử đưa **một tờ** vào khung hình, giữ yên khoảng 0,5–1 giây, đủ sáng và để toàn bộ tờ nằm trong camera.
3. Nếu vẫn không có khung phát hiện, chụp đúng một frame từ webcam và chạy:

   ```bash
   python -m tools.diagnose_frame frame_cam.jpg --out frame_debug.png
   ```

4. Nếu YOLO 9 lớp chỉ bao cả bàn tay/nắm tiền hoặc phân loại sai, cần thu thập thêm ảnh webcam thật có bàn tay che, tờ nghiêng/gấp, ánh sáng yếu; gắn nhãn từng tờ rồi huấn luyện lại detector. Không nên hạ ngưỡng YOLO sâu vì sẽ tăng nhận nhầm nền.

## Các file lõi không bị thay đổi

Không thay đổi model ONNX, thứ tự lớp, pipeline đếm tiền, cơ sở dữ liệu hoặc cấu trúc thư mục. Bản vá chỉ thay đổi giới hạn điều chỉnh confidence trên giao diện.
