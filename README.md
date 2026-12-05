# comfy-video-kaggle

Biến ảnh thành video ngắn bằng **Wan 2.2 5B** (qua ComfyUI), chạy hoàn toàn trên **Kaggle** (GPU miễn phí). Không dùng Colab.

## Chuẩn bị (làm 1 lần)
1. Tài khoản Kaggle, xác minh số điện thoại (để bật GPU và Internet).
2. Kaggle > Datasets > New Dataset: tải ảnh lên (để Private). Ví dụ đặt tên `anh-m1`.
3. Tạo notebook: Kaggle > Code > New Notebook > File > Import Notebook, chọn `kaggle_video.ipynb`.
4. Trong notebook, mở Settings: Accelerator = **GPU T4 x2**, Internet = **On**. Bấm Add Input, thêm dataset ảnh.

## Chạy
1. Chạy **Ô 1** (cài đặt, lần đầu tải ~18GB model).
2. Chạy **Ô 2** với `limit=2` để thử 2 ảnh, xem log để biết mỗi clip mất bao lâu.
3. Hài lòng thì đổi `limit=0` và chạy lại. Video lưu ở `/kaggle/working/videos` (tên giống tên ảnh) và `videos.zip`.

## Chạy nền, không cần giữ trình duyệt
Bấm **Save Version > Save & Run All (Commit)**. Kaggle chạy notebook trong nền (tối đa 12 giờ), xong thì vào tab **Output** của phiên bản đó để tải video. Cần bật Internet và GPU trong Settings.

## Kịch bản JSON (độ dài đúng theo từng cảnh)
Thêm file kịch bản (ví dụ `M1.json`) vào cùng dataset với ảnh. Mỗi cảnh cần các trường `image`, `start`, `end`, `prompt` (tùy chọn `effect`).
- Thời lượng mỗi cảnh = từ lúc cảnh bắt đầu đến lúc cảnh kế bắt đầu (không để lệch tiếng dần). Cảnh cuối lấy `end - start`.
- AI chỉ tạo được vài giây mỗi lần, nên cảnh dài được nối nhiều đoạn: đoạn sau bắt đầu từ khung cuối đoạn trước, rồi cắt đúng số khung.
- Trường `effect` chỉ được dùng như gợi ý chuyển động máy quay trong prompt (zoom_in, pan_right...), không chạy ffmpeg.
- Video lấy đúng tên ảnh (`M1002-0_0_6-0_0_14.png` thành `M1002-0_0_6-0_0_14.mp4`). Danh sách và thời lượng ghi trong `manifest.json`.
- Không có JSON thì code quay về cách cũ: mỗi ảnh một clip `clip_seconds` giây (đọc mốc trong tên file dạng giờ_phút_giây).
- Cảnh dài tốn nhiều GPU (khoảng 3,6 giây GPU cho mỗi khung hình ở chất lượng chuẩn). Dùng `max_scene_seconds` để giới hạn.

## Lưu ý
- Quota GPU miễn phí của Kaggle tính theo thời gian máy bật, kể cả khi để rảnh.
- ComfyUI và model nằm ở `/kaggle/temp` (vùng tạm, không tính vào giới hạn 20GB lưu trữ).
- Wan 2.2 có giấy phép Apache-2.0.
