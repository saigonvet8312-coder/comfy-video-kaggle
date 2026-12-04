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

## Tên file và độ dài clip
- Video lấy đúng tên ảnh: `M1002-0_0_6-0_0_14.png` thành `M1002-0_0_6-0_0_14.mp4`.
- Nếu tên ảnh có mốc thời gian dạng `-0_0_6-0_0_14` (giờ_phút_giây), độ dài clip lấy theo mốc đó (ví dụ 8 giây) nhưng không quá `clip_seconds` và không dưới 2 giây.
- Clip AI chỉ dài vài giây; muốn kéo dài hơn mốc thì dùng ffmpeg làm chậm hoặc lặp clip.

## Lưu ý
- Quota GPU miễn phí của Kaggle tính theo thời gian máy bật, kể cả khi để rảnh.
- ComfyUI và model nằm ở `/kaggle/temp` (vùng tạm, không tính vào giới hạn 20GB lưu trữ).
- Wan 2.2 có giấy phép Apache-2.0.
