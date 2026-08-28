import os
from PIL import Image

def extract_color_gifs(base_dir, output_base_dir, max_frames=40):
    """
    Tìm tất cả các file dạng: base_dir/{name}/{name}_color.gif
    Và extract frames lưu vào: output_base_dir/{name}/
    """
    if not os.path.exists(base_dir):
        print(f"Thư mục gốc không tồn tại: {base_dir}")
        return

    # Duyệt qua tất cả thư mục con trong base_dir
    for item in os.listdir(base_dir):
        folder_path = os.path.join(base_dir, item)
        
        # Chỉ xử lý nếu là thư mục (tương ứng với {name})
        if os.path.isdir(folder_path):
            name = item
            gif_filename = f"{name}_color.gif"
            gif_path = os.path.join(folder_path, gif_filename)

            # Kiểm tra file GIF có tồn tại hay không
            if os.path.exists(gif_path):
                # Tạo thư mục đầu ra riêng cho từng {name}
                target_dir = os.path.join(output_base_dir, name)
                os.makedirs(target_dir, exist_ok=True)

                try:
                    with Image.open(gif_path) as gif:
                        num_frames = min(max_frames, getattr(gif, "n_frames", 1))
                        
                        for i in range(num_frames):
                            gif.seek(i)
                            frame = gif.convert("RGB")
                            frame.save(os.path.join(target_dir, f"frame_{i:02d}.png"))
                            
                        print(f"✓ Đã lưu {num_frames} frames từ {name}/{gif_filename} -> {target_dir}")
                except Exception as e:
                    print(f"✗ Lỗi khi xử lý {gif_path}: {e}")
            else:
                print(f"– Bỏ qua {name}: Không thấy file {gif_filename}")

# Chạy hàm
extract_color_gifs(
    base_dir="/workspace/Animation/data",
    output_base_dir="ours_frames"
)