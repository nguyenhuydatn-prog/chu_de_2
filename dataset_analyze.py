from pathlib import Path
from collections import Counter

# --- CẤU HÌNH ĐƯỜNG DẪN ---
# Thay đường dẫn tới thư mục gốc dự án của bạn (nơi chứa folder 'data')
dataset_path = "C:/Users/Quoc Anh/Tài liệu/chu_de_2/dataset"

# Tên Class (để in ra cho dễ đọc)
class_names = {0: "Tập trung (Focused)", 1: "Mất tập trung (Distracted)"}

def thong_ke_nhanh(folder_path):
    root = Path(folder_path)
    
    # 1. Đếm tổng số file ảnh (jpg, png, jpeg)
    # rglob('*') giúp tìm kiếm trong tất cả thư mục con (train, val)
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    images = [f for f in root.rglob('*') if f.suffix.lower() in image_extensions]
    
    # 2. Đếm số lượng nhãn trong các file .txt
    label_files = list(root.rglob('*.txt'))
    
    label_counts = Counter()
    
    print(f"--- KẾT QUẢ THỐNG KÊ TẠI: {folder_path} ---")
    print(f"📸 Tổng số ảnh tìm thấy: {len(images)}")
    print(f"📝 Tổng số file nhãn (.txt): {len(label_files)}")
    
    # Quét nội dung từng file txt
    for txt_file in label_files:
        with open(txt_file, 'r') as f:
            lines = f.readlines()
            for line in lines:
                parts = line.strip().split()
                if parts:
                    class_id = int(parts[0]) # Số đầu tiên là Class ID
                    label_counts[class_id] += 1

    print("\n📊 Số lượng mẫu (Labels) từng lớp:")
    if len(label_counts) == 0:
        print("   ❌ Không tìm thấy nhãn nào! (Kiểm tra lại folder labels)")
    else:
        for cls_id, count in label_counts.items():
            name = class_names.get(cls_id, f"Class {cls_id}")
            print(f"   🔹 {name}: {count} mẫu")

# Chạy hàm
thong_ke_nhanh(dataset_path)