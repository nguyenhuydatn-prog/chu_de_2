import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image
import cv2
from ultralytics import YOLO
import os
import datetime
import threading

# --- CẤU HÌNH QUAN TRỌNG ---
ID_TAP_TRUNG = 0       
ID_MAT_TAP_TRUNG = 1   
MODEL_PATH = 'runs/detect/classroom_model/weights/best.pt'

# 1. KHAI BÁO ĐƯỜNG DẪN TUYỆT ĐỐI
# Đây là nơi bạn muốn lưu dữ liệu
DATASET_ABS_PATH = "C:/Users/Quoc Anh/Tài liệu/chu_de_2/classroom_dataset"

# Tạo các thư mục con cần thiết nếu chưa có
os.makedirs(os.path.join(DATASET_ABS_PATH, "images/train"), exist_ok=True)
os.makedirs(os.path.join(DATASET_ABS_PATH, "labels/train"), exist_ok=True)
os.makedirs(os.path.join(DATASET_ABS_PATH, "images/val"), exist_ok=True)
os.makedirs(os.path.join(DATASET_ABS_PATH, "labels/val"), exist_ok=True)

# 2. TẠO FILE DATA.YAML CHUẨN (Quan trọng)
# YOLO cần đường dẫn trong YAML dùng dấu "/" thay vì "\" để không bị lỗi escape
yaml_path_str = DATASET_ABS_PATH.replace("\\", "/")

yaml_content = f"""
path: '{yaml_path_str}'  # Trỏ thẳng tới thư mục gốc dataset
train: images/train
val: images/train 
names:
  0: Tap_trung
  1: Mat_tap_trung
"""

# Lưu file data.yaml ngay tại thư mục chạy code (hoặc lưu vào trong dataset cũng được)
# Dùng encoding='utf-8' để hỗ trợ tiếng Việt nếu cần
with open("data.yaml", "w", encoding="utf-8") as f:
    f.write(yaml_content)

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class ClassroomApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Hệ Thống Giám sát & Active Learning")
        self.geometry("1300x850")
        
        self.current_raw_frame = None
        self.current_boxes = []
        self.display_params = {}

        self.load_yolo_model()
        
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        
        self.create_sidebar()
        self.create_main_view()

    def load_yolo_model(self):
        if os.path.exists(MODEL_PATH):
            self.model = YOLO(MODEL_PATH)
            print(f"Loaded: {MODEL_PATH}")
        else:
            self.model = YOLO('yolov8n.pt') 
            print("Loaded default YOLOv8n")

    def create_sidebar(self):
        self.sidebar_frame = ctk.CTkFrame(self, width=280, corner_radius=0)
        self.sidebar_frame.grid(row=0, column=0, sticky="nsew")

        self.logo_label = ctk.CTkLabel(self.sidebar_frame, text="AI TEACHER\nASSISTANT", 
                                     font=ctk.CTkFont(size=22, weight="bold"))
        self.logo_label.grid(row=0, column=0, padx=20, pady=(30, 20))

        self.btn_upload = ctk.CTkButton(self.sidebar_frame, text="1. 📂 Tải Ảnh", command=self.load_image)
        self.btn_upload.grid(row=1, column=0, padx=20, pady=10)

        self.label_instruct = ctk.CTkLabel(self.sidebar_frame, text="*Click vào ô vuông trên ảnh\nđể sửa Đúng/Sai", 
                                           text_color="gray", font=("Arial", 12, "italic"))
        self.label_instruct.grid(row=2, column=0, padx=20, pady=5)

        self.btn_save = ctk.CTkButton(self.sidebar_frame, text="2. 💾 Lưu Dữ Liệu Mới", 
                                      fg_color="#E67E22", hover_color="#D35400",
                                      command=self.save_correction_data)
        self.btn_save.grid(row=3, column=0, padx=20, pady=10)

        self.btn_train = ctk.CTkButton(self.sidebar_frame, text="3. 🚀 Train Lại Model", 
                                       fg_color="#C0392B", hover_color="#922B21",
                                       command=self.start_training_thread)
        self.btn_train.grid(row=4, column=0, padx=20, pady=10)

        self.lbl_status = ctk.CTkLabel(self.sidebar_frame, text="Sẵn sàng", font=("Arial", 12))
        self.lbl_status.grid(row=6, column=0, padx=20, pady=20)

    def create_main_view(self):
        self.main_frame = ctk.CTkFrame(self, fg_color="#1a1a1a")
        self.main_frame.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        
        self.image_label = ctk.CTkLabel(self.main_frame, text="Vui lòng chọn ảnh", font=("Arial", 18))
        self.image_label.place(relx=0.5, rely=0.5, anchor="center")
        self.image_label.bind("<Button-1>", self.on_image_click)

    def load_image(self):
        # Lưu ý: OpenCV imread đôi khi lỗi với đường dẫn tiếng Việt.
        # Nếu gặp lỗi không đọc được ảnh, cần dùng kỹ thuật numpy (imdecode).
        file_path = filedialog.askopenfilename(filetypes=[("Images", "*.jpg;*.jpeg;*.png")])
        if file_path:
            # Fix lỗi đọc ảnh tiếng Việt bằng numpy
            import numpy as np
            stream = open(file_path, "rb")
            bytes = bytearray(stream.read())
            numpyarray = np.asarray(bytes, dtype=np.uint8)
            self.current_raw_frame = cv2.imdecode(numpyarray, cv2.IMREAD_UNCHANGED)
            
            if self.current_raw_frame is not None:
                self.detect_objects()
            else:
                messagebox.showerror("Lỗi", "Không đọc được ảnh! Kiểm tra đường dẫn.")

    def detect_objects(self):
        if self.current_raw_frame is None: return
        results = self.model.predict(self.current_raw_frame, conf=0.5)
        self.current_boxes = []
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])
            self.current_boxes.append({'coords': [x1, y1, x2, y2], 'class': cls})
        self.update_display()

    def update_display(self):
        if self.current_raw_frame is None: return
        display_img = self.current_raw_frame.copy()
        
        for item in self.current_boxes:
            x1, y1, x2, y2 = item['coords']
            cls = item['class']
            color = (0, 255, 0) if cls == ID_TAP_TRUNG else (0, 0, 255)
            label = "Tap trung" if cls == ID_TAP_TRUNG else "Mat TT"
            cv2.rectangle(display_img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(display_img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        img_rgb = cv2.cvtColor(display_img, cv2.COLOR_BGR2RGB)
        im_pil = Image.fromarray(img_rgb)
        
        self.update_idletasks()
        w_frame = self.main_frame.winfo_width() - 20
        h_frame = self.main_frame.winfo_height() - 20
        if w_frame < 100: w_frame, h_frame = 800, 600

        img_w, img_h = im_pil.size
        scale = min(w_frame/img_w, h_frame/img_h)
        new_w = int(img_w * scale)
        new_h = int(img_h * scale)
        
        self.display_params = {'scale': scale}

        ctk_img = ctk.CTkImage(im_pil, size=(new_w, new_h))
        self.image_label.configure(image=ctk_img, text="")
        self.image_label.configure(width=new_w, height=new_h)

    def on_image_click(self, event):
        if not self.current_boxes or 'scale' not in self.display_params: return
        click_x, click_y = event.x, event.y
        scale = self.display_params['scale']
        orig_x = int(click_x / scale)
        orig_y = int(click_y / scale)

        found = False
        for item in self.current_boxes:
            x1, y1, x2, y2 = item['coords']
            if x1 <= orig_x <= x2 and y1 <= orig_y <= y2:
                item['class'] = 1 - item['class']
                found = True
                break 
        
        if found:
            self.update_display()

    def save_correction_data(self):
        """Lưu vào thư mục tuyệt đối đã định nghĩa"""
        if self.current_raw_frame is None: return

        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        img_name = f"train_{ts}.jpg"
        txt_name = f"train_{ts}.txt"
        
        # Đường dẫn lưu file
        save_img_path = os.path.join(DATASET_ABS_PATH, "images/train", img_name)
        save_txt_path = os.path.join(DATASET_ABS_PATH, "labels/train", txt_name)
        
        # Lưu ảnh (Dùng imencode để hỗ trợ tiếng Việt)
        try:
            is_success, im_buf_arr = cv2.imencode(".jpg", self.current_raw_frame)
            if is_success:
                im_buf_arr.tofile(save_img_path)
        except Exception as e:
            messagebox.showerror("Lỗi Lưu Ảnh", str(e))
            return

        # Lưu Label
        h_img, w_img = self.current_raw_frame.shape[:2]
        try:
            with open(save_txt_path, "w") as f:
                for item in self.current_boxes:
                    cls = item['class']
                    x1, y1, x2, y2 = item['coords']
                    
                    dw = 1.0 / w_img
                    dh = 1.0 / h_img
                    x_center = ((x1 + x2) / 2.0) * dw
                    y_center = ((y1 + y2) / 2.0) * dh
                    w = (x2 - x1) * dw
                    h = (y2 - y1) * dh
                    
                    f.write(f"{cls} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}\n")
            
            messagebox.showinfo("Thành công", f"Đã lưu tại:\n{DATASET_ABS_PATH}")
        except Exception as e:
            messagebox.showerror("Lỗi Lưu Label", str(e))

    def start_training_thread(self):
        # Kiểm tra folder train theo đường dẫn tuyệt đối
        train_img_dir = os.path.join(DATASET_ABS_PATH, "images/train")
        if not os.path.exists(train_img_dir) or not os.listdir(train_img_dir):
            messagebox.showwarning("Lỗi", f"Chưa có ảnh trong:\n{train_img_dir}")
            return

        if messagebox.askyesno("Xác nhận", "Bắt đầu training?"):
            self.lbl_status.configure(text="⏳ Đang training...", text_color="yellow")
            self.btn_train.configure(state="disabled")
            threading.Thread(target=self.run_training).start()

    def run_training(self):
        try:
            results = self.model.train(
                data="data.yaml",  # File này đã chứa path tuyệt đối
                epochs=50, 
                imgsz=640, 
                batch=6, # Giảm batch nếu máy yếu
                project="runs/detect",
                name="classroom_finetune",
                exist_ok=True
            )
            
            global MODEL_PATH
            MODEL_PATH = str(results.save_dir / 'weights/best.pt')
            self.model = YOLO(MODEL_PATH)
            
            self.after(0, lambda: messagebox.showinfo("Xong", "Training hoàn tất!"))
            self.after(0, lambda: self.lbl_status.configure(text="✅ Training thành công", text_color="#2CC985"))
            
        except Exception as e:
            print(e)
            self.after(0, lambda: messagebox.showerror("Lỗi", str(e)))
            self.after(0, lambda: self.lbl_status.configure(text="❌ Lỗi training", text_color="red"))
        finally:
            self.after(0, lambda: self.btn_train.configure(state="normal"))

if __name__ == "__main__":
    app = ClassroomApp()
    app.mainloop()