import customtkinter as ctk
from PIL import Image, ImageTk
import cv2
from ultralytics import YOLO
import os

# --- CẤU HÌNH ---
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class ClassroomCameraApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        # 1. Cấu hình cửa sổ
        self.title("Hệ Thống Giám Sát Lớp Học (Real-time Camera)")
        self.geometry("1280x720")

        # Load Model
        self.model_path = 'runs/detect/classroom_model/weights/best.pt'
        if not os.path.exists(self.model_path):
            print("⚠️ Chưa có model riêng, đang dùng yolov8n.pt demo")
            self.model = YOLO('yolov8n.pt') 
            # CHÚ Ý: Nếu dùng yolov8n gốc, class ID sẽ khác (0 là person). 
            # Code dưới đang giả định model của bạn train 2 class: 0 và 1.
        else:
            self.model = YOLO(self.model_path)

        # Biến trạng thái Camera
        self.cap = None
        self.is_running = False

        # 2. Tạo Giao Diện
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.create_sidebar()
        self.create_main_view()

    def create_sidebar(self):
        # Frame Sidebar
        self.sidebar = ctk.CTkFrame(self, width=280, corner_radius=0)
        self.sidebar.grid(row=0, column=0, sticky="nsew")

        # Logo / Tiêu đề
        self.logo = ctk.CTkLabel(self.sidebar, text="LIVE MONITOR", 
                                 font=ctk.CTkFont(size=24, weight="bold"))
        self.logo.grid(row=0, column=0, padx=20, pady=(30, 20))

        # Nút điều khiển Camera
        self.btn_start = ctk.CTkButton(self.sidebar, text="▶️ BẬT CAMERA", 
                                       fg_color="#2CC985", hover_color="#209160",
                                       command=self.start_camera)
        self.btn_start.grid(row=1, column=0, padx=20, pady=10)

        self.btn_stop = ctk.CTkButton(self.sidebar, text="⏹️ TẮT CAMERA", 
                                      fg_color="#FF4D4D", hover_color="#B33636",
                                      state="disabled",
                                      command=self.stop_camera)
        self.btn_stop.grid(row=2, column=0, padx=20, pady=10)

        # --- Dashboard Thống kê ---
        self.lbl_stats = ctk.CTkLabel(self.sidebar, text="THỐNG KÊ TRỰC TUYẾN", anchor="w")
        self.lbl_stats.grid(row=3, column=0, padx=20, pady=(40, 10), sticky="w")

        # Card thống kê (Dùng Frame con để nhóm lại cho đẹp)
        self.stats_frame = ctk.CTkFrame(self.sidebar, fg_color="#2B2B2B")
        self.stats_frame.grid(row=4, column=0, padx=20, pady=0, sticky="ew")

        self.lbl_total = ctk.CTkLabel(self.stats_frame, text="Sĩ số: 0", font=("Arial", 18, "bold"))
        self.lbl_total.pack(pady=10)

        self.lbl_focus = ctk.CTkLabel(self.stats_frame, text="Tập trung: 0", text_color="#2CC985")
        self.lbl_focus.pack(pady=5)

        self.lbl_distract = ctk.CTkLabel(self.stats_frame, text="Mất tập trung: 0", text_color="#FF4D4D")
        self.lbl_distract.pack(pady=5)

        # Progress Bar
        ctk.CTkLabel(self.sidebar, text="Mức độ tập trung lớp học:").grid(row=5, column=0, padx=20, pady=(20,5), sticky="w")
        self.prog_bar = ctk.CTkProgressBar(self.sidebar)
        self.prog_bar.grid(row=6, column=0, padx=20, pady=5)
        self.prog_bar.set(0)

        # Cảnh báo
        self.lbl_alert = ctk.CTkLabel(self.sidebar, text="", font=("Arial", 16, "bold"), text_color="yellow")
        self.lbl_alert.grid(row=7, column=0, padx=20, pady=20)

    def create_main_view(self):
        # Frame chứa video
        self.video_frame = ctk.CTkFrame(self, fg_color="black")
        self.video_frame.grid(row=0, column=1, sticky="nsew", padx=10, pady=10)
        
        # Label hiển thị hình ảnh từ Camera
        self.video_label = ctk.CTkLabel(self.video_frame, text="Camera đang tắt", font=("Arial", 20))
        self.video_label.pack(expand=True, fill="both")

    def start_camera(self):
        if not self.is_running:
            # 0 là webcam mặc định, 1 là webcam cắm ngoài
            # Nếu dùng IP Camera, điền đường dẫn RTSP vào đây (ví dụ: 'rtsp://admin:123@192.168.1.5...')
            self.cap = cv2.VideoCapture(0) 
            
            if not self.cap.isOpened():
                self.lbl_alert.configure(text="❌ Lỗi: Không tìm thấy Camera!")
                return

            self.is_running = True
            self.btn_start.configure(state="disabled")
            self.btn_stop.configure(state="normal")
            self.video_label.configure(text="") # Xóa chữ chờ
            
            # Bắt đầu vòng lặp cập nhật video
            self.update_video_loop()

    def stop_camera(self):
        self.is_running = False
        if self.cap:
            self.cap.release()
        
        self.btn_start.configure(state="normal")
        self.btn_stop.configure(state="disabled")
        self.video_label.configure(text="Camera đã tắt", image=None) # Xóa ảnh cũ
        
        # Reset chỉ số
        self.lbl_total.configure(text="Sĩ số: 0")
        self.prog_bar.set(0)

    def update_video_loop(self):
        # Nếu đã bấm Stop thì dừng hàm này
        if not self.is_running:
            return

        ret, frame = self.cap.read()
        if ret:
            # 1. Chạy AI YOLO trên frame hiện tại
            # conf=0.5: Chỉ lấy độ tin cậy > 50%
            results = self.model.predict(frame, conf=0.5, verbose=False) # verbose=False để đỡ lag Terminal

            # 2. Vẽ khung kết quả
            annotated_frame = results[0].plot()

            # 3. Tính toán thống kê
            self.process_stats(results)

            # 4. Hiển thị lên giao diện
            # Chuyển màu từ BGR (OpenCV) sang RGB (Giao diện)
            img_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
            img_pil = Image.fromarray(img_rgb)
            
            # Resize để vừa khung hình mà không bị méo (Optional)
            # img_pil = img_pil.resize((800, 600)) 

            ctk_img = ctk.CTkImage(light_image=img_pil, dark_image=img_pil, size=img_pil.size)
            self.video_label.configure(image=ctk_img)
            self.video_label.image = ctk_img # Giữ tham chiếu để không bị rác bộ nhớ

        # Gọi lại hàm này sau 10 mili giây (tương đương ~30-60 FPS)
        self.after(10, self.update_video_loop)

    def process_stats(self, results):
        # Lấy danh sách class ID
        classes = results[0].boxes.cls.cpu().numpy()
        
        # --- CẤU HÌNH ID (BẠN SỬA Ở ĐÂY CHO KHỚP MODEL CỦA BẠN) ---
        # Giả sử: 0 = Mất tập trung, 1 = Tập trung
        # Nếu model bạn ngược lại, hãy đổi chỗ số 0 và 1
        count_mat_tap_trung = (classes == 1).sum() 
        count_tap_trung = (classes == 0).sum()
        
        total = count_tap_trung + count_mat_tap_trung

        # Cập nhật giao diện text
        self.lbl_total.configure(text=f"Sĩ số: {total}")
        self.lbl_focus.configure(text=f"Tập trung: {count_tap_trung}")
        self.lbl_distract.configure(text=f"Mất tập trung: {count_mat_tap_trung}")

        # Tính % và cập nhật thanh Progress Bar
        if total > 0:
            ratio = count_tap_trung / total
            self.prog_bar.set(ratio)

            if ratio < 0.5:
                self.prog_bar.configure(progress_color="#FF4D4D") # Đỏ
                self.lbl_alert.configure(text="⚠️ CẢNH BÁO!\nLớp mất trật tự")
            else:
                self.prog_bar.configure(progress_color="#2CC985") # Xanh
                self.lbl_alert.configure(text="✅ Lớp học tốt")
        else:
            self.prog_bar.set(0)
            self.lbl_alert.configure(text="")

if __name__ == "__main__":
    app = ClassroomCameraApp()
    app.mainloop()