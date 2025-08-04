import cv2
import mediapipe as mp
import numpy as np
import pickle
import time
import pandas as pd
from collections import Counter
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
import chatgmn  # Import module chatgmn
from Speech import SpeechText # Import SpeechText từ file thứ ba
import threading
from Micro import Micro
import tkinter.messagebox as messagebox
from BieuDo import get_top_emotions,get_emotions, extract_top_segments, prepare_timeline_data, plot_timeline_in_main_thread
import os

class EmotionDetectionApp:
    #------------------------------------Khởi tạo giao diện quản lý-----------------------------------------
    def __init__(self, root):
        self.root = root
        self.root.title("Hệ Thống Nhận Diện Biểu Cảm Khuôn mặt")
        self.root.geometry("1500x700")
        self.root.minsize(1500, 800)  # Đảm bảo kích thước tối thiểu
        self.root.configure(bg="#f0f0f0")

        # Biến theo dõi trạng thái toàn màn hình
        self.fullscreen = False
        self.root.bind("<F11>", self.toggle_fullscreen)
        self.root.bind("<Escape>",
                       lambda e: self.root.attributes("-fullscreen", False) or setattr(self, 'fullscreen', False))

        # Khởi tạo MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        # Load mô hình đã huấn luyện
        try:
            with open('Model/model.pkl', 'rb') as f:
                data = pickle.load(f)
                self.model = data['model']
                self.label_encoder = data['label_encoder']
                self.scaler = data.get('scaler')  # Nếu có StandardScaler thì lấy ra
            self.model_loaded = True
        except:
            self.model_loaded = False
            print("Không thể tải mô hình. Ứng dụng sẽ chỉ hiển thị landmarks.")

        # Biến điều khiển
        self.running = False
        self.show_landmarks = False
        self.recording = False
        self.cap = None
        self.emotion_counts = Counter()
        self.frame_count = 0
        self.processed_frames = 0
        self.recording_duration = 10 # Default: 30 seconds
        # Khởi tạo đối tượng Micro
        self.micro = Micro()
        self.recording_audio = False # Để theo dõi trạng thái nút
        self.is_muted = True # đang tắt
        # Tạo UI
        self.create_widgets()
        #tạo biến tạm time
        self.emotion_timestamps = []  # Lưu [emotion, timestamp] cho mỗi khung hình có cảm xúc
        self.emotion_changes = []  # Lưu [previous_emotion, new_emotion, timestamp] cho mỗi lần thay đổi cảm xúc
        self.last_emotion = None  # Theo dõi cảm xúc trước đó để phát hiện thay đổi
        self.is_chatting = False
        self.chat_lock = threading.Lock()  # Khóa để đồng bộ hóa hiển thị tin nhắn
        self.current_typing_task = None  # Theo dõi tác vụ gõ hiện tại
        self.is_typing = False  # Trạng thái đang gõ
    def create_widgets(self):
        # Main frame
        main_frame = ttk.Frame(self.root)
        main_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # Frame bên trái (video)
        left_frame = ttk.Frame(main_frame, borderwidth=2, relief=tk.GROOVE)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5, pady=5)

        self.video_canvas = tk.Canvas(left_frame, bg="Gray", width=820, height=520)
        self.video_canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Frame nút điều khiển
        control_frame = ttk.Frame(left_frame)
        control_frame.pack(fill=tk.X, padx=5, pady=5)

        # Style cho các nút
        button_style = ttk.Style()
        button_font = ('Arial', 14)
        button_style.configure('Blue.TButton', background='#3498db', foreground='black', font=button_font)
        button_style.configure('Red.TButton', background='#e74c3c', foreground='black', font=button_font)

        # Nút điều khiển
        self.camera_button = ttk.Button(
            control_frame,
            text="Bật Camera",
            command=self.toggle_camera,
            style='Blue.TButton',
            width=20
        )
        self.camera_button.pack(side=tk.LEFT, padx=5, pady=5, expand=True, fill=tk.X)

        self.landmark_button = ttk.Button(
            control_frame,
            text="Hiển thị Landmarks",
            command=self.toggle_landmarks,
            style='Blue.TButton',
            width=20
        )
        self.landmark_button.pack(side=tk.LEFT, padx=5, pady=5, expand=True, fill=tk.X)

        self.record_button = ttk.Button(
            control_frame,
            text="Kiểm tra cảm súc",
            command=self.toggle_recording,
            style='Blue.TButton',
            width=20
        )
        self.record_button.pack(side=tk.LEFT, padx=5, pady=5, expand=True, fill=tk.X)

        # Nút tắt âm
        self.mute_button = ttk.Button(
            control_frame,
            text="Bật âm",  # Mặc định là tắt, nên hiển thị "Bật âm"
            command=self.toggle_mute,
            style='Red.TButton',  # Mặc định là đỏ (tắt)
            width=20
        )
        self.mute_button.pack(side=tk.LEFT, padx=5, pady=5, expand=True, fill=tk.X)

        # Frame bên phải (thông tin)
        right_frame = ttk.Frame(main_frame, borderwidth=2, relief=tk.GROOVE, width=600)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, padx=5, pady=5)
        right_frame.pack_propagate(False)

        # Frame cho biểu đồ xác suất cảm xúc
        chart_frame = ttk.LabelFrame(right_frame, text="Biểu đồ cảm xúc")
        chart_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        self.chart_frame = chart_frame

        self.fig, self.ax = plt.subplots(figsize=(2, 1), tight_layout=True)
        self.chart_canvas = FigureCanvasTkAgg(self.fig, master=chart_frame)
        self.chart_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.reset_emotion_chart()

        # Frame cho thông tin nhận dạng
        info_frame = ttk.LabelFrame(right_frame, text="Thông Tin Nhận Dạng")
        info_frame.pack(fill=tk.BOTH, padx=5, pady=5)

        self.status_label = ttk.Label(info_frame, text="Đang chờ...", font=("Arial", 14, "bold"), foreground="#3498db")
        self.status_label.pack(padx=5, pady=5)

        self.confidence_label = ttk.Label(info_frame, text="Độ tin cậy: --")
        self.confidence_label.pack(padx=5, pady=5)

        self.recording_status_label = ttk.Label(info_frame, text="Trạng thái ghi: Không ghi", font=("Arial", 12),
                                               foreground="gray")
        self.recording_status_label.pack(padx=5, pady=5)

        # Frame cho cài đặt
        settings_frame = ttk.LabelFrame(right_frame, text="Cài đặt")
        settings_frame.pack(fill=tk.X, padx=5, pady=5)

        # Slider điều chỉnh thời gian ghi
        duration_frame = ttk.Frame(settings_frame)
        duration_frame.pack(fill=tk.X, padx=5, pady=5)

        ttk.Label(duration_frame, text="Thời gian ghi (giây):").pack(side=tk.LEFT, padx=5)

        self.duration_var = tk.IntVar(value=30)
        duration_scale = ttk.Scale(
            duration_frame,
            from_=5,
            to=60,
            orient=tk.HORIZONTAL,
            variable=self.duration_var,
            command=self.update_duration
        )
        duration_scale.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=5)

        self.duration_label = ttk.Label(duration_frame, text="30")
        self.duration_label.pack(side=tk.LEFT, padx=5)

        # Frame cho cuộc trò chuyện
        chat_frame = ttk.LabelFrame(right_frame, text="Trò chuyện")
        chat_frame.pack(fill=tk.BOTH, padx=5, pady=5, expand=True)

        # Tạo một khung con để chứa chat_display và thanh cuộn
        chat_inner_frame = ttk.Frame(chat_frame)
        chat_inner_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        # Tạo widget Text để hiển thị lịch sử trò chuyện
        self.chat_display = tk.Text(chat_inner_frame, font=("Arial", 13), wrap=tk.WORD, state="disabled")
        self.chat_display.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Tạo thanh cuộn dọc và đặt bên phải của chat_inner_frame
        chat_scrollbar = ttk.Scrollbar(chat_inner_frame, orient=tk.VERTICAL, command=self.chat_display.yview)
        chat_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.chat_display.config(yscrollcommand=chat_scrollbar.set)

        # Tạo thanh cuộn ngang
        chat_xscrollbar = ttk.Scrollbar(self.chat_display, orient=tk.HORIZONTAL, command=self.chat_display.xview)
        chat_xscrollbar.pack(side=tk.BOTTOM, fill=tk.X)
        self.chat_display.config(xscrollcommand=chat_xscrollbar.set)

        # Định nghĩa các thẻ màu
        self.chat_display.tag_config('bot', foreground='#0066CC', font=("Arial", 13, "bold"))
        self.chat_display.tag_config('you', foreground='#006600', font=("Arial", 13, "bold"))
        self.chat_display.tag_config('bot_message', foreground='#808080', font=("Arial", 13))
        self.chat_display.tag_config('you_message', foreground='#000000', font=("Arial", 13))

        # Frame nhập tin nhắn
        input_frame = ttk.Frame(chat_frame)
        input_frame.pack(fill=tk.X, padx=5, pady=5)

        # Frame cố định để chứa biểu tượng micro
        icon_frame = ttk.Frame(input_frame, width=45, height=45)  # Kích thước cố định đủ lớn (60x60)
        icon_frame.pack(side=tk.LEFT, padx=5)
        icon_frame.pack_propagate(False)  # Ngăn frame tự điều chỉnh kích thước theo nội dung
        # Nhãn để hiển thị biểu tượng micro (đặt trong icon_frame)
        self.micro_icon_label = ttk.Label(icon_frame)
        self.micro_icon_label.place(relx=0.5, rely=0.5, anchor=tk.CENTER)
        # Tải hình ảnh biểu tượng micro
        try:
            from PIL import Image, ImageTk
            micro_icon_base = Image.open("video/Micro_icon.png")

            # Tạo các phiên bản kích thước khác nhau
            self.micro_icon_small = ImageTk.PhotoImage(micro_icon_base.resize((30, 30), Image.Resampling.LANCZOS))
            self.micro_icon_medium = ImageTk.PhotoImage(micro_icon_base.resize((35, 35), Image.Resampling.LANCZOS))
            self.micro_icon_large = ImageTk.PhotoImage(micro_icon_base.resize((45, 45), Image.Resampling.LANCZOS))

            self.current_icon = self.micro_icon_medium
            self.micro_icon_label.config(image=self.current_icon)
            self.micro_icon_label.image = self.current_icon
            self.micro_icon_label.config(image="")  # Ẩn ban đầu
        except (tk.TclError, FileNotFoundError) as e:
            print(f"Không thể tải biểu tượng micro: {e}")
            self.micro_icon_label.config(text="[Micro Icon]")
        # Tạo entry để nhập tin nhắn
        self.message_entry = ttk.Entry(input_frame, font=("Arial", 13))
        self.message_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5))
        self.message_entry.bind("<Return>", self.send_message)

        # Thêm nút thu âm
        self.audio_button = ttk.Button(
            input_frame,
            text="trò chuyện",
            command=self.toggle_audio_recording,
            style='Blue.TButton',
            width=10
        )
        self.audio_button.pack(side=tk.RIGHT, padx=5)
        # Nút gửi tin nhắn
        send_button = ttk.Button(
            input_frame,
            text="Gửi",
            command=self.send_message,
            style='Blue.TButton',
            width=10
        )
        send_button.pack(side=tk.RIGHT)

        # Trạng thái model
        model_status_frame = ttk.Frame(right_frame)
        model_status_frame.pack(fill=tk.X, padx=5, pady=5)
    def toggle_fullscreen(self, event=None):
        # Chuyển đổi giữa chế độ cửa sổ và toàn màn hình
        self.fullscreen = not self.fullscreen
        self.root.attributes("-fullscreen", self.fullscreen)
        return "break"
    def update_canvas(self, photo):
        # Lấy kích thước canvas
        canvas_width = self.video_canvas.winfo_width()
        canvas_height = self.video_canvas.winfo_height()

        # Kiểm tra nếu canvas chưa được hiển thị đầy đủ
        if canvas_width <= 1 or canvas_height <= 1:
            # Sử dụng kích thước mặc định nếu canvas chưa sẵn sàng
            canvas_width = 720
            canvas_height = 480

        # Lưu kích thước ảnh gốc
        self.original_photo = photo
        self.photo_width = photo.width()
        self.photo_height = photo.height()

        # Tính toán tỷ lệ để vừa khít với canvas
        width_ratio = canvas_width / self.photo_width
        height_ratio = canvas_height / self.photo_height
        self.scale_factor = min(width_ratio, height_ratio)  # Sử dụng min để đảm bảo toàn bộ ảnh vừa khít

        # Tính toán kích thước mới
        new_width = int(self.photo_width * self.scale_factor)
        new_height = int(self.photo_height * self.scale_factor)

        # Tính toán vị trí để căn giữa ảnh
        self.x_offset = (canvas_width - new_width) // 2
        self.y_offset = (canvas_height - new_height) // 2

        # Xóa nội dung hiện có
        self.video_canvas.delete("all")

        # Vẽ nền đen
        self.video_canvas.create_rectangle(0, 0, canvas_width, canvas_height, fill="black")

        # Vẽ ảnh đã được điều chỉnh tỷ lệ
        self.video_canvas.create_image(
            self.x_offset + new_width // 2,
            self.y_offset + new_height // 2,
            image=photo,
            anchor=tk.CENTER
        )
        self.video_canvas.image = photo  # Keep a reference to prevent garbage collection
    def reset_emotion_chart(self):
        """Hàm đặt lại biểu đồ cảm xúc về trạng thái ban đầu."""
        for widget in self.chart_frame.winfo_children():
            widget.destroy()
        self.fig, self.ax = plt.subplots(figsize=(2, 1), tight_layout=True)
        self.ax.text(0.5, 0.5, "Chưa có dữ liệu cảm xúc",
                     horizontalalignment='center', verticalalignment='center',
                     fontsize=12, style='italic')
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.chart_canvas = FigureCanvasTkAgg(self.fig, master=self.chart_frame)
        self.chart_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.chart_canvas.draw()
    def update_chart(self, emotion_percentages):
        if not emotion_percentages:
            return
        try:
            self.ax.clear()
            all_emotions = ["Happy", "Disgust", "Fear", "Angry", "Neutral", "Sad", "Surprise"]
            display_emotions = {emotion: emotion_percentages.get(emotion, 0) for emotion in all_emotions}
            labels = list(display_emotions.keys())
            values = list(display_emotions.values())
            colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6', '#1abc9c', '#e67e22']
            bars = self.ax.bar(labels, values, color=colors)
            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    self.ax.text(bar.get_x() + bar.get_width() / 2., height + 1,
                                 f'{height:.1f}%', ha='center', va='bottom', fontsize=8)
            self.ax.set_ylim(0, 105)
            self.ax.set_ylabel('% Xác suất')
            self.ax.set_title('Phân tích cảm xúc')
            self.ax.tick_params(axis='x', labelsize=8, rotation=30)
            self.chart_canvas.draw()
        except Exception as e:
            print(f"Lỗi trong update_chart: {e}")
    def show_timeline_window(self, timeline_data):
        """Hiển thị biểu đồ timeline trong một cửa sổ Tkinter mới"""
        # Tạo figure trong luồng chính
        fig = plot_timeline_in_main_thread(timeline_data)

        timeline_window = tk.Toplevel(self.root)
        timeline_window.title("Biểu đồ Timeline Cảm xúc")
        timeline_window.geometry("600x400")

        # Tạo canvas để hiển thị biểu đồ
        canvas = FigureCanvasTkAgg(fig, master=timeline_window)
        canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        canvas.draw()

        # Thêm nút đóng cửa sổ
        close_button = ttk.Button(timeline_window, text="Đóng", command=timeline_window.destroy)
        close_button.pack(pady=5)

#------------------------------------------------Quản lý Video-------------------------------------------------------
    def toggle_camera(self):
        if not self.running:
            self.start_camera()
            self.camera_button.config(text="Tắt Camera", style='Red.TButton')
        else:
            self.stop_camera()
            self.camera_button.config(text="Bật Camera", style='Blue.TButton')
    def start_camera(self):
        self.cap = cv2.VideoCapture(0)
        if self.cap.isOpened():
            self.running = True
            self.video_thread = threading.Thread(target=self.process_video)
            self.video_thread.daemon = True
            self.video_thread.start()
        else:
            self.status_label.config(text="Không thể mở camera!", foreground="red")
    def stop_camera(self):
        self.running = False
        if self.cap is not None:
            self.cap.release()

        # Xóa hình ảnh trên canvas
        self.video_canvas.delete("all")

        # Đặt lại nhãn trạng thái
        self.status_label.config(text="Đang chờ...", foreground="#3498db")
        self.confidence_label.config(text="Độ tin cậy: --")

        # Đặt lại biểu đồ cảm xúc
        self.reset_emotion_chart()
    def toggle_landmarks(self):
        self.show_landmarks = not self.show_landmarks
        if self.show_landmarks:
            self.landmark_button.config(text="Ẩn Landmarks", style='Red.TButton')
        else:
            self.landmark_button.config(text="Hiển thị Landmarks", style='Blue.TButton')
    def process_video(self):
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (960, 700))
            real_frame = frame.copy()

            if self.recording:
                self.frame_count += 1

            image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = self.face_mesh.process(image_rgb)

            emotion_percentages = {}
            max_emotion = None
            if results.multi_face_landmarks:
                if self.recording:
                    self.processed_frames += 1

                for face_landmarks in results.multi_face_landmarks:
                    h, w, _ = frame.shape

                    # Hiển thị landmarks nếu được bật
                    if self.show_landmarks:
                        for landmark in face_landmarks.landmark:
                            x, y = int(landmark.x * w), int(landmark.y * h)
                            cv2.circle(frame, (x, y), 1, (0, 255, 0), -1)

                        face_oval = self.mp_face_mesh.FACEMESH_FACE_OVAL
                        for idx1, idx2 in face_oval:
                            pt1 = face_landmarks.landmark[idx1]
                            pt2 = face_landmarks.landmark[idx2]
                            x1, y1 = int(pt1.x * w), int(pt1.y * h)
                            x2, y2 = int(pt2.x * w), int(pt2.y * h)
                            cv2.line(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                    # Xử lý dữ liệu khuôn mặt
                    if self.model_loaded:
                        face_data = []
                        for landmark in face_landmarks.landmark:
                            x, y = int(landmark.x * w), int(landmark.y * h)
                            face_data.append(x)
                            face_data.append(y)

                        if len(face_data) == 936:
                            try:
                                face_data_array = np.array([face_data])

                                # Xử lý dữ liệu tùy thuộc vào loại mô hình
                                if hasattr(self.model, "feature_names_in_"):
                                    face_data_df = pd.DataFrame(face_data_array, columns=self.model.feature_names_in_)
                                    processed_data = face_data_df
                                elif self.scaler:
                                    processed_data = self.scaler.transform(face_data_array)
                                else:
                                    processed_data = face_data_array

                                # Dự đoán cảm xúc
                                probabilities = self.model.predict_proba(processed_data)[0]
                                if not hasattr(self.label_encoder, 'classes_') or len(self.label_encoder.classes_) == 0:
                                    print("Lỗi: self.label_encoder.classes_ rỗng hoặc không tồn tại.")
                                    continue
                                emotion_percentages = {label: round(prob * 100, 2) for label, prob in
                                                      zip(self.label_encoder.classes_, probabilities)}

                                # Lấy cảm xúc có xác suất cao nhất
                                max_emotion = max(emotion_percentages, key=emotion_percentages.get)
                                if self.recording:
                                    self.emotion_counts[max_emotion] += 1
                                    current_time = time.time()
                                    self.emotion_timestamps.append([max_emotion, current_time])

                                    # Phát hiện thay đổi cảm xúc
                                    if self.last_emotion is not None and max_emotion != self.last_emotion:
                                        # Lưu thời điểm thay đổi cảm xúc
                                        elapsed_time = current_time - self.start_time
                                        self.emotion_changes.append([self.last_emotion, max_emotion, elapsed_time])
                                    self.last_emotion = max_emotion

                                # Cập nhật thông tin trên giao diện
                                self.root.after(0, lambda: self.update_chart(emotion_percentages))
                                confidence = emotion_percentages[max_emotion]
                                self.root.after(0, lambda e=max_emotion, c=confidence: self.confidence_label.config(
                                    text=f"Độ tin cậy: {c:.2f}%"
                                ))
                                self.root.after(0, lambda e=max_emotion: self.status_label.config(text=f"Biểu cảm: {e}",
                                                                                                 foreground="#3498db"))

                            except Exception as e:
                                print("Lỗi dự đoán:", e)
                                continue
                        else:
                            print(f"Dữ liệu khuôn mặt không đủ 936 phần tử: {len(face_data)} phần tử")
            else:
                if self.recording:
                    print("Không phát hiện được khuôn mặt trong khung hình.")

            # Hiển thị khung hình
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb)
            imgtk = ImageTk.PhotoImage(image=img)

            # Cập nhật canvas với ảnh mới
            self.root.after(0, lambda photo=imgtk: self.update_canvas(photo))

            # Trì hoãn để giảm tải CPU
            time.sleep(0)

#-------------------------------------------------Quản lý ghi hình-----------------------------------------------
    def toggle_recording(self):
        if not self.running:
            self.status_label.config(text="Vui lòng bật camera trước!", foreground="red")
            return  # Không cho phép ghi hình nếu camera chưa bật

        if not self.recording:
            self.start_recording()
            self.record_button.config(text="Dừng kiểm tra", style='Red.TButton')
        else:
            self.stop_recording()
            self.root.after(0, self.stop_recording_with_button_update)
    def start_recording(self):
        if not self.running:
            self.start_camera()
        self.recording = True
        self.emotion_counts = Counter()
        self.frame_count = 0
        self.processed_frames = 0
        self.recording_duration = self.duration_var.get()
        self.start_time = time.time()
        self.emotion_counts = Counter()  # Xóa sạch emotion_counts
        self.emotion_timestamps = []  # Xóa sạch emotion_timestamps
        self.emotion_changes = []  # Xóa sạch emotion_changes
        self.last_emotion = None  # Đặt lại last_emotion
        self.recording_status_label.config(text="Đang ghi hình...", foreground="#e74c3c")

        # Bắt đầu một luồng theo dõi thời gian ghi
        self.recording_thread = threading.Thread(target=self.monitor_recording)
        self.recording_thread.daemon = True
        self.recording_thread.start()

    def stop_recording(self):
        if self.recording:
            self.recording = False
            self.recording_status_label.config(text="Đã ghi", foreground="green")
            # Chuyển các tác vụ nặng sang luồng riêng
            threading.Thread(target=self.handle_recording_stop, daemon=True).start()
    def monitor_recording(self):
        while self.recording and self.running:
            elapsed = time.time() - self.start_time
            remaining = self.recording_duration - elapsed
            if remaining <= 0:
                self.root.after(0, self.stop_recording_with_button_update)
                break
            self.root.after(0, lambda r=remaining: self.recording_status_label.config(
                text=f"Đang ghi hình... ({r:.1f}s còn lại)", foreground="#e74c3c"))
            time.sleep(0.1)
    def stop_recording_with_button_update(self):
        """Gọi stop_recording và đảm bảo cập nhật nút"""
        self.stop_recording()
        # Đảm bảo nút được cập nhật ngay cả khi có lỗi trong stop_recording
        self.record_button.config(text="Kiểm tra cảm súc", style='Blue.TButton')
    def handle_recording_stop(self):
        """Xử lý các tác vụ sau khi dừng ghi hình trong luồng riêng"""
        # Lưu kết quả ghi hình
        self.save_recording_results()

        # Tạo và hiển thị biểu đồ timeline trong cửa sổ mới
        try:
            top_emotions = get_top_emotions("emotion_report.txt")
            top_segments = extract_top_segments("emotion_report.txt", top_emotions)
            timeline_data = prepare_timeline_data(top_segments)
            self.root.after(0, lambda: self.show_timeline_window(timeline_data))
        except Exception as e:
            print(f"Lỗi khi tạo biểu đồ: {e}")
            self.root.after(0, lambda: self.display_chat_message("Bot", "Không thể tạo biểu đồ cảm xúc."))

        # Đọc file emotion_report.txt và xử lý dữ liệu
        try:
            advice = chatgmn.TuVan()  # Không cần user_input
            self.root.after(0, lambda: self.display_chat_message("Bot", advice))
            self.speak_advice(advice)
        except Exception as e:
            print(f"Lỗi khi tư vấn: {e}")
            self.root.after(0, lambda: self.display_chat_message("Bot", "Không thể đưa ra lời tư vấn ngay bây giờ."))
    def save_recording_results(self):
        # Lưu kết quả ghi hình
        self.filename = "emotion_report.txt"

        if len(self.emotion_counts) > 0:
            # Lấy 3 cảm xúc xuất hiện nhiều nhất
            top_emotions = self.emotion_counts.most_common(3)
            top_emotion_names = [emotion for emotion, _ in top_emotions]  # Chỉ lấy tên của top 3 cảm xúc

            # Tính thời gian ghi hình thực tế (giây)
            recording_time = time.time() - self.start_time if hasattr(self, 'start_time') else self.recording_duration

            # Tính thời gian thực tế của mỗi cảm xúc
            emotion_durations = {emotion: 0.0 for emotion in self.emotion_counts}
            current_emotion = None
            start_time = None

            for emotion, timestamp in self.emotion_timestamps:
                if current_emotion is None:
                    current_emotion = emotion
                    start_time = timestamp
                elif emotion != current_emotion:
                    duration = timestamp - start_time
                    if current_emotion not in emotion_durations:
                        emotion_durations[current_emotion] = 0.0
                    emotion_durations[current_emotion] += duration
                    current_emotion = emotion
                    start_time = timestamp

            # Tính thời gian cho cảm xúc cuối cùng
            if current_emotion is not None:
                duration = time.time() - start_time
                if current_emotion not in emotion_durations:
                    emotion_durations[current_emotion] = 0.0
                emotion_durations[current_emotion] += duration

            # Tạo nội dung báo cáo
            with open(self.filename, "w", encoding="utf-8") as file:
                file.write("Báo cáo cảm xúc:\n")

                # Top 3 cảm xúc
                file.write("Top 3 cảm xúc xuất hiện nhiều nhất:\n")
                for i, (emotion, count) in enumerate(top_emotions, 1):
                    file.write(f"{i}. {emotion}: {count} khung hình ({emotion_durations[emotion]:.2f} giây)\n")

                # Lịch sử thay đổi của top 3 cảm xúc
                file.write("\nLịch sử thay đổi của top 3 cảm xúc:\n")
                if self.emotion_timestamps and self.emotion_changes:
                    last_change_time = 0.0
                    first_emotion = self.emotion_timestamps[0][0] if self.emotion_timestamps else None
                    top_emotion_changes = [
                        change for change in self.emotion_changes
                        if change[0] in top_emotion_names or change[1] in top_emotion_names
                    ]

                    if top_emotion_changes:
                        # Ghi lại cảm xúc đầu tiên nếu nó thuộc top 3
                        if first_emotion in top_emotion_names:
                            file.write(f"- 0.00 giây: bắt đầu với '{first_emotion}'\n")
                        else:
                            # Tìm lần đầu tiên một cảm xúc trong top 3 xuất hiện
                            for previous_emotion, new_emotion, change_time in top_emotion_changes:
                                if new_emotion in top_emotion_names:
                                    file.write(f"- 0.00 giây: bắt đầu với '{previous_emotion}'\n")
                                    last_change_time = 0.0
                                    break

                        # Ghi lại các lần thay đổi liên quan đến top 3 cảm xúc
                        for previous_emotion, new_emotion, change_time in top_emotion_changes:
                            duration = change_time - last_change_time
                            file.write(
                                f"- {change_time:.2f} giây: từ '{previous_emotion}' (duy trì {duration:.2f} giây) sang '{new_emotion}'\n")
                            last_change_time = change_time

                        # Tính thời gian duy trì của cảm xúc cuối cùng trong top 3
                        final_emotion = top_emotion_changes[-1][1] if top_emotion_changes else first_emotion
                        if final_emotion in top_emotion_names:
                            final_duration = recording_time - last_change_time
                            file.write(
                                f"- {recording_time:.2f} giây: kết thúc với '{final_emotion}' (duy trì {final_duration:.2f} giây)\n")
                        else:
                            # Nếu cảm xúc cuối cùng không thuộc top 3, tìm cảm xúc top 3 cuối cùng
                            for previous_emotion, new_emotion, change_time in reversed(top_emotion_changes):
                                if previous_emotion in top_emotion_names:
                                    final_duration = recording_time - change_time
                                    file.write(
                                        f"- {recording_time:.2f} giây: kết thúc với '{previous_emotion}' (duy trì {final_duration:.2f} giây)\n")
                                    break
                else:
                    file.write("Không có thay đổi nào liên quan đến top 3 cảm xúc.\n")

                # Tất cả cảm xúc
                file.write("\nTất cả cảm xúc được phát hiện:\n")
                for emotion, count in self.emotion_counts.items():
                    file.write(f"{emotion}: {count} khung hình ({emotion_durations[emotion]:.2f} giây)\n")

                # Lịch sử thay đổi cảm xúc tổng quát
                file.write("\nLịch sử thay đổi cảm xúc tổng quát:\n")
                if self.emotion_timestamps and self.emotion_changes:
                    last_change_time = 0.0
                    first_emotion = self.emotion_timestamps[0][0]
                    file.write(f"- 0.00 giây: bắt đầu với '{first_emotion}'\n")

                    for i, (previous_emotion, new_emotion, change_time) in enumerate(self.emotion_changes):
                        duration = change_time - last_change_time
                        file.write(
                            f"- {change_time:.2f} giây: từ '{previous_emotion}' (duy trì {duration:.2f} giây) sang '{new_emotion}'\n")
                        last_change_time = change_time

                    final_emotion = self.emotion_changes[-1][1] if self.emotion_changes else first_emotion
                    final_duration = recording_time - last_change_time
                    file.write(
                        f"- {recording_time:.2f} giây: kết thúc với '{final_emotion}' (duy trì {final_duration:.2f} giây)\n")
                else:
                    file.write("Không có thay đổi cảm xúc.\n")

                # Thông tin tổng quan
                file.write(f"\nTổng số khung hình đọc được: {self.frame_count}\n")
                file.write(f"Số khung hình có khuôn mặt nhận diện được: {self.processed_frames}\n")
                file.write(f"Tổng thời gian ghi hình: {recording_time:.2f} giây\n")

            print(f"Tổng số khung hình đọc được: {self.frame_count}")
            print(f"Số khung hình có khuôn mặt nhận diện được: {self.processed_frames}")
            print(f"Tổng thời gian ghi hình: {recording_time:.2f} giây")
            print(f"Đã lưu dữ liệu vào {self.filename}")

            # Trả về cảm xúc xuất hiện nhiều nhất và số khung hình của nó
            most_common_emotion, count = top_emotions[0] if top_emotions else (None, 0)
            return most_common_emotion, count
        else:
            # Trường hợp không có cảm xúc nào được phát hiện
            recording_time = time.time() - self.start_time if hasattr(self, 'start_time') else self.recording_duration
            with open(self.filename, "w", encoding="utf-8") as file:
                file.write("Báo cáo cảm xúc:\n")
                file.write("Không phát hiện được cảm xúc nào.\n")
                file.write("\nLịch sử thay đổi của top 3 cảm xúc:\n")
                file.write("Không có thay đổi nào liên quan đến top 3 cảm xúc.\n")
                file.write("\nLịch sử thay đổi cảm xúc tổng quát:\n")
                file.write("Không có thay đổi cảm xúc.\n")
                file.write(f"\nTổng số khung hình đọc được: {self.frame_count}\n")
                file.write(f"Số khung hình có khuôn mặt nhận diện được: {self.processed_frames}\n")
                file.write(f"Tổng thời gian ghi hình: {recording_time:.2f} giây\n")

            print("Không phát hiện được cảm xúc nào.")
            print(f"Đã lưu dữ liệu vào {self.filename}")
            return None, 0
    def update_duration(self, value):
        self.recording_duration = int(float(value))
        self.duration_label.config(text=str(self.recording_duration))

#------------------------------------------Quản lý Âm Thanh và trò chuyện-----------------------------------------------
    def toggle_mute(self):
        self.is_muted = not self.is_muted
        if self.is_muted:
            self.mute_button.config(text="Bật âm", style='Red.TButton')
        else:
            self.mute_button.config(text="Tắt âm", style='Blue.TButton')
    def speak_advice(self, advice):
        """Phát âm thanh lời khuyên nếu không bị tắt"""
        if not self.is_muted:
            SpeechText(advice)

    def toggle_audio_recording(self):
        """Bật/tắt chế độ trò chuyện trực tiếp"""
        if not self.is_chatting:
            self.start_audio_recording()
            self.audio_button.config(text="Dừng trò chuyện", style='Red.TButton')
            self.micro_icon_label.config(image=self.micro_icon_medium)  # Hiển thị biểu tượng mặc định khi bật
        else:
            self.stop_audio_recording()
            self.audio_button.config(text="Trò chuyện", style='Blue.TButton')
            self.micro_icon_label.config(image="")  # Ẩn biểu tượng khi tắt

    def start_audio_recording(self):
        """Bắt đầu thu âm liên tục cho trò chuyện trực tiếp"""
        self.is_chatting = True
        self.micro.start_recording(self.audio_callback)
        self.update_icon_size()  # Bắt đầu cập nhật kích thước dựa trên mức âm thanh

    def stop_audio_recording(self):
        """Dừng thu âm liên tục"""
        self.is_chatting = False
        self.micro.stop_recording()
        self.micro_icon_label.config(image="")  # Ẩn biểu tượng

    def update_icon_size(self):
        """Cập nhật kích thước biểu tượng dựa trên mức âm thanh"""
        if not self.is_chatting:
            self.micro_icon_label.config(image="")  # Ẩn biểu tượng nếu không thu âm
            return

        # Lấy mức âm thanh từ Micro
        amplitude = self.micro.get_amplitude()

        # Chuẩn hóa mức âm thanh để chọn kích thước biểu tượng
        # Giả sử mức âm thanh từ 0 đến 30000 (có thể điều chỉnh dựa trên thử nghiệm)
        if amplitude < 500:  # Âm thanh nhỏ
            self.current_icon = self.micro_icon_small
        elif amplitude < 1500:  # Âm thanh trung bình
            self.current_icon = self.micro_icon_medium
        else:  # Âm thanh lớn
            self.current_icon = self.micro_icon_large

        self.micro_icon_label.config(image=self.current_icon)
        self.micro_icon_label.image = self.current_icon  # Cập nhật tham chiếu

        # Lặp lại sau 50ms để phản ánh mức âm thanh theo thời gian thực
        self.root.after(50, self.update_icon_size)

    def audio_callback(self, text, error):
        if hasattr(self, 'is_processing') and self.is_processing:
            return  # Bỏ qua nếu đang xử lý tin nhắn khác
        if text:
            self.root.after(0, lambda: self.display_chat_message("Bạn", text))
            threading.Thread(target=self.process_chat_response, args=(text,), daemon=True).start()
        elif error:
            self.root.after(0, lambda: self.display_chat_message("Bot", error))
    def process_chat_response(self, text):
        """Xử lý phản hồi từ mô hình AI"""
        try:
            advice = chatgmn.TuVan(text)
            self.root.after(0, lambda: self.display_chat_message("Bot", advice))
            self.speak_advice(advice)
        except Exception as e:
            print(f"Lỗi khi xử lý phản hồi: {e}")
            self.root.after(0, lambda: self.display_chat_message(
                "Bot", "Có lỗi xảy ra, không thể trả lời ngay bây giờ."
            ))
    def send_message(self, event=None):
        """Gửi tin nhắn từ message_entry"""
        if hasattr(self, 'is_processing') and self.is_processing:
            messagebox.showinfo("Thông báo", "Đang xử lý tin nhắn, vui lòng chờ!")
            return

        message = self.message_entry.get().strip()
        if not message:
            messagebox.showwarning("Cảnh báo", "Vui lòng nhập nội dung để gửi!")
            return

        self.is_processing = True
        self.display_chat_message("you", message)
        self.message_entry.delete(0, tk.END)

        def process_message():
            try:
                advice = chatgmn.TuVan(message)
                self.root.after(0, lambda: self.display_chat_message("Bot", advice))
                self.speak_advice(advice)
            except Exception as e:
                print(f"Lỗi khi gửi tin nhắn đến chatgmn: {e}")
                self.root.after(0, lambda: self.display_chat_message(
                    "Bot", "Có lỗi xảy ra, không thể tư vấn ngay bây giờ."
                ))
            finally:
                self.is_processing = False

        threading.Thread(target=process_message, daemon=True).start()

    def display_chat_message(self, sender, message):
        if not message or not isinstance(message, str):
            message = "Không có phản hồi."

        # Kiểm tra và hủy hiệu ứng gõ hiện tại nếu có
        with self.chat_lock:
            if self.is_typing and self.current_typing_task is not None:
                self.root.after_cancel(self.current_typing_task)
                self.is_typing = False
                self.chat_display.config(state="normal")
                self.chat_display.insert(tk.END, "\n")  # Kết thúc tin nhắn trước đó
                self.chat_display.config(state="disabled")

            self.chat_display.config(state="normal")

            # Xác định thẻ và màu dựa trên người gửi
            if sender == "Bot":
                self.chat_display.insert(tk.END, "Bot: ", "bot")
                message_tag = "bot_message"
            else:
                self.chat_display.insert(tk.END, "You: ", "you")
                message_tag = "you_message"

            # Cuộn xuống ngay sau khi thêm tên người gửi
            self.chat_display.see(tk.END)

            def type_effect(index=0):
                if index == 0:
                    self.is_typing = True  # Bắt đầu hiệu ứng gõ
                    self.chat_display.config(state="normal")
                if index < len(message):
                    self.chat_display.insert(tk.END, message[index], message_tag)
                    self.chat_display.see(tk.END)
                    typing_speed = 5
                    self.current_typing_task = self.root.after(typing_speed, lambda: type_effect(index + 1))
                else:
                    self.chat_display.insert(tk.END, "\n", message_tag)
                    self.chat_display.config(state="disabled")
                    self.chat_display.see(tk.END)
                    self.is_typing = False
                    self.current_typing_task = None

            type_effect()

#----------------------------------Qaunr lý tắt ứng dụng---------------------------------------------
    def on_closing(self):
        """Xử lý khi đóng cửa sổ"""
        print("Bắt đầu đóng ứng dụng...")

        # Dừng các tác vụ đang chạy
        self.running = False
        self.recording = False
        self.is_chatting = False  # Dừng thu âm
        self.recording_audio = False

        # Hủy bỏ tất cả các lệnh "after" đang chờ
        try:
            for after_id in self.root.tk.call('after', 'info'):
                self.root.after_cancel(after_id)
            print("Đã hủy tất cả các lệnh after đang chờ")
        except Exception as e:
            print(f"Lỗi khi hủy lệnh after: {e}")

        # Đảm bảo không có lỗi khi giải phóng camera
        if hasattr(self, 'cap') and self.cap is not None:
            try:
                self.cap.release()
                print("Camera đã được giải phóng.")
            except Exception as e:
                print(f"Lỗi khi giải phóng camera: {e}")
            finally:
                self.cap = None

        # Dừng thu âm từ Micro
        try:
            if hasattr(self, 'micro'):
                self.micro.stop_recording()
                print("Micro đã dừng.")
        except Exception as e:
            print(f"Lỗi khi dừng micro: {e}")

        # Đóng cửa sổ Tkinter một cách an toàn
        try:
            if os.path.exists("emotion_report.txt"):
                os.remove("emotion_report.txt")
                print("Đã xóa tệp emotion_report.txt")
            else:
                print("Tệp emotion_report.txt không tồn tại, không cần xóa.")
        except Exception as e:
            print(f"Lỗi khi xóa tệp emotion_report.txt: {e}")

            # Đóng cửa sổ Tkinter một cách an toàn
        try:
            self.root.protocol("WM_DELETE_WINDOW", lambda: None)
            self.root.update_idletasks()
            self.root.quit()
            self.root.destroy()
            print("Giao diện Tkinter đã đóng.")
        except Exception as e:
            print(f"Lỗi khi đóng Tkinter: {e}")

        try:
            # Hủy bỏ ràng buộc sự kiện đóng cửa sổ để tránh đệ quy
            self.root.protocol("WM_DELETE_WINDOW", lambda: None)
            # Trong một số trường hợp cụ thể, có thể cần bước trung gian
            # để đảm bảo tất cả các callback UI đã được xử lý
            self.root.update_idletasks()
            # Tiếp tục với việc đóng cửa sổ
            self.root.quit()  # Kết thúc mainloop
            self.root.destroy()  # Sau đó hủy cửa sổ
            print("Giao diện Tkinter đã đóng.")
        except Exception as e:
            print(f"Lỗi khi đóng Tkinter: {e}")
def main():
    try:
        root = tk.Tk()
        app = EmotionDetectionApp(root)
        # Đảm bảo protocol được thiết lập đúng
        root.protocol("WM_DELETE_WINDOW", app.on_closing)
        root.mainloop()
    except KeyboardInterrupt:
        print("Ứng dụng bị ngắt bởi người dùng.")
        if 'app' in locals():
            try:
                app.on_closing()
            except Exception as e:
                print(f"Lỗi khi xử lý đóng ứng dụng: {e}")
    except Exception as e:
        print(f"Lỗi chính: {e}")
        if 'app' in locals():
            try:
                app.on_closing()
            except Exception as e:
                print(f"Lỗi khi xử lý đóng ứng dụng: {e}")
    finally:
        print("Đảm bảo tài nguyên được giải phóng.")
        import sys
        sys.exit(0)

if __name__ == "__main__":
    main()