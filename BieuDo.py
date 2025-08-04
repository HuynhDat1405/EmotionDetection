import matplotlib.pyplot as plt
from collections import defaultdict

plt.switch_backend('TkAgg')  # Đảm bảo chạy tốt trong Tkinter

# Định nghĩa màu sắc mặc định cho các cảm xúc
EMOTION_COLORS = {
    "neutral": "#9b59b6",
    "happy": "#3498db",
    "angry": "#f39c12",
    "sad": "#1abc9c",
    "fear": "#e74c3c",
    "disgust": "#2ecc71",
    "surprise": "#e67e22",
    "confused": "#9C27B0", # Tím (156, 39, 176)
    "chưa train": "#9E9E9E" # Xám (158, 158, 158)
}

def get_emotions(file_path):
    emotions = []
    with open(file_path, 'r', encoding='utf-8') as f:
        authorized = False
        lines = f.readlines()
        for line in lines:
            if 'Tất cả cảm xúc được phát hiện:' in line:
                authorized = True
                continue
            if authorized:
                if line.strip() == '' or line.startswith('Lịch sử thay đổi cảm xúc tổng quát:'):
                    break
                parts = line.split(":")
                if len(parts) >= 2:
                    emotion = parts[0].strip()
                    emotions.append(emotion)
    return emotions
def get_top_emotions(file_path):
    top3 = []
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    start = False
    for line in lines:
        if 'Top 3 cảm xúc xuất hiện nhiều nhất' in line:
            start = True
            continue
        if start:
            if line.strip() == '':
                break
            parts = line.split(":")
            if len(parts) >= 2:
                emotion = parts[0].split('.')[-1].strip()
                top3.append(emotion)
        if len(top3) == 3:
            break
    return top3


def extract_top_segments(file_path, emotions):
    segments = defaultdict(list)
    total_recording_time = None
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # Tìm tổng thời gian ghi hình
    for line in lines:
        if line.startswith("Tổng thời gian ghi hình:"):
            parts = line.strip().split(": ")
            if len(parts) > 1:
                time_part = parts[1].split(" ")[0]  # Lấy "X.XX"
                total_recording_time = float(time_part)
                break

    if total_recording_time is None:
        total_recording_time = 10  # Giá trị dự phòng nếu không tìm thấy

    start = False
    emotion_history = []
    for line in lines:
        if "Lịch sử thay đổi của top 3 cảm xúc" in line:
            start = True
            continue
        if start:
            if line.strip() == '' or not line.startswith('-'):
                break
            parts = line.split(":")
            if len(parts) >= 2:
                time_str = parts[0].replace('-', '').replace('giây', '').strip()
                try:
                    time = float(time_str)
                except ValueError:
                    continue  # Bỏ qua nếu không thể chuyển đổi thời gian
                # Xử lý cả dòng "bắt đầu với" và "sang"
                if "bắt đầu với" in line:
                    emotion = parts[1].split("'")[-2].strip()
                else:
                    emotion = parts[1].split("sang '")[-1].replace("'", "").strip()
                emotion_history.append((time, emotion))

    current_time = 0.0
    current_emotion = None

    # Xử lý cảm xúc ban đầu từ dòng "bắt đầu với"
    if emotion_history:
        current_emotion = emotion_history[0][1]  # Lấy cảm xúc khởi đầu
        if current_emotion in emotions:
            # Thêm đoạn từ 0 đến thời điểm thay đổi đầu tiên (hoặc tổng thời gian ghi hình)
            next_change = emotion_history[1][0] if len(emotion_history) > 1 else total_recording_time
            segments[current_emotion].append((current_time, next_change))

    # Bỏ dòng đầu tiên (khởi đầu) và xử lý các thay đổi tiếp theo
    for time_point, emotion in emotion_history[1:]:
        if current_emotion in emotions:
            segments[current_emotion].append((current_time, time_point))
        current_time = time_point
        current_emotion = emotion

    # Thêm đoạn thời gian cuối đến tổng thời gian ghi hình
    if current_emotion in emotions:
        segments[current_emotion].append((current_time, total_recording_time))

    # Nếu không có phân đoạn nào nhưng có top3_emotions, thêm toàn bộ thời gian cho cảm xúc đầu tiên
    if not segments and emotions:
        segments[emotions[0]].append((0.0, total_recording_time))

    return segments


def prepare_timeline_data(segments, fig_size=(6, 3)):
    """
    Chuẩn bị dữ liệu cho biểu đồ timeline, trả về dữ liệu và kích thước figure.
    Không tạo figure trực tiếp để tránh lỗi thread.
    """
    return {
        'segments': segments,
        'fig_size': fig_size
    }


def plot_timeline_in_main_thread(data):
    """
    Tạo và vẽ biểu đồ timeline trong luồng chính.
    Được gọi từ Main2.py trong luồng chính.
    """
    segments = data['segments']
    fig_size = data['fig_size']

    fig, ax = plt.subplots(figsize=fig_size, tight_layout=True)

    # Kiểm tra nếu không có dữ liệu
    if not segments:
        ax.text(0.5, 0.5, "Không có dữ liệu cảm xúc để hiển thị",
                horizontalalignment='center', verticalalignment='center',
                fontsize=12, color='red', weight='bold')
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel('Thời gian (giây)', fontsize=10)
        ax.set_title('Timeline biểu diễn cảm xúc', fontsize=12, weight='bold')
        return fig

    emotions = list(segments.keys())

    # Vẽ biểu đồ với màu sắc mặc định cho từng cảm xúc
    for idx, (emotion, ranges) in enumerate(segments.items()):
        # Sử dụng màu từ EMOTION_COLORS, nếu không có thì dùng màu xám mặc định
        color = EMOTION_COLORS.get(emotion.lower(), '#9E9E9E')
        for start, end in ranges:
            ax.barh(y=emotion, width=end - start, left=start, height=0.4, color=color)

    # Thiết lập nhãn và định dạng
    ax.set_xlabel('Thời gian (giây)', fontsize=10)
    ax.set_title('Timeline biểu diễn cảm xúc', fontsize=12, weight='bold')
    ax.grid(axis='x', linestyle='--', alpha=0.5)

    # Đảm bảo trục y hiển thị đúng ngay cả khi chỉ có một cảm xúc
    ax.set_yticks(range(len(emotions)))
    ax.set_yticklabels(emotions, fontsize=10, weight='bold')

    # Tùy chỉnh khoảng cách trục y để chữ rõ ràng hơn
    ax.margins(y=0.2)  # Thêm khoảng cách trên và dưới trục y

    return fig