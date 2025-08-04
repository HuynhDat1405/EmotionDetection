# HỆ THỐNG NHẬN DIỆN CẢM XÚC KHUÔN MẶT

## Cấu trúc thư mục
```
├── Data/                           # Thư mục chứa dữ liệu đã xử lý
│   └── data.CSV                    # Dữ liệu tọa độ khuôn mặt và nhãn cảm xúc
├── Model/                          # Thư mục chứa mô hình đã huấn luyện
│   └── model.pkl                   # Mô hình đã huấn luyện (SVM/RF/LR)
├── Scripts/                        # Thư mục chứa các script huấn luyện
│   ├── TrainLGR.py                 # Huấn luyện mô hình Logistic Regression
│   ├── TrainRF.py                  # Huấn luyện mô hình Random Forest
│   └── TrainSVC.py                 # Huấn luyện mô hình Support Vector Classification
├── video/                          # Thư mục chứa video mẫu cho từng cảm xúc
│   ├── Angry/                      # Video biểu cảm "Angry"
│   ├── Disgust/                    # Video biểu cảm "Disgust"
│   ├── Fear/                       # Video biểu cảm "Fear"
│   ├── Happy/                      # Video biểu cảm "Happy"
│   ├── Neutral/                    # Video biểu cảm "Neutral"
│   ├── Sad/                        # Video biểu cảm "Sad"
│   └── Surprise/                   # Video biểu cảm "Surprise"
├── .env                            # Tệp chứa biến môi trường (API key Gemini)
├── chatgmn.py                      # Giao tiếp với mô hình Gemini để tư vấn
├── datagen.py                      # Trích xuất dữ liệu từ video
├── emotion_report.txt              # Tệp lưu kết quả ghi hình (cảm xúc và thời gian)
├── Main.py                         # Ứng dụng chính (giao diện và xử lý)
├── Micro.py                        # Xử lý thu âm và nhận diện giọng nói
└── Speech.py                       # Chuyển văn bản thành giọng nói
```
## Cài đặt

1. **Cài đặt Python**: Đảm bảo bạn đã cài ```Python``` (phiên bản 3.11).

2. **Tạo môi trường ảo (khuyến nghị)**:
   ```bash
   python -m venv venv
   source venv/Scripts/activate  # Trên Windows
   # hoặc
   source venv/bin/activate      # Trên Linux/Mac
   ```
3. **Cài đặt thư viện**:
```bash
pip install -r REQUIREMENTS.txt
```
*Lưu ý*: Đảm bảo tệp ```REQUIREMENTS.txt``` chứa các thư viện cần thiết như:
```
matplotlib==3.10.1
mediapipe==0.10.20
speechrecognition
google-generativeai
numpy==2.2.4
opencv_contrib_python==4.11.0.86
opencv_python==4.11.0.86
pandas==2.2.3
pyttsx3==2.98
scikit_learn==1.6.1
speechrecognition==3.14.2

```
4. **Cấu hình API Key cho Gemini**:

* Tạo tệp ```.env``` trong thư mục gốc (nếu chưa có).
* Thêm ```API``` key của bạn:
```
GEMINI_API_KEY=your_api_key_here
```
5. **Cài hệ thống tiếng việt**: (nếu chưa có)

B1:Vào Window vào phần:Settings->Time & language->Language & region->Add a language(Preferred languages)-> 
chọn ngôn ngữ tiếng việt (nếu chưa có).

B2:Sau đó chạy file ```AnVN.reg```
## Sử dụng
Chạy ứng dụng chính:
```bash
python Main.py
```
Ứng dụng sẽ mở một giao diện với các tính năng:

* Bật/Tắt Camera: Sử dụng webcam để nhận diện cảm xúc.
* Hiển thị Landmarks: Hiển thị các điểm đặc trưng trên khuôn mặt.
* Kiểm tra cảm xúc: Ghi hình trong khoảng thời gian (mặc định 30 giây) và phân tích cảm xúc.
* Trò chuyện: Nhập tin nhắn hoặc thu âm để nhận tư vấn từ AI.
* Bật/Tắt âm: Điều khiển âm thanh lời khuyên.
## Huấn luyện mô hình
1. ***Thu thập dữ liệu từ video***
* Đặt các video mẫu vào thư mục video theo từng thư mục cảm xúc ```(Angry, Happy, v.v.)```.
hoặc lấy các dữ liệu trực tiếp từ video
* Chạy script để trích xuất tọa độ khuôn mặt từ video và lưu vào ```Data/data.csv```:
```bash
python datagen.py
```
**Lưu ý quan trọng**:

Sau lần đầu tạo data```.csv```, comment đoạn code sau trong datagen.py để tránh ghi đè tiêu đề cột:
```
Columns = ['Class']
for val in range(1, 468 + 1):
    Columns += ['x{}'.format(val), 'y{}'.format(val)]

with open('Data/data.csv', 'w', newline='') as f:
    csv_writer = csv.writer(f, delimiter=',')
    csv_writer.writerow(Columns)
```
2. ***Huấn luyện mô hình***:

Chọn một trong ba mô hình để huấn luyện:

1) *Logistic Regression*:
```bash
python Scripts/TrainLR.py
```
2) *Random Forest*:
```bash
python Scripts/TrainRF.py
```
3) *Support Vector Classification (SVC)*:
```bash
python Scripts/TrainSVC.py
```

Mô hình sẽ được lưu vào ```Model/model.pkl.```
3. ***Cập nhật mô hình***:

* Nếu bạn huấn luyện một mô hình mới và lưu với tên khác (ví dụ: ```new_model.pkl```),
hãy đảm bảo ứng dụng sử dụng đúng mô hình:
* Mở ```Main.py``` và kiểm tra dòng:
```
with open('Model/model.pkl', 'rb') as f:
```
* Thay ```Model/model.pkl``` thành đường dẫn của mô hình mới (ví dụ: ```Model/new_model.pkl```).
4. ***Chạy hệ thống***:

Sau khi huấn luyện và cập nhật mô hình, chạy lại ứng dụng:
```bash
python Main.py
```
**Lưu ý**:
* Đảm bảo webcam hoạt động bình thường trước khi chạy ứng dụng.
* Nếu gặp lỗi liên quan đến API Gemini, kiểm tra lại API key trong tệp ```.env```.
* Dữ liệu trong ```Data/data.csv``` cần có định dạng đúng (cột ```Class``` và 936 cột tọa độ ```x, y``` cho 468 điểm).
