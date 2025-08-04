import pandas as pd
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, precision_recall_curve, confusion_matrix
from sklearn.preprocessing import label_binarize
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# Đọc dữ liệu
df = pd.read_csv('Data\data.csv')
df = df.dropna()

# Chuyển nhãn thành số
label_encoder = LabelEncoder()
df['Class'] = label_encoder.fit_transform(df['Class'])

# Tách dữ liệu
X = df.drop('Class', axis=1)
y = df['Class']

# Chia tập train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Tạo pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', RandomForestClassifier(
        n_estimators=100,    # Giảm số cây để đơn giản hóa mô hình
        max_depth=40,        # Giới hạn độ sâu để gần với tuyến tính hơn
        min_samples_split=10,  # Yêu cầu số mẫu tối thiểu để chia nhánh
        min_samples_leaf=5,    # Yêu cầu số mẫu tối thiểu ở lá
        max_features='sqrt',   # Giới hạn số đặc trưng xem xét mỗi lần chia
        n_jobs=-1,          # Tận dụng tất cả CPU cores
        random_state=42
    ))
])

pipeline.fit(X_train, y_train)

# Dự đoán trên tập huấn luyện và tập kiểm tra
y_train_pred = pipeline.predict(X_train)
y_test_pred = pipeline.predict(X_test)

# Tính độ chính xác
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

# Chuyển nhãn dự đoán và thực tế về dạng chữ
y_pred_labels = label_encoder.inverse_transform(y_test_pred)
y_test_labels = label_encoder.inverse_transform(y_test)

# Hiển thị kết quả
print("Dự đoán nhãn (đã chuyển về chữ):")
print(y_pred_labels)
print("\nNhãn thực tế (đã chuyển về chữ):")
print(y_test_labels)

# Báo cáo phân loại
print("\nBáo cáo phân loại:")
print(classification_report(y_test_labels, y_pred_labels))

# In độ chính xác
print(f'\nĐộ chính xác trên tập huấn luyện: {train_accuracy * 100:.2f}%')
print(f'Độ chính xác trên tập kiểm tra: {test_accuracy * 100:.2f}%')

# Kiểm tra Overfitting và Underfitting
difference = train_accuracy - test_accuracy
if difference > 0.1:  # Chênh lệch > 10% là dấu hiệu Overfitting
    print("\nCẢNH BÁO: Mô hình có thể bị Overfitting (độ chính xác trên train cao hơn test quá nhiều).")
elif train_accuracy < 0.7 and test_accuracy < 0.7:  # Cả hai đều thấp (<70%) là dấu hiệu Underfitting
    print("\nCẢNH BÁO: Mô hình có thể bị Underfitting (độ chính xác trên cả train và test đều thấp).")
else:
    print("\nMô hình có vẻ ổn định, không có dấu hiệu rõ ràng của Overfitting hoặc Underfitting.")

# Dự đoán xác suất
y_score = pipeline.predict_proba(X_test)

# Binarize nhãn để dùng cho multi-class PR curve
classes = label_encoder.classes_
y_test_binarized = label_binarize(y_test_labels, classes=classes)

# Vẽ biểu đồ Precision-Recall
plt.figure(figsize=(12, 8))
linestyles = ['-', '--', '-.', ':', '-', '--', '-.']  # Các kiểu đường khác nhau cho từng lớp
colors = ['blue', 'orange', 'green', 'red', 'purple', 'brown', 'pink']  # Danh sách màu sắc

for i in range(len(classes)):
    precision, recall, _ = precision_recall_curve(y_test_binarized[:, i], y_score[:, i])
    precision = np.minimum(precision, 1.0)
    recall = np.minimum(recall, 1.0)
    mask = (recall >= 0.8) & (recall <= 1.0) & (precision >= 0.8) & (precision <= 1.0)
    plt.plot(recall[mask], precision[mask], lw=3, linestyle=linestyles[i], color=colors[i],
             alpha=0.8, label=f'class {classes[i]}')

plt.xlim(0.78, 1.0)
plt.ylim(0.78, 1.0)
plt.xticks(np.arange(0.8, 1.01, 0.05))
plt.yticks(np.arange(0.8, 1.01, 0.05))
plt.xlabel("Recall", fontsize=12)
plt.ylabel("Precision", fontsize=12)
plt.title("Precision vs. Recall Curve (Zoomed: 0.8-1.0)", fontsize=14)
plt.legend(loc="best", fontsize=10, bbox_to_anchor=(1.05, 1), borderaxespad=0.)
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

# Tính và vẽ ma trận nhầm lẫn
cm = confusion_matrix(y_test_labels, y_pred_labels, labels=label_encoder.classes_)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
plt.title('Ma trận nhầm lẩn')
plt.xlabel('Dự đoán')
plt.ylabel('Thực tế')
plt.show()

# Lưu mô hình
with open('Model\modelRFtest.pkl', 'wb') as f:
    pickle.dump({'model': pipeline, 'label_encoder': label_encoder}, f)

print("Mô hình đã được lưu vào modelRFtest.pkl")  # Sửa comment cho đúng tên file