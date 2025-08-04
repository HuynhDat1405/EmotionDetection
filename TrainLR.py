import pandas as pd
import pickle
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve
from sklearn.preprocessing import label_binarize
import numpy as np

# Đọc dữ liệu
df = pd.read_csv('Data/Data.csv')
df = df.dropna()

# Chuyển nhãn thành số
label_encoder = LabelEncoder()
df['Class'] = label_encoder.fit_transform(df['Class'])

# Tách dữ liệu
X = df.drop('Class', axis=1)
y = df['Class']

# Chia tập train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
# random_state tái lập thuật toán ngẫu nhiên
# Tạo pipeline
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(max_iter=1000, C=10, solver='liblinear'))# max_iter Nếu mô hình không hội tụ, tăng giá trị này
])
# penalty:
# Xác định loại điều chuẩn (regularization) được sử dụng.
# Giá trị:
# 'l1': Điều chuẩn L1 (Lasso), giúp loại bỏ các đặc trưng không quan trọng .
# 'l2': Điều chuẩn L2 (Ridge), giảm giá trị các hệ số để tránh overfitting (mặc định).
# solver:
# Thuật toán tối ưu hóa để tìm các hệ số
# C:
# Nghịch đảo của cường độ điều chuẩn (regularization strength),
# Nó được sử dụng để kiểm soát mức độ phạt các hệ số (β) trong hàm mất mát
#(max_iter=8000, C=10,solver='saga')
# penalty='l1',solver='liblinear'

# Huấn luyện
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

linestyles = ['-', '--', '-.', ':', '-', '--', '-.']  # Các kiểu đường khác nhau cho từng lớp
colors = ['blue', 'orange', 'green', 'red', 'purple', 'brown', 'pink']  # Danh sách màu sắc
# Vẽ biểu đồ Precision-Recall
plt.figure()
for i in range(len(classes)):
    precision, recall, _ = precision_recall_curve(y_test_binarized[:, i], y_score[:, i])
    plt.plot(recall, precision, lw=2, linestyle=linestyles[i], color=colors[i], label=f'class {classes[i]}')

plt.xlabel("recall")
plt.ylabel("precision")
plt.title("precision vs. recall curve")
plt.legend(loc="lower left")
plt.grid(True)
plt.show()

# Tính và vẽ ma trận nhầm lẫn
cm = confusion_matrix(y_test_labels, y_pred_labels, labels=label_encoder.classes_)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=label_encoder.classes_, yticklabels=label_encoder.classes_)
plt.title('Ma trận nhầm lẫn')
plt.xlabel('Dự đoán')
plt.ylabel('Thực tế')
plt.show()

# Lưu mô hình
with open('Model/modelLRTest.pkl', 'wb') as f:
    pickle.dump({'model': pipeline, 'label_encoder': label_encoder}, f)

print("Mô hình đã được lưu vào model.pkl")