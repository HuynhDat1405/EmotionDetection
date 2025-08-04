import pandas as pd
import pickle
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, precision_recall_curve, confusion_matrix
from sklearn.preprocessing import label_binarize
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

# Đọc dữ liệu
df = pd.read_csv('Data\data1.csv')
df = df.dropna()

# Chuyển nhãn thành số
label_encoder = LabelEncoder()
df['Class'] = label_encoder.fit_transform(df['Class'])

# Tách dữ liệu
X = df.drop('Class', axis=1)
y = df['Class']

# Chia tập train/test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Tạo pipeline với SVC hỗ trợ predict_proba
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('classifier', SVC(C=10, cache_size=2000, probability=True))  # Thêm probability=True
])
# param_grid = {
#     'classifier__C': range(1, 11),  # Thay vì best_C, thử từ 1 đến 10
#     'classifier__gamma': ['scale', 'auto']
# }
#
# grid_search = GridSearchCV(
#     pipeline,
#     param_grid,
#     n_jobs=-1,
#     cv=3,
#     scoring='accuracy'
# )
#
# # Huấn luyện với grid search
# grid_search.fit(X_train, y_train)
#
# # Lấy mô hình tốt nhất
# pipeline = grid_search.best_estimator_
# print("Tham số tốt nhất:", grid_search.best_params_)
# Huấn luyện
pipeline.fit(X_train, y_train)

# Dự đoán & đánh giá
y_pred = pipeline.predict(X_test)
y_pred_labels = label_encoder.inverse_transform(y_pred)  # Chuyển số về chữ
y_test_labels = label_encoder.inverse_transform(y_test)  # Chuyển nhãn thực tế về chữ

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
with open('Model\modelSVCtest.pkl', 'wb') as f:
    pickle.dump({'model': pipeline, 'label_encoder': label_encoder}, f)

print("Mô hình đã được lưu vào modelSVCtest.pkl")