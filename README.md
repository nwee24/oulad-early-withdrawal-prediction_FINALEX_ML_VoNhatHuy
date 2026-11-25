# Dự đoán sinh viên thôi học sớm (OULAD)

Hệ thống dự báo sớm nguy cơ sinh viên thôi học trên bộ dữ liệu Open University Learning Analytics Dataset (OULAD) tại các mốc thời gian đầu khóa học (`D = 14, 28, 56, 84` ngày, mốc triển khai `D = 28`).
Dự án xây dựng quy trình 8 bước theo chuẩn phân tích dữ liệu và Học máy cổ điển, từ khám phá dữ liệu, chống rò rỉ theo thời gian đến huấn luyện và giải thích mô hình.
Kết quả được đóng gói thành ứng dụng web Streamlit hỗ trợ giảng viên theo dõi và cảnh báo sớm.

## Phạm vi dự án

- **Chỉ sử dụng Học máy cổ điển (Machine Learning thuần)**, tuyệt đối không dùng Deep Learning hay các thư viện ngoài giáo trình (`xgboost`, `lightgbm`, `imbalanced-learn`, `shap`, `optuna`).
- **Thuật toán sử dụng (theo slide môn học):** Naive Bayes (`GaussianNB`), KNN (`KNeighborsClassifier`), Cây quyết định (`DecisionTreeClassifier`), SVM tuyến tính (`LinearSVC`), Random Forest (`RandomForestClassifier`), Gradient Boosting (`GradientBoostingClassifier`), K-Means (`KMeans`), và PCA (`PCA`).
- **Chỉ số đánh giá:** Confusion Matrix, Accuracy, Precision, Recall, F1 (lớp dương = *Thôi học*). Toàn bộ số liệu và biểu đồ chi tiết xem tại `artifacts/tables/` và `artifacts/figures/`.

## Cấu trúc thư mục

```text
FINALEX/
├── dataset/                    # Bộ dữ liệu OULAD tải từ UCI (7 file CSV, không đẩy lên Git)
├── cache/                      # Cache đặc trưng theo mốc D (không đẩy lên Git)
├── artifacts/
│   ├── models/                 # best_model.joblib, kmeans.joblib, preprocessor.joblib
│   ├── tables/                 # Các bảng kết quả (.csv)
│   ├── figures/                # Biểu đồ từng bước (step3_*, step4_*, step5_*, step7_*, step8_*)
│   ├── summary.json            # Tổng hợp cấu hình và kết quả chạy
│   ├── defaults_median.json    # Giá trị mặc định cho form dự đoán
│   ├── feature_names.txt       # Danh sách tên đặc trưng
│   └── sample_students.csv     # Tập mẫu sinh viên phục vụ thử nghiệm trên app
├── custom_transformers.py      # Định nghĩa ClusterAdder cho Pipeline
├── notebook.ipynb              # Notebook chính gồm 8 bước xử lý, huấn luyện và đánh giá
├── app.py                      # Ứng dụng Streamlit cảnh báo sớm
├── check_project.py            # Script kiểm tra đầy đủ file đầu vào/đầu ra
├── requirements.txt            # Phiên bản thư viện đã ghim
├── PROGRESS.md                 # Bảng theo dõi tiến độ từng bước
└── README.md                   # Tài liệu hướng dẫn dự án
```

## Cách chạy

1. **Tạo môi trường ảo và cài đặt thư viện:**
   ```bash
   python -m venv venv
   venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **Tải dữ liệu OULAD từ UCI:**
   - Truy cập [UCI OULAD Dataset](https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset), tải và giải nén 7 file CSV (`courses.csv`, `assessments.csv`, `studentInfo.csv`, `studentRegistration.csv`, `studentAssessment.csv`, `studentVle.csv`, `vle.csv`) vào thư mục `dataset/`.
3. **Chạy notebook huấn luyện và xuất kết quả:**
   - Mở `notebook.ipynb` và chạy toàn bộ từ đầu (**Restart & Run All**) để tạo `cache/` và `artifacts/`.
   - Kiểm tra đầy đủ file kết quả:
     ```bash
     python check_project.py
     ```
4. **Chạy ứng dụng Streamlit:**
   ```bash
   python -m streamlit run app.py
   ```
   *(Dùng `python -m streamlit` để tránh lỗi nếu `streamlit` chưa nằm trong `PATH`.)*

## Nguồn dữ liệu và trích dẫn

- **Bộ dữ liệu:** Open University Learning Analytics Dataset (OULAD), phát hành theo giấy phép **CC BY 4.0**.
- **Trích dẫn:**
  > Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics dataset. *Scientific Data*, 4, 170171. https://doi.org/10.1038/sdata.2017.171

## Tài liệu tham khảo

1. Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). *Open University Learning Analytics dataset*. Scientific Data, 4, 170171. https://doi.org/10.1038/sdata.2017.171
2. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830. https://jmlr.org/papers/v12/pedregosa11a.html
3. Giáo trình và slide bài giảng môn học: `[điền]`

## Hạn chế

- Dữ liệu thu thập từ môi trường đào tạo trực tuyến tại Open University (Vương quốc Anh), hành vi học tập và nhân khẩu học (như chỉ số IMD) khác với bối cảnh đại học trực tiếp tại Việt Nam.
- Nhãn `Withdrawn` phản ánh việc rút học phần nói chung, có thể xuất phát từ nhiều nguyên nhân ngoài học tập (tài chính, sức khỏe, công việc) mà dữ liệu VLE/điểm số không ghi nhận được.
- Mô hình triển khai đánh giá tại một mốc thời gian cố định (`D = 28`), chưa theo dõi chuỗi trạng thái liên tục qua nhiều tuần.
- Chưa được kiểm chứng thực tế trên dữ liệu sinh viên VKU.

## Thông tin tác giả

- **Sinh viên thực hiện:** Võ Nhật Huy
- **Môn học:** `[điền]`
- **Lớp:** `[điền]`
- **Giảng viên hướng dẫn:** `[điền]`

## Công cụ hỗ trợ

`[tôi sẽ tự điền]`
