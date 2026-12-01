# Theo dõi tiến độ dự án: Dự đoán sinh viên thôi học sớm (OULAD)

## 1. Bảng giai đoạn

| Giai đoạn | Trạng thái | Ghi chú |
|---|---|---|
| Chọn đề tài và dữ liệu OULAD | Hoàn thành | Bộ dữ liệu OULAD từ UCI (7 bảng CSV) |
| Nghiên cứu tài liệu liên quan | Hoàn thành | Tham khảo Kuzilek et al. (2017) và các nghiên cứu OULAD |
| Bản đầu của notebook và app (làm bằng công cụ hỗ trợ) | Hoàn thành | Đã được thay thế và lưu trữ trong `ban_cu/` |
| Notebook mới theo 8 bước chương 2, chỉ dùng thuật toán trong slide, mốc D = 14, 28, 56, 84, mốc triển khai D = 28 | Hoàn thành | Đã chạy xong toàn bộ từ đầu không lỗi (`notebook.ipynb`) |
| Ứng dụng Streamlit (nhập tay, chọn sinh viên thật, tải CSV) | Hoàn thành bản đầu | Đã đồng bộ đường dẫn `artifacts/` mới (`app.py`) |
| Đồng bộ app với kết quả mới, thêm tab "Kết quả nghiên cứu" | Hoàn thành | Đã đồng bộ `app.py` với `artifacts/summary.json`, `artifacts/tables/`, `artifacts/sample_students.csv` |
| Bản cơ sở chỉ dùng thuật toán trong slide, đã kiểm tra | Hoàn thành | Đã sửa 6 lỗi, chạy lại từ đầu `notebook.ipynb`, kiểm tra qua `check_project.py` và `app.py`; lưu tham chiếu tại `baseline_slide/` |
| Nâng cấp: XGBoost + Stacking | Đang làm | Chuyển sang nhánh `nang-cao` sau khi chốt tag `baseline_slide` |
| Ứng dụng dự đoán đơn giản | Chưa làm | Nhập thông số, nhận dự đoán (không giữ giao diện so sánh) |
| README và báo cáo | Chưa làm | Đã có `README.md` khung chuẩn; còn hoàn thiện báo cáo Word/PDF |
| Slide và chuẩn bị vấn đáp | Chưa làm | Thực hiện sau khi hoàn tất đối chiếu kết quả |

## 2. Đã làm được gì (theo 8 bước trong `notebook.ipynb`)

- **Bước 1 – Bức tranh tổng thể:** Xác định bài toán phân loại nhị phân (lớp dương = *Thôi học*), chỉ số đánh giá (Confusion Matrix, Accuracy, Precision, Recall, F1) và 2 mô hình nền tại các mốc `D = 14, 28, 56, 84`.
  - Kết quả: `artifacts/tables/baseline_metrics.csv`
- **Bước 2 – Lấy dữ liệu:** Đọc 7 bảng OULAD (`studentVle.csv` đọc theo chunk, lọc trước khoảng `[0, 84]`), thống kê kích thước và tỉ lệ thiếu.
  - Kết quả: `artifacts/tables/data_overview.csv`
- **Bước 3 – Khám phá dữ liệu:** Phân tích phân bố ngày hủy đăng ký, tỉ lệ thôi học theo học vấn/IMD/nhóm tuổi/học phần; dựng đặc trưng theo từng mốc `D` (lưu cache vào `cache/`); giảm chiều PCA; phân cụm K-Means bằng quy tắc khuỷu tay và lập hồ sơ cụm.
  - Kết quả: `artifacts/figures/step3_withdraw_timing.png`, `step3_dropout_education.png`, `step3_dropout_imd.png`, `step3_dropout_age.png`, `step3_dropout_module.png`, `step3_pca_variance.png`, `step3_pca_2d.png`, `step3_kmeans_elbow.png`, `artifacts/tables/cluster_profiles.csv`
- **Bước 4 – Chuẩn bị dữ liệu:** Chia train/test 80/20 theo `id_student` (`GroupShuffleSplit`), thiết lập `ColumnTransformer` tiền xử lý, chạy bảng kiểm tra chống rò rỉ dữ liệu và thống kê cân bằng lớp.
  - Kết quả: `artifacts/tables/leakage_check.csv`, `artifacts/figures/step4_class_balance.png`
- **Bước 5 – Chọn mô hình (tại `D = 28`):** Thí nghiệm nhóm đặc trưng (Tĩnh, Tĩnh+Hành vi, Tất cả) và so sánh 6 mô hình ML cổ điển trong slide bằng `GroupKFold` (3-fold) trên tập train.
  - Kết quả: `artifacts/tables/ablation.csv`, `artifacts/figures/step5_model_comparison.png`
- **Bước 6 – Tinh chỉnh siêu tham số (tại `D = 28`):** `GridSearchCV` cho Random Forest và `RandomizedSearchCV` cho Gradient Boosting với xử lý lệch lớp; chọn mô hình triển khai tốt nhất theo CV F1 để tái sử dụng tham số cho các mốc `D` còn lại.
  - Kết quả: `artifacts/models/best_model.joblib`
- **Bước 7 – Trình bày & Đánh giá trên tập test:** Đánh giá 1 lần trên test cho từng mốc `D`, so sánh với mô hình nền, phân tích lỗi FN vs TP, bảng cảnh báo top-k% (5/10/20/30%), phân mức rủi ro theo phân vị 70/90, khái quát theo năm học (train 2013 → test 2014), độ quan trọng đặc trưng, sơ đồ cây quyết định độ sâu 3, và thống kê theo nhóm nhân khẩu học.
  - Kết quả: `artifacts/tables/evaluation_results.csv`, `top_k_alerts.csv`, `results_by_deadline.csv`, `results_by_year.csv`, `feature_importance.csv`, `results_by_group.csv`, `artifacts/figures/step7_confusion_matrices.png`, `step7_risk_levels.png`, `step7_metrics_by_deadline.png`, `step7_feature_importance.png`, `step7_decision_tree.png`
- **Bước 8 – Triển khai & Tổng kết:** Lưu các artifacts phục vụ ứng dụng, tổng hợp cấu hình vào `summary.json`, vẽ hình tổng kết 4 ô và ghi nhận các hạn chế.
  - Kết quả: `artifacts/models/kmeans.joblib`, `artifacts/models/preprocessor.joblib`, `artifacts/summary.json`, `artifacts/defaults_median.json`, `artifacts/feature_names.txt`, `artifacts/sample_students.csv`, `artifacts/figures/step8_summary_figure.png`

## 3. Các quyết định đã chốt và lý do

- **Chỉ dùng thuật toán trong slide môn học:** Đảm bảo đúng phạm vi giáo trình (`GaussianNB`, `KNeighborsClassifier`, `DecisionTreeClassifier`, `LinearSVC`, `RandomForestClassifier`, `GradientBoostingClassifier`, `KMeans`, `PCA`), không dùng Deep Learning hay thư viện ngoài (`xgboost`, `lightgbm`, `imbalanced-learn`, `shap`, `optuna`).
- **Mốc thời gian `D = 14, 28, 56, 84` (triển khai `D = 28`):** Theo tài liệu OULAD, phản ánh các tuần học đầu khóa (2, 4, 8, 12 tuần) để cân bằng giữa tính sớm của cảnh báo và đủ tín hiệu hành vi.
- **Chia train/test và CV theo `id_student` (`GroupShuffleSplit`, `GroupKFold`):** Một sinh viên có thể đăng ký nhiều học phần; tách theo `id_student` để tránh rò rỉ dữ liệu cùng sinh viên giữa train và test/validation.
- **Chống rò rỉ theo mốc thời gian:** Cắt mọi bảng (`studentVle`, `studentAssessment`, `studentRegistration`) theo mốc `D` trước khi tổng hợp đặc trưng; loại sinh viên đã hủy đăng ký trước/tại `D`; loại bài `is_banked == 1` nộp sau `D`; không đưa `final_result` và `date_unregistration` vào đặc trưng; chỉ fit scaler/encoder/K-Means trên train.
- **Xử lý lệch lớp bằng `class_weight="balanced"` / `sample_weight`:** Không dùng SMOTE (ngoài phạm vi thư viện cho phép), giữ phân phối dữ liệu gốc và tăng trọng số lớp thiểu số (*Thôi học*) khi huấn luyện.
- **Quyết định hướng nâng cấp (sau mốc `baseline_slide`):** Giảng viên cho phép dùng thuật toán ngoài giáo trình miễn thuần machine learning (không deep learning). Hướng mới: MỘT dự án duy nhất dùng `XGBoost` để nâng hiệu năng, kết hợp với các thuật toán trong slide bằng `Stacking` (chương 6); ứng dụng là công cụ dự đoán đơn giản (nhập thông số, nhận dự đoán), không có giao diện so sánh. Bản cơ sở được giữ làm mốc đối chiếu qua tag `baseline_slide` và thư mục `baseline_slide/`.

## 4. Việc tiếp theo

1. Chạy lại `notebook.ipynb` trong Jupyter/VS Code để lưu cell outputs trực tiếp vào file `.ipynb` (giúp xem biểu đồ và bảng ngay trên giao diện web GitHub).
2. Hoàn tất kiểm tra và đối chiếu số liệu từ `artifacts/tables/` để đưa vào báo cáo.
3. Tiếp tục đồng bộ tab "Kết quả nghiên cứu" trên `app.py` (khi mở lại tác vụ đang tạm dừng).
4. Hoàn thiện báo cáo cuối kỳ, slide và chuẩn bị vấn đáp.

## 5. Nhật ký

- `2026-11-25` | Hoàn tất tái cấu trúc `notebook.ipynb` theo 8 bước chương 2, chuẩn hóa cấu trúc thư mục `artifacts/` (`models/`, `tables/`, `figures/`) và `cache/`, chạy lại toàn bộ notebook không lỗi, kiểm tra 50/50 file qua `check_project.py` và kiểm tra `app.py` ở chế độ headless.
- `2026-11-25` | Thiết lập `.gitignore`, viết `README.md` và `PROGRESS.md`, tổ chức commit theo từng mốc và chuẩn bị đẩy lên GitHub.
- `2026-12-01` | Chốt mốc bản cơ sở chỉ dùng thuật toán trong slide đã kiểm tra (`notebook.ipynb`, `app.py`, `artifacts/`, `baseline_slide/`), cập nhật `PROGRESS.md` và chuẩn bị gắn tag `baseline_slide` trước khi mở nhánh `nang-cao`.

## 6. Quy trình duy trì từ nay

Mỗi khi hoàn thành một bước mới trong dự án:
1. Cập nhật bảng trạng thái và thêm dòng mới vào mục **Nhật ký** trong `PROGRESS.md` (theo ngày thực tế).
2. Tạo commit riêng cho bước đó với tiền tố `[Buoc-N]` (không gộp nhiều bước vào một commit).
3. Push lên GitHub (`git push`) sau khi đã kiểm tra kỹ thay đổi bằng `git status` và `git diff`.
