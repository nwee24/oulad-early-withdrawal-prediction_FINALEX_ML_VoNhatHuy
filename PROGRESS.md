# Theo dõi tiến độ dự án: Dự đoán sinh viên thôi học sớm (OULAD)

## 1. Bảng giai đoạn

| Giai đoạn | Trạng thái | Ghi chú |
|---|---|---|
| Chọn đề tài và dữ liệu OULAD | Hoàn thành | Bộ dữ liệu OULAD từ UCI (7 bảng CSV) |
| Nghiên cứu tài liệu liên quan | Hoàn thành | Tham khảo Kuzilek et al. (2017) và các nghiên cứu OULAD |
| Bản đầu của notebook và app (làm bằng công cụ hỗ trợ) | Hoàn thành | Đã được thay thế và lưu trữ trong `ban_cu/` |
| Notebook mới theo 8 bước chương 2, chỉ dùng thuật toán trong slide, mốc D = 14, 28, 56, 84, mốc triển khai D = 28 | Hoàn thành | Bản cơ sở (`baseline_slide`), đã được thay thế trên nhánh `nang-cao` bằng bản nâng cấp `XGBoost + Stacking` |
| Ứng dụng Streamlit (một trang, nhập thông số, xác suất ước tính đã hiệu chỉnh, mức rủi ro, 3 nút ví dụ mẫu, tải CSV) | Hoàn thành | Đã thu gọn thành công cụ dự đoán đơn giản cho cố vấn học tập (`app.py`), lọc 3 nút ví dụ mẫu, đo `form_fidelity.csv`, mở khoảng ô nhập p99 |
| Đồng bộ app với kết quả mới, thêm tab "Kết quả nghiên cứu" | Đã hủy | Theo định hướng mới ứng dụng chỉ là công cụ dự đoán đơn giản (nhập thông số, nhận dự đoán), không có giao diện so sánh hay tab kết quả nghiên cứu; kết quả nghiên cứu nằm trong `notebook.ipynb` và `report/` |
| Bản cơ sở chỉ dùng thuật toán trong slide, đã kiểm tra | Hoàn thành | Đã sửa 6 lỗi, chạy lại từ đầu `notebook.ipynb`, kiểm tra qua `check_project.py` và `app.py`; chốt tag `baseline_slide` và lưu tham chiếu tại `baseline_slide/` |
| Nâng cấp: XGBoost + Stacking | Hoàn thành | Đã nâng cấp `notebook.ipynb` trên nhánh `nang-cao` (so sánh 8 mô hình OOF công bằng, PR-AUC, bootstrap ghép cặp, đối chứng GB slide); chạy sạch từ kernel mới |
| Hiệu chỉnh xác suất mượt (Sigmoid) | Hoàn thành | Đã thêm `SigmoidCalibrator` vào `custom_transformers.py`, so sánh Isotonic vs Sigmoid theo sai số 10 nhóm decile, lưu `artifacts/models/calibrator.joblib` |
| Sửa phản ứng thanh trượt (tự tính đặc trưng tương đối) | Hoàn thành | Đã xuất `artifacts/cohort_stats.json`, tự động tính 3 đặc trưng tương đối trong `app.py` (expander "Nâng cao"); `active_days` 2.7% → 94.0%, `total_clicks` 29.0% → 71.7% (còn 28.3% ở học phần click cao do giữ cố định `clicks_last_7d`/`click_*`) |
| README và báo cáo | Đang làm | Đã cập nhật `README.md` (thêm `cohort_stats.json`), chạy lại `scripts/make_report_tables.py` xuất `report/so_lieu_bao_cao.md` kèm bảng kiểm toán trước/sau; còn hoàn thiện file báo cáo Word/PDF |
| Slide và chuẩn bị vấn đáp | Chưa làm | Thực hiện sau khi hoàn tất báo cáo |

## 2. Đã làm được gì (theo 8 bước trong `notebook.ipynb`)

- **Bước 1 – Bức tranh tổng thể:** Xác định bài toán phân loại nhị phân (lớp dương = *Thôi học*), chỉ số đánh giá (Confusion Matrix, Accuracy, Precision, Recall, F1) và 2 mô hình nền tại các mốc `D = 14, 28, 56, 84`.
  - Kết quả: `artifacts/tables/baseline_metrics.csv`
- **Bước 2 – Lấy dữ liệu:** Đọc 7 bảng OULAD (`studentVle.csv` đọc theo chunk, lọc trước khoảng `[0, 84]`), thống kê kích thước và tỉ lệ thiếu.
  - Kết quả: `artifacts/tables/data_overview.csv`
- **Bước 3 – Khám phá dữ liệu:** Phân tích phân bố ngày hủy đăng ký, tỉ lệ thôi học theo học vấn/IMD/nhóm tuổi/học phần; dựng đặc trưng theo từng mốc `D` (lưu cache vào `cache/`); giảm chiều PCA; phân cụm K-Means bằng quy tắc khuỷu tay và lập hồ sơ cụm.
  - Kết quả: `artifacts/figures/step3_withdraw_timing.png`, `step3_dropout_education.png`, `step3_dropout_imd.png`, `step3_dropout_age.png`, `step3_dropout_module.png`, `step3_pca_variance.png`, `step3_pca_2d.png`, `step3_kmeans_elbow.png`, `artifacts/tables/cluster_profiles.csv`
- **Bước 4 – Chuẩn bị dữ liệu:** Chia train/test 80/20 theo `id_student` (`GroupShuffleSplit`), thiết lập `ColumnTransformer` tiền xử lý, chạy bảng kiểm tra chống rò rỉ dữ liệu và thống kê cân bằng lớp.
  - Kết quả: `artifacts/tables/leakage_check.csv`, `artifacts/figures/step4_class_balance.png`
- **Bước 5 – Chọn mô hình (tại `D = 28`):** So sánh công bằng 6 mô hình slide + `XGBoost` + `Stacking` bằng `GroupKFold` (3-fold) trên tập train với ngưỡng tối ưu trên OOF gộp và `PR-AUC`.
  - Kết quả: `artifacts/tables/model_comparison.csv`, `artifacts/figures/step5_model_comparison.png`
- **Bước 6 – Quy tắc chọn mô hình, ngưỡng OOF & hiệu chỉnh (tại `D = 28`):** Chọn mô hình triển khai theo quy tắc trên CV F1, chọn ngưỡng quyết định OOF (kèm đối chứng `Gradient Boosting` slide), fit cả `IsotonicRegression` và `SigmoidCalibrator` trên OOF tập train.
  - Kết quả: `artifacts/models/best_model.joblib`
- **Bước 7 – Trình bày & Đánh giá trên tập test:** Đánh giá 1 lần trên test cho từng mốc `D`, so sánh với mô hình nền và bản cơ sở (`baseline_slide/`) qua Bootstrap ghép cặp 1,000 lần, đối chiếu hiệu chỉnh 10 nhóm decile (`calibration_deciles.csv`), thí nghiệm ablation với mô hình triển khai, phân tích lỗi FN vs TP, bảng cảnh báo top-k%, mức rủi ro theo phân vị 70/90, khái quát theo năm học (2013 → 2014), độ quan trọng đặc trưng, sơ đồ cây quyết định và thống kê theo nhóm.
  - Kết quả: `artifacts/tables/evaluation_results.csv`, `upgrade_vs_baseline.csv`, `calibration_deciles.csv`, `ablation.csv`, `top_k_alerts.csv`, `results_by_deadline.csv`, `results_by_year.csv`, `feature_importance.csv`, `results_by_group.csv`, `artifacts/figures/step7_*.png`
- **Bước 8 – Triển khai & Tổng kết:** Lưu `calibrator.joblib`, `kmeans.joblib`, `preprocessor.joblib`, `summary.json`, `defaults_median.json`, `feature_names.txt`, 300 mẫu `sample_students.csv`, vẽ hình tổng kết 4 ô.
  - Kết quả: `artifacts/models/calibrator.joblib`, `artifacts/models/kmeans.joblib`, `artifacts/models/preprocessor.joblib`, `artifacts/summary.json`, `artifacts/defaults_median.json`, `artifacts/feature_names.txt`, `artifacts/sample_students.csv`, `artifacts/figures/step8_summary_figure.png`

## 3. Các quyết định đã chốt và lý do

- **Giai đoạn 1 (mốc `baseline_slide`) chỉ dùng thuật toán trong slide môn học:** Đảm bảo đúng phạm vi giáo trình (`GaussianNB`, `KNeighborsClassifier`, `DecisionTreeClassifier`, `LinearSVC`, `RandomForestClassifier`, `GradientBoostingClassifier`, `KMeans`, `PCA`), không dùng Deep Learning hay các thư viện ngoài ở mốc cơ sở.
- **Mốc thời gian `D = 14, 28, 56, 84` (triển khai `D = 28`):** Theo tài liệu OULAD, phản ánh các tuần học đầu khóa (2, 4, 8, 12 tuần) để cân bằng giữa tính sớm của cảnh báo và đủ tín hiệu hành vi.
- **Chia train/test và CV theo `id_student` (`GroupShuffleSplit`, `GroupKFold`):** Một sinh viên có thể đăng ký nhiều học phần; tách theo `id_student` để tránh rò rỉ dữ liệu cùng sinh viên giữa train và test/validation.
- **Chống rò rỉ theo mốc thời gian:** Cắt mọi bảng (`studentVle`, `studentAssessment`, `studentRegistration`) theo mốc `D` trước khi tổng hợp đặc trưng; loại sinh viên đã hủy đăng ký trước/tại `D`; loại bài `is_banked == 1` nộp sau `D`; không đưa `final_result` và `date_unregistration` vào đặc trưng; chỉ fit scaler/encoder/K-Means trên train.
- **Xử lý lệch lớp bằng `class_weight="balanced"` / `sample_weight`:** Không dùng SMOTE (ngoài phạm vi thư viện cho phép), giữ phân phối dữ liệu gốc và tăng trọng số lớp thiểu số (*Thôi học*) khi huấn luyện.
- **Quyết định hướng nâng cấp (sau mốc `baseline_slide`):** Giảng viên cho phép dùng thuật toán ngoài giáo trình miễn thuần machine learning (không deep learning). Hướng mới: MỘT dự án duy nhất dùng `XGBoost` để nâng hiệu năng, kết hợp với các thuật toán trong slide bằng `Stacking` (chương 6); ứng dụng là công cụ dự đoán đơn giản (nhập thông số, nhận dự đoán), không có giao diện so sánh. Bản cơ sở được giữ làm mốc đối chiếu qua tag `baseline_slide` và thư mục `baseline_slide/`.

## 4. Việc tiếp theo

1. Chốt các thay đổi Giai đoạn B–C (hoặc xử lý bổ sung B7 nếu có) và ghi mốc tag lên GitHub theo quy trình.
2. Hoàn thiện báo cáo Word/PDF từ số liệu trong `report/so_lieu_bao_cao.md`.
3. Chuẩn bị slide thuyết trình và bộ câu hỏi vấn đáp.

## 5. Nhật ký

- `2026-11-25` | Hoàn tất tái cấu trúc `notebook.ipynb` theo 8 bước chương 2, chuẩn hóa cấu trúc thư mục `artifacts/` (`models/`, `tables/`, `figures/`) và `cache/`, chạy lại toàn bộ notebook không lỗi, kiểm tra 50/50 file qua `check_project.py` và kiểm tra `app.py` ở chế độ headless.
- `2026-11-25` | Thiết lập `.gitignore`, viết `README.md` và `PROGRESS.md`, tổ chức commit theo từng mốc và chuẩn bị đẩy lên GitHub.
- `2026-12-01` | Chốt mốc bản cơ sở chỉ dùng thuật toán trong slide đã kiểm tra (`notebook.ipynb`, `app.py`, `artifacts/`, `baseline_slide/`), cập nhật `PROGRESS.md` và gắn tag `baseline_slide` trước khi mở nhánh `nang-cao`.
- `2026-12-02` | Nâng cấp `notebook.ipynb` trên nhánh `nang-cao`: thử nghiệm nhóm đặc trưng Xu hướng theo thời gian, so sánh công bằng 8 mô hình (6 slide + `XGBoost` + `Stacking`), kiểm định Bootstrap ghép cặp và hiệu chỉnh xác suất.
- `2026-12-10` | Lập `docs/bao_cao_hien_trang.md`, commit chốt mốc `moc-nang-cap-notebook` và `moc-ung-dung-v1`; thêm `SigmoidCalibrator` (hiệu chỉnh mượt), thu gọn `app.py` còn 1 trang kèm `form_fidelity.csv` và khoảng p99, tạo `scripts/make_report_tables.py`, xuất `report/so_lieu_bao_cao.md`, cập nhật `README.md` và `PROGRESS.md`.
- `2026-12-10` | Rà soát lại bảng tiến độ đúng thực tế (ghi `Đã hủy` cho việc thêm tab Kết quả nghiên cứu, đánh dấu `Sửa phản ứng thanh trượt` = `Đang làm`) và bắt đầu bước khắc phục B7.
- `2026-12-10` | Hoàn tất B7: kiểm toán trước (`slider_audit_truoc.csv`), xuất `cohort_stats.json`, cập nhật `app.py` tự tính 3 đặc trưng tương đối, kiểm toán sau (`slider_audit_sau.csv`, `form_fidelity.csv`), cập nhật `README.md` và `report/so_lieu_bao_cao.md`.

## 6. Quy trình duy trì từ nay

Mỗi khi hoàn thành một bước mới trong dự án:
1. Cập nhật bảng trạng thái và thêm dòng mới vào mục **Nhật ký** trong `PROGRESS.md` (theo ngày thực tế).
2. Tạo commit riêng cho bước đó với tiền tố `[Buoc-N]` (không gộp nhiều bước vào một commit).
3. Push lên GitHub (`git push`) sau khi đã kiểm tra kỹ thay đổi bằng `git status` và `git diff`.
