# Báo cáo hiện trạng dự án OULAD (`FINALEX`)

- **Thời điểm lập báo cáo:** `2026-12-10`
- **Phạm vi kiểm tra:** Chỉ đọc, kiểm tra lệnh an toàn và chạy thử `app.py` (không sửa code, không chạy lại `notebook.ipynb`, không commit/push).

---

## 1. GIT

- **Nhánh hiện tại (`git branch --show-current`):** `nang-cao`
- **Remote (`git remote -v`):**
  - `origin  https://github.com/nwee24/oulad-early-withdrawal-prediction_FINALEX_ML_VoNhatHuy.git (fetch)`
  - `origin  https://github.com/nwee24/oulad-early-withdrawal-prediction_FINALEX_ML_VoNhatHuy.git (push)`
- **Các nhánh (`git branch -a`):** `main`, `* nang-cao`, `remotes/origin/main`, `remotes/origin/nang-cao`
- **Danh sách tag (`git tag -l --format=...`):**
  - `baseline_slide | b416107e | 2026-12-01 19:45:26 +0700`
  - `moc-1-notebook | 3db01a2d | 2026-11-25 16:45:56 +0700`
  - `moc-2-ung-dung-ban-dau | e949c00a | 2026-11-25 16:45:56 +0700`
- **Đối chiếu tag theo kế hoạch:**
  - `baseline_slide`: **Có** (tại `b416107e`).
  - `moc-nang-cap-notebook`: **Chưa có**.
  - `moc-ung-dung`: **Chưa có** (chỉ có tag cũ `moc-2-ung-dung-ban-dau`).
- **Các commit gần nhất (`git log --date=short --format="%h %ad %s" -n 15` — tổng cộng đang có 6 commit trong lịch sử nhánh `nang-cao`):**
  1. `b416107e 2026-12-01 [Co-so] Bản chỉ dùng thuật toán trong slide, đã kiểm tra`
  2. `e949c00a 2026-11-25 [Ung dung] Ứng dụng Streamlit bản đầu`
  3. `f9a7844d 2026-11-25 [Ket qua] Bảng và biểu đồ kết quả, summary.json`
  4. `3db01a2d 2026-11-25 [Buoc 1-8] Notebook theo 8 bước chương 2 (đã chạy, có kết quả)`
  5. `810709c2 2026-11-25 [Khung] Cấu trúc dự án, .gitignore, requirements, README, PROGRESS`
  6. `1ab358a3 2026-11-12 Clean repository - ML project for student dropout prediction (OULAD)`
- **Commit chưa push (`git status -sb`):** `## nang-cao...origin/nang-cao` → **0 commit chưa push** trên nhánh `nang-cao`.
- **File đã sửa chưa commit / chưa theo dõi (`git status --short`):**
  - **24 file đã sửa (`M`):** `app.py`, `notebook.ipynb`, `check_project.py`, `requirements.txt`, `artifacts/summary.json`, `artifacts/models/best_model.joblib`, `artifacts/models/kmeans.joblib`, 9 bảng trong `artifacts/tables/` (`ablation.csv`, `evaluation_results.csv`, `feature_importance.csv`, `leakage_check.csv`, `model_comparison.csv`, `results_by_deadline.csv`, `results_by_group.csv`, `results_by_year.csv`, `top_k_alerts.csv`), 8 hình trong `artifacts/figures/` (`step3_pca_2d.png`, `step3_pca_variance.png`, `step5_model_comparison.png`, `step7_confusion_matrices.png`, `step7_feature_importance.png`, `step7_metrics_by_deadline.png`, `step7_risk_levels.png`, `step8_summary_figure.png`).
  - **5 mục chưa theo dõi (`??`):** `artifacts/models/calibrator.joblib`, `artifacts/tables/calibration_deciles.csv`, `artifacts/tables/upgrade_vs_baseline.csv`, `.streamlit/`, `scratch/`.
- **File > 50 MB (loại trừ `venv/`, `dataset/`, `.git/`):** **Không có** (lệnh `Get-ChildItem` lọc `> 50MB` trả về rỗng).

---

## 2. NOTEBOOK VÀ ARTIFACTS

- **Trạng thái [notebook.ipynb](file:///e:/CaNhan/VoNhatHuy_Namba/HOCMAY/Machine%20learning/FINALEX/notebook.ipynb):**
  - Tổng số cell: **33** (21 cell code, 12 cell markdown).
  - Số cell code có output: **21/21**.
  - Số cell báo lỗi (`output_type == "error"`): **0** (`[]`).
  - `LastWriteTime`: `2026-12-02 07:44:54`.
- **Mô hình & bộ hiệu chỉnh hiện tại:**
  - `artifacts/summary.json` (`best_model`): **`Stacking`** (`StackingClassifier` với tầng 1 gồm `XGBoost`, `RandomForestClassifier`, `LinearSVC`; bộ gộp `LogisticRegression` L2). Trong `artifacts/tables/model_comparison.csv` có đủ cả `Stacking` và `XGBoost`.
  - Bộ hiệu chỉnh `artifacts/models/calibrator.joblib`: **`sklearn.isotonic.IsotonicRegression`** (không phải sigmoid).
  - `custom_transformers.py`: chỉ có lớp `ClusterAdder` (dòng 6), **không có** lớp `SigmoidCalibrator`.
- **So sánh `LastWriteTime` của `notebook.ipynb` (`2026-12-02 07:44:54`) với các file trong `artifacts/`:**
  - **Nhận định thực tế:** Toàn bộ 38 file trong `artifacts/` đều được sinh ra trong **cùng một lần chạy notebook từ đầu** (`07:39:12` → `07:44:53`), trước thời điểm `notebook.ipynb` được ghi xuống đĩa ở cuối lần chạy (`07:44:54`) từ 1 giây đến ~5 phút 42 giây. Không có file nào thuộc lần chạy ngày cũ hơn (`2026-11-28` hay `2026-12-01`).
  - **12 file có `LastWriteTime` ≥ `07:44:49` (trong vòng 5 giây trước khi ghi `.ipynb`):** `defaults_median.json` (`07:44:53`), `feature_names.txt` (`07:44:53`), `sample_students.csv` (`07:44:53`), `summary.json` (`07:44:53`), `models/kmeans.joblib` (`07:44:53`), `models/preprocessor.joblib` (`07:44:53`), `tables/results_by_group.csv` (`07:44:53`), `tables/feature_importance.csv` (`07:44:52`), `figures/step7_decision_tree.png` (`07:44:52`), `figures/step8_summary_figure.png` (`07:44:53`), `tables/results_by_year.csv` (`07:44:51`), `figures/step7_feature_importance.png` (`07:44:51`).
  - **26 file có `LastWriteTime` sớm hơn `07:44:49` (nhưng vẫn cùng lần chạy `2026-12-02 07:39:12–07:44:40`):** `data_overview.csv` (`07:39:12`), các hình `step3_*` (`07:39:13–07:39:20`), `cluster_profiles.csv` (`07:39:21`), `baseline_metrics.csv` (`07:39:37`), `step4_class_balance.png` (`07:39:38`), `calibrator.joblib` (`07:42:51`), `model_comparison.csv` (`07:42:51`), `step5_model_comparison.png` (`07:42:51`), `best_model.joblib` (`07:42:56`), `leakage_check.csv` (`07:42:56`), `evaluation_results.csv` (`07:43:11`), `step7_confusion_matrices.png` (`07:43:11`), `upgrade_vs_baseline.csv` (`07:44:07`), `calibration_deciles.csv` (`07:44:11`), `ablation.csv` (`07:44:39`), `top_k_alerts.csv` (`07:44:40`), `results_by_deadline.csv` (`07:44:40`), `step7_metrics_by_deadline.png` (`07:44:40`), `step7_risk_levels.png` (`07:44:40`).
- **Quét từ khóa cấm (`keras`, `torch`, `tensorflow`, `MLPClassifier`, `autogluon`, `autosklearn`, `imblearn`, `optuna`, `shap`):**
  - `notebook.ipynb` (toàn bộ cell code): **`[]`** (0 kết quả).
  - `app.py`: **`[]`** (0 kết quả).
  - `custom_transformers.py`: **`[]`** (0 kết quả).
- **Quét output `notebook.ipynb` tìm `"rõ rệt"`, `"vượt trội"`:**
  - `"vượt trội"`: **0 lần**.
  - `"rõ rệt"`: **1 lần** tại **Cell 27** (`Bước 7.9`): `Kết luận: F1 cao nhất trên test đạt 0.4205 tại D=28; mô hình vượt mô hình nền rõ rệt.`

---

## 3. CÁC HẠNG MỤC CỦA PROMPT 3b

| Hạng mục | Trạng thái | Bằng chứng |
|---|---|---|
| `custom_transformers.py` có `SigmoidCalibrator`? | **Không** | [custom_transformers.py](file:///e:/CaNhan/VoNhatHuy_Namba/HOCMAY/Machine%20learning/FINALEX/custom_transformers.py) (dòng 1–18) chỉ định nghĩa `ClusterAdder`. |
| `artifacts/models/calibrator.joblib` thuộc loại nào? | **IsotonicRegression** | Kiểm tra `joblib.load('artifacts/models/calibrator.joblib')` trả về `<class 'sklearn.isotonic.IsotonicRegression'>`. |
| `summary.json` có khóa `calibration.loai_hieu_chinh`? | **Không** | [summary.json](file:///e:/CaNhan/VoNhatHuy_Namba/HOCMAY/Machine%20learning/FINALEX/artifacts/summary.json) (dòng 26–30) chỉ có `xac_suat_du_doan_tb`, `ti_le_thoi_hoc_thuc_te`, `file_calibrator`. |
| `artifacts/tables/form_fidelity.csv` có tồn tại? | **Không** | `Path('artifacts/tables/form_fidelity.csv').exists()` trả về `False` (không có số liệu tương quan hay tỉ lệ cùng mức rủi ro). |
| `app.py`: nút "Ví dụ mẫu" có lọc để mức rủi ro dòng gốc = mức rủi ro dòng dựng từ ô nhập? | **Không** | `pick_three_sample_indices()` ([app.py](file:///e:/CaNhan/VoNhatHuy_Namba/HOCMAY/Machine%20learning/FINALEX/app.py#L207-L222)) chỉ chọn trung vị theo `P_RAW_SAMPLE` trên dòng gốc, không dựng lại `build_form_row()` để đối chiếu mức rủi ro. |
| `app.py`: có ô nhập `n_late`? | **Không** | `Select-String "n_late" app.py` chỉ khớp dòng 148 trong danh sách `HV_COLS`; không có widget nhập `n_late` trong sidebar. |
| `app.py`: khoảng ô nhập có mở theo phân vị 99? | **Không** | `Select-String "0\.99|quantile" app.py` chỉ khớp phân vị `0.70`, `0.90` của `RISK_LOW`/`RISK_HIGH` (dòng 165–166); các thanh trượt dùng hằng số cố định (`0..1500`, `0..300`, `0..10`, `-300..30`, v.v.). |
| Đã có phép đo tỉ lệ "đứng yên" khi kéo thanh trượt chưa? | **Không** | Không có chuỗi `form_fidelity` hay `đứng yên` trong `app.py` hoặc bảng kết quả nào. *(Quan sát khi chạy thử AppTest: trên mẫu Cao `45.9%`, kéo `inp_clicks=50` và `inp_score=20` đều đứng yên ở `45.9%` do bậc thang của `IsotonicRegression`; trên mẫu Thấp `11.3%`, kéo `inp_clicks=10` đổi thành `10.0%`, sau đó kéo `inp_score=20` về lại `11.3%`.)* |

---

## 4. APP (`app.py`)

- **Kiểm tra cú pháp (`venv\Scripts\python.exe -m py_compile app.py`):** Thoát mã `0` (không lỗi).
- **Chạy headless 15 giây (`streamlit run app.py --server.headless true --server.port 8504`):** Trả về `HTTP_STATUS=200`; log stderr chỉ có `Uvicorn server started on :::8504`, **không có exception**.
- **`streamlit.testing.v1.AppTest`:**
  - Khởi tạo mặc định: `Thấp` (`13.1%`)
  - Bấm 3 nút ví dụ mẫu:
    - `🟢 Thấp` → `Thấp` (`11.3%`)
    - `🟡 T.bình` → `Trung bình` (`28.3%`)
    - `🔴 Cao` → `Cao` (`45.9%`)
  - Đổi 3 thanh trượt chính (từ trạng thái `🔴 Cao` ở `45.9%`):
    - `inp_clicks = 50` → `Cao` (`45.9%`) *(đứng yên)*
    - `inp_score = 20` → `Cao` (`45.9%`) *(đứng yên)*
    - `inp_recency = 25` → `Cao` (`50.0%`)
  - Thử thêm từ `🟢 Thấp` (`11.3%`): `inp_clicks = 10` → `Thấp` (`10.0%`); `inp_score = 20` → `Thấp` (`11.3%`).
- **Đối chiếu 5 sinh viên đầu trong [sample_students.csv](file:///e:/CaNhan/VoNhatHuy_Namba/HOCMAY/Machine%20learning/FINALEX/artifacts/sample_students.csv) (`app.predict_students` vs `calibrator.predict(model.predict_proba(...)[:, 1])`):**
  - `SV 0`: `app=0.364000 | direct=0.364000 | match=True`
  - `SV 1`: `app=0.080925 | direct=0.080925 | match=True`
  - `SV 2`: `app=0.282918 | direct=0.282918 | match=True`
  - `SV 3`: `app=0.364000 | direct=0.364000 | match=True`
  - `SV 4`: `app=0.080925 | direct=0.080925 | match=True`
- **Danh sách con số gõ tay trong [app.py](file:///e:/CaNhan/VoNhatHuy_Namba/HOCMAY/Machine%20learning/FINALEX/app.py) (ngoài hằng số khoảng `[min, max, step]` của ô nhập, chỉ số mảng và chuỗi CSS/HTML):**
  - Dòng 137: `28` (dự phòng cho `DEPLOY_D` nếu thiếu trong `summary.json`).
  - Dòng 160: `[0.15, 0.30, 0.50]` (mảng điểm dự phòng khi `sample_students.csv` rỗng).
  - Dòng 165–166: `0.70`, `0.90` (phân vị dự phòng nếu thiếu `risk_bands` trong `summary.json`).
  - Dòng 227: `179.0` (dự phòng cho `DEFAULT_TOTAL_CLICKS` nếu thiếu `total_clicks` trong `defaults_median.json`).
  - Dòng 243–258: giá trị fallback cho `default_widget_values()` nếu thiếu khóa trong `defaults_median.json` (`0`, `2`, `4`, `60`, `-53`, `179`, `10`, `25`, `0.0`, `1.0`, `1`, `68`).
  - Dòng 416–423: `0.20`, `0.80`, `1.20`, `1.0` (mức biến thiên xấu đi 20% để đo độ nhạy cục bộ).
  - Dòng 545: `100` (giới hạn hiển thị `.head(100)` cho bảng CSV tải lên).
  - Dòng 598: `0.001`, `3` (ngưỡng lọc mức tăng > 0.1 điểm % và lấy tối đa 3 yếu tố).
- **`venv\Scripts\python.exe check_project.py`:** **51/51 file hợp lệ** (thoát mã `0`).

---

## 5. TÀI LIỆU

- **[README.md](file:///e:/CaNhan/VoNhatHuy_Namba/HOCMAY/Machine%20learning/FINALEX/README.md) (`LastWriteTime: 2026-12-01 19:50:38`):**
  - **Hướng dẫn chạy:** Đủ 4 bước:
    1. `python -m venv venv` → `venv\Scripts\activate` → `pip install -r requirements.txt` (lưu ý: `check_project.py` và các script nội bộ dùng venv, lệnh đều đúng chuẩn).
    2. Tải 7 file CSV OULAD từ UCI đặt vào `dataset/` (có nhắc rõ).
    3. Chạy `notebook.ipynb` (**Restart & Run All**) → `python check_project.py`.
    4. `python -m streamlit run app.py`.
  - **Mục Hạn chế & Nguồn trích dẫn:** Có đủ (dòng 58–75, trích dẫn Kuzilek et al. 2017, CC BY 4.0, Pedregosa et al. 2011).
  - **Chỗ còn `[điền]` / `[tôi sẽ tự điền]`:** Dòng 68 (`Giáo trình và slide bài giảng môn học: [điền]`), dòng 80 (`Môn học: [điền]`), dòng 81 (`Lớp: [điền]`), dòng 82 (`Giảng viên hướng dẫn: [điền]`), dòng 86 (`Công cụ hỗ trợ: [tôi sẽ tự điền]`).
  - **Độ lệch nội dung & số liệu:** Không gõ tay con số kết quả (không lệch số với `summary.json`), **nhưng nội dung mô tả bị lỗi thời so với nhánh `nang-cao`**: dòng 9–10 vẫn ghi `"tuyệt đối không dùng ... xgboost"` và chỉ liệt kê 8 thuật toán slide; mục cấu trúc thư mục dòng 20 chưa liệt kê `calibrator.joblib`, chưa nhắc `baseline_slide/`.
- **[PROGRESS.md](file:///e:/CaNhan/VoNhatHuy_Namba/HOCMAY/Machine%20learning/FINALEX/PROGRESS.md) (`LastWriteTime: 2026-12-01 19:44:11`):**
  - **Không khớp thực tế hiện tại** (vẫn ở trạng thái ngày `2026-12-01` trước khi chạy nâng cấp):
    - Dòng 14 ghi `Nâng cấp: XGBoost + Stacking | Đang làm` (thực tế notebook nâng cấp đã chạy xong).
    - Dòng 15 ghi `Ứng dụng dự đoán đơn giản | Chưa làm` (thực tế `app.py` đã thu gọn thành công cụ dự đoán đơn giản).
    - Mục 2 (dòng 29–35) vẫn mô tả Bước 5–8 theo bản cơ sở 6 mô hình slide (`GridSearchCV` RF & `RandomizedSearchCV` GB) thay vì `XGBoost + Stacking + IsotonicRegression`.
    - Mục 4 (dòng 49–51) vẫn còn việc cũ như `"Tiếp tục đồng bộ tab Kết quả nghiên cứu trên app.py"`.
- **[requirements.txt](file:///e:/CaNhan/VoNhatHuy_Namba/HOCMAY/Machine%20learning/FINALEX/requirements.txt):** Đã ghim phiên bản toàn bộ 8 thư viện (`pandas==2.3.3`, `numpy==2.2.6`, `scikit-learn==1.7.2`, `xgboost==3.2.0`, `matplotlib==3.10.9`, `seaborn==0.13.2`, `joblib==1.6.0`, `streamlit==1.65.0`).
- **Thư mục `report/`, file `.docx` và file slide:**
  - Thư mục `report/`: **Không có** (`Test-Path "report"` = `False`).
  - File `.docx` hiện có: chỉ có bản lưu cũ `ban_cu/bao_cao_du_doan_thoi_hoc_oulad.docx` và bản sao `ban_cu/truoc_don_dep/bao_cao_du_doan_thoi_hoc_oulad.docx` (cùng `LastWriteTime: 2026-11-10 09:41:37`, `638,310 B`). Kiểm tra `word/document.xml` bằng `zipfile` thấy còn đầy đủ từ khóa bản cũ: `ROC` (18 lần), `SVM` (14 lần), `0.716` (4 lần), `0,716` (2 lần). **Chưa có file báo cáo mới.**
  - File slide (`.pptx`, `.ppt`, `.pdf`): **Không có**.

---

## 6. KẾT QUẢ CHÍNH (đọc trực tiếp từ `summary.json` và `artifacts/tables/*.csv`)

- **Mô hình triển khai:** `Stacking` (tầng 1: `XGBoost`, `Random Forest`, `LinearSVC`; bộ gộp: `LogisticRegression` L2 không dùng `class_weight`), ngưỡng quyết định out-of-fold = `0.2135`.
- **Mốc triển khai:** `D = 28` ngày (`N_test = 5,496`).
- **Hiệu suất CV (3-fold `GroupKFold`, ngưỡng OOF tối ưu):** `cv_f1 = 0.4237 ± 0.0128`, `cv_pr_auc = 0.3867 ± 0.0188` ([model_comparison.csv](file:///e:/CaNhan/VoNhatHuy_Namba/HOCMAY/Machine%20learning/FINALEX/artifacts/tables/model_comparison.csv)).
- **Hiệu suất trên tập test `D = 28` ([summary.json](file:///e:/CaNhan/VoNhatHuy_Namba/HOCMAY/Machine%20learning/FINALEX/artifacts/summary.json)):** `test_f1 = 0.4205`, `test_precision = 0.3358`, `test_recall = 0.5624`, `test_accuracy = 0.7242`.
- **So với bản cơ sở và đối chứng tại `D = 28` (Bootstrap ghép cặp 1,000 lần, `SEED=42` — [upgrade_vs_baseline.csv](file:///e:/CaNhan/VoNhatHuy_Namba/HOCMAY/Machine%20learning/FINALEX/artifacts/tables/upgrade_vs_baseline.csv) & `summary.json`):**
  - Bản cơ sở (`GB slide`, ngưỡng `0.5`): `F1 = 0.4022` → chênh lệch `ΔF1 = +0.0183`, 95% CI = `[+0.0062, +0.0317]` (`co_y_nghia_thong_ke = true`).
  - Đối chứng (`GB slide`, ngưỡng OOF `0.497`): `F1 = 0.4025` → chênh lệch `ΔF1 = +0.0180`, 95% CI = `[+0.0058, +0.0315]` (`co_y_nghia_thong_ke_doi_chung = true`).
  - Hiệu suất các mốc khác (`Nâng cấp Stacking`, ngưỡng `0.214`): `D=14` (`F1=0.4032`), `D=56` (`F1=0.3882`), `D=84` (`F1=0.3514`).
- **Mức rủi ro (chia theo phân vị 70/90 của ĐIỂM THÔ trên tập test `D=28`):**
  - `Thấp` (`< 0.212706`, `3,847` SV): tỉ lệ thôi học thực tế **`11.10%`** (`0.110996`).
  - `Trung bình` (`0.212706 – 0.405105`, `1,099` SV): tỉ lệ thôi học thực tế **`25.75%`** (`0.257507`).
  - `Cao` (`>= 0.405105`, `550` SV): tỉ lệ thôi học thực tế **`48.73%`** (`0.487273`).
  - Tỉ lệ thôi học chung tập test: **`17.79%`** (`0.177948`).
- **Hiệu chỉnh xác suất (`IsotonicRegression`, [calibration_deciles.csv](file:///e:/CaNhan/VoNhatHuy_Namba/HOCMAY/Machine%20learning/FINALEX/artifacts/tables/calibration_deciles.csv)):**
  - Trên toàn tập test `D = 28`: `xac_suat_du_doan_tb` (sau hiệu chỉnh) = **`0.1880`** so với `ti_le_thoi_hoc_thuc_te` = **`0.1779`**.
  - Theo 10 nhóm decile: tăng đơn điệu từ Decile 1 (`hiệu chỉnh 0.0504` vs `thực tế 0.0436`) đến Decile 10 (`hiệu chỉnh 0.4882` vs `thực tế 0.4873`).

---

## 7. TỔNG HỢP

### 7.1 Bảng tổng hợp theo giai đoạn

| Giai đoạn | Trạng thái | Bằng chứng | Còn thiếu |
|---|---|---|---|
| Bản cơ sở slide | **Hoàn thành** | Tag `baseline_slide` tại `b416107e`, thư mục `baseline_slide/` chứa đủ `evaluation_results.csv`, `model_comparison.csv`, `summary.json`, `README.md`. | Không (đã chốt mốc tham chiếu). |
| Nâng cấp notebook (`XGBoost + Stacking`) | **Hoàn thành** | [notebook.ipynb](file:///e:/CaNhan/VoNhatHuy_Namba/HOCMAY/Machine%20learning/FINALEX/notebook.ipynb) chạy sạch 21/21 cell code, không lỗi; `summary.json`, `model_comparison.csv`, `upgrade_vs_baseline.csv` đầy đủ. | Câu kết luận Cell 27 còn chữ `"rõ rệt"`; chưa gắn tag `moc-nang-cap-notebook` và chưa commit/push lên `nang-cao`. |
| Hiệu chỉnh xác suất | **Một phần** | Đã có `calibrator.joblib` (`IsotonicRegression`) và `calibration_deciles.csv` với xác suất hiệu chỉnh khớp thực tế (`0.1880` vs `0.1779`). | Các hạng mục của Prompt 3b chưa có: `SigmoidCalibrator` trong `custom_transformers.py`, khóa `calibration.loai_hieu_chinh` trong `summary.json`, và xử lý hiện tượng đứng yên bậc thang của Isotonic. |
| App dự đoán | **Một phần** | [app.py](file:///e:/CaNhan/VoNhatHuy_Namba/HOCMAY/Machine%20learning/FINALEX/app.py) thu gọn còn 1 trang, `py_compile` OK, headless HTTP 200, 5 SV khớp `100%` (`diff < 1e-12`). | Chưa có các hạng mục 3b: `form_fidelity.csv`, lọc nút mẫu đảm bảo mức rủi ro dòng dựng == dòng gốc, ô nhập `n_late`, khoảng ô nhập theo phân vị 99, đo tỉ lệ "đứng yên" khi kéo thanh trượt. Chưa gắn tag `moc-ung-dung`. |
| Git và tiến độ | **Một phần** | Nhánh `nang-cao`, remote hợp lệ, tag `baseline_slide` đã push. | 24 file sửa + 5 mục mới chưa commit/push; `PROGRESS.md` lỗi thời so với thực tế; thiếu tag `moc-nang-cap-notebook` và `moc-ung-dung`. |
| README | **Một phần** | [README.md](file:///e:/CaNhan/VoNhatHuy_Namba/HOCMAY/Machine%20learning/FINALEX/README.md) có hướng dẫn chạy, trích dẫn OULAD, hạn chế, không lệch số liệu. | Nội dung dòng 9–10 vẫn ghi cấm `xgboost` và chỉ liệt kê thuật toán slide; dòng 20 thiếu `calibrator.joblib`; còn 5 chỗ `[điền]` / `[tôi sẽ tự điền]`. |
| Báo cáo | **Chưa làm** | `report/` chưa tồn tại; chỉ có bản cũ `ban_cu/bao_cao_du_doan_thoi_hoc_oulad.docx` (`2026-11-10`, còn `ROC`/`SVM`/`0.716`). | Toàn bộ file báo cáo mới khớp bản nâng cấp `Stacking + XGBoost + Isotonic`. |
| Slide | **Chưa làm** | Không tìm thấy file `.pptx`, `.ppt` hay `.pdf` trong thư mục dự án. | Toàn bộ file slide thuyết trình. |
| Bộ câu hỏi vấn đáp | **Chưa làm** | Không tìm thấy tài liệu câu hỏi vấn đáp trong workspace (kiểm tra danh sách file gốc & `ban_cu/`). | Toàn bộ bộ câu hỏi và đáp án bảo vệ. |

### 7.2 Danh sách vấn đề cần xử lý

| Mức | Mô tả vấn đề | File & dòng | Cách sửa đề xuất | Ước lượng |
|---|---|---|---|---|
| **Chặn** | Chưa có báo cáo mới và slide; bản `.docx` duy nhất nằm trong `ban_cu/` (`2026-11-10`) chứa số liệu bản cũ (`ROC`, `SVM`, `0.716`). | `ban_cu/bao_cao_du_doan_thoi_hoc_oulad.docx` (không có `report/` hay `.pptx`). | Tạo báo cáo mới (Word/PDF) và slide theo đúng số liệu bản `nang-cao` (`artifacts/tables/`, `artifacts/figures/`, `baseline_slide/`). | 3–5 giờ |
| **Quan trọng** | `IsotonicRegression` tạo hàm bậc thang khiến xác suất đứng yên khi kéo một số thanh trượt (thử AppTest từ `🔴 Cao`: đổi `inp_clicks=50` và `inp_score=20` vẫn giữ `45.9%`); chưa thực hiện các hạng mục Prompt 3b (`SigmoidCalibrator` hoặc đo tỉ lệ đứng yên, `form_fidelity.csv`, ô nhập `n_late`, lọc nút mẫu theo dòng dựng, mở khoảng theo p99). | `custom_transformers.py`, `notebook.ipynb` (Bước 6, 8), `app.py` (dòng 207–222, 470–514). | Nếu triển khai Prompt 3b: kiểm tra/thêm `SigmoidCalibrator` (Platt scaling) vs Isotonic, thêm `n_late` & khoảng p99 vào `app.py`, xuất `form_fidelity.csv` và đo tỉ lệ đứng yên; nếu giữ Isotonic thì bổ sung test đo tỉ lệ đứng yên và làm rõ trong app. | 45–90 phút |
| **Quan trọng** | `README.md` mô tả sai phạm vi của nhánh `nang-cao` (ghi cấm `xgboost`, thiếu `calibrator.joblib`) và còn 5 chỗ `[điền]` / `[tôi sẽ tự điền]`. | `README.md` (dòng 9–10, 20, 68, 80–82, 86). | Cập nhật `README.md` cho khớp bản `XGBoost + Stacking + IsotonicRegression` (giữ mục đối chiếu `baseline_slide/`) và điền thông tin môn/lớp/giảng viên/công cụ. | 15–20 phút |
| **Quan trọng** | `PROGRESS.md` chưa phản ánh trạng thái sau khi nâng cấp notebook và thu gọn `app.py`; 24 file đã sửa + `calibrator.joblib` + `upgrade_vs_baseline.csv` + `calibration_deciles.csv` chưa commit/push. | `PROGRESS.md` (dòng 14–16, 29–35, 49–51, 56–58); `git status`. | Cập nhật `PROGRESS.md`, commit theo từng mốc (`[Nang-cap-notebook]`, `[Ung-dung]`), gắn tag `moc-nang-cap-notebook`, `moc-ung-dung` và push nhánh `nang-cao`. | 15–20 phút |
| **Nhỏ** | Câu kết luận tự động ở Cell 27 của `notebook.ipynb` vẫn chứa từ `"rõ rệt"` (`"mô hình vượt mô hình nền rõ rệt"`). | `notebook.ipynb` (Cell 27, dòng kết luận Bước 7). | Sửa câu f-string Cell 27 bỏ chữ `"rõ rệt"` để thống nhất văn phong trung thực toàn notebook. | 5 phút |
| **Nhỏ** | Thư mục tạm `scratch/` và `.streamlit/` chưa được xử lý (chưa vào `.gitignore` hoặc chưa dọn trước khi commit). | `.gitignore`, `scratch/`, `.streamlit/`. | Dọn `scratch/` (hoặc thêm vào `.gitignore`) trước khi commit lên `nang-cao`. | 5 phút |

### 7.3 Đề xuất thứ tự làm tiếp (chưa thực hiện)

1. **Quyết định & hoàn thiện Prompt 3b (nếu muốn xử lý triệt để vấn đề thanh trượt đứng yên và độ trung thực form):** Bổ sung `SigmoidCalibrator` hoặc kiểm tra Isotonic vs Sigmoid, thêm `n_late`, mở khoảng thanh trượt theo phân vị 99, lọc 3 nút mẫu, tạo `artifacts/tables/form_fidelity.csv` và sửa bỏ chữ `"rõ rệt"` ở Cell 27; chạy lại `notebook.ipynb` và kiểm tra lại `app.py`.
2. **Cập nhật tài liệu (`README.md`, `PROGRESS.md`) & dọn `scratch/`:** Sửa `README.md` theo nhánh `nang-cao`, điền các chỗ `[điền]`, cập nhật `PROGRESS.md` theo ngày thực tế.
3. **Chốt Git trên nhánh `nang-cao`:** Commit tách nhóm theo đúng quy trình (`notebook.ipynb` + `artifacts/` → tag `moc-nang-cap-notebook`; `app.py` + `check_project.py` → tag `moc-ung-dung`; `README.md` + `PROGRESS.md`) và `git push -u origin nang-cao --tags`.
4. **Hoàn thiện sản phẩm nộp & bảo vệ:** Viết báo cáo mới (tách biệt hoàn toàn với `ban_cu/`), làm slide thuyết trình và soạn bộ câu hỏi vấn đáp bám đúng số liệu `baseline_slide/` vs `artifacts/`.
