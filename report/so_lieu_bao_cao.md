# Số liệu tổng hợp phục vụ báo cáo

*(Tài liệu được sinh tự động từ `artifacts/summary.json` và `artifacts/tables/*.csv` bởi `scripts/make_report_tables.py`.)*

## Tổng quan cấu hình & kết quả triển khai
- **Mô hình triển khai:** `Stacking` | **Mốc triển khai D:** `28` ngày | **Ngưỡng quyết định OOF:** `0.2135`
- **Cross-Validation (`3`-fold GroupKFold):** `cv_f1 = 0.4237 ± 0.0128`, `cv_pr_auc = 0.3867 ± 0.0188`
- **Tập kiểm tra (`D = 28`):** `test_f1 = 0.4205`, `test_precision = 0.3358`, `test_recall = 0.5624`, `test_accuracy = 0.7242`

## 1. Mô hình nền (`baseline_metrics.csv`)
| D | Mô hình | N_test | N_thoi | Tỉ lệ thôi học | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 14 | Đoán không ai thôi học | 5596 | 1092 | 0.1951 | 0.8049 | 0.0000 | 0.0000 | 0.0000 |
| 14 | Đoán tất cả thôi học | 5596 | 1092 | 0.1951 | 0.1951 | 0.1951 | 1.0000 | 0.3266 |
| 28 | Đoán không ai thôi học | 5496 | 978 | 0.1779 | 0.8221 | 0.0000 | 0.0000 | 0.0000 |
| 28 | Đoán tất cả thôi học | 5496 | 978 | 0.1779 | 0.1779 | 0.1779 | 1.0000 | 0.3021 |
| 56 | Đoán không ai thôi học | 5269 | 805 | 0.1528 | 0.8472 | 0.0000 | 0.0000 | 0.0000 |
| 56 | Đoán tất cả thôi học | 5269 | 805 | 0.1528 | 0.1528 | 0.1528 | 1.0000 | 0.2651 |
| 84 | Đoán không ai thôi học | 5113 | 621 | 0.1215 | 0.8785 | 0.0000 | 0.0000 | 0.0000 |
| 84 | Đoán tất cả thôi học | 5113 | 621 | 0.1215 | 0.1215 | 0.1215 | 1.0000 | 0.2166 |

## 2. So sánh các mô hình (`model_comparison.csv`)
| mô hình | loại | cv_f1_mean | cv_f1_std | cv_pr_auc_mean | cv_pr_auc_std | tham số tốt nhất |
| --- | --- | --- | --- | --- | --- | --- |
| Stacking | mới | 0.4237 | 0.0128 | 0.3867 | 0.0188 | base=[XGBoost, RF, LinearSVC], meta=LogisticRegression(L2, no class_weight) |
| SVM tuyến tính | slide | 0.4191 | 0.0096 | 0.3762 | 0.0167 | {'clf__C': 0.01} |
| XGBoost | mới | 0.4187 | 0.0147 | 0.3843 | 0.0222 | {'clf__subsample': 0.9, 'clf__reg_lambda': 2.0, 'clf__n_estimators': 100, 'clf__min_child_weight': 1, 'clf__max_depth': 3, 'clf__learning_rate': 0.1, 'clf__colsample_bytree': 0.7} |
| Gradient Boosting | slide | 0.4136 | 0.0106 | 0.3813 | 0.0164 | {'clf__n_estimators': 80, 'clf__max_depth': 5, 'clf__learning_rate': 0.1} |
| Rừng ngẫu nhiên | slide | 0.4102 | 0.0182 | 0.3752 | 0.0200 | {'clf__max_depth': 8, 'clf__min_samples_leaf': 30, 'clf__n_estimators': 100} |
| Cây quyết định | slide | 0.3886 | 0.0125 | 0.3311 | 0.0157 | {'clf__max_depth': 6, 'clf__min_samples_leaf': 50} |
| KNN | slide | 0.3684 | 0.0106 | 0.3175 | 0.0073 | {'clf__n_neighbors': 15} |
| Naive Bayes | slide | 0.3448 | 0.0158 | 0.2799 | 0.0147 | {'priors': [0.5, 0.5]} |

## 3. Thí nghiệm nhóm đặc trưng (`ablation.csv`)
| Nhóm đặc trưng | F1 CV (mean) | F1 CV (std) | F1 test |
| --- | --- | --- | --- |
| Tĩnh | 0.3609 | 0.0088 | 0.3599 |
| Tĩnh + Hành vi VLE | 0.3891 | 0.0082 | 0.3938 |
| Tất cả | 0.4238 | 0.0128 | 0.4205 |

## 4. Kết quả theo mốc thời gian D (`results_by_deadline.csv`)
| D | F1 | Precision | Recall | Accuracy |
| --- | --- | --- | --- | --- |
| 14 | 0.4032 | 0.3044 | 0.5971 | 0.6551 |
| 28 | 0.4205 | 0.3358 | 0.5624 | 0.7242 |
| 56 | 0.3882 | 0.3175 | 0.4994 | 0.7595 |
| 84 | 0.3514 | 0.2913 | 0.4428 | 0.8015 |

## 5. Bảng cảnh báo Top-k% (`top_k_alerts.csv`)
| Top % | k sinh viên | Precision@k | Recall@k | Lift |
| --- | --- | --- | --- | --- |
| Top 5% | 274 | 0.5438 | 0.1524 | 3.0560 |
| Top 10% | 549 | 0.4863 | 0.2730 | 2.7328 |
| Top 20% | 1099 | 0.3876 | 0.4356 | 2.1782 |
| Top 30% | 1648 | 0.3343 | 0.5634 | 1.8786 |

## 6. Mức rủi ro theo phân vị 70/90 điểm thô (`summary.json -> risk_bands`)
- **Tỉ lệ thôi học chung tập test:** `0.177948`
| Mức rủi ro | Ngưỡng điểm thô | Số sinh viên | Tỉ lệ thôi học thực tế |
| --- | --- | --- | --- |
| Thấp | < 0.212706 | 3847 | 0.1110 |
| Trung bình | [0.212706, 0.405105) | 1099 | 0.2575 |
| Cao | >= 0.405105 | 550 | 0.4873 |

## 7. Hiệu chỉnh xác suất & bảng 10 nhóm Decile (`calibration_deciles.csv`)
| Loại hiệu chỉnh | MAE 10 nhóm | Số giá trị khác nhau (4 số lẻ) | XS dự đoán TB (test) | Tỉ lệ thôi học thực tế (test) | File calibrator |
| --- | --- | --- | --- | --- | --- |
| sigmoid | 0.0110 | 2807 | 0.1881 | 0.1779 | artifacts/models/calibrator.joblib |

| Nhóm (Decile) | N | Xác suất dự đoán TB | Xác suất Isotonic TB | Xác suất Sigmoid TB | Xác suất hiệu chỉnh TB | Tỉ lệ thôi học thực tế |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 550 | 0.0558 | 0.0504 | 0.0543 | 0.0543 | 0.0436 |
| 2 | 550 | 0.0811 | 0.0801 | 0.0793 | 0.0793 | 0.0782 |
| 3 | 549 | 0.0994 | 0.0980 | 0.0975 | 0.0975 | 0.0874 |
| 4 | 550 | 0.1159 | 0.1156 | 0.1139 | 0.1139 | 0.1109 |
| 5 | 549 | 0.1357 | 0.1314 | 0.1337 | 0.1337 | 0.1184 |
| 6 | 550 | 0.1615 | 0.1584 | 0.1594 | 0.1594 | 0.1564 |
| 7 | 549 | 0.1936 | 0.1965 | 0.1916 | 0.1916 | 0.1821 |
| 8 | 550 | 0.2395 | 0.2429 | 0.2379 | 0.2379 | 0.2273 |
| 9 | 549 | 0.3314 | 0.3185 | 0.3306 | 0.3306 | 0.2878 |
| 10 | 550 | 0.4820 | 0.4882 | 0.4829 | 0.4829 | 0.4873 |

## 8. So với bản cơ sở và đối chứng kèm khoảng tin cậy Bootstrap (`upgrade_vs_baseline.csv` & `summary.json`)
| Phép so sánh tại D=28 | F1 đối chiếu | F1 nâng cấp | Chênh lệch ΔF1 | 95% CI thấp | 95% CI cao | Có ý nghĩa thống kê |
| --- | --- | --- | --- | --- | --- | --- |
| Nâng cấp vs Cơ sở (GB slide, ngưỡng 0.5) | 0.4022 | 0.4205 | 0.0183 | 0.0062 | 0.0317 | True |
| Nâng cấp vs Đối chứng (GB slide, ngưỡng OOF) | 0.4025 | 0.4205 | 0.0180 | 0.0058 | 0.0315 | True |

| D | Phiên bản | N_test | Accuracy | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| 14 | Cơ sở (GB slide, ngưỡng 0.5) | 5596 | 0.6562 | 0.3000 | 0.5714 | 0.3934 |
| 14 | Nâng cấp (Stacking, ngưỡng 0.214) | 5596 | 0.6551 | 0.3044 | 0.5971 | 0.4032 |
| 28 | Cơ sở (GB slide, ngưỡng 0.5) | 5496 | 0.7020 | 0.3127 | 0.5634 | 0.4022 |
| 28 | Đối chứng (GB slide, ngưỡng OOF 0.497) | 5496 | 0.6991 | 0.3112 | 0.5695 | 0.4025 |
| 28 | Nâng cấp (Stacking, ngưỡng 0.214) | 5496 | 0.7242 | 0.3358 | 0.5624 | 0.4205 |
| 56 | Cơ sở (GB slide, ngưỡng 0.5) | 5269 | 0.7100 | 0.2794 | 0.5689 | 0.3748 |
| 56 | Nâng cấp (Stacking, ngưỡng 0.214) | 5269 | 0.7595 | 0.3175 | 0.4994 | 0.3882 |
| 84 | Cơ sở (GB slide, ngưỡng 0.5) | 5113 | 0.7278 | 0.2408 | 0.5765 | 0.3397 |
| 84 | Nâng cấp (Stacking, ngưỡng 0.214) | 5113 | 0.8015 | 0.2913 | 0.4428 | 0.3514 |

## 9. Kiểm tra chống rò rỉ dữ liệu (`leakage_check.csv`)
| Kiểm tra | Giá trị đo | Kết quả |
| --- | --- | --- |
| Không dùng final_result làm đặc trưng | False | Đạt |
| Không dùng date_unregistration làm đặc trưng | False | Đạt |
| [D=14] Không còn SV có date_unregistration≤D | 0 dòng vi phạm | Đạt |
| [D=28] Không còn SV có date_unregistration≤D | 0 dòng vi phạm | Đạt |
| [D=56] Không còn SV có date_unregistration≤D | 0 dòng vi phạm | Đạt |
| [D=84] Không còn SV có date_unregistration≤D | 0 dòng vi phạm | Đạt |
| [D=14] Giao nhau id_student train/test | 0 SV trùng | Đạt |
| [D=28] Giao nhau id_student train/test | 0 SV trùng | Đạt |
| [D=56] Giao nhau id_student train/test | 0 SV trùng | Đạt |
| [D=84] Giao nhau id_student train/test | 0 SV trùng | Đạt |
| [D=14] Max date_submitted được dùng ≤ D | 14 ≤ 14 | Đạt |
| [D=14] Max date studentVle (đặc trưng tuần/khoảng trống) ≤ D | 14 ≤ 14 | Đạt |
| [D=28] Max date_submitted được dùng ≤ D | 28 ≤ 28 | Đạt |
| [D=28] Max date studentVle (đặc trưng tuần/khoảng trống) ≤ D | 28 ≤ 28 | Đạt |
| [D=56] Max date_submitted được dùng ≤ D | 56 ≤ 56 | Đạt |
| [D=56] Max date studentVle (đặc trưng tuần/khoảng trống) ≤ D | 56 ≤ 56 | Đạt |
| [D=84] Max date_submitted được dùng ≤ D | 84 ≤ 84 | Đạt |
| [D=84] Max date studentVle (đặc trưng tuần/khoảng trống) ≤ D | 84 ≤ 84 | Đạt |
| Bài banked có date_submitted>D (tổng các D) → đã loại | 0 dòng đã loại | Đạt |
| K-Means fit trên đúng tập train D=DEPLOY_D | 22019 == 22019 | Đạt |
| Scaler fit trên đúng tập train (n_samples_seen == N_train) | 22019 == 22019 | Đạt |

## 10. Độ trung thực của form nhập liệu (`form_fidelity.csv`)
| N_mau | ti_le_cung_muc_rui_ro | tuong_quan_diem_tho | mae_diem_tho | so_mau_thap_khop | so_mau_trung_binh_khop | so_mau_cao_khop | them_n_late |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 300 | 0.9300 | 0.9684 | 0.0209 | 214 | 41 | 24 | False |

## 11. Kiểm toán phản ứng thanh trượt (`slider_audit_truoc.csv` & `slider_audit_sau.csv`)
### Trước khi sửa (đặc trưng tương đối độc lập)
| thanh_truot | ten_hien_thi | p25 | p75 | ky_vong | ti_le_dung_huong | ti_le_nguoc_huong | ti_le_khong_doi | tb_thay_doi_diem_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| total_clicks | Tổng số click VLE | 84.0000 | 396.00 | Tăng → giảm rủi ro | 0.2900 | 0.7100 | 0.0000 | 0.4484 |
| active_days | Số ngày hoạt động | 6.0000 | 17.0000 | Tăng → giảm rủi ro | 0.0267 | 0.9733 | 0.0000 | 1.8294 |
| clicks_last_7d | Click 7 ngày gần nhất | 4.0000 | 85.0000 | Tăng → giảm rủi ro | 1.0000 | 0.0000 | 0.0000 | -0.7683 |
| last_active_recency | Số ngày từ lần hoạt động cuối | 0.0000 | 4.0000 | Tăng → tăng rủi ro | 0.9567 | 0.0433 | 0.0000 | 0.8765 |
| score_mean | Điểm trung bình | 0.0000 | 84.0000 | Tăng → giảm rủi ro | 0.9200 | 0.0800 | 0.0000 | -3.5890 |
| n_submitted | Số bài đã nộp | 0.0000 | 1.0000 | Tăng → giảm rủi ro | 0.8500 | 0.1500 | 0.0000 | -1.2754 |
| relative_score_z | Điểm tương đối (z-score) | -0.1000 | 0.6600 | Tăng → giảm rủi ro | 1.0000 | 0.0000 | 0.0000 | -6.5513 |
| relative_clicks | Click tương đối so với lớp | 0.5400 | 1.7700 | Tăng → giảm rủi ro | 1.0000 | 0.0000 | 0.0000 | -1.7273 |
| relative_active_days | Ngày HĐ tương đối so với lớp | 0.5700 | 1.5500 | Tăng → giảm rủi ro | 1.0000 | 0.0000 | 0.0000 | -3.3987 |

### Sau khi sửa (tự động tính đặc trưng tương đối từ `cohort_stats.json`)
| thanh_truot | ten_hien_thi | p25 | p75 | ky_vong | ti_le_dung_huong | ti_le_nguoc_huong | ti_le_khong_doi | tb_thay_doi_diem_pct |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| total_clicks | Tổng số click VLE | 84.0000 | 396.00 | Tăng → giảm rủi ro | 0.7167 | 0.2833 | 0.0000 | -0.7718 |
| active_days | Số ngày hoạt động | 6.0000 | 17.0000 | Tăng → giảm rủi ro | 0.9400 | 0.0600 | 0.0000 | -1.9564 |
| clicks_last_7d | Click 7 ngày gần nhất | 4.0000 | 85.0000 | Tăng → giảm rủi ro | 1.0000 | 0.0000 | 0.0000 | -0.7679 |
| last_active_recency | Số ngày từ lần hoạt động cuối | 0.0000 | 4.0000 | Tăng → tăng rủi ro | 0.9567 | 0.0433 | 0.0000 | 0.8768 |
| score_mean | Điểm trung bình | 0.0000 | 84.0000 | Tăng → giảm rủi ro | 1.0000 | 0.0000 | 0.0000 | -21.7541 |
| n_submitted | Số bài đã nộp | 0.0000 | 1.0000 | Tăng → giảm rủi ro | 0.8500 | 0.1500 | 0.0000 | -1.2794 |
| relative_score_z | Điểm tương đối (z-score) | -0.1000 | 0.6600 | Tăng → giảm rủi ro | 1.0000 | 0.0000 | 0.0000 | -6.5513 |
| relative_clicks | Click tương đối so với lớp | 0.5400 | 1.7700 | Tăng → giảm rủi ro | 1.0000 | 0.0000 | 0.0000 | -1.7273 |
| relative_active_days | Ngày HĐ tương đối so với lớp | 0.5700 | 1.5500 | Tăng → giảm rủi ro | 1.0000 | 0.0000 | 0.0000 | -3.3987 |

## 12. Kiểm toán chất lượng dữ liệu gốc (`data_quality_audit.csv`)
| Hạng mục kiểm tra | Số lượng | Chi tiết | Cách xử lý trong pipeline |
| --- | --- | --- | --- |
| Trùng dòng / trùng khóa [courses] | 0 | full_dup=0, key_dup=0 (trên 22 dòng) | Không có bản ghi trùng khóa; studentVle cộng dồn sum_click theo (KEYS, date) |
| Trùng dòng / trùng khóa [assessments] | 0 | full_dup=0, key_dup=0 (trên 206 dòng) | Không có bản ghi trùng khóa; studentVle cộng dồn sum_click theo (KEYS, date) |
| Trùng dòng / trùng khóa [studentInfo] | 0 | full_dup=0, key_dup=0 (trên 32,593 dòng) | Không có bản ghi trùng khóa; studentVle cộng dồn sum_click theo (KEYS, date) |
| Trùng dòng / trùng khóa [studentRegistration] | 0 | full_dup=0, key_dup=0 (trên 32,593 dòng) | Không có bản ghi trùng khóa; studentVle cộng dồn sum_click theo (KEYS, date) |
| Trùng dòng / trùng khóa [studentAssessment] | 0 | full_dup=0, key_dup=0 (trên 173,912 dòng) | Không có bản ghi trùng khóa; studentVle cộng dồn sum_click theo (KEYS, date) |
| Trùng dòng / trùng khóa [vle] | 0 | full_dup=0, key_dup=0 (trên 6,364 dòng) | Không có bản ghi trùng khóa; studentVle cộng dồn sum_click theo (KEYS, date) |
| Giá trị '?' trong imd_band | 1111 | 1111/32593 dòng (3.41%) | Đổi '?' -> NaN ở imd_to_ord(), điền median trên tập Train |
| Giá trị '?' trong date_registration | 45 | 45/32593 dòng | pd.to_numeric(errors='coerce') -> NaN, loại ở lọc <= D hoặc điền median Train |
| Giá trị '?' trong date_unregistration | 22521 | Sinh viên không hủy học phần | Chuyển NaN (hợp lệ: date_unregistration.isna()) |
| Giá trị '?' trong studentAssessment.score | 173 | 173/173912 bài nộp | pd.to_numeric(errors='coerce') -> NaN, bỏ qua khi tính điểm TB |
| Nhãn Withdrawn nhưng thiếu date_unregistration | 93 | 93/32593 lượt đăng ký (0.29%) | Giữ nguyên là thôi học (tỉ lệ rất nhỏ 0.29%), không sửa nhãn |
| Không phải Withdrawn nhưng có date_unregistration | 9 | 9/32593 lượt đăng ký | Giữ nhãn final_result gốc; lọc mốc <= D theo date_unregistration |
| Hủy trước/ngay ngày khai giảng (unreg <= 0) | 3097 | 3097 lượt hủy sớm | Tự động loại khỏi cohort khi yêu cầu date_unregistration > D |
| Đăng ký muộn sau khai giảng (reg > 0) | 234 | 234 lượt | Giữ lại nếu reg <= D và đánh dấu cờ nhị phân late_registration |
| Điểm số ngoài khoảng hợp lệ [0, 100] | 0 | Kiểm tra score < 0 hoặc score > 100 | Không có giá trị lỗi ngoài [0, 100] |

## 13. Thống kê mô tả EDA (`eda_descriptive_stats.csv`)
| Đặc trưng | N | Mean | Median | Std | Q1 | Q3 | IQR | Skewness |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| total_clicks | 27515 | 282.26 | 179.00 | 338.13 | 68.0000 | 376.00 | 308.00 | 3.4440 |
| active_days | 27515 | 10.9540 | 10.0000 | 7.4100 | 5.0000 | 16.0000 | 11.0000 | 0.5280 |
| clicks_last_7d | 27515 | 58.5640 | 25.0000 | 92.4640 | 2.0000 | 77.0000 | 75.0000 | 4.1500 |
| last_active_recency | 27515 | 3.4810 | 2.0000 | 5.0500 | 0.0000 | 4.0000 | 4.0000 | 2.2930 |
| avg_clicks_per_active_day | 27515 | 21.5000 | 18.3750 | 15.9100 | 11.0000 | 28.5000 | 17.5000 | 2.0650 |
| score_mean | 27515 | 53.0100 | 68.0000 | 37.2240 | 0.0000 | 83.0000 | 83.0000 | -0.5010 |
| submission_rate | 27515 | 0.7270 | 1.0000 | 0.4440 | 0.0000 | 1.0000 | 1.0000 | -1.0210 |
| n_submitted | 27515 | 0.7620 | 1.0000 | 0.4960 | 0.0000 | 1.0000 | 1.0000 | -0.3960 |
| date_registration | 27515 | -66.4690 | -53.0000 | 47.5070 | -95.0000 | -29.0000 | 66.0000 | -1.0420 |
| studied_credits | 27515 | 76.3240 | 60.0000 | 38.2410 | 60.0000 | 90.0000 | 30.0000 | 1.7480 |
| imd_band_ord | 27515 | 4.1400 | 4.0000 | 2.8780 | 2.0000 | 7.0000 | 5.0000 | 0.1360 |
| relative_score_z | 27515 | 0.0000 | 0.0930 | 0.9050 | -0.0950 | 0.6190 | 0.7140 | -1.4770 |
| relative_clicks | 27515 | 1.3290 | 0.9510 | 1.6550 | 0.4410 | 1.6920 | 1.2520 | 6.9450 |
| relative_active_days | 27515 | 1.0530 | 1.0000 | 0.7090 | 0.5000 | 1.4670 | 0.9670 | 1.1230 |

## 14. Tương quan & Kiểm định giả thuyết Mann-Whitney U (`eda_stat_tests_num.csv`)
| Đặc trưng | Median (y=0) | Median (y=1) | Spearman r | Pearson r | Mann-Whitney p-value | Khác biệt (p<0.05) |
| --- | --- | --- | --- | --- | --- | --- |
| total_clicks | 188.00 | 144.00 | -0.0791 | -0.0750 | 0.0000 | Có ý nghĩa |
| active_days | 10.0000 | 8.0000 | -0.0889 | -0.0918 | 0.0000 | Có ý nghĩa |
| clicks_last_7d | 27.0000 | 16.0000 | -0.0849 | -0.0715 | 0.0000 | Có ý nghĩa |
| last_active_recency | 1.0000 | 2.0000 | 0.0637 | 0.0573 | 0.0000 | Có ý nghĩa |
| avg_clicks_per_active_day | 18.6670 | 17.1250 | -0.0433 | -0.0383 | 0.0000 | Có ý nghĩa |
| score_mean | 70.0000 | 57.0000 | -0.1149 | -0.0939 | 0.0000 | Có ý nghĩa |
| submission_rate | 1.0000 | 1.0000 | -0.0344 | -0.0328 | 0.0000 | Có ý nghĩa |
| n_submitted | 1.0000 | 1.0000 | -0.0271 | -0.0261 | 0.0000 | Có ý nghĩa |
| date_registration | -52.0000 | -58.0000 | -0.0397 | -0.0461 | 0.0000 | Có ý nghĩa |
| studied_credits | 60.0000 | 60.0000 | 0.0994 | 0.1035 | 0.0000 | Có ý nghĩa |
| imd_band_ord | 4.0000 | 4.0000 | -0.0343 | -0.0345 | 0.0000 | Có ý nghĩa |
| relative_score_z | 0.1710 | 0.0000 | -0.1905 | -0.2184 | 0.0000 | Có ý nghĩa |
| relative_clicks | 1.0070 | 0.7200 | -0.1249 | -0.0895 | 0.0000 | Có ý nghĩa |
| relative_active_days | 1.0000 | 0.7690 | -0.1282 | -0.1263 | 0.0000 | Có ý nghĩa |

## 15. Kiểm định Chi-square biến phân loại (`eda_stat_tests_cat.csv`)
| Biến phân loại | Số nhóm | Chi2 | dof | p-value | Liên quan tới thôi học (p<0.05) |
| --- | --- | --- | --- | --- | --- |
| highest_education | 5 | 202.22 | 4 | 0.0000 | Có ý nghĩa |
| imd_band | 11 | 254.18 | 10 | 0.0000 | Có ý nghĩa |
| age_band | 3 | 38.2800 | 2 | 0.0000 | Có ý nghĩa |
| code_module | 7 | 1024.43 | 6 | 0.0000 | Có ý nghĩa |
| gender | 2 | 5.7300 | 1 | 0.0166 | Có ý nghĩa |
| disability | 2 | 109.12 | 1 | 0.0000 | Có ý nghĩa |

## 16. Đối chiếu khoảng cách cho KNN (`knn_distance_comparison.csv`)
| Cấu hình khoảng cách | Chuẩn hóa thang đo | CV F1 (OOF) | CV F1 std | CV PR-AUC |
| --- | --- | --- | --- | --- |
| Euclidean (p=2) + Có StandardScaler | Có | 0.3684 | 0.0106 | 0.3175 |
| Manhattan (p=1) + Có StandardScaler | Có | 0.3792 | 0.0047 | 0.3239 |
| Cosine + Có StandardScaler | Có | 0.3753 | 0.0105 | 0.3203 |
| Euclidean (p=2) + KHÔNG StandardScaler | Không | 0.3264 | 0.0047 | 0.2334 |

## 17. Chiến lược giữ chân sinh viên & Tối ưu chi phí (`business_strategy.csv`)
| Phân khúc / Kịch bản | Quy mô (trên N_test) | Tỉ lệ thôi học thực tế | Hành động giữ chân đề xuất | Tác động tối ưu chi phí |
| --- | --- | --- | --- | --- |
| Mức Cao (Top 10%: >= 0.405) | 550/5496 (10.0%) | 48.7% (gấp 2.74x TB) | Cố vấn gọi điện / gặp 1-1 ngay trong tuần 4; kiểm tra lý do vắng mặt & bài tập trễ | Tập trung nhân lực tư vấn trực tiếp vào đúng 10% sinh viên rủi ro cao nhất |
| Mức Trung bình (20%: [0.213, 0.405)) | 1099/5496 (20.0%) | 25.8% (gấp 1.45x TB) | Gửi email/thông báo tự động nhắc hạn bài tập, gợi ý tài liệu & giờ trợ giảng | Can thiệp bán tự động chi phí thấp, theo dõi chuyển biến sau 1–2 tuần |
| Mức Thấp (70%: < 0.213) | 3847/5496 (70.0%) | 11.1% | Chỉ theo dõi định kỳ qua hệ thống cảnh báo trên LMS | Giảm 70% khối lượng rà soát thủ công cho đội ngũ cố vấn |
| Ngân sách hẹp: Top 5% (k=274) | 274/5496 (5.0%) | 54.4% (Lift = 3.06x) | Khi chỉ đủ nhân sự gọi 5% lớp, gọi theo danh sách xếp hạng giảm dần trên web | Hiệu quả bắt trúng cao gấp 3.06 lần so với gọi ngẫu nhiên (17.8%) |
| Hành vi Cụm 0 vs Cụm 1 (K-Means) & Top đặc trưng | Cụm 0: 6570 SV train | Cụm 0: 20.8% vs Cụm 1: 13.9% | Kích hoạt thói quen vào LMS sớm cho Cụm 0 (TB 151 click, 6.8 ngày); ưu tiên hỗ trợ dựa trên (relative_score_z, code_module_BBB, weighted_score_mean) | Chuyển từ hỗ trợ dàn trải sang can thiệp đúng điểm nghẽn học tập từng môn |
