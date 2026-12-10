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
