# -*- coding: utf-8 -*-
"""Đọc artifacts/summary.json và artifacts/tables/*.csv để xuất report/so_lieu_bao_cao.md."""
import json
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
ART_DIR = BASE_DIR / "artifacts"
TABLE_DIR = ART_DIR / "tables"
REPORT_DIR = BASE_DIR / "report"
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def df_to_md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    int_cols = {c for c in cols if pd.api.types.is_integer_dtype(df[c])}
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            val = r[c]
            if c in int_cols:
                cells.append(str(int(val)))
            elif isinstance(val, (float,)):
                cells.append(f"{val:.4f}" if abs(val) < 100 else f"{val:.2f}")
            else:
                cells.append(str(val))
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, sep] + rows)


def read_csv_md(filename: str) -> str:
    p = TABLE_DIR / filename
    if not p.exists():
        return f"> Thiếu file `{p.relative_to(BASE_DIR)}`."
    return df_to_md(pd.read_csv(p))


def main() -> None:
    summary = json.loads((ART_DIR / "summary.json").read_text(encoding="utf-8"))
    rb = summary.get("risk_bands", {})
    cal = summary.get("calibration", {})
    sv = summary.get("so_voi_co_so", {})
    so_sv = rb.get("so_sinh_vien", {})

    risk_df = pd.DataFrame([
        {
            "Mức rủi ro": "Thấp",
            "Ngưỡng điểm thô": f"< {rb.get('nguong_trung_binh')}",
            "Số sinh viên": so_sv.get("thap"),
            "Tỉ lệ thôi học thực tế": rb.get("thap"),
        },
        {
            "Mức rủi ro": "Trung bình",
            "Ngưỡng điểm thô": f"[{rb.get('nguong_trung_binh')}, {rb.get('nguong_cao')})",
            "Số sinh viên": so_sv.get("trung_binh"),
            "Tỉ lệ thôi học thực tế": rb.get("trung_binh"),
        },
        {
            "Mức rủi ro": "Cao",
            "Ngưỡng điểm thô": f">= {rb.get('nguong_cao')}",
            "Số sinh viên": so_sv.get("cao"),
            "Tỉ lệ thôi học thực tế": rb.get("cao"),
        },
    ])

    ci_df = pd.DataFrame([
        {
            "Phép so sánh tại D=" + str(summary.get("deploy_D")): "Nâng cấp vs Cơ sở (GB slide, ngưỡng 0.5)",
            "F1 đối chiếu": sv.get("f1_co_so_D28"),
            "F1 nâng cấp": sv.get("f1_nang_cap_D28"),
            "Chênh lệch ΔF1": sv.get("chenh_lech_f1"),
            "95% CI thấp": sv.get("ci_95_thap"),
            "95% CI cao": sv.get("ci_95_cao"),
            "Có ý nghĩa thống kê": sv.get("co_y_nghia_thong_ke"),
        },
        {
            "Phép so sánh tại D=" + str(summary.get("deploy_D")): "Nâng cấp vs Đối chứng (GB slide, ngưỡng OOF)",
            "F1 đối chiếu": sv.get("f1_doi_chung_D28"),
            "F1 nâng cấp": sv.get("f1_nang_cap_D28"),
            "Chênh lệch ΔF1": sv.get("chenh_lech_f1_doi_chung"),
            "95% CI thấp": sv.get("ci_95_thap_doi_chung"),
            "95% CI cao": sv.get("ci_95_cao_doi_chung"),
            "Có ý nghĩa thống kê": sv.get("co_y_nghia_thong_ke_doi_chung"),
        },
    ])

    cal_sum_df = pd.DataFrame([{
        "Loại hiệu chỉnh": cal.get("loai_hieu_chinh"),
        "MAE 10 nhóm": cal.get("sai_so_10_nhom"),
        "Số giá trị khác nhau (4 số lẻ)": cal.get("so_gia_tri_khac_nhau"),
        "XS dự đoán TB (test)": cal.get("xac_suat_du_doan_tb"),
        "Tỉ lệ thôi học thực tế (test)": cal.get("ti_le_thoi_hoc_thuc_te"),
        "File calibrator": cal.get("file_calibrator"),
    }])

    sections = [
        "# Số liệu tổng hợp phục vụ báo cáo",
        "",
        "*(Tài liệu được sinh tự động từ `artifacts/summary.json` và `artifacts/tables/*.csv` bởi `scripts/make_report_tables.py`.)*",
        "",
        "## Tổng quan cấu hình & kết quả triển khai",
        f"- **Mô hình triển khai:** `{summary.get('best_model')}` | **Mốc triển khai D:** `{summary.get('deploy_D')}` ngày | **Ngưỡng quyết định OOF:** `{summary.get('nguong_quyet_dinh')}`",
        f"- **Cross-Validation (`{summary.get('cv_folds')}`-fold GroupKFold):** `cv_f1 = {summary.get('cv_f1')} ± {summary.get('cv_f1_std')}`, `cv_pr_auc = {summary.get('cv_pr_auc')} ± {summary.get('cv_pr_auc_std')}`",
        f"- **Tập kiểm tra (`D = {summary.get('deploy_D')}`):** `test_f1 = {summary.get('test_f1')}`, `test_precision = {summary.get('test_precision')}`, `test_recall = {summary.get('test_recall')}`, `test_accuracy = {summary.get('test_accuracy')}`",
        "",
        "## 1. Mô hình nền (`baseline_metrics.csv`)",
        read_csv_md("baseline_metrics.csv"),
        "",
        "## 2. So sánh các mô hình (`model_comparison.csv`)",
        read_csv_md("model_comparison.csv"),
        "",
        "## 3. Thí nghiệm nhóm đặc trưng (`ablation.csv`)",
        read_csv_md("ablation.csv"),
        "",
        "## 4. Kết quả theo mốc thời gian D (`results_by_deadline.csv`)",
        read_csv_md("results_by_deadline.csv"),
        "",
        "## 5. Bảng cảnh báo Top-k% (`top_k_alerts.csv`)",
        read_csv_md("top_k_alerts.csv"),
        "",
        "## 6. Mức rủi ro theo phân vị 70/90 điểm thô (`summary.json -> risk_bands`)",
        f"- **Tỉ lệ thôi học chung tập test:** `{rb.get('ti_le_thoi_hoc_chung')}`",
        df_to_md(risk_df),
        "",
        "## 7. Hiệu chỉnh xác suất & bảng 10 nhóm Decile (`calibration_deciles.csv`)",
        df_to_md(cal_sum_df),
        "",
        read_csv_md("calibration_deciles.csv"),
        "",
        "## 8. So với bản cơ sở và đối chứng kèm khoảng tin cậy Bootstrap (`upgrade_vs_baseline.csv` & `summary.json`)",
        df_to_md(ci_df),
        "",
        read_csv_md("upgrade_vs_baseline.csv"),
        "",
        "## 9. Kiểm tra chống rò rỉ dữ liệu (`leakage_check.csv`)",
        read_csv_md("leakage_check.csv"),
        "",
        "## 10. Độ trung thực của form nhập liệu (`form_fidelity.csv`)",
        read_csv_md("form_fidelity.csv"),
        "",
        "## 11. Kiểm toán phản ứng thanh trượt (`slider_audit_truoc.csv` & `slider_audit_sau.csv`)",
        "### Trước khi sửa (đặc trưng tương đối độc lập)",
        read_csv_md("slider_audit_truoc.csv"),
        "",
        "### Sau khi sửa (tự động tính đặc trưng tương đối từ `cohort_stats.json`)",
        read_csv_md("slider_audit_sau.csv"),
        "",
        "## 12. Kiểm toán chất lượng dữ liệu gốc (`data_quality_audit.csv`)",
        read_csv_md("data_quality_audit.csv"),
        "",
        "## 13. Thống kê mô tả EDA (`eda_descriptive_stats.csv`)",
        read_csv_md("eda_descriptive_stats.csv"),
        "",
        "## 14. Tương quan & Kiểm định giả thuyết Mann-Whitney U (`eda_stat_tests_num.csv`)",
        read_csv_md("eda_stat_tests_num.csv"),
        "",
        "## 15. Kiểm định Chi-square biến phân loại (`eda_stat_tests_cat.csv`)",
        read_csv_md("eda_stat_tests_cat.csv"),
        "",
        "## 16. Đối chiếu khoảng cách cho KNN (`knn_distance_comparison.csv`)",
        read_csv_md("knn_distance_comparison.csv"),
        "",
        "## 17. Chiến lược giữ chân sinh viên & Tối ưu chi phí (`business_strategy.csv`)",
        read_csv_md("business_strategy.csv"),
        "",
    ]

    out_path = REPORT_DIR / "so_lieu_bao_cao.md"
    out_path.write_text("\n".join(sections), encoding="utf-8")
    print(f"[OK] Đã xuất {out_path.relative_to(BASE_DIR)} ({out_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
