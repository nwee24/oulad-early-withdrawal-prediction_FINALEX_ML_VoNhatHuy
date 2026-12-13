"""Kiểm tra toàn bộ file mà notebook.ipynb và app.py cần đều tồn tại."""
from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset"
ART_DIR = BASE_DIR / "artifacts"
MODEL_DIR = ART_DIR / "models"
TABLE_DIR = ART_DIR / "tables"
FIG_DIR = ART_DIR / "figures"
CACHE_DIR = BASE_DIR / "cache"

REQUIRED_FILES = [
    BASE_DIR / "notebook.ipynb",
    BASE_DIR / "app.py",
    BASE_DIR / "custom_transformers.py",
    BASE_DIR / "requirements.txt",
    BASE_DIR / "README.md",
    # Dataset (7 bảng OULAD)
    DATA_DIR / "courses.csv",
    DATA_DIR / "assessments.csv",
    DATA_DIR / "studentInfo.csv",
    DATA_DIR / "studentRegistration.csv",
    DATA_DIR / "studentAssessment.csv",
    DATA_DIR / "studentVle.csv",
    DATA_DIR / "vle.csv",
    # Cache đặc trưng
    CACHE_DIR / "features_D14.pkl",
    CACHE_DIR / "features_D28.pkl",
    CACHE_DIR / "features_D56.pkl",
    CACHE_DIR / "features_D84.pkl",
    # Artifacts gốc
    ART_DIR / "summary.json",
    ART_DIR / "cohort_stats.json",
    ART_DIR / "defaults_median.json",
    ART_DIR / "feature_names.txt",
    ART_DIR / "sample_students.csv",
    # Models
    MODEL_DIR / "best_model.joblib",
    MODEL_DIR / "calibrator.joblib",
    MODEL_DIR / "kmeans.joblib",
    MODEL_DIR / "preprocessor.joblib",
    # Tables
    TABLE_DIR / "data_overview.csv",
    TABLE_DIR / "leakage_check.csv",
    TABLE_DIR / "baseline_metrics.csv",
    TABLE_DIR / "cluster_profiles.csv",
    TABLE_DIR / "ablation.csv",
    TABLE_DIR / "evaluation_results.csv",
    TABLE_DIR / "top_k_alerts.csv",
    TABLE_DIR / "results_by_deadline.csv",
    TABLE_DIR / "results_by_year.csv",
    TABLE_DIR / "feature_importance.csv",
    TABLE_DIR / "results_by_group.csv",
    TABLE_DIR / "calibration_deciles.csv",
    TABLE_DIR / "upgrade_vs_baseline.csv",
    TABLE_DIR / "form_fidelity.csv",
    TABLE_DIR / "slider_audit_truoc.csv",
    TABLE_DIR / "slider_audit_sau.csv",
    TABLE_DIR / "data_quality_audit.csv",
    TABLE_DIR / "eda_descriptive_stats.csv",
    TABLE_DIR / "eda_stat_tests_num.csv",
    TABLE_DIR / "eda_stat_tests_cat.csv",
    TABLE_DIR / "knn_distance_comparison.csv",
    TABLE_DIR / "business_strategy.csv",
    # Figures
    FIG_DIR / "step3_withdraw_timing.png",
    FIG_DIR / "step3_dropout_education.png",
    FIG_DIR / "step3_dropout_imd.png",
    FIG_DIR / "step3_dropout_age.png",
    FIG_DIR / "step3_dropout_module.png",
    FIG_DIR / "step3_pca_variance.png",
    FIG_DIR / "step3_pca_2d.png",
    FIG_DIR / "step3_kmeans_elbow.png",
    FIG_DIR / "step3_eda_boxplots.png",
    FIG_DIR / "step3_correlation_heatmap.png",
    FIG_DIR / "step4_class_balance.png",
    FIG_DIR / "step5_model_comparison.png",
    FIG_DIR / "step7_confusion_matrices.png",
    FIG_DIR / "step7_risk_levels.png",
    FIG_DIR / "step7_metrics_by_deadline.png",
    FIG_DIR / "step7_feature_importance.png",
    FIG_DIR / "step7_decision_tree.png",
    FIG_DIR / "step8_summary_figure.png",
]


def main() -> int:
    missing = 0
    for path in REQUIRED_FILES:
        rel = path.relative_to(BASE_DIR)
        if path.exists() and path.stat().st_size > 0:
            print(f"[OK]      {rel}")
        else:
            print(f"[MISSING] {rel}")
            missing += 1
    print(f"\nTổng kết: {len(REQUIRED_FILES) - missing}/{len(REQUIRED_FILES)} file hợp lệ.")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
