# -*- coding: utf-8 -*-
"""
OULAD Student Early Warning System
Công cụ cảnh báo sớm nguy cơ thôi học dành cho bộ phận cố vấn học tập.
"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import streamlit as st
import sklearn
import xgboost

# ------------------------------------------------------------------
# 0. Cấu hình đường dẫn & import custom transformer
# ------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
ART_DIR = BASE_DIR / "artifacts"
MODEL_DIR = ART_DIR / "models"
TABLE_DIR = ART_DIR / "tables"
sys.path.insert(0, str(BASE_DIR))
from custom_transformers import ClusterAdder, SigmoidCalibrator  # noqa: F401

st.set_page_config(
    page_title="Cảnh báo Sớm Thôi học – OULAD",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = (
    "<style>"
    'html, body, [data-testid="stAppViewContainer"] {'
    'font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;'
    "color: #0F172A; background-color: #F8FAFC; font-size: 15px;}"
    ".block-container {padding-top: 1.4rem !important; padding-bottom: 2.5rem !important; max-width: 1180px !important;}"
    '[data-testid="stSidebar"] {background-color: #FFFFFF !important; border-right: 1px solid #E2E8F0;}'
    "</style>"
)
st.markdown(CSS, unsafe_allow_html=True)

# ------------------------------------------------------------------
# 1. Nạp mô hình, bộ hiệu chỉnh & dữ liệu (kiểm tra thiếu file an toàn)
# ------------------------------------------------------------------
@st.cache_resource(show_spinner="Đang nạp mô hình dự đoán…")
def load_model_bundle():
    model_path = MODEL_DIR / "best_model.joblib"
    cal_path = MODEL_DIR / "calibrator.joblib"
    km_path = MODEL_DIR / "kmeans.joblib"

    if not model_path.exists():
        return None, f"Thiếu file mô hình: `{model_path.relative_to(BASE_DIR)}`."
    if not cal_path.exists():
        return None, f"Thiếu file bộ hiệu chỉnh: `{cal_path.relative_to(BASE_DIR)}`."

    try:
        model = joblib.load(model_path)
        calibrator = joblib.load(cal_path)
    except Exception as exc:
        err = (
            f"Không thể nạp `best_model.joblib` / `calibrator.joblib`: {exc} "
            f"(phiên bản đang cài: xgboost=={xgboost.__version__}, scikit-learn=={sklearn.__version__})."
        )
        return None, err

    pre = model.named_steps.get("pre")
    so_cols = list(pre.transformers_[0][2]) if pre is not None else []
    nom_cols = list(pre.transformers_[1][2]) if pre is not None else []

    kmeans = None
    if km_path.exists():
        try:
            kmeans = joblib.load(km_path)
        except Exception:
            kmeans = None

    return (model, calibrator, kmeans, so_cols, nom_cols), None


@st.cache_data(show_spinner=False)
def load_json_safe(path_str):
    p = Path(path_str)
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def load_csv_safe(path_str):
    p = Path(path_str)
    if not p.exists():
        return None
    return pd.read_csv(p)


@st.cache_data(show_spinner=False)
def load_lines_safe(path_str):
    p = Path(path_str)
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def clamp(val, lo, hi):
    return max(lo, min(hi, val))


bundle, load_err = load_model_bundle()
if bundle is None:
    st.warning(load_err or "Không thể khởi tạo mô hình. Vui lòng chạy `notebook.ipynb` trước.")
    st.stop()

MODEL, CALIBRATOR, KMEANS, SO_COLS, NOM_COLS = bundle

SUMMARY = load_json_safe(str(ART_DIR / "summary.json"))
if SUMMARY is None:
    st.warning("Thiếu file `artifacts/summary.json`. Các ngưỡng rủi ro sẽ dùng giá trị dự phòng.")
    SUMMARY = {}

DEFS = load_json_safe(str(ART_DIR / "defaults_median.json"))
if DEFS is None:
    st.warning("Thiếu file `artifacts/defaults_median.json`. Giá trị mặc định của các ô nhập sẽ dùng 0.")
    DEFS = {}

FEAT_NAMES = load_lines_safe(str(ART_DIR / "feature_names.txt")) or (SO_COLS + NOM_COLS)
SAMPLE_STUDENTS = load_csv_safe(str(ART_DIR / "sample_students.csv"))
if SAMPLE_STUDENTS is None:
    st.warning("Thiếu file `artifacts/sample_students.csv`. Ba nút ví dụ mẫu sẽ tạm ẩn.")
    SAMPLE_STUDENTS = pd.DataFrame(columns=SO_COLS + NOM_COLS)

CLUSTER_PROFILES = load_csv_safe(str(TABLE_DIR / "cluster_profiles.csv"))

COHORT_STATS = load_json_safe(str(ART_DIR / "cohort_stats.json"))
if COHORT_STATS is None:
    st.warning("Thiếu file `artifacts/cohort_stats.json`. Các đặc trưng tương đối sẽ dùng giá trị dự phòng.")
    COHORT_STATS = {}

DEPLOY_D = int(SUMMARY.get("deploy_D", SUMMARY.get("best_deadline_D", 28)))
BEST_MODEL_NAME = str(SUMMARY.get("best_model", "Stacking"))

MODULES = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG"]
PRESENTATIONS = ["2013B", "2013J", "2014B", "2014J"]

HV_COLS = [
    "total_clicks", "active_days", "distinct_sites", "avg_clicks_per_active_day",
    "last_active_recency", "forum_clicks", "quiz_clicks", "content_clicks",
    "collab_clicks", "other_clicks", "forum_share", "quiz_share", "content_share",
    "has_vle_activity", "n_assessments_due", "n_submitted", "submission_rate",
    "score_mean", "score_max", "score_min", "n_late", "score_trend_slope",
    "weighted_score_mean", "relative_score_z",
]

# Mức rủi ro & ngưỡng từ summary.json -> risk_bands
_rb = SUMMARY.get("risk_bands", {})
if not _rb or "nguong_trung_binh" not in _rb or "nguong_cao" not in _rb:
    st.warning("Thiếu khóa `risk_bands` (`nguong_trung_binh`, `nguong_cao`) trong `artifacts/summary.json`.")

@st.cache_data(show_spinner=False)
def _sample_raw_scores():
    if SAMPLE_STUDENTS.empty:
        return np.array([0.15, 0.30, 0.50])
    return MODEL.predict_proba(SAMPLE_STUDENTS[SO_COLS + NOM_COLS])[:, 1]


P_RAW_SAMPLE = _sample_raw_scores()
RISK_LOW = float(_rb.get("nguong_trung_binh", np.quantile(P_RAW_SAMPLE, 0.70)))
RISK_HIGH = float(_rb.get("nguong_cao", np.quantile(P_RAW_SAMPLE, 0.90)))
BAND_RATES = {
    k: float(_rb[k]) for k in ("thap", "trung_binh", "cao") if k in _rb
}

CLUSTER_DESC = {}
if CLUSTER_PROFILES is not None and not CLUSTER_PROFILES.empty:
    for _, r in CLUSTER_PROFILES.iterrows():
        cl = int(r.get("Cụm", r.get("cluster", 0)))
        tl = r.get("Tỉ lệ thôi học", r.get("ti_le_thoi_hoc", float("nan")))
        tl_str = f"{tl:.1%}" if pd.notna(tl) else "?"
        CLUSTER_DESC[cl] = f"Cụm {cl} (tỉ lệ thôi học lịch sử: {tl_str})"


# ------------------------------------------------------------------
# 2. Hàm dự đoán & phân tích độ nhạy
# ------------------------------------------------------------------
def predict_students(df_raw):
    """Dự đoán điểm thô, xác suất hiệu chỉnh (Isotonic) và cụm K-Means."""
    p_raw = MODEL.predict_proba(df_raw)[:, 1]
    p_cal = CALIBRATOR.predict(p_raw)
    if KMEANS is not None:
        try:
            X_hv = df_raw[[c for c in HV_COLS if c in df_raw.columns]].fillna(0).values
            clusters = KMEANS.predict(X_hv)
        except Exception:
            clusters = None
    else:
        clusters = None
    return p_raw, p_cal, clusters


def classify_risk(p_raw):
    """Phân mức rủi ro dựa trên ĐIỂM THÔ theo ngưỡng phân vị 70/90."""
    if p_raw < RISK_LOW:
        return "Thấp", "#16A34A", "#DCFCE7", "#15803D", "thap"
    if p_raw < RISK_HIGH:
        return "Trung bình", "#D97706", "#FEF3C7", "#B45309", "trung_binh"
    return "Cao", "#DC2626", "#FEE2E2", "#B91C1C", "cao"


def _widget_bounds():
    """Mở khoảng ô nhập theo phân vị 99 (và 1) của dữ liệu mẫu; số ngày không vượt DEPLOY_D."""
    def _p99_int(col, base_hi, cap=None):
        hi = base_hi
        if not SAMPLE_STUDENTS.empty and col in SAMPLE_STUDENTS.columns:
            val = pd.to_numeric(SAMPLE_STUDENTS[col], errors="coerce").dropna()
            if len(val) > 0:
                hi = max(base_hi, int(np.ceil(float(np.quantile(val, 0.99)))))
        return min(hi, cap) if cap is not None else hi

    def _p99_flt(col, base_hi):
        hi = base_hi
        if not SAMPLE_STUDENTS.empty and col in SAMPLE_STUDENTS.columns:
            val = pd.to_numeric(SAMPLE_STUDENTS[col], errors="coerce").dropna()
            if len(val) > 0:
                hi = max(base_hi, round(float(np.quantile(val, 0.99)), 1))
        return hi

    def _p01_int(col, base_lo):
        lo = base_lo
        if not SAMPLE_STUDENTS.empty and col in SAMPLE_STUDENTS.columns:
            val = pd.to_numeric(SAMPLE_STUDENTS[col], errors="coerce").dropna()
            if len(val) > 0:
                lo = min(base_lo, int(np.floor(float(np.quantile(val, 0.01)))))
        return lo

    def _p01_flt(col, base_lo):
        lo = base_lo
        if not SAMPLE_STUDENTS.empty and col in SAMPLE_STUDENTS.columns:
            val = pd.to_numeric(SAMPLE_STUDENTS[col], errors="coerce").dropna()
            if len(val) > 0:
                lo = min(base_lo, round(float(np.quantile(val, 0.01)), 1))
        return lo

    return {
        "prev_hi": _p99_int("num_of_prev_attempts", 6),
        "credits_hi": _p99_int("studied_credits", 240),
        "reg_lo": _p01_int("date_registration", -300),
        "reg_hi": _p99_int("date_registration", 30),
        "clicks_hi": _p99_int("total_clicks", 1500),
        "active_hi": DEPLOY_D,
        "clicks7_hi": _p99_int("clicks_last_7d", 300),
        "recency_hi": DEPLOY_D,
        "rel_score_lo": _p01_flt("relative_score_z", -3.0),
        "rel_score_hi": _p99_flt("relative_score_z", 3.0),
        "rel_clicks_hi": _p99_flt("relative_clicks", 10.0),
        "rel_active_hi": _p99_flt("relative_active_days", 5.0),
        "due_hi": _p99_int("n_assessments_due", 10),
        "sub_hi": _p99_int("n_submitted", 10),
    }


BOUNDS = _widget_bounds()

DEFAULT_TOTAL_CLICKS = float(DEFS.get("total_clicks", 179.0))
CLICK_BREAKDOWN_KEYS = [
    "forum_clicks", "quiz_clicks", "content_clicks", "collab_clicks", "other_clicks",
    "click_resource", "click_subpage", "click_oucontent", "click_url", "click_forumng",
    "click_quiz", "click_page", "click_oucollaborate", "click_questionnaire", "click_ouwiki",
    "click_dataplus", "click_externalquiz", "click_homepage", "click_glossary",
    "click_ouelluminate", "click_dualpane", "other_activity_clicks",
]

AGE_LABELS = ["Dưới 35", "35-55", "Trên 55"]
EDU_LABELS = ["Chưa có bằng", "Dưới A Level", "A Level/tương đương", "Đại học", "Sau đại học"]


def compute_relative_features(code_module, code_presentation, total_clicks, active_days, score_mean):
    """Tính đặc trưng tương đối theo đúng công thức Cell 9 và thống kê trong cohort_stats.json."""
    by_coh = COHORT_STATS.get("by_cohort", {})
    fb = COHORT_STATS.get("fallback", {})
    st_c = by_coh.get(f"{code_module}__{code_presentation}", fb)
    med_c = float(st_c.get("med_total_clicks", DEFS.get("total_clicks", 179.0)))
    med_a = float(st_c.get("med_active_days", DEFS.get("active_days", 10.0)))
    mean_s = float(st_c.get("mean_score_mean", DEFS.get("score_mean", 50.0)))
    std_s = float(st_c.get("std_score_mean", 35.0))
    rel_clicks = float(total_clicks) / (med_c + 1e-9)
    rel_active = float(active_days) / (med_a + 1e-9)
    rel_score_z = (float(score_mean) - mean_s) / (std_s + 1e-9)
    return rel_clicks, rel_active, rel_score_z


def _build_row_from_inputs(vals):
    """Dựng 1 dòng dữ liệu đầu vào từ từ điển giá trị ô nhập + trung vị cho cột ẩn."""
    row = dict(DEFS)
    row["age_band_ord"] = int(vals["age_band_ord"])
    row["highest_education_ord"] = int(vals["highest_education_ord"])
    row["imd_band_ord"] = int(vals["imd_band_ord"])
    row["num_of_prev_attempts"] = int(vals["num_of_prev_attempts"])
    row["studied_credits"] = int(vals["studied_credits"])
    row["date_registration"] = int(vals["date_registration"])
    row["late_registration"] = 1 if row["date_registration"] > 0 else 0

    total = float(vals["total_clicks"])
    active = float(vals["active_days"])
    row["total_clicks"] = total
    row["active_days"] = active
    row["clicks_last_7d"] = float(vals["clicks_last_7d"])
    row["last_active_recency"] = float(vals["last_active_recency"])

    due = float(vals["n_assessments_due"])
    sub = float(vals["n_submitted"])
    score = float(vals["score_mean"])
    if vals.get("auto_relative", True) and COHORT_STATS:
        rc, ra, rz = compute_relative_features(
            vals["code_module"], vals["code_presentation"], total, active, score
        )
        row["relative_clicks"] = rc
        row["relative_active_days"] = ra
        row["relative_score_z"] = rz
    else:
        row["relative_score_z"] = float(vals["relative_score_z"])
        row["relative_clicks"] = float(vals["relative_clicks"])
        row["relative_active_days"] = float(vals["relative_active_days"])
    row["n_assessments_due"] = due
    row["n_submitted"] = sub
    row["submission_rate"] = (sub / due) if due > 0 else 0.0
    row["score_mean"] = score
    row["weighted_score_mean"] = score if sub > 0 else 0.0
    row["score_max"] = max(score, float(DEFS.get("score_max", score))) if sub > 0 else 0.0
    row["score_min"] = min(score, float(DEFS.get("score_min", score))) if sub > 0 else 0.0

    row["avg_clicks_per_active_day"] = total / max(active, 1.0)
    row["regularity_ratio"] = active / max(float(DEPLOY_D), 1.0)
    row["has_vle_activity"] = 1 if total > 0 else 0
    scale = total / DEFAULT_TOTAL_CLICKS if DEFAULT_TOTAL_CLICKS > 0 else 1.0
    for k in CLICK_BREAKDOWN_KEYS:
        if k in DEFS:
            row[k] = float(DEFS[k]) * scale

    gender_code = vals["gender"]
    dis_code = vals["disability"]
    row["imd_x_logclicks"] = float(row["imd_band_ord"]) * float(np.log1p(total))
    row["credits_x_clicks"] = float(row["studied_credits"]) * total
    row["disability_x_active"] = (1.0 if dis_code == "Y" else 0.0) * active

    full = {c: float(row.get(c, 0.0)) for c in SO_COLS}
    full.update({
        "gender": gender_code,
        "disability": dis_code,
        "code_module": vals["code_module"],
        "code_presentation": vals["code_presentation"],
    })
    return full


def _sample_row_to_inputs(r):
    """Ánh xạ 1 dòng sample_students.csv sang đúng bộ giá trị ô nhập (đã ép vào BOUNDS)."""
    mod = str(r.get("code_module", "BBB"))
    pres = str(r.get("code_presentation", "2013J"))
    due = clamp(int(round(float(r.get("n_assessments_due", 1)))), 0, BOUNDS["due_hi"])
    sub = clamp(int(round(float(r.get("n_submitted", 0)))), 0, BOUNDS["sub_hi"])
    return {
        "age_band_ord": clamp(int(round(float(r.get("age_band_ord", 0)))), 0, 2),
        "gender": "M" if str(r.get("gender", "M")) == "M" else "F",
        "disability": "Y" if str(r.get("disability", "N")) == "Y" else "N",
        "highest_education_ord": clamp(int(round(float(r.get("highest_education_ord", 2)))), 0, 4),
        "imd_band_ord": clamp(int(round(float(r.get("imd_band_ord", 4)))), 0, 9),
        "num_of_prev_attempts": clamp(int(round(float(r.get("num_of_prev_attempts", 0)))), 0, BOUNDS["prev_hi"]),
        "studied_credits": clamp(int(round(float(r.get("studied_credits", 60)))), 30, BOUNDS["credits_hi"]),
        "date_registration": clamp(int(round(float(r.get("date_registration", -30)))), BOUNDS["reg_lo"], BOUNDS["reg_hi"]),
        "code_module": mod if mod in MODULES else "BBB",
        "code_presentation": pres if pres in PRESENTATIONS else "2013J",
        "total_clicks": clamp(int(round(float(r.get("total_clicks", 0)))), 0, BOUNDS["clicks_hi"]),
        "active_days": clamp(int(round(float(r.get("active_days", 0)))), 0, BOUNDS["active_hi"]),
        "clicks_last_7d": clamp(int(round(float(r.get("clicks_last_7d", 0)))), 0, BOUNDS["clicks7_hi"]),
        "last_active_recency": clamp(int(round(float(r.get("last_active_recency", DEPLOY_D)))), 0, BOUNDS["recency_hi"]),
        "relative_score_z": clamp(round(float(r.get("relative_score_z", 0.0)), 2), BOUNDS["rel_score_lo"], BOUNDS["rel_score_hi"]),
        "relative_clicks": clamp(round(float(r.get("relative_clicks", 1.0)), 2), 0.0, BOUNDS["rel_clicks_hi"]),
        "relative_active_days": clamp(round(float(r.get("relative_active_days", 1.0)), 2), 0.0, BOUNDS["rel_active_hi"]),
        "n_assessments_due": due,
        "n_submitted": min(sub, due) if due > 0 else sub,
        "score_mean": clamp(int(round(float(r.get("score_mean", 0)))), 0, 100),
    }


@st.cache_data(show_spinner=False)
def _sample_form_raw_scores():
    if SAMPLE_STUDENTS.empty:
        return np.array([])
    form_rows = [_build_row_from_inputs(_sample_row_to_inputs(r)) for _, r in SAMPLE_STUDENTS.iterrows()]
    df_form = pd.DataFrame(form_rows)[SO_COLS + NOM_COLS]
    return MODEL.predict_proba(df_form)[:, 1]


P_FORM_RAW_SAMPLE = _sample_form_raw_scores()


def pick_three_sample_indices():
    """Chọn 3 sinh viên thật sao cho mức rủi ro từ DÒNG GỐC và DÒNG DỰNG TỪ Ô NHẬP đều khớp nhãn nút."""
    if SAMPLE_STUDENTS.empty or len(P_FORM_RAW_SAMPLE) == 0:
        return {}
    picks = {}
    orig_labels = np.array([classify_risk(float(x))[0] for x in P_RAW_SAMPLE])
    form_labels = np.array([classify_risk(float(x))[0] for x in P_FORM_RAW_SAMPLE])
    for name in ("Thấp", "Trung bình", "Cao"):
        idxs = np.where((orig_labels == name) & (form_labels == name))[0]
        if len(idxs) > 0:
            order = idxs[np.argsort(P_RAW_SAMPLE[idxs])]
            picks[name] = int(order[len(order) // 2])
    return picks


SAMPLE_PICKS = pick_three_sample_indices()


def default_widget_values():
    """Giá trị mặc định lấy từ defaults_median.json, ép vào khoảng hợp lệ."""
    return {
        "age_band_ord": clamp(int(round(float(DEFS.get("age_band_ord", 0)))), 0, 2),
        "gender": "M" if str(DEFS.get("gender", "M")) == "M" else "F",
        "disability": "Y" if str(DEFS.get("disability", "N")) == "Y" else "N",
        "highest_education_ord": clamp(int(round(float(DEFS.get("highest_education_ord", 2)))), 0, 4),
        "imd_band_ord": clamp(int(round(float(DEFS.get("imd_band_ord", 4)))), 0, 9),
        "num_of_prev_attempts": clamp(int(round(float(DEFS.get("num_of_prev_attempts", 0)))), 0, BOUNDS["prev_hi"]),
        "studied_credits": clamp(int(round(float(DEFS.get("studied_credits", 60)))), 30, BOUNDS["credits_hi"]),
        "date_registration": clamp(int(round(float(DEFS.get("date_registration", -53)))), BOUNDS["reg_lo"], BOUNDS["reg_hi"]),
        "code_module": str(DEFS.get("code_module", "BBB")) if str(DEFS.get("code_module", "BBB")) in MODULES else "BBB",
        "code_presentation": str(DEFS.get("code_presentation", "2013J")) if str(DEFS.get("code_presentation", "2013J")) in PRESENTATIONS else "2013J",
        "total_clicks": clamp(int(round(float(DEFS.get("total_clicks", 179)))), 0, BOUNDS["clicks_hi"]),
        "active_days": clamp(int(round(float(DEFS.get("active_days", 10)))), 0, BOUNDS["active_hi"]),
        "clicks_last_7d": clamp(int(round(float(DEFS.get("clicks_last_7d", 25)))), 0, BOUNDS["clicks7_hi"]),
        "last_active_recency": clamp(int(round(float(DEFS.get("last_active_recency", 2)))), 0, BOUNDS["recency_hi"]),
        "relative_score_z": clamp(round(float(DEFS.get("relative_score_z", 0.0)), 2), BOUNDS["rel_score_lo"], BOUNDS["rel_score_hi"]),
        "relative_clicks": clamp(round(float(DEFS.get("relative_clicks", 1.0)), 2), 0.0, BOUNDS["rel_clicks_hi"]),
        "relative_active_days": clamp(round(float(DEFS.get("relative_active_days", 1.0)), 2), 0.0, BOUNDS["rel_active_hi"]),
        "n_assessments_due": clamp(int(round(float(DEFS.get("n_assessments_due", 1)))), 0, BOUNDS["due_hi"]),
        "n_submitted": clamp(int(round(float(DEFS.get("n_submitted", 1)))), 0, BOUNDS["sub_hi"]),
        "score_mean": clamp(int(round(float(DEFS.get("score_mean", 68)))), 0, 100),
    }


def apply_sample_student_to_state(idx):
    """Điền toàn bộ ô nhập trong st.session_state từ 1 dòng thật trong sample_students.csv."""
    v = _sample_row_to_inputs(SAMPLE_STUDENTS.iloc[idx])
    st.session_state["inp_auto_rel"] = True
    rc, ra, rz = compute_relative_features(
        v["code_module"], v["code_presentation"], v["total_clicks"], v["active_days"], v["score_mean"]
    )
    st.session_state["inp_age"] = v["age_band_ord"]
    st.session_state["inp_gender"] = "Nam" if v["gender"] == "M" else "Nữ"
    st.session_state["inp_disability"] = "Có" if v["disability"] == "Y" else "Không"
    st.session_state["inp_edu"] = v["highest_education_ord"]
    st.session_state["inp_imd"] = v["imd_band_ord"]
    st.session_state["inp_prev"] = v["num_of_prev_attempts"]
    st.session_state["inp_credits"] = v["studied_credits"]
    st.session_state["inp_reg"] = v["date_registration"]
    st.session_state["inp_module"] = v["code_module"]
    st.session_state["inp_pres"] = v["code_presentation"]
    st.session_state["inp_clicks"] = v["total_clicks"]
    st.session_state["inp_active"] = v["active_days"]
    st.session_state["inp_clicks7"] = v["clicks_last_7d"]
    st.session_state["inp_recency"] = v["last_active_recency"]
    st.session_state["inp_rel_score"] = clamp(round(rz, 2), BOUNDS["rel_score_lo"], BOUNDS["rel_score_hi"])
    st.session_state["inp_rel_clicks"] = clamp(round(rc, 2), 0.0, BOUNDS["rel_clicks_hi"])
    st.session_state["inp_rel_active"] = clamp(round(ra, 2), 0.0, BOUNDS["rel_active_hi"])
    st.session_state["inp_due"] = v["n_assessments_due"]
    st.session_state["inp_sub"] = v["n_submitted"]
    st.session_state["inp_score"] = v["score_mean"]


def init_session_state():
    d = default_widget_values()
    mapping = {
        "inp_auto_rel": True,
        "inp_age": d["age_band_ord"],
        "inp_gender": "Nam" if d["gender"] == "M" else "Nữ",
        "inp_disability": "Có" if d["disability"] == "Y" else "Không",
        "inp_edu": d["highest_education_ord"],
        "inp_imd": d["imd_band_ord"],
        "inp_prev": d["num_of_prev_attempts"],
        "inp_credits": d["studied_credits"],
        "inp_reg": d["date_registration"],
        "inp_module": d["code_module"],
        "inp_pres": d["code_presentation"],
        "inp_clicks": d["total_clicks"],
        "inp_active": d["active_days"],
        "inp_clicks7": d["clicks_last_7d"],
        "inp_recency": d["last_active_recency"],
        "inp_rel_score": d["relative_score_z"],
        "inp_rel_clicks": d["relative_clicks"],
        "inp_rel_active": d["relative_active_days"],
        "inp_due": d["n_assessments_due"],
        "inp_sub": d["n_submitted"],
        "inp_score": d["score_mean"],
    }
    for k, v in mapping.items():
        if k not in st.session_state:
            st.session_state[k] = v


def build_form_row():
    """Dựng 1 dòng dữ liệu đầu vào từ st.session_state + trung vị cho các cột ẩn."""
    vals = {
        "auto_relative": bool(st.session_state.get("inp_auto_rel", True)),
        "age_band_ord": st.session_state["inp_age"],
        "highest_education_ord": st.session_state["inp_edu"],
        "imd_band_ord": st.session_state["inp_imd"],
        "num_of_prev_attempts": st.session_state["inp_prev"],
        "studied_credits": st.session_state["inp_credits"],
        "date_registration": st.session_state["inp_reg"],
        "total_clicks": st.session_state["inp_clicks"],
        "active_days": st.session_state["inp_active"],
        "clicks_last_7d": st.session_state["inp_clicks7"],
        "last_active_recency": st.session_state["inp_recency"],
        "relative_score_z": st.session_state["inp_rel_score"],
        "relative_clicks": st.session_state["inp_rel_clicks"],
        "relative_active_days": st.session_state["inp_rel_active"],
        "n_assessments_due": st.session_state["inp_due"],
        "n_submitted": st.session_state["inp_sub"],
        "score_mean": st.session_state["inp_score"],
        "gender": "M" if st.session_state["inp_gender"] == "Nam" else "F",
        "disability": "Y" if st.session_state["inp_disability"] == "Có" else "N",
        "code_module": st.session_state["inp_module"],
        "code_presentation": st.session_state["inp_pres"],
    }
    return pd.DataFrame([_build_row_from_inputs(vals)])


def resolve_categorical(df):
    df = df.copy()
    for c in list(df.columns):
        if c.startswith("cluster_") or c in ("y", "y_thuc_te"):
            df = df.drop(columns=[c])
    missing = [c for c in SO_COLS + NOM_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột dữ liệu: {', '.join(missing[:5])}")
    return df[SO_COLS + NOM_COLS]


SENS_FEATURES = [
    ("score_mean", "Điểm trung bình bài tập", "down"),
    ("relative_score_z", "Điểm tương đối so với lớp (z-score)", "down"),
    ("n_submitted", "Số bài đã nộp", "down"),
    ("total_clicks", "Tổng số lượt click VLE", "down"),
    ("active_days", "Số ngày hoạt động VLE", "down"),
    ("clicks_last_7d", "Số click 7 ngày gần nhất", "down"),
    ("last_active_recency", "Số ngày vắng mặt gần nhất", "up"),
    ("relative_clicks", "Tỉ lệ click so với lớp", "down"),
    ("studied_credits", "Số tín chỉ đăng ký", "up"),
]


def local_sensitivity(row_df):
    """Thay đổi từng đặc trưng chính theo hướng xấu đi 20% và đo mức tăng xác suất."""
    _, base_cal, _ = predict_students(row_df)
    base = float(base_cal[0])
    results = []
    for feat, vi_name, direction in SENS_FEATURES:
        if feat not in row_df.columns:
            continue
        v0 = float(row_df[feat].iloc[0])
        r = row_df.copy()
        if direction == "down":
            if feat == "relative_score_z":
                r[feat] = v0 - 0.20 * max(abs(v0), 1.0)
            else:
                r[feat] = max(0.0, v0 * 0.80)
            if feat == "n_submitted" and "n_assessments_due" in r.columns:
                due = float(r["n_assessments_due"].iloc[0])
                r["submission_rate"] = float(r[feat].iloc[0]) / due if due > 0 else 0.0
        else:
            r[feat] = v0 * 1.20 if v0 > 0 else 1.0
        if st.session_state.get("inp_auto_rel", True) and COHORT_STATS and feat in ("score_mean", "total_clicks", "active_days"):
            rc_p, ra_p, rz_p = compute_relative_features(
                str(r["code_module"].iloc[0]),
                str(r["code_presentation"].iloc[0]),
                float(r["total_clicks"].iloc[0]),
                float(r["active_days"].iloc[0]),
                float(r["score_mean"].iloc[0]),
            )
            r["relative_clicks"] = rc_p
            r["relative_active_days"] = ra_p
            r["relative_score_z"] = rz_p
        _, p_new_arr, _ = predict_students(r)
        delta = float(p_new_arr[0]) - base
        results.append((vi_name, delta))
    results.sort(key=lambda t: -t[1])
    return base, results


init_session_state()

# ==================================================================
# HEADER & CẢNH BÁO PHẠM VI
# ==================================================================
st.title("🎓 Cảnh báo sớm sinh viên có nguy cơ thôi học")
st.markdown(
    f"Công cụ hỗ trợ **bộ phận cố vấn học tập** ước lượng nguy cơ thôi học trong **{DEPLOY_D} ngày đầu** "
    "để **xếp hạng ưu tiên liên hệ sinh viên** kịp thời."
)
st.warning(
    "⚠️ **Lưu ý phạm vi dữ liệu:** Mô hình được huấn luyện trên dữ liệu đào tạo trực tuyến **Open University (Anh)**, "
    "**chưa kiểm chứng trên sinh viên VKU**. Kết quả chỉ hỗ trợ sàng lọc ưu tiên."
)

# ==================================================================
# THANH BÊN: BA NÚT VÍ DỤ MẪU + 3 NHÓM Ô NHẬP + CHẾ ĐỘ CSV
# ==================================================================
with st.sidebar:
    st.subheader("Thông số đầu vào")
    mode = st.radio(
        "Chế độ sử dụng:",
        ["Nhập thông số sinh viên", "Tải danh sách CSV"],
        index=0,
        help="Chọn nhập/điều chỉnh thông số cho 1 sinh viên hoặc tải file CSV để xếp hạng nhiều sinh viên.",
    )

    uploaded_file = None
    if mode == "Nhập thông số sinh viên":
        if SAMPLE_PICKS:
            st.caption("Điền nhanh ví dụ mẫu từ `sample_students.csv`:")
            b1, b2, b3 = st.columns(3)
            if "Thấp" in SAMPLE_PICKS and b1.button("🟢 Thấp", use_container_width=True, help="Điền hồ sơ sinh viên thật ở mức Thấp."):
                apply_sample_student_to_state(SAMPLE_PICKS["Thấp"])
            if "Trung bình" in SAMPLE_PICKS and b2.button("🟡 T.bình", use_container_width=True, help="Điền hồ sơ sinh viên thật ở mức Trung bình."):
                apply_sample_student_to_state(SAMPLE_PICKS["Trung bình"])
            if "Cao" in SAMPLE_PICKS and b3.button("🔴 Cao", use_container_width=True, help="Điền hồ sơ sinh viên thật ở mức Cao."):
                apply_sample_student_to_state(SAMPLE_PICKS["Cao"])

        with st.expander("1. Hồ sơ sinh viên", expanded=False):
            st.selectbox(
                "Nhóm tuổi:",
                options=[0, 1, 2],
                format_func=lambda i: AGE_LABELS[i],
                key="inp_age",
                help="Dữ liệu OULAD chỉ cung cấp 3 nhóm tuổi (Dưới 35 / 35-55 / Trên 55), không có tuổi cụ thể.",
            )
            st.selectbox("Giới tính:", ["Nam", "Nữ"], key="inp_gender", help="Giới tính ghi nhận khi nhập học.")
            st.selectbox("Khuyết tật:", ["Không", "Có"], key="inp_disability", help="Sinh viên có đăng ký hỗ trợ khuyết tật hay không.")
            st.selectbox(
                "Trình độ học vấn:",
                options=[0, 1, 2, 3, 4],
                format_func=lambda i: EDU_LABELS[i],
                key="inp_edu",
                help="Bằng cấp cao nhất trước khi vào khóa học.",
            )
            st.slider(
                "Mức khó khăn khu vực IMD:",
                0, 9, key="inp_imd",
                help="Chỉ số khu vực (không phải cá nhân): 0 = khu vực khó khăn nhất, 9 = ít khó khăn nhất.",
            )
            st.number_input("Số lần đăng ký trước:", 0, BOUNDS["prev_hi"], step=1, key="inp_prev", help="Số lần từng học lại học phần này trước đây.")
            st.number_input("Số tín chỉ:", 30, BOUNDS["credits_hi"], step=30, key="inp_credits", help="Tổng số tín chỉ đăng ký trong học kỳ.")
            st.slider(
                "Ngày đăng ký (so với khai giảng):",
                BOUNDS["reg_lo"], BOUNDS["reg_hi"], key="inp_reg",
                help="Số ngày đăng ký trước/sau khai giảng (âm = đăng ký sớm trước khai giảng).",
            )
            st.selectbox("Học phần:", MODULES, key="inp_module", help="Mã học phần OULAD (AAA–GGG).")
            st.selectbox("Đợt học:", PRESENTATIONS, key="inp_pres", help="Đợt khai giảng (B = tháng 2, J = tháng 10).")

        with st.expander("2. Hoạt động online", expanded=True):
            st.slider("Tổng số click VLE:", 0, BOUNDS["clicks_hi"], step=10, key="inp_clicks", help=f"Tổng lượt tương tác học trực tuyến trong {DEPLOY_D} ngày đầu.")
            st.slider("Số ngày hoạt động:", 0, BOUNDS["active_hi"], key="inp_active", help=f"Số ngày có truy cập VLE (tối đa {DEPLOY_D} ngày).")
            st.slider("Click 7 ngày gần nhất:", 0, BOUNDS["clicks7_hi"], key="inp_clicks7", help="Số lượt click trong 7 ngày cuối trước mốc đánh giá.")
            st.slider("Số ngày từ lần hoạt động cuối:", 0, BOUNDS["recency_hi"], key="inp_recency", help="Số ngày kể từ lần truy cập gần nhất (càng lớn càng vắng lâu).")

        with st.expander("3. Học tập", expanded=True):
            st.number_input("Số bài đến hạn:", 0, BOUNDS["due_hi"], step=1, key="inp_due", help=f"Số bài tập có hạn nộp trong {DEPLOY_D} ngày đầu.")
            st.number_input("Số bài đã nộp:", 0, BOUNDS["sub_hi"], step=1, key="inp_sub", help="Số bài tập sinh viên đã nộp tính đến mốc đánh giá.")
            st.slider("Điểm trung bình:", 0, 100, key="inp_score", help="Điểm trung bình các bài tập đã nộp (thang 0–100).")

        with st.expander("Nâng cao (Đặc trưng tương đối so với lớp)", expanded=False):
            auto_rel = st.checkbox(
                "Tự động tính từ số liệu trên",
                key="inp_auto_rel",
                help="Khi bật, app tự tính 3 chỉ số tương đối dựa trên học phần, đợt học và thống kê cohort_stats.json; tắt để nhập tay.",
            )
            if auto_rel and COHORT_STATS:
                rc_a, ra_a, rz_a = compute_relative_features(
                    st.session_state["inp_module"],
                    st.session_state["inp_pres"],
                    st.session_state["inp_clicks"],
                    st.session_state["inp_active"],
                    st.session_state["inp_score"],
                )
                st.caption(
                    f"Đang tự tính: `z-score điểm = {rz_a:+.2f}`, "
                    f"`click tương đối = {rc_a:.2f}x`, "
                    f"`ngày HĐ tương đối = {ra_a:.2f}x`."
                )
            else:
                st.slider("Điểm tương đối so với lớp (z-score):", BOUNDS["rel_score_lo"], BOUNDS["rel_score_hi"], step=0.1, key="inp_rel_score", help="Độ lệch điểm so với bạn cùng lớp (0 = trung bình lớp).")
                st.slider("Click tương đối so với lớp:", 0.0, BOUNDS["rel_clicks_hi"], step=0.1, key="inp_rel_clicks", help="Tỉ lệ tổng click so với trung vị lớp (1.0 = ngang trung vị lớp).")
                st.slider("Ngày hoạt động tương đối so với lớp:", 0.0, BOUNDS["rel_active_hi"], step=0.1, key="inp_rel_active", help="Tỉ lệ số ngày hoạt động so với trung vị lớp (1.0 = ngang trung vị lớp).")
    else:
        uploaded_file = st.file_uploader("Tải lên file CSV sinh viên", type=["csv"], help="File CSV cần đủ các cột đặc trưng đầu vào.")
        sp_path = ART_DIR / "sample_students.csv"
        if sp_path.exists():
            with open(sp_path, "rb") as f_s:
                st.download_button("📥 Tải CSV mẫu", f_s, file_name="sample_students.csv", mime="text/csv", use_container_width=True)

# ==================================================================
# KHU CHÍNH: KẾT QUẢ DỰ ĐOÁN TỨC THÌ
# ==================================================================
if mode == "Tải danh sách CSV":
    if uploaded_file is not None:
        try:
            df_up = pd.read_csv(uploaded_file)
            df_raw = resolve_categorical(df_up)
            p_raw_arr, p_cal_arr, cl_arr = predict_students(df_raw)
            res = df_up.copy()
            res["Xác suất thôi học ước tính (%)"] = (p_cal_arr * 100).round(1)
            res["Mức rủi ro"] = [classify_risk(x)[0] for x in p_raw_arr]
            if cl_arr is not None:
                res["Phân khúc K-Means"] = [f"Cụm {int(c)}" for c in cl_arr]
            res_sorted = res.sort_values("Xác suất thôi học ước tính (%)", ascending=False)
            n_hi = int((p_raw_arr >= RISK_HIGH).sum())
            n_md = int(((p_raw_arr >= RISK_LOW) & (p_raw_arr < RISK_HIGH)).sum())
            n_lo = int((p_raw_arr < RISK_LOW).sum())
            c1, c2, c3 = st.columns(3)
            c1.metric("🔴 Mức Cao", f"{n_hi} SV")
            c2.metric("🟡 Mức Trung bình", f"{n_md} SV")
            c3.metric("🟢 Mức Thấp", f"{n_lo} SV")
            cols_show = ["Xác suất thôi học ước tính (%)", "Mức rủi ro"] + (["Phân khúc K-Means"] if cl_arr is not None else [])
            st.dataframe(res_sorted[cols_show].head(100), use_container_width=True, hide_index=True)
            st.download_button("📥 Xuất danh sách xếp hạng CSV", res_sorted.to_csv(index=False).encode("utf-8-sig"), "xep_hang_canh_bao.csv", "text/csv")
        except Exception as exc:
            st.error(f"Lỗi xử lý file CSV: {exc}")
    else:
        st.info("👈 Vui lòng tải file CSV ở thanh bên trái để xếp hạng danh sách sinh viên.")
else:
    row_df = build_form_row()
    p_raw_arr, p_cal_arr, cl_arr = predict_students(row_df)
    p_raw = float(p_raw_arr[0])
    p_cal = float(p_cal_arr[0])
    lbl_text, lbl_color, lbl_bg, lbl_border, band_key = classify_risk(p_raw)
    band_rate = BAND_RATES.get(band_key)
    band_line = (
        f"Ở nhóm mức này, thực tế **{band_rate:.1%}** sinh viên đã thôi học (tập kiểm tra)."
        if band_rate is not None
        else "Chưa có tỉ lệ thôi học thực tế theo nhóm trong `summary.json`."
    )

    card_html = (
        '<div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:14px;padding:24px 28px;margin-bottom:16px;">'
        '<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:16px;">'
        "<div>"
        '<div style="font-size:13px;font-weight:700;color:#64748B;text-transform:uppercase;">Xác suất thôi học ước tính</div>'
        f'<div style="font-size:48px;font-weight:800;color:#0F172A;line-height:1.1;">{p_cal*100:.1f}%</div>'
        "</div>"
        '<div style="text-align:right;">'
        '<div style="font-size:13px;font-weight:700;color:#64748B;text-transform:uppercase;margin-bottom:6px;">Mức rủi ro</div>'
        f'<div style="display:inline-block;background:{lbl_bg};border:1.5px solid {lbl_border};color:{lbl_color};'
        f'padding:6px 18px;border-radius:24px;font-size:16px;font-weight:700;">{lbl_text}</div>'
        "</div></div></div>"
    )
    st.markdown(card_html, unsafe_allow_html=True)
    st.markdown(band_line)
    cal_label = (
        "Sigmoid (Platt)"
        if SUMMARY.get("calibration", {}).get("loai_hieu_chinh") == "sigmoid"
        else "Isotonic Regression"
    )
    st.caption(
        f"Ghi chú: Xác suất đã hiệu chỉnh bằng {cal_label} trên dữ liệu Open University, "
        "chỉ mang tính ước lượng dùng để xếp hạng ưu tiên, không phải dự báo chắc chắn cho từng cá nhân."
    )

    if band_key == "cao":
        st.error("**Khuyến nghị (Mức Cao):** Ưu tiên liên hệ trực tiếp với sinh viên để trao đổi và hỗ trợ kịp thời.")
    elif band_key == "trung_binh":
        st.warning("**Khuyến nghị (Mức Trung bình):** Gửi nhắc nhở hạn nộp bài và theo dõi mức độ tương tác trong tuần.")
    else:
        st.success("**Khuyến nghị (Mức Thấp):** Tiếp tục theo dõi định kỳ theo kế hoạch chung.")

    if cl_arr is not None and CLUSTER_DESC:
        cl_id = int(cl_arr[0])
        if cl_id in CLUSTER_DESC:
            st.caption(f"Phân khúc K-Means: {CLUSTER_DESC[cl_id]}")

    st.subheader("Yếu tố đang kéo xác suất lên")
    _, sens = local_sensitivity(row_df)
    sens_pos = [(name, d) for name, d in sens if d > 0.001][:3]
    if sens_pos:
        cols_s = st.columns(len(sens_pos))
        for i, (vi_name, delta) in enumerate(sens_pos):
            cols_s[i].metric(vi_name, f"+{delta*100:.1f} điểm %", help="Mức tăng xác suất ước tính khi thông số này xấu đi 20%.")
    else:
        st.info("Khi làm xấu đi 20% từng đặc trưng đơn lẻ, xác suất ước tính của hồ sơ này chưa tăng đáng kể.")

with st.expander("Giải thích thuật ngữ"):
    st.markdown(
        "- **IMD (Index of Multiple Deprivation):** Chỉ số thiếu thốn của **khu vực** sinh sống tại Anh (0 = khu vực khó khăn nhất, 9 = ít khó khăn nhất), không phản ánh trực tiếp thu nhập cá nhân.\n"
        "- **Nhóm tuổi:** Dữ liệu OULAD chỉ cung cấp 3 nhóm tuổi (*Dưới 35*, *35–55*, *Trên 55*), không có số tuổi chính xác.\n"
        "- **Z-score (`relative_score_z`):** Độ lệch điểm của sinh viên so với trung bình lớp cùng môn/kỳ (`0` = ngang mức trung bình lớp).\n"
        "- **Xác suất ước tính:** Xác suất thôi học sau hiệu chỉnh từ mô hình "
        f"`{BEST_MODEL_NAME}`, dùng để sắp xếp thứ tự ưu tiên hỗ trợ."
    )

st.caption(
    "**Lưu ý kỹ thuật:** Các đặc trưng không có ô nhập ở thanh bên (như chi tiết từng loại tài liệu VLE, độ lệch chuẩn lượt click theo ngày, "
    "xu hướng điểm…) được điền tự động bằng giá trị trung vị từ `artifacts/defaults_median.json`."
)
