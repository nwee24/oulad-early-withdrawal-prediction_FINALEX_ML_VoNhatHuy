# -*- coding: utf-8 -*-
"""
OULAD Student Early Warning System
Ứng dụng Streamlit cảnh báo sớm nguy cơ thôi học (đồng bộ với notebook.ipynb).
"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import streamlit as st

# ------------------------------------------------------------------
# 0. Cấu hình đường dẫn & import custom transformer
# ------------------------------------------------------------------
BASE_DIR  = Path(__file__).resolve().parent
ART_DIR   = BASE_DIR / "artifacts"
MODEL_DIR = ART_DIR / "models"
TABLE_DIR = ART_DIR / "tables"
FIG_DIR   = ART_DIR / "figures"
sys.path.insert(0, str(BASE_DIR))
from custom_transformers import ClusterAdder  # noqa: F401

st.set_page_config(
    page_title="Hệ thống Cảnh báo Sớm Thôi học – OULAD",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CSS = (
    "<style>"
    'html, body, [data-testid="stAppViewContainer"] {'
    'font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;'
    "color: #0F172A; background-color: #F8FAFC; font-size: 15px;}"
    ".block-container {padding-top: 1.5rem !important; padding-bottom: 3rem !important; max-width: 1280px !important;}"
    '[data-testid="stSidebar"] {background-color: #FFFFFF !important; border-right: 1px solid #E2E8F0;}'
    '[data-testid="stTabs"] [data-baseweb="tab-list"] {gap: 6px; border-bottom: 2px solid #E2E8F0; padding-bottom: 2px;}'
    '[data-testid="stTabs"] [data-baseweb="tab"] {font-size: 14px !important; font-weight: 600 !important;'
    "padding: 10px 16px !important; border-radius: 8px 8px 0 0 !important; color: #475569 !important; background: transparent !important;}"
    '[data-testid="stTabs"] [aria-selected="true"] {color: #2563EB !important; border-bottom: 2px solid #2563EB !important;}'
    '[data-testid="stMetricLabel"] {font-size: 12px !important;}'
    '[data-testid="stMetricValue"] {font-size: 24px !important; font-weight: 700 !important;}'
    "</style>"
)
st.markdown(CSS, unsafe_allow_html=True)

# ------------------------------------------------------------------
# 1. Nạp mô hình & dữ liệu (có kiểm tra thiếu file an toàn)
# ------------------------------------------------------------------
@st.cache_resource(show_spinner="Đang khởi tạo mô hình…")
def load_model_bundle():
    model_path = MODEL_DIR / "best_model.joblib"
    if not model_path.exists():
        return None
    model = joblib.load(model_path)
    pre = model.named_steps["pre"]
    so_cols = list(pre.transformers_[0][2])
    nom_cols = list(pre.transformers_[1][2])
    if "cluster" in model.named_steps:
        ca = model.named_steps["cluster"]
        kmeans = ca.kmeans
    else:
        km_path = MODEL_DIR / "kmeans.joblib"
        kmeans = joblib.load(km_path) if km_path.exists() else None
    return model, pre, kmeans, so_cols, nom_cols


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
        return [l.strip() for l in f if l.strip()]


def show_img_safe(path, caption=None):
    if path.exists():
        st.image(str(path), use_container_width=True, caption=caption)
    else:
        st.warning(f"Thiếu file hình ảnh: `{path.relative_to(BASE_DIR)}`")


def clamp(val, lo, hi):
    return max(lo, min(hi, val))


bundle = load_model_bundle()
if bundle is None:
    st.warning("Thiếu file mô hình: `artifacts/models/best_model.joblib`. Vui lòng chạy `notebook.ipynb` trước.")
    st.stop()

MODEL, PRE, KMEANS, SO_COLS, NOM_COLS = bundle

SUMMARY = load_json_safe(str(ART_DIR / "summary.json"))
if SUMMARY is None:
    st.warning("Thiếu file `artifacts/summary.json`. Một số chỉ số tổng hợp sẽ dùng giá trị mặc định.")
    SUMMARY = {}

DEFS = load_json_safe(str(ART_DIR / "defaults_median.json"))
if DEFS is None:
    st.warning("Thiếu file `artifacts/defaults_median.json`.")
    DEFS = {}

FEAT_NAMES = load_lines_safe(str(ART_DIR / "feature_names.txt")) or (SO_COLS + NOM_COLS)
SAMPLE_STUDENTS = load_csv_safe(str(ART_DIR / "sample_students.csv"))
if SAMPLE_STUDENTS is None:
    st.warning("Thiếu file `artifacts/sample_students.csv`.")
    SAMPLE_STUDENTS = pd.DataFrame(columns=SO_COLS + NOM_COLS)

CLUSTER_PROFILES = load_csv_safe(str(TABLE_DIR / "cluster_profiles.csv"))
EVAL_RESULTS = load_csv_safe(str(TABLE_DIR / "evaluation_results.csv"))
FI_DF = load_csv_safe(str(TABLE_DIR / "feature_importance.csv"))

DEPLOY_D = int(SUMMARY.get("deploy_D", SUMMARY.get("best_deadline_D", 28)))
DEADLINES = SUMMARY.get("deadlines", [14, 28, 56, 84])
CV_FOLDS = int(SUMMARY.get("cv_folds", 3))
BEST_MODEL_NAME = str(SUMMARY.get("best_model", "Gradient Boosting"))
METRICS_DEPLOY = SUMMARY.get("metrics_by_D", {}).get(str(DEPLOY_D), {})
CV_F1_DEPLOY = float(SUMMARY.get("cv_f1", SUMMARY.get("best_f1", 0.0)))
F1_DEPLOY = float(SUMMARY.get("test_f1", METRICS_DEPLOY.get("f1", CV_F1_DEPLOY)))
REC_DEPLOY = float(SUMMARY.get("test_recall", METRICS_DEPLOY.get("recall", 0.0)))

MODULES = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG"]
PRESENTATIONS = ["2013B", "2013J", "2014B", "2014J"]

if FI_DF is not None and {"Đặc trưng", "Độ quan trọng"}.issubset(FI_DF.columns):
    TOP10 = dict(zip(FI_DF["Đặc trưng"].head(10), FI_DF["Độ quan trọng"].head(10)))
else:
    TOP10 = SUMMARY.get("top10_features", {})

TOP10_VI = {
    "submission_rate": "Tỉ lệ nộp bài",
    "relative_score_z": "Điểm tương đối so với lớp (z-score)",
    "score_mean": "Điểm TB bài tập",
    "score_min": "Điểm thấp nhất",
    "weighted_score_mean": "Điểm TB có trọng số",
    "score_max": "Điểm cao nhất",
    "clicks_last_7d": "Clicks 7 ngày gần nhất",
    "click_velocity": "Tốc độ click/ngày",
    "relative_clicks": "Clicks so với bạn cùng lớp",
    "relative_active_days": "Ngày học so với bạn cùng lớp",
    "date_registration": "Ngày đăng ký học phần",
    "studied_credits": "Số tín chỉ đăng ký",
    "imd_x_logclicks": "Tương tác IMD × log(clicks)",
}
DEFAULT_TOTAL_CLICKS = float(DEFS.get("total_clicks", 190.0))
CLICK_BREAKDOWN_KEYS = [
    "forum_clicks", "quiz_clicks", "content_clicks", "collab_clicks", "other_clicks",
    "click_resource", "click_subpage", "click_oucontent", "click_url", "click_forumng",
    "click_quiz", "click_page", "click_oucollaborate", "click_questionnaire", "click_ouwiki",
    "click_dataplus", "click_externalquiz", "click_homepage", "click_glossary",
    "click_ouelluminate", "click_dualpane", "other_activity_clicks",
]


def _cum_desc(profiles):
    if profiles is None or profiles.empty:
        return {}
    desc = {}
    for _, r in profiles.iterrows():
        cl = int(r.get("Cụm", r.get("cluster", 0)))
        tl = r.get("Tỉ lệ thôi học", r.get("ti_le_thoi_hoc", float("nan")))
        tl_str = f"{tl:.1%}" if pd.notna(tl) else "?"
        desc[cl] = (f"Cụm {cl}", f"Tỉ lệ thôi học lịch sử: {tl_str}")
    return desc


CLUSTER_DESC = _cum_desc(CLUSTER_PROFILES)


@st.cache_data(show_spinner=False)
def _sample_scores():
    if SAMPLE_STUDENTS.empty:
        return np.array([0.3, 0.5, 0.7])
    raw = SAMPLE_STUDENTS[SO_COLS + NOM_COLS]
    return MODEL.predict_proba(raw)[:, 1]


P_RAW_SAMPLE = _sample_scores()
P_SAMPLE = np.sort(P_RAW_SAMPLE)

_rb = SUMMARY.get("risk_bands", {})
if _rb and "nguong_trung_binh" in _rb and "nguong_cao" in _rb:
    RISK_LOW = float(_rb["nguong_trung_binh"])
    RISK_HIGH = float(_rb["nguong_cao"])
else:
    RISK_LOW = float(np.quantile(P_SAMPLE, 0.70))
    RISK_HIGH = float(np.quantile(P_SAMPLE, 0.90))


def _band_dropout_rates():
    rates = {}
    if _rb:
        for k in ("thap", "trung_binh", "cao"):
            if k in _rb:
                rates[k] = float(_rb[k])
    if len(rates) == 3:
        return rates
    y_col = "y" if "y" in SAMPLE_STUDENTS.columns else ("y_thuc_te" if "y_thuc_te" in SAMPLE_STUDENTS.columns else None)
    if y_col is not None and len(SAMPLE_STUDENTS) > 0:
        yv = SAMPLE_STUDENTS[y_col].values
        m_low = P_RAW_SAMPLE < RISK_LOW
        m_med = (P_RAW_SAMPLE >= RISK_LOW) & (P_RAW_SAMPLE < RISK_HIGH)
        m_high = P_RAW_SAMPLE >= RISK_HIGH
        rates["thap"] = float(yv[m_low].mean()) if m_low.any() else 0.0
        rates["trung_binh"] = float(yv[m_med].mean()) if m_med.any() else 0.0
        rates["cao"] = float(yv[m_high].mean()) if m_high.any() else 0.0
    return rates


BAND_RATES = _band_dropout_rates()


def risk_label(p):
    if p < RISK_LOW:
        return "Thấp (An toàn)", "#16A34A", "#DCFCE7", "#15803D", "thap"
    if p < RISK_HIGH:
        return "Trung bình (Cần chú ý)", "#D97706", "#FEF3C7", "#B45309", "trung_binh"
    return "Cao (Báo động đỏ)", "#DC2626", "#FEE2E2", "#B91C1C", "cao"


def build_form_row(form):
    row = dict(DEFS)
    for k, v in form.items():
        if k in SO_COLS:
            row[k] = v
    total = float(row.get("total_clicks", 0))
    active = float(row.get("active_days", 1))
    row["avg_clicks_per_active_day"] = total / max(active, 1)
    row["clicks_first_half"] = total / 2
    row["clicks_second_half"] = total / 2
    row["has_vle_activity"] = 1 if total > 0 else 0
    scale = total / DEFAULT_TOTAL_CLICKS if DEFAULT_TOTAL_CLICKS > 0 else 1.0
    for k in CLICK_BREAKDOWN_KEYS:
        if k in DEFS:
            row[k] = float(DEFS[k]) * scale
    tb = max(row.get("forum_clicks", 0) + row.get("quiz_clicks", 0) + row.get("content_clicks", 0), 1e-9)
    row["forum_share"] = row.get("forum_clicks", 0) / tb
    row["quiz_share"] = row.get("quiz_clicks", 0) / tb
    row["content_share"] = row.get("content_clicks", 0) / tb
    imd = float(row.get("imd_band_ord", 5))
    credits = float(row.get("studied_credits", 60))
    logc = float(np.log1p(total))
    row["imd_x_logclicks"] = imd * logc
    row["credits_x_clicks"] = credits * total
    row["disability_x_active"] = (1.0 if form.get("disability") == "Y" else 0.0) * active
    if "n_submitted" in form and "n_assessments_due" in form:
        nd = float(row.get("n_assessments_due", 1))
        if nd > 0:
            row["submission_rate"] = float(row["n_submitted"]) / nd
    cat = {
        "gender": form.get("gender", str(DEFS.get("gender", "M"))),
        "disability": form.get("disability", str(DEFS.get("disability", "N"))),
        "code_module": form.get("code_module", str(DEFS.get("code_module", "BBB"))),
        "code_presentation": form.get("code_presentation", str(DEFS.get("code_presentation", "2013J"))),
    }
    full = {c: row.get(c, 0.0) for c in SO_COLS}
    full.update(cat)
    return pd.DataFrame([full])


def resolve_categorical(df):
    df = df.copy()
    for c in list(df.columns):
        if c.startswith("cluster_") or c in ("y", "y_thuc_te"):
            df = df.drop(columns=[c])

    def _recon(prefix, choices, col_name, default):
        if col_name in df.columns:
            return
        onehot = [f"{prefix}{ch}" for ch in choices if f"{prefix}{ch}" in df.columns]
        if not onehot:
            df[col_name] = default
            return
        idx = df[onehot].astype(float).values.argmax(axis=1)
        df[col_name] = [[c.replace(prefix, "") for c in onehot][i] for i in idx]

    _recon("gender_", ["F", "M"], "gender", "M")
    _recon("disability_", ["N", "Y"], "disability", "N")
    _recon("code_module_", MODULES, "code_module", "BBB")
    _recon("code_presentation_", PRESENTATIONS, "code_presentation", "2013J")
    missing = [c for c in SO_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột số: {', '.join(missing[:5])}")
    return df[SO_COLS + NOM_COLS]


HV_COLS = [
    "total_clicks", "active_days", "distinct_sites", "avg_clicks_per_active_day",
    "last_active_recency", "forum_clicks", "quiz_clicks", "content_clicks",
    "collab_clicks", "other_clicks", "forum_share", "quiz_share", "content_share",
    "has_vle_activity", "n_assessments_due", "n_submitted", "submission_rate",
    "score_mean", "score_max", "score_min", "n_late", "score_trend_slope",
    "weighted_score_mean", "relative_score_z",
]


def predict_batch(df_raw):
    proba = MODEL.predict_proba(df_raw)[:, 1]
    if KMEANS is not None:
        X_hv = df_raw[[c for c in HV_COLS if c in df_raw.columns]].fillna(0).values
        clusters = KMEANS.predict(X_hv)
    else:
        clusters = np.zeros(len(df_raw), dtype=int)
    return proba, clusters


def local_sensitivity(row_df, top_feats):
    base = MODEL.predict_proba(row_df)[:, 1][0]
    results = []
    for feat in top_feats:
        if feat not in row_df.columns:
            continue
        v0 = float(row_df[feat].iloc[0])
        r = row_df.copy()
        r[feat] = v0 * 0.3 if v0 > 0 else min(v0 - 0.5, -0.5)
        p = MODEL.predict_proba(r)[:, 1][0]
        results.append((feat, p - base))
    results.sort(key=lambda t: -t[1])
    return base, results


# ==================================================================
# HEADER & CẢNH BÁO DỮ LIỆU ANH
# ==================================================================
hdr_left, hdr_right = st.columns([6, 6])
with hdr_left:
    h_left = (
        '<div style="display:flex;align-items:center;gap:14px;">'
        '<div style="width:48px;height:48px;background:#2563EB;border-radius:12px;'
        'display:flex;align-items:center;justify-content:center;'
        'color:white;font-size:24px;box-shadow:0 4px 6px -1px rgba(37,99,235,0.2);">🎓</div>'
        "<div>"
        '<h2 style="margin:0;font-size:22px;font-weight:800;color:#0F172A;letter-spacing:-0.02em;">OULAD Early Warning</h2>'
        f'<p style="margin:2px 0 0;font-size:13px;color:#64748B;">Hệ thống Cảnh báo Sớm Nguy cơ Thôi học – Cửa sổ {DEPLOY_D} Ngày đầu</p>'
        "</div></div>"
    )
    st.markdown(h_left, unsafe_allow_html=True)

with hdr_right:
    h_right = (
        '<div style="display:flex;justify-content:flex-end;gap:12px;align-items:center;height:100%;">'
        '<div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:10px;padding:8px 16px;text-align:center;">'
        '<div style="font-size:11px;font-weight:700;color:#64748B;text-transform:uppercase;letter-spacing:.05em;">Mô hình</div>'
        f'<div style="font-size:14px;font-weight:700;color:#0F172A;">{BEST_MODEL_NAME}</div></div>'
        '<div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:10px;padding:8px 16px;text-align:center;">'
        f'<div style="font-size:11px;font-weight:700;color:#64748B;text-transform:uppercase;letter-spacing:.05em;">F1 (D={DEPLOY_D})</div>'
        f'<div style="font-size:14px;font-weight:700;color:#2563EB;">{F1_DEPLOY:.3f}</div></div>'
        '<div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:10px;padding:8px 16px;text-align:center;">'
        f'<div style="font-size:11px;font-weight:700;color:#64748B;text-transform:uppercase;letter-spacing:.05em;">Recall (D={DEPLOY_D})</div>'
        f'<div style="font-size:14px;font-weight:700;color:#0F172A;">{REC_DEPLOY:.3f}</div></div>'
        "</div>"
    )
    st.markdown(h_right, unsafe_allow_html=True)

st.warning(
    "⚠️ **Lưu ý phạm vi dữ liệu:** Mô hình được huấn luyện trên bộ dữ liệu đào tạo trực tuyến **OULAD (Open University, Vương quốc Anh)** "
    "và **chưa được kiểm chứng trên dữ liệu sinh viên VKU**. Điểm rủi ro là **xếp hạng tương đối** để hỗ trợ tham khảo, không phải xác suất tuyệt đối."
)

# ==================================================================
# SIDEBAR
# ==================================================================
with st.sidebar:
    st.markdown('<h3 style="margin-top:0;font-size:17px;font-weight:700;color:#0F172A;">Điều khiển Phân tích</h3>', unsafe_allow_html=True)
    mode = st.radio(
        "Phương thức kiểm tra:",
        ["Chọn sinh viên thật (Mẫu tập test)", "Nhập hồ sơ tùy chỉnh", "Tải danh sách CSV"],
        index=0,
        help="Chọn 1 hồ sơ có sẵn trong sample_students.csv, tự điều chỉnh thanh trượt (cập nhật tức thì), hoặc tải lên CSV.",
    )
    st.markdown('<hr style="margin:14px 0;border-color:#F1F5F9;"/>', unsafe_allow_html=True)

    form_data = {}
    idx_sel = 0
    uploaded_file = None

    if mode.startswith("Chọn sinh viên thật"):
        st.markdown('<div style="font-size:13px;font-weight:600;color:#334155;margin-bottom:6px;">Chọn hồ sơ từ tập kiểm tra:</div>', unsafe_allow_html=True)
        n_total = len(SAMPLE_STUDENTS)
        if n_total > 0:
            y_col = "y" if "y" in SAMPLE_STUDENTS.columns else "y_thuc_te"
            idx_sel = st.selectbox(
                f"Sinh viên (tổng {n_total} hồ sơ):",
                range(n_total),
                format_func=lambda i: f"SV #{i+1} — {'🔴 Thôi học' if int(SAMPLE_STUDENTS.iloc[i].get(y_col, 0)) == 1 else '🟢 Ở lại'}",
                help="Dùng nguyên vẹn dòng dữ liệu gốc từ sample_students.csv, không thay thế bằng giá trị trung vị.",
            )
            st.caption(f"Dữ liệu gốc từ lịch sử học tập {DEPLOY_D} ngày đầu.")
        else:
            st.warning("Không có dữ liệu trong `sample_students.csv`.")

    elif mode.startswith("Nhập hồ sơ tùy chỉnh"):
        st.markdown('<div style="font-size:13px;font-weight:600;color:#334155;margin-bottom:6px;">Chọn kịch bản nhanh:</div>', unsafe_allow_html=True)
        preset = st.radio(
            "Kịch bản:",
            ["Tùy chỉnh tự do", "🟢 Tích cực (Ít rủi ro)", "🟡 Giảm tương tác", "🔴 Bỏ bài tập (Nguy cơ cao)"],
            index=0,
            label_visibility="collapsed",
            help="Chọn nhanh cấu hình mẫu hoặc tự kéo thanh trượt bên dưới; điểm rủi ro cập nhật tức thì.",
        )
        p_clicks = clamp(int(DEFS.get("total_clicks", 190)), 0, 1500)
        p_sub = clamp(float(DEFS.get("submission_rate", 1.0)), 0.0, 1.0)
        p_score = clamp(int(round(float(DEFS.get("score_mean", 69)))), 0, 100)
        p_active = clamp(int(round(float(DEFS.get("active_days", 10)))), 0, DEPLOY_D)
        if "Tích cực" in preset:
            p_clicks, p_sub, p_score, p_active = 450, 1.0, 85, min(20, DEPLOY_D)
        elif "Giảm tương tác" in preset:
            p_clicks, p_sub, p_score, p_active = 120, 0.67, 58, min(7, DEPLOY_D)
        elif "Bỏ bài" in preset:
            p_clicks, p_sub, p_score, p_active = 25, 0.0, 20, 2

        with st.expander("📝 1. Học tập & Tương tác VLE", expanded=True):
            form_data["submission_rate"] = st.slider(
                "Tỉ lệ nộp bài:", 0.0, 1.0, float(p_sub), 0.05,
                help="Số bài tập đã nộp chia cho tổng số bài đến hạn tính tới mốc D.",
            )
            form_data["score_mean"] = st.slider(
                "Điểm trung bình:", 0, 100, int(p_score),
                help="Điểm trung bình các bài tập đã nộp (thang 0–100).",
            )
            form_data["total_clicks"] = st.slider(
                "Tổng số clicks VLE:", 0, 1500, int(p_clicks), 10,
                help=f"Tổng số lượt tương tác trên hệ thống học trực tuyến trong {DEPLOY_D} ngày đầu.",
            )
            form_data["active_days"] = st.slider(
                "Số ngày có vào học:", 0, DEPLOY_D, int(p_active),
                help=f"Số ngày khác nhau sinh viên có truy cập VLE (tối đa {DEPLOY_D} ngày).",
            )
            form_data["clicks_last_7d"] = st.slider(
                "Clicks 7 ngày gần nhất:", 0, 300, clamp(int(p_clicks // 4), 0, 300),
                help="Số lượt click trong 7 ngày cuối trước mốc D (đo độ tích cực gần đây).",
            )
            form_data["click_velocity"] = st.slider(
                "Tốc độ click/ngày:", 0.0, 50.0, clamp(round(p_clicks / max(DEPLOY_D, 1), 1), 0.0, 50.0), 0.5,
                help="Trung bình số click mỗi ngày trong cửa sổ quan sát.",
            )
            form_data["last_active_recency"] = st.slider(
                "Số ngày từ lần học cuối:", 0, DEPLOY_D, clamp(2 if "Tích cực" in preset else 12, 0, DEPLOY_D),
                help="Số ngày kể từ lần truy cập VLE gần nhất đến mốc D (càng lớn càng vắng mặt lâu).",
            )
            form_data["relative_score_z"] = st.slider(
                "Điểm tương đối so với lớp (z-score):", -3.0, 3.0,
                clamp(0.8 if "Tích cực" in preset else (-1.2 if "Bỏ bài" in preset else float(DEFS.get("relative_score_z", 0.0))), -3.0, 3.0), 0.1,
                help="Độ lệch điểm của sinh viên so với trung bình cùng môn/kỳ học (0 = ngang mức trung bình).",
            )
            form_data["relative_clicks"] = 0.5 if "Tích cực" in preset else (-0.8 if "Bỏ bài" in preset else 0.0)
            form_data["relative_active_days"] = 0.5 if "Tích cực" in preset else (-0.8 if "Bỏ bài" in preset else 0.0)
            form_data["n_assessments_due"] = 3
            form_data["n_submitted"] = int(round(3 * form_data["submission_rate"]))

        with st.expander("👤 2. Hồ sơ cá nhân & Đăng ký", expanded=False):
            g = st.selectbox("Giới tính:", ["Nam", "Nữ"], help="Giới tính sinh viên ghi nhận trong OULAD.")
            form_data["gender"] = "M" if g == "Nam" else "F"
            age_lbl = st.selectbox(
                "Nhóm tuổi:",
                ["Dưới 35", "35-55", "Trên 55"],
                index=clamp(int(round(float(DEFS.get("age_band_ord", 0)))), 0, 2),
                help="Bộ dữ liệu OULAD chỉ cung cấp theo 3 nhóm tuổi (Dưới 35 / 35-55 / Trên 55), không có tuổi chính xác.",
            )
            form_data["age_band_ord"] = {"Dưới 35": 0, "35-55": 1, "Trên 55": 2}[age_lbl]
            form_data["imd_band_ord"] = st.slider(
                "Chỉ số vùng IMD (0 = khó khăn nhất, 9 = ít khó khăn nhất):",
                0, 9, clamp(int(round(float(DEFS.get("imd_band_ord", 4)))), 0, 9),
                help="Chỉ số thiếu thốn đa chiều (Index of Multiple Deprivation) tại Anh: 0 = khu vực khó khăn nhất, 9 = ít khó khăn nhất.",
            )
            edu = st.selectbox(
                "Trình độ học vấn:",
                ["Chưa có bằng", "Dưới A Level", "A Level/tương đương", "Đại học", "Sau đại học"],
                index=clamp(int(round(float(DEFS.get("highest_education_ord", 2)))), 0, 4),
                help="Trình độ học vấn cao nhất trước khi vào khóa học.",
            )
            form_data["highest_education_ord"] = {"Chưa có bằng": 0, "Dưới A Level": 1, "A Level/tương đương": 2, "Đại học": 3, "Sau đại học": 4}[edu]
            form_data["num_of_prev_attempts"] = st.number_input(
                "Số lần đăng ký trước:", 0, 6, clamp(int(round(float(DEFS.get("num_of_prev_attempts", 0)))), 0, 6), step=1,
                help="Số lần sinh viên từng học lại học phần này trước đây.",
            )
            form_data["studied_credits"] = st.number_input(
                "Tín chỉ đăng ký:", 30, 240, clamp(int(round(float(DEFS.get("studied_credits", 60)))), 30, 240), step=30,
                help="Tổng số tín chỉ sinh viên đang theo học trong học kỳ.",
            )
            form_data["date_registration"] = st.slider(
                "Ngày đăng ký (so với ngày khai giảng):", -300, 30,
                clamp(int(round(float(DEFS.get("date_registration", -30)))), -300, 30),
                help="Số ngày đăng ký trước ngày bắt đầu khóa học (ví dụ -30 là đăng ký sớm 30 ngày).",
            )
            dis = st.selectbox("Khuyết tật:", ["Không", "Có"], help="Sinh viên có khai báo hỗ trợ khuyết tật hay không.")
            form_data["disability"] = "Y" if dis == "Có" else "N"
            form_data["code_module"] = st.selectbox("Mã môn:", MODULES, index=1, help="Mã học phần OULAD (AAA–GGG).")
            form_data["code_presentation"] = st.selectbox("Kỳ học:", PRESENTATIONS, index=1, help="Kỳ khai giảng (B = tháng 2, J = tháng 10).")

    else:
        st.markdown('<div style="font-size:13px;color:#475569;">Tải file CSV để dự báo hàng loạt:</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Chọn file CSV", type=["csv"], label_visibility="collapsed")
        sp = ART_DIR / "sample_students.csv"
        if sp.exists():
            with open(sp, "rb") as f_samp:
                st.download_button("📥 Tải CSV mẫu", f_samp, file_name="sample_students.csv", mime="text/csv", use_container_width=True)

    st.markdown('<div style="height:20px;"></div>', unsafe_allow_html=True)
    st.caption(f"OULAD Early Warning • Mốc D={DEPLOY_D} • VKU ML Project")

# ==================================================================
# TABS CHÍNH
# ==================================================================
tab_pred, tab_research, tab_model, tab_glossary, tab_limits, tab_about = st.tabs([
    "🎯 Kết quả Dự đoán",
    "🔬 Kết quả nghiên cứu",
    "📊 Yếu tố Rủi ro",
    "📖 Thuật ngữ",
    "⚠️ Hạn chế",
    "ℹ️ Tổng quan",
])

# ------------------------------------------------------------------
# TAB 1: KẾT QUẢ DỰ ĐOÁN
# ------------------------------------------------------------------
with tab_pred:
    if mode.startswith("Tải danh sách CSV"):
        if uploaded_file is not None:
            try:
                df_up = pd.read_csv(uploaded_file)
                st.markdown(f"#### 📄 Kết quả cho {len(df_up)} sinh viên")
                df_raw = resolve_categorical(df_up)
                proba, clusters = predict_batch(df_raw)
                res = df_up.copy()
                res["Điểm rủi ro (/100)"] = (proba * 100).round(1)
                res["Mức rủi ro"] = [risk_label(p)[0] for p in proba]
                res["Phân nhóm hành vi"] = [f"Cụm {c}" for c in clusters]
                n_high = int((proba >= RISK_HIGH).sum())
                n_med = int(((proba >= RISK_LOW) & (proba < RISK_HIGH)).sum())
                n_low = int((proba < RISK_LOW).sum())
                c1, c2, c3 = st.columns(3)
                c1.metric("🔴 Mức Cao", f"{n_high} SV", f"{n_high/len(df_up):.1%}")
                c2.metric("🟡 Mức Trung bình", f"{n_med} SV", f"{n_med/len(df_up):.1%}")
                c3.metric("🟢 Mức Thấp", f"{n_low} SV", f"{n_low/len(df_up):.1%}")
                st.dataframe(res[["Điểm rủi ro (/100)", "Mức rủi ro", "Phân nhóm hành vi"]].head(50), use_container_width=True)
                st.download_button("📥 Xuất kết quả CSV", res.to_csv(index=False).encode("utf-8"), "du_bao_nguy_co.csv", "text/csv")
            except Exception as e:
                st.error(f"Lỗi xử lý file: {e}")
        else:
            st.info("👈 Vui lòng chọn file CSV ở thanh bên trái.")
    else:
        try:
            if mode.startswith("Chọn sinh viên thật") and len(SAMPLE_STUDENTS) > 0:
                row_df = SAMPLE_STUDENTS.iloc[[idx_sel]][SO_COLS + NOM_COLS].reset_index(drop=True)
            else:
                row_df = build_form_row(form_data)

            proba, clusters = predict_batch(row_df)
            p = float(proba[0])
            cl = int(clusters[0])
            lbl_text, lbl_color, lbl_bg, lbl_border, band_key = risk_label(p)
            band_rate = BAND_RATES.get(band_key)
            band_rate_str = f"Tỉ lệ thôi học thực tế ở mức này: {band_rate:.1%}" if band_rate is not None else ""
            cname, cdesc = CLUSTER_DESC.get(cl, (f"Cụm {cl}", ""))
            pct = float(np.mean(P_SAMPLE <= p)) * 100

            gauge_low = RISK_LOW * 100
            gauge_mid = (RISK_HIGH - RISK_LOW) * 100
            gauge_high = (1 - RISK_HIGH) * 100
            pin_pct = min(max(p * 100, 4), 96)
            score_int = int(round(p * 100))
            pct_int = int(round(pct))
            gl_int = int(round(gauge_low))
            gh_int = int(round(RISK_HIGH * 100))

            sc = (
                '<div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:16px;'
                'padding:28px 32px;margin-bottom:24px;box-shadow:0 4px 6px -1px rgba(0,0,0,0.04);">'
                '<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:20px;">'
                "<div>"
                '<div style="font-size:12px;font-weight:700;color:#64748B;text-transform:uppercase;letter-spacing:.06em;margin-bottom:6px;">'
                "Điểm rủi ro (xếp hạng tương đối)</div>"
                '<div style="display:flex;align-items:baseline;gap:8px;">'
                f'<span style="font-size:56px;font-weight:900;color:#0F172A;line-height:1;">{score_int}</span>'
                '<span style="font-size:22px;color:#94A3B8;font-weight:400;">/100</span>'
                "</div>"
                '<div style="margin-top:8px;font-size:14px;color:#64748B;">'
                f'Cao hơn <strong style="color:#0F172A;">{pct_int}%</strong> sinh viên trong tập mẫu. {band_rate_str}'
                "</div></div>"
                '<div style="text-align:right;">'
                '<div style="font-size:12px;font-weight:700;color:#64748B;text-transform:uppercase;letter-spacing:.06em;margin-bottom:8px;">Mức rủi ro</div>'
                f'<div style="display:inline-block;background:{lbl_bg};border:1.5px solid {lbl_border};'
                f'color:{lbl_color};padding:8px 22px;border-radius:30px;font-size:17px;font-weight:700;">{lbl_text}</div>'
                f'<div style="font-size:13px;color:#64748B;margin-top:8px;">Phân nhóm: <strong>{cname}</strong> ({cdesc.split(": ")[-1]})</div>'
                "</div></div>"
                '<div style="margin-top:28px;">'
                '<div style="display:flex;justify-content:space-between;font-size:12px;font-weight:600;margin-bottom:6px;">'
                f'<span style="color:#16A34A;">🟢 Thấp (0–{gl_int})</span>'
                f'<span style="color:#D97706;">🟡 Trung bình ({gl_int}–{gh_int})</span>'
                f'<span style="color:#DC2626;">🔴 Cao ({gh_int}–100)</span>'
                "</div>"
                '<div style="position:relative;height:16px;background:#E2E8F0;border-radius:8px;overflow:hidden;display:flex;">'
                f'<div style="width:{gauge_low:.1f}%;background:#22C55E;"></div>'
                f'<div style="width:{gauge_mid:.1f}%;background:#F59E0B;"></div>'
                f'<div style="width:{gauge_high:.1f}%;background:#EF4444;"></div>'
                "</div>"
                '<div style="position:relative;margin-top:8px;height:28px;">'
                f'<div style="position:absolute;left:{pin_pct:.1f}%;transform:translateX(-50%);'
                'background:#0F172A;color:#FFFFFF;padding:3px 10px;border-radius:6px;'
                'font-size:12px;font-weight:700;white-space:nowrap;box-shadow:0 2px 4px rgba(0,0,0,.2);">'
                f"▲ {score_int}</div></div></div></div>"
            )
            st.markdown(sc, unsafe_allow_html=True)

            col_rec, col_fact = st.columns(2)
            with col_rec:
                if p >= RISK_HIGH:
                    rtitle = "🚨 Đề xuất can thiệp Khẩn cấp"
                    ritems = (
                        '<div style="margin-bottom:10px;">• <strong>Liên hệ trực tiếp:</strong> Cố vấn gặp hoặc gọi điện trong 48h.</div>'
                        '<div style="margin-bottom:10px;">• <strong>Rà soát bài tập:</strong> Hỗ trợ gia hạn hoặc hướng dẫn bù bài.</div>'
                        "<div>• <strong>Tìm nguyên nhân:</strong> Kỹ thuật VLE, sức khỏe hay tài chính/cá nhân?</div>"
                    )
                    rbg, rborder = "#FEF2F2", "#F87171"
                elif p >= RISK_LOW:
                    rtitle = "⚠️ Đề xuất quan sát & Nhắc nhở"
                    ritems = (
                        '<div style="margin-bottom:10px;">• <strong>Gửi email nhắc:</strong> Tự động cảnh báo hạn nộp bài sắp tới.</div>'
                        '<div style="margin-bottom:10px;">• <strong>Theo dõi tuần tiếp theo:</strong> Nếu click không tăng → chuyển lên can thiệp cấp 1.</div>'
                        "<div>• <strong>Giới thiệu trợ giảng:</strong> Gửi tài liệu ôn tập và lịch phụ đạo.</div>"
                    )
                    rbg, rborder = "#FFFBEB", "#FCD34D"
                else:
                    rtitle = "✅ Tình trạng học tập Tốt"
                    ritems = (
                        '<div style="margin-bottom:10px;">• <strong>Duy trì tiến độ:</strong> Sinh viên đang tương tác tích cực, nộp bài đúng hạn.</div>'
                        "<div>• <strong>Không cần can thiệp:</strong> Tiếp tục theo dõi định kỳ.</div>"
                    )
                    rbg, rborder = "#F0FDF4", "#86EFAC"

                rec_html = (
                    f'<div style="background:{rbg};border:1.5px solid {rborder};border-radius:12px;padding:22px;min-height:160px;">'
                    f'<div style="font-size:16px;font-weight:700;color:#0F172A;margin-bottom:12px;">{rtitle}</div>'
                    f'<div style="font-size:14px;color:#334155;line-height:1.75;">{ritems}</div>'
                    "</div>"
                )
                st.markdown(rec_html, unsafe_allow_html=True)

            with col_fact:
                if mode.startswith("Chọn sinh viên thật") and len(SAMPLE_STUDENTS) > 0:
                    y_col = "y" if "y" in SAMPLE_STUDENTS.columns else "y_thuc_te"
                    thuc_te = int(SAMPLE_STUDENTS.iloc[idx_sel].get(y_col, -1))
                    if thuc_te != -1:
                        tt_str = "ĐÃ THÔI HỌC" if thuc_te == 1 else "VẪN TIẾP TỤC HỌC"
                        tt_color = "#DC2626" if thuc_te == 1 else "#16A34A"
                        tt_desc = (
                            "Mô hình đã xếp vào nhóm cần chú ý/nguy cơ cao!" if (thuc_te == 1 and p >= RISK_LOW)
                            else ("Dự báo khớp kết quả tích cực thực tế." if (thuc_te == 0 and p < RISK_HIGH)
                            else "Cần kết hợp đánh giá định tính của giảng viên.")
                        )
                        fact_html = (
                            '<div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:12px;padding:22px;min-height:160px;">'
                            '<div style="font-size:11px;font-weight:700;color:#64748B;text-transform:uppercase;margin-bottom:6px;">Kết quả thực tế sau khóa học</div>'
                            f'<div style="font-size:26px;font-weight:800;color:{tt_color};margin-bottom:8px;">{tt_str}</div>'
                            f'<div style="font-size:14px;color:#475569;line-height:1.65;">{tt_desc}</div>'
                            f'<div style="margin-top:14px;padding-top:10px;border-top:1px solid #F1F5F9;font-size:12px;color:#94A3B8;">Đối chiếu từ {len(SAMPLE_STUDENTS)} sinh viên mẫu OULAD.</div>'
                            "</div>"
                        )
                        st.markdown(fact_html, unsafe_allow_html=True)
                else:
                    pl_html = (
                        '<div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:12px;padding:22px;min-height:160px;">'
                        '<div style="font-size:11px;font-weight:700;color:#64748B;text-transform:uppercase;margin-bottom:8px;">Nguyên lý xếp hạng rủi ro</div>'
                        '<div style="font-size:14px;color:#475569;line-height:1.7;">'
                        f'Điểm <strong>{score_int}</strong> là xếp hạng tương đối so với bạn cùng khóa (không phải xác suất tuyệt đối).<br><br>'
                        "<strong>Phân ngưỡng (phân vị 70 / 90):</strong><br>"
                        f"• <strong>Dưới {gl_int}</strong>: Mức Thấp (An toàn)<br>"
                        f"• <strong>{gl_int}–{gh_int}</strong>: Mức Trung bình (Cần quan sát)<br>"
                        f"• <strong>Trên {gh_int}</strong>: Mức Cao (Báo động đỏ)"
                        "</div></div>"
                    )
                    st.markdown(pl_html, unsafe_allow_html=True)

            st.markdown('<h3 style="margin:28px 0 14px;font-size:18px;font-weight:700;color:#0F172A;">Phân tích độ nhạy: Yếu tố nào làm tăng nguy cơ?</h3>', unsafe_allow_html=True)
            top_items = list(TOP10.items())[:6]
            _, sens = local_sensitivity(row_df, [f for f, _ in top_items])
            sens_valid = [t for t in sens if t[1] > 0.005]
            if sens_valid:
                cols_s = st.columns(min(len(sens_valid), 3))
                for i, (feat, delta) in enumerate(sens_valid[:3]):
                    with cols_s[i]:
                        vi = TOP10_VI.get(feat, feat)
                        sens_html = (
                            '<div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:10px;padding:18px;'
                            'box-shadow:0 1px 3px rgba(0,0,0,.04);text-align:center;">'
                            '<div style="font-size:12px;color:#64748B;font-weight:600;margin-bottom:4px;">Nếu giảm 30%:</div>'
                            f'<div style="font-size:15px;font-weight:700;color:#0F172A;margin-bottom:6px;">{vi}</div>'
                            f'<div style="font-size:18px;font-weight:800;color:#DC2626;">+{delta*100:.1f} điểm rủi ro</div>'
                            "</div>"
                        )
                        st.markdown(sens_html, unsafe_allow_html=True)
            else:
                st.info("Ở hồ sơ này, giảm nhẹ từng yếu tố đơn lẻ chưa làm biến động lớn điểm rủi ro.")
        except Exception as e:
            st.error(f"Lỗi dự đoán: {e}")

# ------------------------------------------------------------------
# TAB 2: KẾT QUẢ NGHIÊN CỨU (10 MỤC + HÌNH TỔNG KẾT)
# ------------------------------------------------------------------
with tab_research:
    st.markdown("### 🔬 Tổng hợp Kết quả Nghiên cứu theo 8 bước")
    show_img_safe(FIG_DIR / "step8_summary_figure.png", caption="Hình tổng kết 4 ô: F1 theo mốc D, Ma trận nhầm lẫn, Top đặc trưng và Mức rủi ro")
    st.divider()

    # 1. Mô hình nền vs mô hình chính
    st.markdown("#### 1. Mô hình nền so với mô hình chính")
    bsl_df = load_csv_safe(str(TABLE_DIR / "baseline_metrics.csv"))
    c_b1, c_b2 = st.columns(2)
    with c_b1:
        if bsl_df is not None:
            st.dataframe(bsl_df, use_container_width=True, hide_index=True)
        else:
            st.warning("Thiếu file `artifacts/tables/baseline_metrics.csv`.")
    with c_b2:
        if EVAL_RESULTS is not None:
            st.dataframe(EVAL_RESULTS, use_container_width=True, hide_index=True)
        else:
            st.warning("Thiếu file `artifacts/tables/evaluation_results.csv`.")
    if bsl_df is not None and EVAL_RESULTS is not None and not EVAL_RESULTS.empty:
        ev_d = EVAL_RESULTS[(EVAL_RESULTS["D"] == DEPLOY_D) & (EVAL_RESULTS["Mô hình"] == BEST_MODEL_NAME)]
        bs_all = bsl_df[(bsl_df["D"] == DEPLOY_D) & (bsl_df["Mô hình"].str.contains("tất cả", case=False, na=False))]
        if not ev_d.empty and not bs_all.empty:
            f1_m = float(ev_d.iloc[0]["F1"])
            f1_b = float(bs_all.iloc[0]["F1"])
            st.info(f"**Kết luận:** Tại D={DEPLOY_D}, mô hình chính ({BEST_MODEL_NAME}) đạt F1={f1_m:.4f}, vượt mô hình nền đoán tất cả thôi học (F1={f1_b:.4f}).")

    # 2. Bỏ từng nhóm đặc trưng (Ablation)
    st.markdown("#### 2. Thí nghiệm nhóm đặc trưng (Ablation)")
    abl_df = load_csv_safe(str(TABLE_DIR / "ablation.csv"))
    if abl_df is not None and not abl_df.empty:
        st.dataframe(abl_df, use_container_width=True, hide_index=True)
        best_abl = abl_df.loc[abl_df["F1 CV (mean)"].idxmax()]
        st.info(f"**Kết luận:** Nhóm đặc trưng '{best_abl['Nhóm đặc trưng']}' đạt F1 CV cao nhất là {best_abl['F1 CV (mean)']:.4f} (±{best_abl['F1 CV (std)']:.4f}).")
    else:
        st.warning("Thiếu file `artifacts/tables/ablation.csv`.")

    # 3. So sánh các thuật toán bằng cross-validation
    st.markdown("#### 3. So sánh các thuật toán bằng Cross-Validation")
    mc_df = load_csv_safe(str(TABLE_DIR / "model_comparison.csv"))
    c_m1, c_m2 = st.columns(2)
    with c_m1:
        if mc_df is not None and not mc_df.empty:
            st.dataframe(mc_df, use_container_width=True, hide_index=True)
        elif EVAL_RESULTS is not None:
            st.dataframe(EVAL_RESULTS[EVAL_RESULTS["D"] == DEPLOY_D], use_container_width=True, hide_index=True)
        else:
            st.warning("Thiếu file `artifacts/tables/model_comparison.csv`.")
    with c_m2:
        show_img_safe(FIG_DIR / "step5_model_comparison.png")
    st.info(f"**Kết luận:** Sau tinh chỉnh CV {CV_FOLDS}-fold tại D={DEPLOY_D}, {BEST_MODEL_NAME} được chọn triển khai với CV F1={CV_F1_DEPLOY:.4f} (Test F1={F1_DEPLOY:.4f}).")

    # 4. Kết quả theo mốc D
    st.markdown("#### 4. Kết quả theo mốc thời gian D")
    rd_df = load_csv_safe(str(TABLE_DIR / "results_by_deadline.csv"))
    c_d1, c_d2 = st.columns(2)
    with c_d1:
        if rd_df is not None and not rd_df.empty:
            st.dataframe(rd_df, use_container_width=True, hide_index=True)
        else:
            st.warning("Thiếu file `artifacts/tables/results_by_deadline.csv`.")
    with c_d2:
        show_img_safe(FIG_DIR / "step7_metrics_by_deadline.png")
    if rd_df is not None and not rd_df.empty:
        best_d_row = rd_df.loc[rd_df["F1"].idxmax()]
        st.info(f"**Kết luận:** F1 trên tập test đạt cao nhất là {best_d_row['F1']:.4f} tại mốc D={int(best_d_row['D'])} ngày (Recall={best_d_row['Recall']:.4f}).")

    # 5. Bảng cảnh báo top-k%
    st.markdown("#### 5. Bảng cảnh báo Top-k% sinh viên")
    tk_df = load_csv_safe(str(TABLE_DIR / "top_k_alerts.csv"))
    if tk_df is not None and not tk_df.empty:
        st.dataframe(tk_df, use_container_width=True, hide_index=True)
        r_top5 = tk_df.iloc[0]
        r_top30 = tk_df.iloc[-1]
        st.info(
            f"**Kết luận:** Nhóm {r_top5['Top %']} ({int(r_top5['k sinh viên'])} SV) đạt Precision@k={r_top5['Precision@k']:.4f} "
            f"(Lift={r_top5['Lift']:.2f}x); mở rộng lên {r_top30['Top %']} bắt được {r_top30['Recall@k']:.1%} tổng số ca thôi học."
        )
    else:
        st.warning("Thiếu file `artifacts/tables/top_k_alerts.csv`.")

    # 6. Khái quát theo năm học
    st.markdown("#### 6. Khái quát theo năm học (2013 → 2014)")
    st.caption("Cách chia: Huấn luyện trên khóa 2013 (2013B, 2013J), kiểm tra trên khóa 2014 (2014B, 2014J); loại khỏi tập test các sinh viên đã có mặt ở tập train.")
    yr_df = load_csv_safe(str(TABLE_DIR / "results_by_year.csv"))
    if yr_df is not None and not yr_df.empty:
        st.dataframe(yr_df, use_container_width=True, hide_index=True)
        yr_dep = yr_df[yr_df["D"] == DEPLOY_D].iloc[0] if (yr_df["D"] == DEPLOY_D).any() else yr_df.iloc[0]
        st.info(f"**Kết luận:** Khi tổng quát sang năm 2014 tại D={int(yr_dep['D'])}, mô hình đạt F1={yr_dep['F1']:.4f} trên {int(yr_dep['N test'])} sinh viên mới.")
    else:
        st.warning("Thiếu file `artifacts/tables/results_by_year.csv`.")

    # 7. Kết quả theo nhóm
    st.markdown("#### 7. Kết quả theo nhóm nhân khẩu học")
    st.caption("⚠️ Lưu ý: Nhóm nhỏ, chỉ mang tính thống kê mô tả (nhóm < 20 mẫu không đủ ý nghĩa thống kê).")
    grp_df = load_csv_safe(str(TABLE_DIR / "results_by_group.csv"))
    if grp_df is not None and not grp_df.empty:
        st.dataframe(grp_df, use_container_width=True, hide_index=True)
        top_grp = grp_df.loc[grp_df["Recall"].idxmax()]
        st.info(f"**Kết luận:** Trong các nhóm thống kê tại D={DEPLOY_D}, nhóm {top_grp['Nhóm']}={top_grp['Giá trị']} (N={int(top_grp['N'])}) có Recall cao nhất là {top_grp['Recall']:.3f}.")
    else:
        st.warning("Thiếu file `artifacts/tables/results_by_group.csv`.")

    # 8. Ma trận nhầm lẫn, độ quan trọng đặc trưng, sơ đồ cây quyết định
    st.markdown("#### 8. Ma trận nhầm lẫn, Độ quan trọng đặc trưng & Sơ đồ cây quyết định")
    c_v1, c_v2 = st.columns(2)
    with c_v1:
        show_img_safe(FIG_DIR / "step7_confusion_matrices.png")
    with c_v2:
        show_img_safe(FIG_DIR / "step7_feature_importance.png")
    show_img_safe(FIG_DIR / "step7_decision_tree.png")
    if FI_DF is not None and not FI_DF.empty:
        top1 = FI_DF.iloc[0]
        st.info(f"**Kết luận:** Đặc trưng quan trọng nhất của {BEST_MODEL_NAME} là `{top1['Đặc trưng']}` với trọng số {top1['Độ quan trọng']:.4f}.")

    # 9. Phân cụm K-Means
    st.markdown("#### 9. Phân cụm hành vi K-Means")
    c_k1, c_k2 = st.columns(2)
    with c_k1:
        if CLUSTER_PROFILES is not None and not CLUSTER_PROFILES.empty:
            st.dataframe(CLUSTER_PROFILES, use_container_width=True, hide_index=True)
        else:
            st.warning("Thiếu file `artifacts/tables/cluster_profiles.csv`.")
    with c_k2:
        show_img_safe(FIG_DIR / "step3_kmeans_elbow.png")
    if CLUSTER_PROFILES is not None and not CLUSTER_PROFILES.empty:
        hi_cl = CLUSTER_PROFILES.loc[CLUSTER_PROFILES["Tỉ lệ thôi học"].idxmax()]
        lo_cl = CLUSTER_PROFILES.loc[CLUSTER_PROFILES["Tỉ lệ thôi học"].idxmin()]
        st.info(
            f"**Kết luận:** K-Means chia thành {len(CLUSTER_PROFILES)} cụm; Cụm {int(hi_cl['Cụm'])} có tỉ lệ thôi học cao nhất ({hi_cl['Tỉ lệ thôi học']:.1%}) "
            f"so với Cụm {int(lo_cl['Cụm'])} ({lo_cl['Tỉ lệ thôi học']:.1%})."
        )

    # 10. Kiểm tra rò rỉ dữ liệu
    st.markdown("#### 10. Kiểm tra chống rò rỉ dữ liệu")
    lk_df = load_csv_safe(str(TABLE_DIR / "leakage_check.csv"))
    if lk_df is not None and not lk_df.empty:
        st.dataframe(lk_df, use_container_width=True, hide_index=True)
        n_ok = int((lk_df["Kết quả"] == "Đạt").sum())
        st.info(f"**Kết luận:** Đã kiểm tra {len(lk_df)} điều kiện chống rò rỉ, kết quả {n_ok}/{len(lk_df)} Đạt.")
    else:
        st.warning("Thiếu file `artifacts/tables/leakage_check.csv`.")

# ------------------------------------------------------------------
# TAB 3: PHÂN TÍCH YẾU TỐ RỦI RO
# ------------------------------------------------------------------
with tab_model:
    st.markdown('<h3 style="margin-top:0;font-size:20px;font-weight:700;color:#0F172A;">Mô hình Học máy & Trọng số Đặc trưng</h3>', unsafe_allow_html=True)
    st.markdown(f'<p style="font-size:14px;color:#64748B;">{BEST_MODEL_NAME} phân tích {DEPLOY_D} ngày đầu để xác định chỉ báo sớm quan trọng nhất.</p>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 1. Top 15 Đặc trưng quan trọng nhất")
        show_img_safe(FIG_DIR / "step7_feature_importance.png")
    with c2:
        st.markdown("#### 2. Tỉ lệ thôi học theo Mức rủi ro")
        show_img_safe(FIG_DIR / "step7_risk_levels.png")
    st.divider()
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("#### 3. Chọn số cụm K-Means (Elbow)")
        show_img_safe(FIG_DIR / "step3_kmeans_elbow.png")
    with c4:
        st.markdown("#### 4. Phân tích thành phần chính (PCA)")
        show_img_safe(FIG_DIR / "step3_pca_variance.png")

# ------------------------------------------------------------------
# TAB 4: THUẬT NGỮ
# ------------------------------------------------------------------
with tab_glossary:
    st.markdown("### 📖 Giải thích Thuật ngữ (Tiếng Việt đơn giản)")
    terms = [
        ("IMD (Index of Multiple Deprivation)", "Chỉ số đánh giá mức độ thiếu thốn của khu vực sinh sống tại Anh. Trong app quy ước: 0 = khu vực khó khăn nhất, 9 = ít khó khăn nhất."),
        ("Nhóm tuổi", "OULAD chỉ công bố 3 nhóm tuổi: Dưới 35, 35–55, và Trên 55 (không có số tuổi chính xác của từng sinh viên)."),
        ("Trình độ học vấn", "Bằng cấp cao nhất sinh viên có trước khi vào khóa học (từ Chưa có bằng đến Sau đại học)."),
        ("Số lần đăng ký trước", "Số lần sinh viên từng đăng ký lại môn học này trước kỳ hiện tại."),
        ("Tín chỉ", "Tổng số tín chỉ sinh viên đăng ký học trong kỳ (phản ánh khối lượng học tập)."),
        ("Ngày đăng ký", "Số ngày tính từ lúc đăng ký đến ngày khai giảng; giá trị âm nghĩa là đăng ký sớm trước ngày khai giảng."),
        ("Z-score so với lớp (relative_score_z)", "Điểm của sinh viên cao hay thấp hơn mức trung bình của bạn cùng môn/kỳ bao nhiêu độ lệch chuẩn (0 = đúng bằng trung bình lớp)."),
        ("Precision (Độ chính xác dương)", "Trong số những sinh viên bị mô hình cảnh báo 'Thôi học', có bao nhiêu phần trăm thực sự thôi học."),
        ("Recall (Độ nhạy / Độ phủ)", "Trong số tất cả sinh viên thực tế thôi học, mô hình phát hiện được bao nhiêu phần trăm."),
        ("F1-Score", "Trung bình điều hòa giữa Precision và Recall, dùng để cân bằng giữa việc bắt sót và báo nhầm."),
        ("Lift", "Mức độ vượt trội của nhóm cảnh báo top-k% so với chọn ngẫu nhiên (ví dụ Lift = 3x nghĩa là tỉ lệ thôi học cao gấp 3 lần trung bình chung)."),
        ("Mô hình nền (Baseline)", "Mô hình đơn giản nhất làm chuẩn đối chiếu: 'đoán không ai thôi học' và 'đoán tất cả đều thôi học'."),
        ("Mức rủi ro (Thấp / Trung bình / Cao)", "Phân tầng theo phân vị 70 và 90 của điểm rủi ro trên tập kiểm tra để giảng viên ưu tiên nguồn lực hỗ trợ."),
    ]
    for name, desc in terms:
        st.markdown(f"- **{name}:** {desc}")

# ------------------------------------------------------------------
# TAB 5: HẠN CHẾ
# ------------------------------------------------------------------
with tab_limits:
    st.markdown("### ⚠️ Hạn chế của Dữ liệu và Mô hình")
    st.markdown(
        "- **Bối cảnh dữ liệu Anh (OULAD):** Dữ liệu được thu thập từ trường đại học đào tạo từ xa Open University (Vương quốc Anh), hành vi học trực tuyến và các yếu tố xã hội (như chỉ số IMD) khác với sinh viên đại học chính quy tại Việt Nam.\n"
        "- **Nhãn `Withdrawn` có nhiều nguyên nhân ngoài học tập:** Sinh viên rút học phần có thể do tài chính, sức khỏe, gia đình hoặc công việc — những yếu tố không xuất hiện trong nhật ký click VLE hay điểm bài tập.\n"
        "- **Điểm rủi ro là xếp hạng tương đối:** Điểm từ 0–100 phản ánh thứ tự ưu tiên nguy cơ so với bạn cùng khóa (do mô hình dùng `class_weight`/`sample_weight` xử lý lệch lớp), **không** phải xác suất thôi học tuyệt đối.\n"
        f"- **Đánh giá tại một mốc thời gian chính (D = {DEPLOY_D}):** Mô hình triển khai chụp cắt ngang hành vi trong {DEPLOY_D} ngày đầu, chưa theo dõi diễn biến liên tục qua từng tuần.\n"
        "- **Chưa kiểm chứng trên sinh viên VKU:** Cần hiệu chỉnh lại đặc trưng và đánh giá trên dữ liệu thực tế của VKU trước khi áp dụng chính thức."
    )

# ------------------------------------------------------------------
# TAB 6: TỔNG QUAN DỰ ÁN
# ------------------------------------------------------------------
with tab_about:
    st.markdown("### ℹ️ Tổng quan Dự án")
    st.markdown(
        f"Dự án **Dự đoán sinh viên thôi học sớm (OULAD)** áp dụng quy trình 8 bước Học máy cổ điển trên `scikit-learn` "
        f"(không sử dụng Deep Learning, XGBoost, LightGBM, SMOTE hay ROC-AUC). "
        f"Các mốc thời gian khảo sát gồm `D = {DEADLINES}` ngày, mốc triển khai chính `D = {DEPLOY_D}` ngày, "
        f"tách train/test và Cross-Validation ({CV_FOLDS}-fold) theo `id_student` để chống rò rỉ dữ liệu."
    )
    st.markdown(
        "**Tài liệu tham khảo:**\n"
        "- Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). *Open University Learning Analytics dataset*. Scientific Data, 4, 170171.\n"
        "- Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR, 12, 2825–2830."
    )
