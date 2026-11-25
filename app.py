# -*- coding: utf-8 -*-
"""
OULAD Student Early Warning System
Giao diện dashboard chuyên nghiệp - Modern SaaS design.
HTML được gán vào biến string TRƯỚC khi truyền vào st.markdown() để tránh Streamlit
parse indented HTML thành code block.
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import streamlit as st

# ------------------------------------------------------------------
# 0. Cấu hình & import custom transformer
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

# ------------------------------------------------------------------
# CSS toàn cục
# ------------------------------------------------------------------
CSS = """
<style>
html, body, [data-testid="stAppViewContainer"] {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif;
    color: #0F172A;
    background-color: #F8FAFC;
    font-size: 15px;
}
.block-container {
    padding-top: 1.5rem !important;
    padding-bottom: 3rem !important;
    max-width: 1280px !important;
}
[data-testid="stSidebar"] {
    background-color: #FFFFFF !important;
    border-right: 1px solid #E2E8F0;
}
[data-testid="stSidebar"] h1,[data-testid="stSidebar"] h2,[data-testid="stSidebar"] h3 {
    color: #0F172A !important;
}
[data-testid="stTabs"] [data-baseweb="tab-list"] {
    gap: 6px;
    border-bottom: 2px solid #E2E8F0;
    padding-bottom: 2px;
}
[data-testid="stTabs"] [data-baseweb="tab"] {
    font-size: 14px !important;
    font-weight: 600 !important;
    padding: 10px 18px !important;
    border-radius: 8px 8px 0 0 !important;
    color: #475569 !important;
    background: transparent !important;
}
[data-testid="stTabs"] [aria-selected="true"] {
    color: #2563EB !important;
    border-bottom: 2px solid #2563EB !important;
}
.stButton > button {
    font-size: 14px !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    padding: 10px 20px !important;
}
[data-testid="stMetricLabel"] { font-size: 12px !important; }
[data-testid="stMetricValue"] { font-size: 24px !important; font-weight: 700 !important; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ------------------------------------------------------------------
# 1. Load artifacts
# ------------------------------------------------------------------
@st.cache_resource(show_spinner="Đang khởi tạo hệ thống…")
def load_artifacts():
    model    = joblib.load(MODEL_DIR / "best_model.joblib")
    pre      = model.named_steps["pre"]
    so_cols  = list(pre.transformers_[0][2])
    nom_cols = list(pre.transformers_[1][2])
    if "cluster" in model.named_steps:
        ca           = model.named_steps["cluster"]
        kmeans       = ca.kmeans
        behavior_idx = ca.behavior_idx
    else:
        kmeans       = joblib.load(MODEL_DIR / "kmeans.joblib")
        static_cols  = {
            "age_band_ord", "imd_band_ord", "highest_education_ord",
            "num_of_prev_attempts", "studied_credits", "date_registration", "has_disability",
        }
        behavior_idx = [i for i, c in enumerate(so_cols) if c not in static_cols]
    with open(ART_DIR / "feature_names.txt", encoding="utf-8") as f:
        feat_names = [l.strip() for l in f if l.strip()]
    with open(ART_DIR / "summary.json", encoding="utf-8") as f:
        summary = json.load(f)
    with open(ART_DIR / "defaults_median.json", encoding="utf-8") as f:
        defs = json.load(f)
    cp  = pd.read_csv(TABLE_DIR / "cluster_profiles.csv")
    ev  = pd.read_csv(TABLE_DIR / "evaluation_results.csv")
    ss  = pd.read_csv(ART_DIR / "sample_students.csv")
    return model, pre, kmeans, behavior_idx, so_cols, nom_cols, feat_names, summary, defs, cp, ev, ss

(MODEL, PRE, KMEANS, BEHAVIOR_IDX, SO_COLS, NOM_COLS, FEAT_NAMES,
 SUMMARY, DEFS, CLUSTER_PROFILES, EVAL_RESULTS, SAMPLE_STUDENTS) = load_artifacts()

_rb       = SUMMARY.get("risk_bands", {})
RISK_LOW  = float(_rb.get("nguong_trung_binh", 0.50))
RISK_HIGH = float(_rb.get("nguong_cao",        0.67))

MODULES       = ["AAA","BBB","CCC","DDD","EEE","FFF","GGG"]
PRESENTATIONS = ["2013B","2013J","2014B","2014J"]
TOP10         = SUMMARY.get("top10_features", {})
TOP10_VI = {
    "submission_rate":      "Tỉ lệ nộp bài",
    "relative_score_z":     "Điểm tương đối (z)",
    "score_mean":           "Điểm TB bài tập",
    "score_min":            "Điểm thấp nhất",
    "weighted_score_mean":  "Điểm TB có trọng số",
    "score_max":            "Điểm cao nhất",
    "clicks_last_7d":       "Clicks 7 ngày gần",
    "click_velocity":       "Tốc độ click/ngày",
    "relative_clicks":      "Clicks so với bạn",
    "relative_active_days": "Ngày học so với bạn",
}
DEFAULT_TOTAL_CLICKS = float(DEFS.get("total_clicks", 190.0))
CLICK_BREAKDOWN_KEYS = [
    "forum_clicks","quiz_clicks","content_clicks","collab_clicks","other_clicks",
    "click_resource","click_subpage","click_oucontent","click_url","click_forumng",
    "click_quiz","click_page","click_oucollaborate","click_questionnaire","click_ouwiki",
    "click_dataplus","click_externalquiz","click_homepage","click_glossary",
    "click_ouelluminate","click_dualpane","other_activity_clicks",
]

def _cum_desc(profiles):
    desc = {}
    for _, r in profiles.iterrows():
        cl = int(r.get("Cụm", r.get("cluster", 0)))
        tl = r.get("Tỉ lệ thôi học", r.get("ti_le_thoi_hoc", float("nan")))
        tl_str = f"{tl:.0%}" if not (isinstance(tl, float) and tl != tl) else "?"
        desc[cl] = (f"Cụm {cl}", f"Tỉ lệ thôi học lịch sử: {tl_str}")
    return desc

CLUSTER_DESC = _cum_desc(CLUSTER_PROFILES)

@st.cache_data(show_spinner=False)
def _sorted_proba():
    raw = SAMPLE_STUDENTS[SO_COLS + NOM_COLS]
    return np.sort(MODEL.predict_proba(raw)[:, 1])

P_SAMPLE = _sorted_proba()

def risk_label(p):
    if p < RISK_LOW:
        return "An toàn (Thấp)", "#16A34A", "#DCFCE7", "#15803D"
    if p < RISK_HIGH:
        return "Cần chú ý (Trung bình)", "#D97706", "#FEF3C7", "#B45309"
    return "Báo động đỏ (Cao)", "#DC2626", "#FEE2E2", "#B91C1C"

def build_form_row(form):
    row = dict(DEFS)
    for k, v in form.items():
        if k in SO_COLS:
            row[k] = v
    total  = float(row.get("total_clicks", 0))
    active = float(row.get("active_days", 1))
    row["avg_clicks_per_active_day"] = total / max(active, 1)
    row["clicks_first_half"]  = total / 2
    row["clicks_second_half"] = total / 2
    row["has_vle_activity"]   = 1 if total > 0 else 0
    scale = total / DEFAULT_TOTAL_CLICKS if DEFAULT_TOTAL_CLICKS > 0 else 1.0
    for k in CLICK_BREAKDOWN_KEYS:
        if k in DEFS:
            row[k] = float(DEFS[k]) * scale
    tb = max(row.get("forum_clicks",0)+row.get("quiz_clicks",0)+row.get("content_clicks",0), 1e-9)
    row["forum_share"]   = row.get("forum_clicks",0)   / tb
    row["quiz_share"]    = row.get("quiz_clicks",0)    / tb
    row["content_share"] = row.get("content_clicks",0) / tb
    imd     = float(row.get("imd_band_ord", 5))
    credits = float(row.get("studied_credits", 60))
    logc    = float(np.log1p(total))
    row["imd_x_logclicks"]    = imd * logc
    row["credits_x_clicks"]   = credits * total
    row["disability_x_active"]= (1.0 if form.get("disability") == "Y" else 0.0) * active
    if "n_submitted" in form and "n_assessments_due" in form:
        nd = float(row.get("n_assessments_due", 1))
        if nd > 0:
            row["submission_rate"] = float(row["n_submitted"]) / nd
    cat = {
        "gender":            form.get("gender",            str(DEFS.get("gender","M"))),
        "disability":        form.get("disability",        str(DEFS.get("disability","N"))),
        "code_module":       form.get("code_module",       str(DEFS.get("code_module","BBB"))),
        "code_presentation": form.get("code_presentation", str(DEFS.get("code_presentation","2013J"))),
    }
    full = {c: row.get(c, 0.0) for c in SO_COLS}
    full.update(cat)
    return pd.DataFrame([full])

def resolve_categorical(df):
    df = df.copy()
    for c in list(df.columns):
        if c.startswith("cluster_") or c == "y_thuc_te":
            df = df.drop(columns=[c])
    def _recon(prefix, choices, col_name, default):
        if col_name in df.columns:
            return
        onehot = [f"{prefix}{ch}" for ch in choices if f"{prefix}{ch}" in df.columns]
        if not onehot:
            df[col_name] = default
            return
        idx = df[onehot].astype(float).values.argmax(axis=1)
        df[col_name] = [[c.replace(prefix,"") for c in onehot][i] for i in idx]
    _recon("gender_",            ["F","M"],       "gender",            "M")
    _recon("disability_",        ["N","Y"],        "disability",        "N")
    _recon("code_module_",       MODULES,          "code_module",       "BBB")
    _recon("code_presentation_", PRESENTATIONS,    "code_presentation", "2013J")
    missing = [c for c in SO_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột số: {', '.join(missing[:5])}")
    return df[SO_COLS + NOM_COLS]

def predict_batch(df_raw):
    Xp       = PRE.transform(df_raw)
    proba    = MODEL.predict_proba(df_raw)[:, 1]
    clusters = KMEANS.predict(Xp[:, BEHAVIOR_IDX])
    return proba, clusters

def local_sensitivity(row_df, top_feats):
    base = MODEL.predict_proba(row_df)[:, 1][0]
    results = []
    for feat in top_feats:
        if feat not in row_df.columns:
            continue
        v0 = float(row_df[feat].iloc[0])
        r  = row_df.copy()
        r[feat] = v0 * 0.3 if v0 > 0 else min(v0 - 0.5, -0.5)
        p = MODEL.predict_proba(r)[:, 1][0]
        results.append((feat, p - base))
    results.sort(key=lambda t: -t[1])
    return base, results

# ==================================================================
# HEADER
# ==================================================================
hdr_left, hdr_right = st.columns([6, 6])
with hdr_left:
    h = ('<div style="display:flex;align-items:center;gap:14px;">'
         '<div style="width:48px;height:48px;background:#2563EB;border-radius:12px;'
         'display:flex;align-items:center;justify-content:center;'
         'color:white;font-size:24px;box-shadow:0 4px 6px -1px rgba(37,99,235,0.2);">🎓</div>'
         '<div>'
         '<h2 style="margin:0;font-size:22px;font-weight:800;color:#0F172A;letter-spacing:-0.02em;">OULAD Early Warning</h2>'
         '<p style="margin:2px 0 0;font-size:13px;color:#64748B;">'
         'Hệ thống Dự báo Sớm Nguy cơ Thôi học – Cửa sổ 30 Ngày đầu</p>'
         '</div></div>')
    st.markdown(h, unsafe_allow_html=True)

with hdr_right:
    f1_val  = SUMMARY.get("best_f1", 0)
    rec_val = SUMMARY.get("recall", 0)
    h = (f'<div style="display:flex;justify-content:flex-end;gap:12px;align-items:center;height:100%;">'
         f'<div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:10px;padding:8px 16px;text-align:center;">'
         f'<div style="font-size:11px;font-weight:700;color:#64748B;text-transform:uppercase;letter-spacing:.05em;">Mô hình</div>'
         f'<div style="font-size:14px;font-weight:700;color:#0F172A;">Random Forest</div></div>'
         f'<div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:10px;padding:8px 16px;text-align:center;">'
         f'<div style="font-size:11px;font-weight:700;color:#64748B;text-transform:uppercase;letter-spacing:.05em;">F1-Score</div>'
         f'<div style="font-size:14px;font-weight:700;color:#2563EB;">{f1_val:.3f}</div></div>'
         f'<div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:10px;padding:8px 16px;text-align:center;">'
         f'<div style="font-size:11px;font-weight:700;color:#64748B;text-transform:uppercase;letter-spacing:.05em;">Recall</div>'
         f'<div style="font-size:14px;font-weight:700;color:#0F172A;">{rec_val:.3f}</div></div>'
         f'</div>')
    st.markdown(h, unsafe_allow_html=True)

st.markdown('<div style="height:16px;"></div>', unsafe_allow_html=True)

# ==================================================================
# SIDEBAR
# ==================================================================
with st.sidebar:
    st.markdown('<h3 style="margin-top:0;font-size:17px;font-weight:700;color:#0F172A;">Điều khiển Phân tích</h3>', unsafe_allow_html=True)
    mode = st.radio(
        "Phương thức kiểm tra:",
        ["Mẫu sinh viên thực tế (Nhanh)", "Nhập hồ sơ tùy chỉnh", "Tải danh sách CSV"],
        index=0,
    )
    st.markdown('<hr style="margin:14px 0;border-color:#F1F5F9;"/>', unsafe_allow_html=True)

    form_data = {}

    # --- Chế độ 1: Chọn mẫu ---
    if mode.startswith("Mẫu sinh viên thực tế"):
        st.markdown('<div style="font-size:13px;font-weight:600;color:#334155;margin-bottom:6px;">Chọn hồ sơ từ tập kiểm tra:</div>', unsafe_allow_html=True)
        n_total = len(SAMPLE_STUDENTS)
        idx_sel = st.selectbox(
            f"Sinh viên (tổng {n_total} hồ sơ):",
            range(n_total),
            format_func=lambda i: f"SV #{i+1} — {'🔴 Thôi học' if int(SAMPLE_STUDENTS.iloc[i].get('y_thuc_te', 0)) == 1 else '🟢 Ở lại'}",
        )
        stu = SAMPLE_STUDENTS.iloc[idx_sel]
        for col in SO_COLS + NOM_COLS:
            if col in stu.index:
                form_data[col] = stu[col]
        st.caption("Dữ liệu được nạp từ lịch sử học tập 30 ngày đầu.")

    # --- Chế độ 2: Nhập tùy chỉnh ---
    elif mode.startswith("Nhập hồ sơ tùy chỉnh"):
        st.markdown('<div style="font-size:13px;font-weight:600;color:#334155;margin-bottom:6px;">Chọn kịch bản nhanh:</div>', unsafe_allow_html=True)
        preset = st.radio(
            "Kịch bản:",
            ["Tùy chỉnh tự do", "🟢 Tích cực (Ít rủi ro)", "🟡 Giảm tương tác", "🔴 Bỏ bài tập (Nguy cơ cao)"],
            index=0, label_visibility="collapsed",
        )
        p_clicks = int(DEFS.get("total_clicks", 190))
        p_sub    = float(DEFS.get("submission_rate", 1.0))
        p_score  = int(DEFS.get("score_mean", 69))
        p_active = int(DEFS.get("active_days", 10))
        if "Tích cực" in preset:
            p_clicks, p_sub, p_score, p_active = 450, 1.0, 85, 20
        elif "Giảm tương tác" in preset:
            p_clicks, p_sub, p_score, p_active = 120, 0.67, 58, 7
        elif "Bỏ bài" in preset:
            p_clicks, p_sub, p_score, p_active = 25, 0.0, 20, 2

        with st.expander("📝 1. Học tập & Tương tác VLE", expanded=True):
            form_data["submission_rate"] = st.slider("Tỉ lệ nộp bài:", 0.0, 1.0, float(p_sub), 0.05)
            form_data["score_mean"]      = st.slider("Điểm TB:", 0, 100, int(p_score))
            form_data["total_clicks"]    = st.slider("Tổng clicks:", 0, 1500, int(p_clicks), 10)
            form_data["active_days"]     = st.slider("Ngày có vào học:", 0, 30, int(p_active))
            form_data["clicks_last_7d"]  = st.slider("Clicks 7 ngày gần:", 0, 300, int(p_clicks // 4))
            form_data["click_velocity"]  = st.slider("Tốc độ click/ngày:", 0.0, 50.0, float(p_clicks / 15), 0.5)
            form_data["last_active_recency"]  = st.slider("Ngày kể từ lần học cuối:", 0, 30, 2 if "Tích cực" in preset else 12)
            form_data["relative_clicks"]      = 0.5 if "Tích cực" in preset else (-0.8 if "Bỏ bài" in preset else 0.0)
            form_data["relative_active_days"] = 0.5 if "Tích cực" in preset else (-0.8 if "Bỏ bài" in preset else 0.0)
            form_data["n_assessments_due"]    = 3
            form_data["n_submitted"]          = int(3 * form_data["submission_rate"])

        with st.expander("👤 2. Hồ sơ cá nhân", expanded=False):
            g = st.selectbox("Giới tính:", ["Nam", "Nữ"])
            form_data["gender"] = "M" if g == "Nam" else "F"
            edu = st.selectbox("Trình độ học vấn:", ["Chưa có bằng","Dưới A Level","A Level/tương đương","Đại học","Sau đại học"], index=2)
            form_data["highest_education_ord"] = {"Chưa có bằng":0,"Dưới A Level":1,"A Level/tương đương":2,"Đại học":3,"Sau đại học":4}[edu]
            form_data["studied_credits"] = st.number_input("Tín chỉ đăng ký:", 30, 240, 60, step=30)
            dis = st.selectbox("Khuyết tật:", ["Không", "Có"])
            form_data["disability"]        = "Y" if dis == "Có" else "N"
            form_data["code_module"]       = st.selectbox("Mã môn:", MODULES, index=1)
            form_data["code_presentation"] = st.selectbox("Kỳ học:", PRESENTATIONS, index=1)

    # --- Chế độ 3: Upload CSV ---
    else:
        st.markdown('<div style="font-size:13px;color:#475569;">Tải file CSV để dự báo hàng loạt:</div>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader("Chọn file CSV", type=["csv"], label_visibility="collapsed")
        sp = ART_DIR / "sample_students.csv"
        if sp.exists():
            with open(sp, "rb") as f_samp:
                st.download_button("📥 Tải CSV mẫu", f_samp, file_name="sample_students.csv", mime="text/csv", use_container_width=True)

    st.markdown('<div style="height:20px;"></div>', unsafe_allow_html=True)
    st.caption("OULAD Early Warning v2.0 • VKU ML Final Project")

# ==================================================================
# TABS CHÍNH
# ==================================================================
tab_pred, tab_model, tab_compare, tab_about = st.tabs([
    "🎯 Kết quả Dự đoán & Khuyến nghị",
    "📊 Phân tích Yếu tố Rủi ro",
    "⚖️ So sánh Hiệu năng Mô hình",
    "ℹ️ Tổng quan Dự án",
])

# ------------------------------------------------------------------
# TAB 1: DỰ ĐOÁN & KHUYẾN NGHỊ
# ------------------------------------------------------------------
with tab_pred:
    if mode.startswith("Tải danh sách CSV"):
        if "uploaded_file" in dir() and uploaded_file is not None:
            try:
                df_up = pd.read_csv(uploaded_file)
                st.markdown(f"#### 📄 Kết quả cho {len(df_up)} sinh viên")
                df_raw = resolve_categorical(df_up)
                proba, clusters = predict_batch(df_raw)
                res = df_up.copy()
                res["Điểm rủi ro (/100)"]  = (proba * 100).round(1)
                res["Mức nguy cơ"]          = [risk_label(p)[0] for p in proba]
                res["Phân nhóm hành vi"]    = [f"Cụm {c}" for c in clusters]
                n_high = int((proba >= RISK_HIGH).sum())
                n_med  = int(((proba >= RISK_LOW) & (proba < RISK_HIGH)).sum())
                n_low  = int((proba < RISK_LOW).sum())
                c1, c2, c3 = st.columns(3)
                c1.metric("🔴 Nguy cơ Cao", f"{n_high} SV", f"{n_high/len(df_up):.1%}")
                c2.metric("🟡 Cần chú ý",   f"{n_med} SV",  f"{n_med/len(df_up):.1%}")
                c3.metric("🟢 An toàn",     f"{n_low} SV",  f"{n_low/len(df_up):.1%}")
                st.dataframe(res[["Điểm rủi ro (/100)","Mức nguy cơ","Phân nhóm hành vi"]].head(50), use_container_width=True)
                st.download_button("📥 Xuất kết quả CSV", res.to_csv(index=False).encode("utf-8"), "du_bao_nguy_co.csv", "text/csv")
            except Exception as e:
                st.error(f"Lỗi xử lý file: {e}")
        else:
            st.info("👈 Vui lòng chọn file CSV ở thanh bên trái.")

    else:
        try:
            if mode.startswith("Mẫu sinh viên thực tế"):
                row_df = SAMPLE_STUDENTS.iloc[[idx_sel]][SO_COLS + NOM_COLS].reset_index(drop=True)
            else:
                row_df = build_form_row(form_data)

            proba, clusters = predict_batch(row_df)
            p   = float(proba[0])
            cl  = int(clusters[0])
            lbl_text, lbl_color, lbl_bg, lbl_border = risk_label(p)
            cname, cdesc = CLUSTER_DESC.get(cl, (f"Cụm {cl}", ""))
            pct = float(np.mean(P_SAMPLE <= p)) * 100

            # ---- SCORECARD ----
            gauge_low  = RISK_LOW * 100
            gauge_mid  = (RISK_HIGH - RISK_LOW) * 100
            gauge_high = (1 - RISK_HIGH) * 100
            pin_pct    = min(max(p * 100, 4), 96)
            score_int  = int(p * 100)
            pct_int    = int(pct)
            gl_int     = int(gauge_low)
            gh_int     = int(RISK_HIGH * 100)

            sc = (
                f'<div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:16px;'
                f'padding:28px 32px;margin-bottom:24px;box-shadow:0 4px 6px -1px rgba(0,0,0,0.04);">'
                f'<div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:20px;">'
                f'<div>'
                f'<div style="font-size:12px;font-weight:700;color:#64748B;text-transform:uppercase;letter-spacing:.06em;margin-bottom:6px;">Chỉ số rủi ro thôi học (Risk Score)</div>'
                f'<div style="display:flex;align-items:baseline;gap:8px;">'
                f'<span style="font-size:56px;font-weight:900;color:#0F172A;line-height:1;">{score_int}</span>'
                f'<span style="font-size:22px;color:#94A3B8;font-weight:400;">/100</span>'
                f'</div>'
                f'<div style="margin-top:8px;font-size:14px;color:#64748B;">'
                f'Cao hơn <strong style="color:#0F172A;">{pct_int}%</strong> sinh viên trong toàn bộ khóa học.'
                f'</div>'
                f'</div>'
                f'<div style="text-align:right;">'
                f'<div style="font-size:12px;font-weight:700;color:#64748B;text-transform:uppercase;letter-spacing:.06em;margin-bottom:8px;">Trạng thái đánh giá</div>'
                f'<div style="display:inline-block;background:{lbl_bg};border:1.5px solid {lbl_border};'
                f'color:{lbl_color};padding:8px 22px;border-radius:30px;font-size:17px;font-weight:700;">{lbl_text}</div>'
                f'<div style="font-size:13px;color:#64748B;margin-top:8px;">Phân nhóm: <strong>{cname}</strong> ({cdesc.split(": ")[-1]})</div>'
                f'</div>'
                f'</div>'
                f'<div style="margin-top:28px;">'
                f'<div style="display:flex;justify-content:space-between;font-size:12px;font-weight:600;margin-bottom:6px;">'
                f'<span style="color:#16A34A;">🟢 An toàn (0–{gl_int}%)</span>'
                f'<span style="color:#D97706;">🟡 Chú ý ({gl_int}%–{gh_int}%)</span>'
                f'<span style="color:#DC2626;">🔴 Nguy cơ ({gh_int}%–100%)</span>'
                f'</div>'
                f'<div style="position:relative;height:16px;background:#E2E8F0;border-radius:8px;overflow:hidden;display:flex;">'
                f'<div style="width:{gauge_low:.1f}%;background:#22C55E;"></div>'
                f'<div style="width:{gauge_mid:.1f}%;background:#F59E0B;"></div>'
                f'<div style="width:{gauge_high:.1f}%;background:#EF4444;"></div>'
                f'</div>'
                f'<div style="position:relative;margin-top:8px;height:28px;">'
                f'<div style="position:absolute;left:{pin_pct:.1f}%;transform:translateX(-50%);'
                f'background:#0F172A;color:#FFFFFF;padding:3px 10px;border-radius:6px;'
                f'font-size:12px;font-weight:700;white-space:nowrap;box-shadow:0 2px 4px rgba(0,0,0,.2);">'
                f'▲ {score_int}</div>'
                f'</div>'
                f'</div>'
                f'</div>'
            )
            st.markdown(sc, unsafe_allow_html=True)

            # ---- KHUYẾN NGHỊ + ĐỐI CHIẾU ----
            col_rec, col_fact = st.columns(2)
            with col_rec:
                if p >= RISK_HIGH:
                    rtitle = "🚨 Đề xuất can thiệp Khẩn cấp"
                    ritems = (
                        '<div style="margin-bottom:10px;">• <strong>Liên hệ trực tiếp:</strong> Cố vấn gặp hoặc gọi điện trong 48h.</div>'
                        '<div style="margin-bottom:10px;">• <strong>Rà soát bài tập:</strong> Hỗ trợ gia hạn hoặc hướng dẫn bù bài.</div>'
                        '<div>• <strong>Tìm nguyên nhân:</strong> Kỹ thuật VLE, sức khỏe hay tài chính/cá nhân?</div>'
                    )
                    rbg, rborder = "#FEF2F2", "#F87171"
                elif p >= RISK_LOW:
                    rtitle = "⚠️ Đề xuất quan sát & Nhắc nhở"
                    ritems = (
                        '<div style="margin-bottom:10px;">• <strong>Gửi email nhắc:</strong> Tự động cảnh báo hạn nộp bài sắp tới.</div>'
                        '<div style="margin-bottom:10px;">• <strong>Theo dõi tuần 4:</strong> Nếu click không tăng → chuyển lên can thiệp cấp 1.</div>'
                        '<div>• <strong>Giới thiệu trợ giảng:</strong> Gửi tài liệu ôn tập và lịch phụ đạo.</div>'
                    )
                    rbg, rborder = "#FFFBEB", "#FCD34D"
                else:
                    rtitle = "✅ Tình trạng học tập Tốt"
                    ritems = (
                        '<div style="margin-bottom:10px;">• <strong>Duy trì tiến độ:</strong> Sinh viên đang tương tác tích cực, nộp bài đúng hạn.</div>'
                        '<div>• <strong>Không cần can thiệp:</strong> Tiếp tục theo dõi qua bảng định kỳ.</div>'
                    )
                    rbg, rborder = "#F0FDF4", "#86EFAC"

                rec_html = (
                    f'<div style="background:{rbg};border:1.5px solid {rborder};border-radius:12px;padding:22px;min-height:160px;">'
                    f'<div style="font-size:16px;font-weight:700;color:#0F172A;margin-bottom:12px;">{rtitle}</div>'
                    f'<div style="font-size:14px;color:#334155;line-height:1.75;">{ritems}</div>'
                    f'</div>'
                )
                st.markdown(rec_html, unsafe_allow_html=True)

            with col_fact:
                if mode.startswith("Mẫu sinh viên thực tế"):
                    thuc_te = int(SAMPLE_STUDENTS.iloc[idx_sel].get("y_thuc_te", -1))
                    if thuc_te != -1:
                        tt_str   = "ĐÃ THÔI HỌC" if thuc_te == 1 else "VẪN TIẾP TỤC HỌC"
                        tt_color = "#DC2626" if thuc_te == 1 else "#16A34A"
                        tt_desc  = (
                            "Mô hình đã cảnh báo chính xác nguy cơ cao!" if (thuc_te == 1 and p >= RISK_LOW)
                            else ("Dự báo khớp kết quả tích cực thực tế." if (thuc_te == 0 and p < RISK_HIGH)
                            else "Cần kết hợp đánh giá định tính của giảng viên.")
                        )
                        fact_html = (
                            f'<div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:12px;padding:22px;min-height:160px;">'
                            f'<div style="font-size:11px;font-weight:700;color:#64748B;text-transform:uppercase;margin-bottom:6px;">Kết quả thực tế sau khóa học</div>'
                            f'<div style="font-size:26px;font-weight:800;color:{tt_color};margin-bottom:8px;">{tt_str}</div>'
                            f'<div style="font-size:14px;color:#475569;line-height:1.65;">{tt_desc}</div>'
                            f'<div style="margin-top:14px;padding-top:10px;border-top:1px solid #F1F5F9;font-size:12px;color:#94A3B8;">Dữ liệu đối chiếu từ 300 sinh viên OULAD.</div>'
                            f'</div>'
                        )
                        st.markdown(fact_html, unsafe_allow_html=True)
                else:
                    score_int2 = int(p * 100)
                    pl_html = (
                        f'<div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:12px;padding:22px;min-height:160px;">'
                        f'<div style="font-size:11px;font-weight:700;color:#64748B;text-transform:uppercase;margin-bottom:8px;">Nguyên lý xếp hạng rủi ro</div>'
                        f'<div style="font-size:14px;color:#475569;line-height:1.7;">'
                        f'Điểm <strong>{score_int2}</strong> thể hiện vị trí rủi ro so với bạn cùng khóa (class_weight="balanced").<br><br>'
                        f'<strong>Phân ngưỡng:</strong><br>'
                        f'• <strong>Dưới {gl_int}</strong>: An toàn / nguy cơ thấp<br>'
                        f'• <strong>{gl_int}–{gh_int}</strong>: Cần quan sát &amp; nhắc nhở<br>'
                        f'• <strong>Trên {gh_int}</strong>: Báo động đỏ, can thiệp sớm'
                        f'</div>'
                        f'</div>'
                    )
                    st.markdown(pl_html, unsafe_allow_html=True)

            # ---- PHÂN TÍCH ĐỘ NHẠY ----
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
                            f'<div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:10px;padding:18px;'
                            f'box-shadow:0 1px 3px rgba(0,0,0,.04);text-align:center;">'
                            f'<div style="font-size:12px;color:#64748B;font-weight:600;margin-bottom:4px;">Nếu giảm 30%:</div>'
                            f'<div style="font-size:15px;font-weight:700;color:#0F172A;margin-bottom:6px;">{vi}</div>'
                            f'<div style="font-size:18px;font-weight:800;color:#DC2626;">+{delta*100:.1f} điểm rủi ro</div>'
                            f'</div>'
                        )
                        st.markdown(sens_html, unsafe_allow_html=True)
            else:
                st.info("Ở hồ sơ này, giảm nhẹ từng yếu tố đơn lẻ chưa làm biến động lớn điểm rủi ro.")

        except Exception as e:
            st.error(f"Có lỗi trong quá trình tính toán: {e}")

# ------------------------------------------------------------------
# TAB 2: PHÂN TÍCH YẾU TỐ RỦI RO
# ------------------------------------------------------------------
with tab_model:
    st.markdown('<h3 style="margin-top:0;font-size:20px;font-weight:700;color:#0F172A;">Mô hình Học máy & Trọng số Đặc trưng</h3>', unsafe_allow_html=True)
    st.markdown('<p style="font-size:14px;color:#64748B;">Random Forest phân tích 30 ngày đầu để xác định chỉ báo sớm quan trọng nhất.</p>', unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### 1. Top 15 Đặc trưng quan trọng nhất")
        fi = FIG_DIR / "step7_feature_importance.png"
        if fi.exists():
            st.image(str(fi), use_container_width=True)
        st.caption("Tỉ lệ nộp bài, điểm đánh giá và clicks 7 ngày là 3 nhân tố chi phối nhất.")

    with c2:
        st.markdown("#### 2. Phân bố Điểm rủi ro vs Thôi học")
        pv = FIG_DIR / "step7_risk_levels.png"
        if pv.exists():
            st.image(str(pv), use_container_width=True)
        st.caption("Nhóm nguy cơ cao chứa hơn 70% sinh viên thực tế đã thôi học.")

    st.markdown('<hr style="margin:24px 0;border-color:#E2E8F0;"/>', unsafe_allow_html=True)

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("#### 3. Phân cụm Hành vi (K-Means)")
        cp = FIG_DIR / "step3_kmeans_elbow.png"
        if cp.exists():
            st.image(str(cp), use_container_width=True)

    with c4:
        st.markdown("#### 4. Phân tích thành phần chính (PCA)")
        pca = FIG_DIR / "step3_pca_variance.png"
        if pca.exists():
            st.image(str(pca), use_container_width=True)

# ------------------------------------------------------------------
# TAB 3: SO SÁNH HIỆU NĂNG
# ------------------------------------------------------------------
with tab_compare:
    st.markdown('<h3 style="margin-top:0;font-size:20px;font-weight:700;color:#0F172A;">Đánh giá & Lựa chọn Mô hình</h3>', unsafe_allow_html=True)
    st.markdown('<p style="font-size:14px;color:#64748B;">Thử nghiệm trên các mốc thời gian D = 14, 28, 56, 84 ngày với các thuật toán học máy cổ điển.</p>', unsafe_allow_html=True)

    col_sel, _ = st.columns([3, 9])
    d_col = "D" if "D" in EVAL_RESULTS.columns else "moc_D"
    with col_sel:
        d_opts = sorted(EVAL_RESULTS[d_col].unique().tolist()) if d_col in EVAL_RESULTS.columns else [14, 28, 56, 84]
        d_val = st.selectbox("Mốc thời gian (D):", d_opts, index=0)

    sub = EVAL_RESULTS[EVAL_RESULTS[d_col] == d_val].copy() if d_col in EVAL_RESULTS.columns else EVAL_RESULTS
    cols_show = [c for c in ["Mô hình","Accuracy","Precision","Recall","F1","mo_hinh","accuracy","precision","recall","f1","cv_f1"] if c in sub.columns]
    sort_col = "F1" if "F1" in sub.columns else "f1"
    st.dataframe(sub[cols_show].sort_values(sort_col, ascending=False).round(3), use_container_width=True, hide_index=True)

    cf1, ccm = st.columns(2)
    with cf1:
        st.markdown("#### So sánh F1-Score theo mốc thời gian")
        f1p = FIG_DIR / "step7_metrics_by_deadline.png"
        if f1p.exists():
            st.image(str(f1p), use_container_width=True)
    with ccm:
        st.markdown("#### Ma trận nhầm lẫn – Mô hình triển khai")
        cmp = FIG_DIR / "step7_confusion_matrices.png"
        if cmp.exists():
            st.image(str(cmp), use_container_width=True)

# ------------------------------------------------------------------
# TAB 4: TỔNG QUAN DỰ ÁN
# ------------------------------------------------------------------
with tab_about:
    hero = (
        '<div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:12px;padding:28px;margin-bottom:20px;">'
        '<h3 style="margin-top:0;font-size:20px;color:#0F172A;">Mục tiêu & Phương pháp luận</h3>'
        '<p style="font-size:15px;color:#475569;line-height:1.75;">'
        'Dự án xây dựng mô hình dự báo sinh viên có nguy cơ thôi học sớm tại trường đại học trực tuyến '
        'dựa trên bộ dữ liệu <strong>OULAD (Open University Learning Analytics Dataset)</strong>. '
        'Thay vì đợi đến cuối học kỳ, hệ thống tập trung phân tích <strong>30 ngày đầu (D=30)</strong> '
        'để nhà trường can thiệp kịp thời nhất.'
        '</p>'
        '</div>'
    )
    st.markdown(hero, unsafe_allow_html=True)

    ca1, ca2 = st.columns(2)
    with ca1:
        feat_html = (
            '<div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:12px;padding:24px;">'
            '<h4 style="margin-top:0;font-size:16px;color:#0F172A;">📌 Đặc trưng cốt lõi</h4>'
            '<ul style="font-size:14px;color:#475569;line-height:1.85;padding-left:18px;margin-bottom:0;">'
            '<li><strong>Hành vi VLE:</strong> Clicks, ngày học, tần suất click 7 ngày, tốc độ tương tác.</li>'
            '<li><strong>Kết quả học tập:</strong> Tỉ lệ nộp bài, điểm TB, điểm tương đối (z-score).</li>'
            '<li><strong>Nhân khẩu học:</strong> Trình độ học vấn, tín chỉ, chỉ số vùng khó IMD.</li>'
            '<li><strong>Đặc trưng nâng cao:</strong> Phân cụm K-Means tiêm vào Pipeline.</li>'
            '</ul>'
            '</div>'
        )
        st.markdown(feat_html, unsafe_allow_html=True)

    with ca2:
        pipe_html = (
            '<div style="background:#FFFFFF;border:1px solid #E2E8F0;border-radius:12px;padding:24px;">'
            '<h4 style="margin-top:0;font-size:16px;color:#0F172A;">⚙️ Pipeline & Thuật toán</h4>'
            '<ul style="font-size:14px;color:#475569;line-height:1.85;padding-left:18px;margin-bottom:0;">'
            '<li><strong>Thuần ML cổ điển:</strong> Random Forest, SVM, Decision Tree, Naive Bayes, KNN.</li>'
            '<li><strong>Kiến trúc Pipeline:</strong> ColumnTransformer → ClusterAdder (K-Means) → RandomForest.</li>'
            '<li><strong>Đánh giá:</strong> Cross-validation 5-fold trên Train, kiểm chứng độc lập trên Test 300 SV.</li>'
            '</ul>'
            '</div>'
        )
        st.markdown(pipe_html, unsafe_allow_html=True)

    with st.expander("📚 Tài liệu & Nghiên cứu tham khảo"):
        for bm in SUMMARY.get("benchmarks", []):
            nguon = bm.get("nguon","")
            nam   = bm.get("nam","")
            chi   = bm.get("chi_so","")
            url   = bm.get("url","#")
            st.markdown(f"- **{nguon}** ({nam}) — *{chi}* — [Liên kết]({url})")
