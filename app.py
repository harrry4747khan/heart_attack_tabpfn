import os
import warnings
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.impute import SimpleImputer
from tabpfn import TabPFNClassifier

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="CardioAI — Heart Attack Risk Predictor",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# CUSTOM STYLISH CSS (DARK GLASSMORPHISM MEDICAL UI)
# ---------------------------------------------------------
st.markdown("""
<style>
    /* Global background */
    .stApp {
        background: radial-gradient(circle at 10% 10%, #131c31 0%, #0b1120 45%, #070b14 100%);
        color: #e2e8f0;
    }

    /* Hide default Streamlit header padding & footer */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }
    footer { visibility: hidden; }
    header[data-testid="stHeader"] { visibility: hidden; }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #090d16 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }

    /* Hero banner */
    .hero-card {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.72), rgba(15, 23, 42, 0.85));
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 20px;
        padding: 1.6rem 2rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 20px 50px rgba(0, 0, 0, 0.35);
        backdrop-filter: blur(12px);
    }
    .hero-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #7dd3fc;
        background: rgba(56, 189, 248, 0.12);
        border: 1px solid rgba(56, 189, 248, 0.30);
        margin-bottom: 0.6rem;
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0.1rem 0 0.35rem 0;
        background: linear-gradient(90deg, #f8fafc 0%, #7dd3fc 55%, #fb7185 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-sub {
        color: #94a3b8;
        font-size: 0.96rem;
        margin: 0 0 1rem 0;
    }
    .pill-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.6rem;
    }
    .stat-pill {
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 0.45rem 0.9rem;
        font-size: 0.82rem;
        color: #cbd5e1;
    }
    .stat-pill strong {
        color: #f8fafc;
        margin-right: 0.25rem;
    }

    /* Glass section cards */
    .glass-box {
        background: rgba(15, 23, 42, 0.62);
        border: 1px solid rgba(148, 163, 184, 0.15);
        border-radius: 16px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.9rem;
    }
    .section-heading {
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        color: #7dd3fc;
        margin-bottom: 0.6rem;
    }

    /* Primary Predict button */
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #e11d48 0%, #be123c 50%, #2563eb 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 1.5rem;
        font-size: 1.02rem;
        font-weight: 700;
        letter-spacing: 0.02em;
        box-shadow: 0 10px 25px rgba(225, 29, 72, 0.30);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    div.stButton > button[kind="primary"]:hover {
        box-shadow: 0 14px 30px rgba(37, 99, 235, 0.38);
    }

    /* Result banner */
    .result-card {
        border-radius: 18px;
        padding: 1.4rem 1.6rem;
        text-align: center;
        margin-top: 0.6rem;
        border: 1px solid rgba(255, 255, 255, 0.14);
        backdrop-filter: blur(10px);
    }
    .risk-low {
        background: linear-gradient(135deg, rgba(6, 78, 59, 0.55), rgba(15, 23, 42, 0.8));
        border-color: rgba(52, 211, 153, 0.45);
    }
    .risk-mod {
        background: linear-gradient(135deg, rgba(120, 53, 15, 0.55), rgba(15, 23, 42, 0.8));
        border-color: rgba(251, 191, 36, 0.45);
    }
    .risk-high {
        background: linear-gradient(135deg, rgba(136, 19, 55, 0.60), rgba(15, 23, 42, 0.82));
        border-color: rgba(251, 113, 133, 0.50);
    }
    .kpi-card {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 14px;
        padding: 1rem;
        text-align: center;
    }
    .kpi-label {
        font-size: 0.78rem;
        color: #94a3b8;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .kpi-val {
        font-size: 1.65rem;
        font-weight: 800;
        color: #f8fafc;
        margin-top: 0.25rem;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# FUZZY LOGIC & GAUGE HELPERS
# ---------------------------------------------------------
def triangular_mf(x, a, b, c):
    if x <= a or x >= c:
        return 0.0
    elif x <= b:
        return (x - a) / (b - a) if b != a else 1.0
    else:
        return (c - x) / (c - b) if c != b else 1.0


def fuzzy_risk_level(prob, age):
    p_low = triangular_mf(prob, -0.1, 0.0, 0.45)
    p_med = triangular_mf(prob, 0.25, 0.50, 0.75)
    p_high = triangular_mf(prob, 0.55, 1.0, 1.1)

    a_young = triangular_mf(age, 0, 25, 45)
    a_mid = triangular_mf(age, 35, 52, 68)
    a_old = triangular_mf(age, 58, 75, 120)

    r_low = max(min(p_low, a_young), min(p_low, a_mid), min(p_med, a_young))
    r_med = max(min(p_low, a_old), min(p_med, a_mid), min(p_high, a_young))
    r_high = max(min(p_med, a_old), min(p_high, a_mid), min(p_high, a_old))

    denom = r_low + r_med + r_high
    score = (20 * r_low + 55 * r_med + 88 * r_high) / denom if denom > 0 else prob * 100

    if score < 38:
        return round(score, 2), "Low Risk", "#34d399", "risk-low"
    elif score < 68:
        return round(score, 2), "Moderate Risk", "#fbbf24", "risk-mod"
    else:
        return round(score, 2), "High Risk", "#fb7185", "risk-high"


def render_svg_gauge(score, color):
    pct = max(0.0, min(100.0, score))
    arc_len = 251.2
    offset = arc_len * (1 - pct / 100.0)
    return (
        '<div style="display:flex; justify-content:center; margin:0.4rem 0 0.2rem 0;">'
        '<svg width="260" height="145" viewBox="0 0 220 125">'
        '<path d="M 30 105 A 80 80 0 0 1 190 105" '
        'fill="none" stroke="rgba(148,163,184,0.22)" stroke-width="18" stroke-linecap="round"/>'
        f'<path d="M 30 105 A 80 80 0 0 1 190 105" '
        f'fill="none" stroke="{color}" stroke-width="18" stroke-linecap="round" '
        f'stroke-dasharray="{arc_len}" stroke-dashoffset="{offset:.1f}"/>'
        f'<text x="110" y="88" text-anchor="middle" font-size="30" font-weight="800" fill="#f8fafc">{pct:.1f}</text>'
        '<text x="110" y="108" text-anchor="middle" font-size="11" fill="#94a3b8" letter-spacing="1.2">FUZZY SCORE / 100</text>'
        '</svg>'
        '</div>'
    )


@st.cache_resource
def load_and_fit_model():
    data_path = os.path.join(BASE_DIR, "data", "heart.csv")
    try:
        from ucimlrepo import fetch_ucirepo
        heart = fetch_ucirepo(id=45)
        X = heart.data.features.copy()
        y = (heart.data.targets.iloc[:, 0] > 0).astype(int)
    except Exception as fetch_err:
        if os.path.exists(data_path):
            df = pd.read_csv(data_path)
            target_col = "target" if "target" in df.columns else df.columns[-1]
            X = df.drop(columns=[target_col]).copy()
            y = (df[target_col] > 0).astype(int)
        else:
            raise RuntimeError(
                "Could not fetch UCI Heart Disease dataset via ucimlrepo and "
                f"local fallback file was not found at {data_path}."
            ) from fetch_err

    X = X.apply(pd.to_numeric, errors="coerce")
    imputer = SimpleImputer(strategy="median")
    X_clean = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    ckpt_path = os.path.join(BASE_DIR, "tabpfn-v2-classifier.ckpt")
    model = TabPFNClassifier(
        model_path=ckpt_path,
        device="cpu",
        random_state=42,
    )
    model.fit(X_clean, y)
    return model, X_clean.columns.tolist()


# ---------------------------------------------------------
# PRESET PROFILES FOR ONE-CLICK DEMO
# ---------------------------------------------------------
PRESETS = {
    "Custom": dict(age=54, sex=1, cp=1, trestbps=130, chol=240, fbs=0, restecg=0, thalach=150, exang=0, oldpeak=1.0, slope=1, ca=0, thal=3),
    "Low Risk": dict(age=38, sex=0, cp=2, trestbps=118, chol=195, fbs=0, restecg=0, thalach=175, exang=0, oldpeak=0.0, slope=1, ca=0, thal=3),
    "Moderate Risk": dict(age=56, sex=1, cp=3, trestbps=138, chol=248, fbs=0, restecg=1, thalach=142, exang=0, oldpeak=1.4, slope=2, ca=1, thal=3),
    "High Risk": dict(age=62, sex=1, cp=4, trestbps=150, chol=285, fbs=1, restecg=2, thalach=118, exang=1, oldpeak=2.8, slope=2, ca=3, thal=7),
}

if "preset" not in st.session_state:
    st.session_state.preset = PRESETS["Custom"].copy()
if "preset_ver" not in st.session_state:
    st.session_state.preset_ver = 0


def apply_preset(name):
    st.session_state.preset = PRESETS[name].copy()
    st.session_state.preset_ver += 1
    st.session_state.pop("last_prediction", None)
    st.rerun()


# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### 🫀 CardioAI Studio")
    st.caption("BSCS Final Year Project\nThe University of Agriculture Peshawar")
    st.divider()
    st.markdown("**Model Stack**")
    st.markdown("- **Core Model:** TabPFN v2\n- **Selection:** LassoCV (5-Fold)\n- **Risk Layer:** Fuzzy Logic\n- **Dataset:** UCI Cleveland (303)")

p = st.session_state.preset
pv = st.session_state.preset_ver

# ---------------------------------------------------------
# HERO BANNER
# ---------------------------------------------------------
st.markdown("""
<div class="hero-card">
  <div class="hero-badge">AI-Assisted Cardiovascular Screening</div>
  <div class="hero-title">Heart Attack Risk Prediction</div>
  <p class="hero-sub">Powered by <strong>TabPFN v2</strong> (Tabular Foundation Model) &amp; a Mamdani-style <strong>Fuzzy Inference System</strong> on the UCI Heart Disease Dataset.</p>
  <div class="pill-row">
    <div class="stat-pill"><strong>303</strong> Patient Records</div>
    <div class="stat-pill"><strong>13</strong> Clinical Features</div>
    <div class="stat-pill"><strong>85.46%</strong> 5-Fold CV Accuracy</div>
    <div class="stat-pill"><strong>91.65%</strong> ROC-AUC</div>
  </div>
</div>
""", unsafe_allow_html=True)

try:
    with st.spinner("Initializing TabPFN v2 foundation model..."):
        model, feature_cols = load_and_fit_model()
except Exception as err:
    st.error(f"Failed to load model or dataset: {err}")
    st.stop()

# ---------------------------------------------------------
# MAIN TABS
# ---------------------------------------------------------
tab_predict, tab_results = st.tabs(["🩺 Live Risk Predictor", "📊 Model Results & Charts"])

with tab_predict:
    c1, c2, c3 = st.columns(3, gap="medium")

    with c1:
        st.markdown('<div class="section-heading">1. Patient &amp; Symptoms</div>', unsafe_allow_html=True)
        age = st.slider("Age (years)", 18, 95, int(p["age"]), key=f"age_{pv}")
        sex_label = st.radio("Sex", ["Male", "Female"], index=0 if p["sex"] == 1 else 1, horizontal=True, key=f"sex_{pv}")
        sex = 1 if sex_label == "Male" else 0
        cp = st.selectbox(
            "Chest Pain Type (cp)",
            [1, 2, 3, 4],
            index=[1, 2, 3, 4].index(p["cp"]),
            format_func=lambda x: {
                1: "1 — Typical Angina",
                2: "2 — Atypical Angina",
                3: "3 — Non-Anginal Pain",
                4: "4 — Asymptomatic",
            }[x],
            key=f"cp_{pv}",
        )
        exang_label = st.radio("Exercise-Induced Angina", ["No (0)", "Yes (1)"], index=int(p["exang"]), horizontal=True, key=f"exang_{pv}")
        exang = 1 if "1" in exang_label else 0

    with c2:
        st.markdown('<div class="section-heading">2. Vitals &amp; Bloodwork</div>', unsafe_allow_html=True)
        trestbps = st.number_input("Resting Blood Pressure (mm Hg)", 80, 220, int(p["trestbps"]), key=f"trestbps_{pv}")
        chol = st.number_input("Serum Cholesterol (mg/dL)", 100, 600, int(p["chol"]), key=f"chol_{pv}")
        fbs_label = st.radio("Fasting Blood Sugar > 120 mg/dL", ["No (0)", "Yes (1)"], index=int(p["fbs"]), horizontal=True, key=f"fbs_{pv}")
        fbs = 1 if "1" in fbs_label else 0
        thalach = st.slider("Max Heart Rate Achieved", 60, 220, int(p["thalach"]), key=f"thalach_{pv}")

    with c3:
        st.markdown('<div class="section-heading">3. Cardiac Test Results</div>', unsafe_allow_html=True)
        restecg = st.selectbox(
            "Resting ECG (restecg)",
            [0, 1, 2],
            index=[0, 1, 2].index(p["restecg"]),
            format_func=lambda x: {
                0: "0 — Normal",
                1: "1 — ST-T Abnormality",
                2: "2 — LV Hypertrophy",
            }[x],
            key=f"restecg_{pv}",
        )
        oldpeak = st.slider("ST Depression (oldpeak)", 0.0, 6.5, float(p["oldpeak"]), 0.1, key=f"oldpeak_{pv}")
        slope = st.selectbox(
            "ST Segment Slope (slope)",
            [1, 2, 3],
            index=[1, 2, 3].index(p["slope"]),
            format_func=lambda x: {1: "1 — Upsloping", 2: "2 — Flat", 3: "3 — Downsloping"}[x],
            key=f"slope_{pv}",
        )
        ca = st.selectbox("Major Vessels Colored (ca)", [0, 1, 2, 3], index=int(p["ca"]), key=f"ca_{pv}")
        thal = st.selectbox(
            "Thalassemia (thal)",
            [3, 6, 7],
            index=[3, 6, 7].index(p["thal"]),
            format_func=lambda x: {3: "3 — Normal", 6: "6 — Fixed Defect", 7: "7 — Reversible Defect"}[x],
            key=f"thal_{pv}",
        )

    st.write("")
    if st.button("Predict Heart Attack Risk", type="primary", width="stretch"):
        input_data = {
            "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
            "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
            "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
        }
        input_df = pd.DataFrame([input_data])[feature_cols]

        try:
            with st.spinner("Running TabPFN v2 risk assessment..."):
                prob = float(model.predict_proba(input_df)[0, 1])
            pred = int(prob >= 0.5)
            fuzzy_score, risk_label, color, css_class = fuzzy_risk_level(prob, age)
            st.session_state["last_prediction"] = {
                "prob": prob,
                "pred": pred,
                "fuzzy_score": fuzzy_score,
                "risk_label": risk_label,
                "color": color,
                "css_class": css_class,
                "age": age,
            }
        except Exception as pred_err:
            st.error(f"Prediction failed: {pred_err}")

    if "last_prediction" in st.session_state:
        res = st.session_state["last_prediction"]
        prob = res["prob"]
        pred = res["pred"]
        fuzzy_score = res["fuzzy_score"]
        risk_label = res["risk_label"]
        color = res["color"]
        css_class = res["css_class"]
        pred_age = res["age"]

        result_html = (
            f'<div class="result-card {css_class}">'
            f'<div style="font-size:0.82rem; text-transform:uppercase; letter-spacing:0.08em; color:{color}; font-weight:700;">'
            'Assessment Complete</div>'
            f'<div style="font-size:2rem; font-weight:800; color:#f8fafc; margin:0.2rem 0;">{risk_label}</div>'
            f'{render_svg_gauge(fuzzy_score, color)}'
            f'<div style="color:#cbd5e1; font-size:0.92rem;">'
            f'TabPFN predicts <strong>{prob*100:.1f}%</strong> disease probability '
            f'(Binary class: <strong>{"Disease (1)" if pred == 1 else "No Disease (0)"}</strong>).'
            '</div></div>'
        )
        st.markdown(result_html, unsafe_allow_html=True)

        st.write("")
        k1, k2, k3 = st.columns(3)
        k1.markdown(f'<div class="kpi-card"><div class="kpi-label">TabPFN Probability</div><div class="kpi-val">{prob*100:.1f}%</div></div>', unsafe_allow_html=True)
        k2.markdown(f'<div class="kpi-card"><div class="kpi-label">Fuzzy Risk Score</div><div class="kpi-val">{fuzzy_score}</div></div>', unsafe_allow_html=True)
        k3.markdown(f'<div class="kpi-card"><div class="kpi-label">Patient Age</div><div class="kpi-val">{pred_age} yrs</div></div>', unsafe_allow_html=True)

        st.caption("Academic demonstration only — not a substitute for professional medical diagnosis.")

with tab_results:
    st.markdown('<div class="section-heading">5-Fold Cross-Validation Summary</div>', unsafe_allow_html=True)
    outputs_dir = os.path.join(BASE_DIR, "outputs")
    cv_csv = os.path.join(outputs_dir, "cv_5fold_results.csv")
    if os.path.exists(cv_csv):
        st.dataframe(pd.read_csv(cv_csv), width="stretch", hide_index=True)

    chart_cols = st.columns(2)
    with chart_cols[0]:
        img_cv = os.path.join(outputs_dir, "cv_5fold_comparison.png")
        img_roc = os.path.join(outputs_dir, "roc_curves.png")
        if os.path.exists(img_cv):
            st.image(img_cv, caption="5-Fold CV Model Comparison", width="stretch")
        if os.path.exists(img_roc):
            st.image(img_roc, caption="ROC Curve Comparison", width="stretch")
    with chart_cols[1]:
        img_cm = os.path.join(outputs_dir, "confusion_matrix_tabpfn.png")
        img_mc = os.path.join(outputs_dir, "model_comparison.png")
        if os.path.exists(img_cm):
            st.image(img_cm, caption="TabPFN Confusion Matrix", width="stretch")
        if os.path.exists(img_mc):
            st.image(img_mc, caption="Single Split Model Comparison", width="stretch")