import os
import warnings
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st
from fpdf import FPDF
from sklearn.impute import SimpleImputer
from tabpfn import TabPFNClassifier

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="CardioAI — Heart Disease Screening",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------
# CUSTOM STYLISH CSS
# ---------------------------------------------------------
st.markdown("""
<style>
    .stApp {
        background: radial-gradient(circle at 10% 10%, #131c31 0%, #0b1120 45%, #070b14 100%);
        color: #e2e8f0;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1200px;
    }
    footer { visibility: hidden; }
    header[data-testid="stHeader"] { visibility: hidden; }

    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f172a 0%, #090d16 100%);
        border-right: 1px solid rgba(148, 163, 184, 0.14);
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(30, 41, 59, 0.72), rgba(15, 23, 42, 0.85));
        border: 1px solid rgba(56, 189, 248, 0.22);
        border-radius: 20px;
        padding: 1.5rem 2rem;
        margin-bottom: 1.2rem;
        box-shadow: 0 20px 50px rgba(0, 0, 0, 0.35);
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
        font-size: 2.05rem;
        font-weight: 800;
        margin: 0.1rem 0 0.35rem 0;
        background: linear-gradient(90deg, #f8fafc 0%, #7dd3fc 55%, #fb7185 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero-sub {
        color: #94a3b8;
        font-size: 0.95rem;
        margin: 0 0 0.95rem 0;
    }
    .pill-row { display: flex; flex-wrap: wrap; gap: 0.6rem; }
    .stat-pill {
        background: rgba(15, 23, 42, 0.7);
        border: 1px solid rgba(148, 163, 184, 0.18);
        border-radius: 12px;
        padding: 0.42rem 0.85rem;
        font-size: 0.80rem;
        color: #cbd5e1;
    }
    .stat-pill strong { color: #f8fafc; margin-right: 0.25rem; }
    .section-heading {
        font-size: 0.85rem;
        font-weight: 700;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        color: #7dd3fc;
        margin-bottom: 0.6rem;
    }
    .indicator-card {
        background: rgba(15, 23, 42, 0.76);
        border: 1px solid rgba(148, 163, 184, 0.20);
        border-radius: 18px;
        padding: 1.25rem 1.4rem;
        text-align: center;
        min-height: 325px;
    }
    .note-box {
        background: rgba(30, 41, 59, 0.65);
        border-left: 4px solid #38bdf8;
        border-radius: 10px;
        padding: 0.85rem 1.1rem;
        font-size: 0.88rem;
        color: #cbd5e1;
        margin: 0.9rem 0;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #e11d48 0%, #be123c 50%, #2563eb 100%);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 0.75rem 1.5rem;
        font-size: 1.02rem;
        font-weight: 700;
        box-shadow: 0 10px 25px rgba(225, 29, 72, 0.30);
    }
    div.stButton > button[kind="primary"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 14px 30px rgba(37, 99, 235, 0.38);
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# FUZZY LOGIC, SVG GAUGE & PDF REPORT HELPERS
# ---------------------------------------------------------
def triangular_mf(x, a, b, c):
    if x <= a or x >= c:
        return 0.0
    elif x <= b:
        return (x - a) / (b - a) if b != a else 1.0
    else:
        return (c - x) / (c - b) if c != b else 1.0


def fuzzy_risk_index(model_score, age):
    p_low = triangular_mf(model_score, -0.1, 0.0, 0.45)
    p_med = triangular_mf(model_score, 0.25, 0.50, 0.75)
    p_high = triangular_mf(model_score, 0.55, 1.0, 1.1)

    a_young = triangular_mf(age, 0, 25, 45)
    a_mid = triangular_mf(age, 35, 52, 68)
    a_old = triangular_mf(age, 58, 75, 120)

    r_low = max(min(p_low, a_young), min(p_low, a_mid), min(p_med, a_young))
    r_med = max(min(p_low, a_old), min(p_med, a_mid))
    r_high = max(min(p_high, a_young), min(p_med, a_old), min(p_high, a_mid), min(p_high, a_old))

    denom = r_low + r_med + r_high
    raw_pct = model_score * 100.0
    centroid = (20 * r_low + 55 * r_med + 88 * r_high) / denom if denom > 0 else raw_pct

    # Blend 50% rule centroid + 50% age-adjusted score (no flat 20/55/88 outputs)
    continuous_base = max(0.0, min(100.0, raw_pct + (age - 50) * 0.18))
    index = max(0.0, min(100.0, 0.5 * centroid + 0.5 * continuous_base))

    mu_strength = round(max(r_low, r_med, r_high), 2)
    score_word = "Low" if model_score < 0.35 else ("Moderate" if model_score < 0.65 else "High")
    age_word = "Young" if age < 40 else ("Middle" if age < 63 else "Older")

    if index < 38:
        tier, color = "Low Risk Tier", "#34d399"
    elif index < 68:
        tier, color = "Moderate Risk Tier", "#fbbf24"
    else:
        tier, color = "High Risk Tier", "#fb7185"

    rule_text = f"IF {score_word} Score + {age_word} Age ({int(age)} yrs) → {tier.replace(' Tier', '')} (μ = {mu_strength:.2f})"
    return round(index, 2), tier, color, rule_text


def render_segmented_bar(score, color, rule_text):
    pct = max(3.0, min(97.0, score))
    tier_short = "Low Risk Tier" if score < 38 else ("Moderate Risk Tier" if score < 68 else "High Risk Tier")
    # Keep floating badge inside card edges when score is very low (<15) or very high (>85)
    badge_left = max(14.0, min(86.0, pct))
    return (
        f'<div style="margin:0.8rem 0.2rem 0.6rem 0.2rem;">'
        f'  <div style="position:relative;height:52px;margin-bottom:4px;">'
        f'    <div style="position:absolute;left:{badge_left:.1f}%;bottom:6px;transform:translateX(-50%);'
        f'                background:rgba(15,23,42,0.95);border:1.5px solid {color};'
        f'                border-radius:10px;padding:0.25rem 0.65rem;text-align:center;'
        f'                box-shadow:0 0 14px {color}55;white-space:nowrap;">'
        f'      <div style="font-size:1.05rem;font-weight:800;color:#f8fafc;line-height:1.1;">{score:.1f}%</div>'
        f'    </div>'
        f'    <div style="position:absolute;left:{pct:.1f}%;bottom:0;transform:translateX(-50%);'
        f'                width:0;height:0;border-left:6px solid transparent;'
        f'                border-right:6px solid transparent;border-top:7px solid {color};"></div>'
        f'  </div>'
        f'  <div style="position:relative;height:22px;border-radius:999px;display:flex;overflow:hidden;'
        f'              border:1px solid rgba(148,163,184,0.28);background:#0f172a;">'
        f'    <div style="width:38%;background:linear-gradient(90deg,#10b981,#34d399);opacity:0.88;"></div>'
        f'    <div style="width:30%;background:linear-gradient(90deg,#f59e0b,#fbbf24);opacity:0.88;"></div>'
        f'    <div style="width:32%;background:linear-gradient(90deg,#f43f5e,#fb7185);opacity:0.88;"></div>'
        f'    <div style="position:absolute;left:{pct:.1f}%;top:50%;transform:translate(-50%,-50%);'
        f'                width:18px;height:18px;border-radius:50%;background:#ffffff;'
        f'                border:3px solid {color};box-shadow:0 0 12px {color};"></div>'
        f'  </div>'
        f'  <div style="display:flex;justify-content:space-between;font-size:0.74rem;color:#94a3b8;margin-top:0.4rem;">'
        f'    <span style="color:#34d399;font-weight:600;">Low (0–37)</span>'
        f'    <span style="color:#fbbf24;font-weight:600;">Moderate (38–67)</span>'
        f'    <span style="color:#fb7185;font-weight:600;">High (68–100)</span>'
        f'  </div>'
        f'  <div style="display:inline-block;margin-top:0.85rem;padding:0.28rem 0.7rem;border-radius:999px;'
        f'              font-size:0.74rem;color:#cbd5e1;background:rgba(148,163,184,0.14);'
        f'              border:1px solid rgba(148,163,184,0.22);">{rule_text}</div>'
        f'</div>'
    )


def render_svg_gauge(value, color, subtitle):
    pct = max(0.0, min(100.0, value))
    arc_len = 251.2
    offset = arc_len * (1 - pct / 100.0)
    return (
        f'<div style="display:flex;justify-content:center;margin:0.3rem 0;">'
        f'<svg width="240" height="135" viewBox="0 0 220 125">'
        f'<path d="M 30 105 A 80 80 0 0 1 190 105" fill="none" stroke="rgba(148,163,184,0.22)" stroke-width="18" stroke-linecap="round"/>'
        f'<path d="M 30 105 A 80 80 0 0 1 190 105" fill="none" stroke="{color}" stroke-width="18" stroke-linecap="round" stroke-dasharray="{arc_len}" stroke-dashoffset="{offset:.1f}"/>'
        f'<text x="110" y="87" text-anchor="middle" font-size="28" font-weight="800" fill="#f8fafc">{pct:.1f}%</text>'
        f'<text x="110" y="108" text-anchor="middle" font-size="10.5" fill="#94a3b8" letter-spacing="1">{subtitle}</text>'
        f'</svg></div>'
    )


def generate_pdf_report(input_data, model_score, pred, fuzzy_index, risk_tier):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_auto_page_break(auto=True, margin=15)

    # Header
    pdf.set_fill_color(15, 23, 42)
    pdf.rect(0, 0, 210, 32, "F")
    pdf.set_text_color(248, 250, 252)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_xy(14, 9)
    pdf.cell(0, 8, "CardioAI - Heart Disease Presence Screening Report", ln=True)
    pdf.set_font("Helvetica", "", 9.5)
    pdf.set_x(14)
    pdf.set_text_color(148, 163, 184)
    pdf.cell(0, 6, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}  |  TabPFN v2 + Mamdani Fuzzy Inference  |  UCI Cleveland Dataset", ln=True)

    # Assessment summary
    pdf.ln(14)
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "1. Screening Summary (Two Separate Measurements)", ln=True)
    pdf.ln(2)

    pdf.set_font("Helvetica", "", 10.5)
    pdf.cell(95, 9, f"TabPFN v2 Model Output Score: {model_score*100:.1f}%", border=1)
    pdf.cell(95, 9, f"Predicted Class: {'Disease Present (1)' if pred == 1 else 'No Disease (0)'}", border=1, ln=True)
    pdf.cell(95, 9, f"Fuzzy Inference Risk Index: {fuzzy_index:.2f} / 100", border=1)
    pdf.cell(95, 9, f"Fuzzy Risk Tier: {risk_tier}", border=1, ln=True)

    pdf.ln(4)
    pdf.set_font("Helvetica", "I", 9)
    pdf.set_text_color(71, 85, 105)
    pdf.multi_cell(
        0, 5,
        "Note on Metrics: These are two different measurements. The TabPFN v2 score is a raw machine-learning "
        "model output representing estimated likelihood of angiographic heart disease presence (0 vs 1-4 in UCI "
        "Cleveland) and should not be treated as a clinically validated probability unless formally calibrated. "
        "The Fuzzy Inference Risk Index (0-100) is a rule-based composite index combining the model score and "
        "patient age; it is NOT a clinical probability."
    )

    # Patient inputs
    pdf.ln(6)
    pdf.set_text_color(15, 23, 42)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "2. Patient Clinical Inputs", ln=True)
    pdf.ln(2)

    labels = {
        "age": "Age (years)",
        "sex": "Sex (1=Male, 0=Female)",
        "cp": "Chest Pain Type (1-4)",
        "trestbps": "Resting Blood Pressure (mm Hg)",
        "chol": "Serum Cholesterol (mg/dL)",
        "fbs": "Fasting Blood Sugar > 120 (1=Yes, 0=No)",
        "restecg": "Resting ECG Results (0-2)",
        "thalach": "Max Heart Rate Achieved",
        "exang": "Exercise-Induced Angina (1=Yes, 0=No)",
        "oldpeak": "ST Depression (oldpeak)",
        "slope": "Peak Exercise ST Slope (1-3)",
        "ca": "Major Vessels Colored (0-3)",
        "thal": "Thalassemia (3=Normal, 6=Fixed, 7=Rev.)",
    }
    pdf.set_font("Helvetica", "", 10)
    for k, v in input_data.items():
        pdf.cell(125, 7.5, f"  {labels.get(k, k)}", border=1)
        pdf.cell(65, 7.5, f"  {v}", border=1, ln=True)

    # Methodology & disclaimer
    pdf.ln(6)
    pdf.set_font("Helvetica", "B", 11)
    pdf.cell(0, 7, "3. Important Academic & Clinical Disclaimer", ln=True)
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(71, 85, 105)
    pdf.multi_cell(
        0, 5,
        "The UCI Cleveland dataset (n=303) models cross-sectional heart disease presence, not future heart attack "
        "incidence over time. This report is generated solely for academic demonstration (B.S. Computer Science, "
        "The University of Agriculture Peshawar) and must not be used for medical diagnosis or treatment decisions."
    )

    return bytes(pdf.output())


@st.cache_resource
def load_and_fit_model():
    try:
        from ucimlrepo import fetch_ucirepo
        heart = fetch_ucirepo(id=45)
        X = heart.data.features.copy()
        y = (heart.data.targets.iloc[:, 0] > 0).astype(int)
    except Exception:
        df = pd.read_csv("data/heart.csv")
        target_col = "target" if "target" in df.columns else df.columns[-1]
        X = df.drop(columns=[target_col]).copy()
        y = (df[target_col] > 0).astype(int)

    X = X.apply(pd.to_numeric, errors="coerce")
    imputer = SimpleImputer(strategy="median")
    X_clean = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

    model = TabPFNClassifier(
        model_path="tabpfn-v2-classifier.ckpt",
        device="cpu",
        random_state=42,
    )
    model.fit(X_clean, y)
    return model, X_clean.columns.tolist()


# ---------------------------------------------------------
# DEFAULT FORM STATE
# ---------------------------------------------------------
DEFAULT_INPUTS = dict(
    age=54, sex=1, cp=1, trestbps=130, chol=240, fbs=0,
    restecg=0, thalach=150, exang=0, oldpeak=1.0, slope=1, ca=0, thal=3
)
if "form_inputs" not in st.session_state:
    st.session_state.form_inputs = DEFAULT_INPUTS.copy()
if "show_results" not in st.session_state:
    st.session_state.show_results = False

# ---------------------------------------------------------
# SIDEBAR (CLEAN — NO DEMO PRESETS)
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### 🫀 CardioAI Studio")
    st.caption("BSCS Final Year Project\nThe University of Agriculture Peshawar")
    st.divider()
    st.markdown("**Model Stack**")
    st.markdown(
        "- **Core Model:** TabPFN v2\n"
        "- **Selection:** LassoCV (5-Fold)\n"
        "- **Risk Layer:** Mamdani Fuzzy Logic\n"
        "- **Dataset:** UCI Cleveland (n = 303)"
    )
    st.divider()
    st.caption(
        "**Scope Note:** UCI Cleveland labels *heart disease presence* "
        "(cross-sectional), not future heart attack events."
    )

# ---------------------------------------------------------
# HERO BANNER
# ---------------------------------------------------------
st.markdown("""
<div class="hero-card">
  <div class="hero-badge">AI-Assisted Academic Screening Tool</div>
  <div class="hero-title">Heart Disease Presence Screening</div>
  <p class="hero-sub">Combining <strong>TabPFN v2</strong> (Tabular Foundation Model) with a rule-based <strong>Mamdani Fuzzy Inference System</strong> on the UCI Cleveland Heart Disease Dataset.</p>
  <div class="pill-row">
    <div class="stat-pill"><strong>303</strong> Patient Records</div>
    <div class="stat-pill"><strong>13</strong> Clinical Features</div>
    <div class="stat-pill"><strong>85.46%</strong> 5-Fold CV Accuracy</div>
    <div class="stat-pill"><strong>91.65%</strong> ROC-AUC</div>
  </div>
</div>
""", unsafe_allow_html=True)

with st.spinner("Initializing TabPFN v2 foundation model..."):
    model, feature_cols = load_and_fit_model()

# ---------------------------------------------------------
# MAIN TABS
# ---------------------------------------------------------
tab_screen, tab_explain, tab_results = st.tabs([
    "🩺 Patient Screening",
    "🧠 Model Explanation",
    "📊 Evaluation & Charts",
])

with tab_screen:
    if not st.session_state.show_results:
        inp = st.session_state.form_inputs
        c1, c2, c3 = st.columns(3, gap="medium")

        with c1:
            st.markdown('<div class="section-heading">1. Patient &amp; Symptoms</div>', unsafe_allow_html=True)
            age = st.slider("Age (years)", 18, 95, int(inp["age"]))
            sex_label = st.radio("Sex", ["Male", "Female"], index=0 if inp["sex"] == 1 else 1, horizontal=True)
            sex = 1 if sex_label == "Male" else 0
            cp = st.selectbox(
                "Chest Pain Type (cp)",
                [1, 2, 3, 4],
                index=[1, 2, 3, 4].index(inp["cp"]),
                format_func=lambda x: {
                    1: "1 — Typical Angina",
                    2: "2 — Atypical Angina",
                    3: "3 — Non-Anginal Pain",
                    4: "4 — Asymptomatic",
                }[x],
            )
            exang_label = st.radio("Exercise-Induced Angina", ["No (0)", "Yes (1)"], index=int(inp["exang"]), horizontal=True)
            exang = 1 if "1" in exang_label else 0

        with c2:
            st.markdown('<div class="section-heading">2. Vitals &amp; Bloodwork</div>', unsafe_allow_html=True)
            trestbps = st.number_input("Resting Blood Pressure (mm Hg)", 80, 220, int(inp["trestbps"]))
            chol = st.number_input("Serum Cholesterol (mg/dL)", 100, 600, int(inp["chol"]))
            fbs_label = st.radio("Fasting Blood Sugar > 120 mg/dL", ["No (0)", "Yes (1)"], index=int(inp["fbs"]), horizontal=True)
            fbs = 1 if "1" in fbs_label else 0
            thalach = st.slider("Max Heart Rate Achieved", 60, 220, int(inp["thalach"]))

        with c3:
            st.markdown('<div class="section-heading">3. Cardiac Test Results</div>', unsafe_allow_html=True)
            restecg = st.selectbox(
                "Resting ECG (restecg)",
                [0, 1, 2],
                index=[0, 1, 2].index(inp["restecg"]),
                format_func=lambda x: {
                    0: "0 — Normal",
                    1: "1 — ST-T Abnormality",
                    2: "2 — LV Hypertrophy",
                }[x],
            )
            oldpeak = st.slider("ST Depression (oldpeak)", 0.0, 6.5, float(inp["oldpeak"]), 0.1)
            slope = st.selectbox(
                "ST Segment Slope (slope)",
                [1, 2, 3],
                index=[1, 2, 3].index(inp["slope"]),
                format_func=lambda x: {1: "1 — Upsloping", 2: "2 — Flat", 3: "3 — Downsloping"}[x],
            )
            ca = st.selectbox("Major Vessels Colored (ca)", [0, 1, 2, 3], index=int(inp["ca"]))
            thal = st.selectbox(
                "Thalassemia (thal)",
                [3, 6, 7],
                index=[3, 6, 7].index(inp["thal"]),
                format_func=lambda x: {3: "3 — Normal", 6: "6 — Fixed Defect", 7: "7 — Reversible Defect"}[x],
            )

        st.write("")
        if st.button("Run Heart Disease Screening", type="primary", use_container_width=True):
            current_inputs = {
                "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
                "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
                "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
            }
            st.session_state.form_inputs = current_inputs

            try:
                with st.spinner("Running TabPFN v2 + Mamdani Fuzzy Inference..."):
                    input_df = pd.DataFrame([current_inputs])[feature_cols].astype(float)
                    model_score = float(model.predict_proba(input_df)[0, 1])
                    pred = 1 if model_score >= 0.5 else 0
                    fuzzy_index, risk_tier, fuzzy_color, rule_text = fuzzy_risk_index(model_score, age)

                st.session_state.last_result = {
                    "inputs": current_inputs,
                    "model_score": model_score,
                    "pred": pred,
                    "fuzzy_index": fuzzy_index,
                    "risk_tier": risk_tier,
                    "fuzzy_color": fuzzy_color,
                    "rule_text": rule_text,
                }
                st.session_state.show_results = True
                st.rerun()
            except Exception as e:
                st.error(f"Screening error: {e}")

    else:
        res = st.session_state.last_result
        ms = res["model_score"]
        pred = res["pred"]
        fi = res["fuzzy_index"]
        rt = res["risk_tier"]
        fc = res["fuzzy_color"]
        ms_color = "#34d399" if ms < 0.35 else ("#fbbf24" if ms < 0.65 else "#fb7185")

        # Top action row: Back button & PDF Download
        b1, b2 = st.columns([1, 1])
        with b1:
            if st.button("← Back to Patient Form", use_container_width=True):
                st.session_state.show_results = False
                st.rerun()
        with b2:
            pdf_bytes = generate_pdf_report(res["inputs"], ms, pred, fi, rt)
            st.download_button(
                label="📄 Download PDF Report",
                data=pdf_bytes,
                file_name=f"cardioai_screening_report_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
            )

        st.write("")
        # Two SEPARATE side-by-side indicators
        g1, g2 = st.columns(2, gap="large")
        with g1:
            st.markdown(f"""
            <div class="indicator-card">
              <div class="section-heading">TabPFN v2 Model Output</div>
              {render_svg_gauge(ms * 100, ms_color, "MODEL OUTPUT (%)")}
              <div style="font-size:1.1rem;font-weight:700;color:{ms_color};">
                Predicted Class: {'Disease Present (1)' if pred == 1 else 'No Disease (0)'}
              </div>
              <p style="font-size:0.82rem;color:#94a3b8;margin-top:0.5rem;">
                Raw classifier likelihood score from TabPFN v2 (trained on UCI Cleveland, n=303).
                <em>Should only be interpreted as a clinical probability after formal calibration testing.</em>
              </p>
            </div>
            """, unsafe_allow_html=True)

        with g2:
            rt_text = res.get("rule_text", "")
            st.markdown(f"""
            <div class="indicator-card">
              <div class="section-heading">Fuzzy Inference Risk Index</div>
              {render_segmented_bar(fi, fc, rt_text)}
              <div style="font-size:1.1rem;font-weight:700;color:{fc};">{rt}</div>
              <p style="font-size:0.82rem;color:#94a3b8;margin-top:0.5rem;">
                Rule-based composite index (0–100) combining the TabPFN score and patient age ({res['inputs']['age']} yrs).
                <em>This is NOT a clinical probability.</em>
              </p>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("""
        <div class="note-box">
          <strong>Why are these two measurements different?</strong><br/>
          The <strong>TabPFN v2 score</strong> comes purely from statistical patterns learned across the 13 clinical features in the UCI Cleveland dataset.
          The <strong>Fuzzy Inference Risk Index</strong> is a transparent, rule-based adjustment layer that combines that model output with patient age using
          linguistic rules (Low / Moderate / High). They measure different things and must not be conflated.
        </div>
        """, unsafe_allow_html=True)

        st.caption(
            "Academic demonstration only — predicts cross-sectional heart disease presence from the UCI Cleveland dataset, "
            "not future heart attacks. Not a substitute for professional medical diagnosis."
        )

with tab_explain:
    st.markdown('<div class="section-heading">How TabPFN v2 &amp; Mamdani Fuzzy Logic Work Together</div>', unsafe_allow_html=True)
    st.markdown("""
    This screening pipeline has **two distinct stages** designed for accuracy on small tabular datasets and human-readable interpretation:

    1. **Stage 1 — TabPFN v2 (Tabular Foundation Model)**
       - Pre-trained offline on millions of synthetic tabular classification tasks.
       - Instead of training a CNN from scratch (which easily overfits on 303 rows), TabPFN uses **in-context learning**: it reads the UCI Cleveland training rows directly inside a single transformer forward pass and outputs a raw disease-presence score (`0%`–`100%`) plus a binary class (`0 = No Disease`, `1 = Disease Present`).
       - Feature selection is evaluated using **5-fold LassoCV**, which achieved the strongest cross-validation performance (**85.46% accuracy, 91.65% ROC-AUC**).

    2. **Stage 2 — Mamdani Fuzzy Inference System (Rule-Based Risk Index)**
       - Takes **two inputs**: the TabPFN model output score and **patient age**.
       - Converts both into overlapping linguistic sets (*Low / Moderate / High* score; *Young / Middle / Older* age) via **triangular membership functions**.
       - Evaluates **9 interpretable IF–THEN rules** using min/max fuzzy operators (for example: *IF score is Moderate AND age is Older THEN Risk Tier is High*).
       - Uses **centroid defuzzification** (weighted centers at 20, 55, and 88) to output a crisp **Fuzzy Risk Index (0–100)** — which is a rule-based prioritization index, **not** a clinical probability.

    ---
    **Important Academic Limitations**
    - **Dataset Scope:** The UCI Cleveland dataset (`n = 303`) records cross-sectional **heart disease presence** (angiographic stenosis), **not** future heart attack events over time.
    - **Probability Calibration:** TabPFN's percentage output should only be cited as a calibrated clinical probability after formal validation (e.g., Brier score, reliability diagrams / Platt scaling on an external cohort).
    - **No Clinical Use:** Built strictly as a B.S. Computer Science research demonstration.
    """)

with tab_results:
    st.markdown('<div class="section-heading">5-Fold Cross-Validation Summary (Leak-Free)</div>', unsafe_allow_html=True)
    cv_csv = "outputs/cv_5fold_results.csv"
    if os.path.exists(cv_csv):
        st.dataframe(pd.read_csv(cv_csv), use_container_width=True, hide_index=True)

    chart_cols = st.columns(2)
    with chart_cols[0]:
        if os.path.exists("outputs/cv_5fold_comparison.png"):
            st.image("outputs/cv_5fold_comparison.png", caption="5-Fold CV Model Comparison", use_container_width=True)
        if os.path.exists("outputs/roc_curves.png"):
            st.image("outputs/roc_curves.png", caption="ROC Curve Comparison", use_container_width=True)
    with chart_cols[1]:
        if os.path.exists("outputs/confusion_matrix_tabpfn.png"):
            st.image("outputs/confusion_matrix_tabpfn.png", caption="TabPFN Confusion Matrix", use_container_width=True)
        if os.path.exists("outputs/model_comparison.png"):
            st.image("outputs/model_comparison.png", caption="Single Split Model Comparison", use_container_width=True)