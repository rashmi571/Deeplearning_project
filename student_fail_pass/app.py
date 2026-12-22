import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# LOAD MODEL
# ============================================================

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("student_pass_fail_model.keras")
    scaler = joblib.load("scaler.pkl")
    return model, scaler


model, scaler = load_model()


# ============================================================
# CUSTOM CSS  (background, navbar, sidebar menu)
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --ink: #0f2a3d;
    --ink-soft: #17384f;
    --teal: #14b8a6;
    --teal-dark: #0d9488;
    --paper: #eef3f8;
    --text: #1f2937;
    --muted: #64748b;
}

html, body, [class*="css"], .stApp {
    font-family: 'Manrope', sans-serif;
}

/* ---------- BACKGROUND ---------- */
.stApp {
    background:
        radial-gradient(900px 500px at 100% 0%, rgba(20,184,166,0.14), transparent 60%),
        radial-gradient(800px 500px at 0% 100%, rgba(15,42,61,0.10), transparent 60%),
        linear-gradient(180deg, #f4f7fb 0%, #e9eff6 100%);
    background-attachment: fixed;
}

/* ---------- STREAMLIT TOP BAR ---------- */
header[data-testid="stHeader"] {
    background: rgba(15, 42, 61, 0.92);
    backdrop-filter: blur(8px);
    border-bottom: 3px solid var(--teal);
    height: 3.2rem;
}
header[data-testid="stHeader"] * { color: #e2e8f0 !important; }

#MainMenu { visibility: visible; }
footer { visibility: hidden; }

.block-container {
    padding-top: 1.5rem;
    max-width: 1200px;
}

/* ---------- CUSTOM NAVBAR ---------- */
.navbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: var(--ink);
    color: white;
    padding: 14px 24px;
    border-radius: 14px;
    margin-bottom: 22px;
    box-shadow: 0 8px 24px rgba(15,42,61,0.25);
}
.navbar .brand {
    font-size: 20px;
    font-weight: 800;
    letter-spacing: 0.2px;
}
.navbar .brand span { color: var(--teal); }
.navbar .links { display: flex; gap: 8px; }
.navbar .links a {
    color: #cbd5e1;
    text-decoration: none;
    font-size: 14px;
    font-weight: 600;
    padding: 7px 14px;
    border-radius: 999px;
    transition: background 0.2s, color 0.2s;
}
.navbar .links a:hover { background: rgba(255,255,255,0.1); color: white; }
.navbar .links a.active { background: var(--teal); color: #04221f; }

/* ---------- HEADINGS ---------- */
.main-title {
    font-size: 40px;
    font-weight: 800;
    color: var(--ink);
    margin-bottom: 4px;
}
.subtitle {
    font-size: 17px;
    color: var(--muted);
    margin-bottom: 26px;
}

/* ---------- BORDERED CONTAINERS AS CARDS ---------- */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: white;
    border: 1px solid #dbe4ee !important;
    border-radius: 16px !important;
    box-shadow: 0 6px 20px rgba(15,42,61,0.06);
}

/* ---------- METRICS ---------- */
div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #dbe4ee;
    border-left: 5px solid var(--teal);
    padding: 14px 18px;
    border-radius: 12px;
}

/* ---------- RESULT CARDS ---------- */
.result-pass, .result-fail {
    padding: 26px;
    border-radius: 16px;
    text-align: center;
}
.result-pass { background: #ecfdf5; border: 2px solid #10b981; }
.result-fail { background: #fef2f2; border: 2px solid #ef4444; }
.result-title { font-size: 30px; font-weight: 800; color: var(--ink); }
.probability { font-size: 46px; font-weight: 800; color: var(--ink); }
.result-label { color: var(--muted); font-weight: 600; }

/* ---------- BUTTON ---------- */
div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, var(--teal), var(--teal-dark));
    border: none;
    border-radius: 12px;
    font-weight: 700;
    padding: 0.7rem 1rem;
    box-shadow: 0 6px 16px rgba(20,184,166,0.35);
}
div.stButton > button[kind="primary"]:hover {
    filter: brightness(1.07);
}

/* ---------- SIDEBAR ---------- */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, var(--ink) 0%, #0a1d2b 100%);
    border-right: 1px solid rgba(255,255,255,0.06);
}
section[data-testid="stSidebar"] * { color: #e2e8f0; }
section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.12); }

.side-brand {
    font-size: 22px;
    font-weight: 800;
    padding: 6px 0 2px 0;
}
.side-brand span { color: var(--teal); }
.side-caption { font-size: 12px; color: #94a3b8 !important; margin-bottom: 8px; }
.side-heading {
    font-size: 12px;
    font-weight: 700;
    color: #94a3b8 !important;
    margin: 14px 0 6px 0;
}
.chip {
    display: inline-block;
    background: rgba(20,184,166,0.15);
    border: 1px solid rgba(20,184,166,0.4);
    padding: 4px 10px;
    border-radius: 999px;
    font-size: 12px;
    margin: 0 6px 6px 0;
}

/* Sidebar radio -> menu items */
section[data-testid="stSidebar"] div[role="radiogroup"] { gap: 6px; }
section[data-testid="stSidebar"] div[role="radiogroup"] > label {
    background: rgba(255,255,255,0.04);
    border: 1px solid transparent;
    border-radius: 10px;
    padding: 10px 12px;
    width: 100%;
    transition: background 0.2s, border-color 0.2s;
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
    background: rgba(255,255,255,0.10);
}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
    background: rgba(20,184,166,0.20);
    border-color: var(--teal);
}
/* hide the round radio dot */
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {
    display: none;
}
section[data-testid="stSidebar"] div[role="radiogroup"] p {
    font-weight: 600;
    font-size: 15px;
}

/* ---------- FOOTER ---------- */
.footer {
    text-align: center;
    color: var(--muted);
    font-size: 13px;
    padding: 18px 0 6px 0;
}
</style>
""", unsafe_allow_html=True)


# ============================================================
# SIDEBAR (MENU)
# ============================================================

with st.sidebar:

    st.markdown(
        '<div class="side-brand">🎓 Student<span>AI</span></div>'
        '<div class="side-caption">Pass / Fail prediction</div>',
        unsafe_allow_html=True
    )

    st.markdown('<div class="side-heading">MENU</div>', unsafe_allow_html=True)

    page = st.radio(
        "Menu",
        ["🔮  Predictor", "🤖  Model Info"],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown('<div class="side-heading">INPUT FEATURES</div>', unsafe_allow_html=True)
    st.markdown(
        '<span class="chip">📚 Study Hours</span>'
        '<span class="chip">📅 Attendance</span>'
        '<span class="chip">📝 Previous Marks</span>',
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown('<div class="side-heading">MODEL</div>', unsafe_allow_html=True)
    st.write("Neural Network · TensorFlow / Keras")
    st.write("Optimizer: Adam")
    st.write("Activation: ReLU + Sigmoid")


# ============================================================
# TOP NAVBAR
# ============================================================

active_predict = "active" if page.endswith("Predictor") else ""
active_info = "active" if page.endswith("Model Info") else ""

st.markdown(
    f"""
    <div class="navbar">
        <div class="brand">🎓 Student<span>AI</span> Predictor</div>
        <div class="links">
            <a class="{active_predict}">Predictor</a>
            <a class="{active_info}">Model Info</a>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# PAGE: PREDICTOR
# ============================================================

if page.endswith("Predictor"):

    st.markdown('<div class="main-title">Student Performance Predictor</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Deep learning based student pass / fail prediction</div>',
        unsafe_allow_html=True
    )

    # ---------- TOP METRICS ----------
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🧠 Model", "Neural Network")
    c2.metric("📚 Features", "3")
    c3.metric("⚡ Optimizer", "Adam")
    c4.metric("🎯 Output", "Pass / Fail")

    st.markdown("<br>", unsafe_allow_html=True)

    # ---------- INPUT CARD ----------
    with st.container(border=True):

        st.markdown("### 🧑‍🎓 Enter Student Details")
        st.write("Provide the student's academic information below.")

        col1, col2, col3 = st.columns(3)

        with col1:
            study_hours = st.number_input(
                "📚 Study Hours", min_value=0.0, max_value=24.0, value=7.0, step=0.5
            )

        with col2:
            attendance = st.number_input(
                "📅 Attendance (%)", min_value=0.0, max_value=100.0, value=85.0, step=1.0
            )

        with col3:
            previous_marks = st.number_input(
                "📝 Previous Marks", min_value=0.0, max_value=100.0, value=72.0, step=1.0
            )

    st.markdown("<br>", unsafe_allow_html=True)

    predict_button = st.button(
        "🔮 Predict Student Result",
        use_container_width=True,
        type="primary"
    )

    # ---------- PREDICTION ----------
    if predict_button:

        new_student = pd.DataFrame(
            [[study_hours, attendance, previous_marks]],
            columns=["Study_Hours", "Attendance", "Previous_Marks"]
        )

        new_student_scaled = scaler.transform(new_student)

        probability = float(model.predict(new_student_scaled, verbose=0)[0][0])

        pass_probability = probability * 100
        fail_probability = (1 - probability) * 100

        st.markdown("<br>", unsafe_allow_html=True)

        if probability >= 0.5:
            st.markdown(
                f"""
                <div class="result-pass">
                    <div class="result-title">🎉 STUDENT WILL PASS</div>
                    <div class="probability">{pass_probability:.2f}%</div>
                    <div class="result-label">Pass Probability</div>
                </div>
                """,
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"""
                <div class="result-fail">
                    <div class="result-title">⚠️ STUDENT MAY FAIL</div>
                    <div class="probability">{fail_probability:.2f}%</div>
                    <div class="result-label">Fail Probability</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        # ---------- PROBABILITIES ----------
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### 📊 Prediction Probability")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("✅ Pass Probability", f"{pass_probability:.2f}%")
            st.progress(probability)

        with col2:
            st.metric("❌ Fail Probability", f"{fail_probability:.2f}%")
            st.progress(1 - probability)

        # ---------- SUMMARY ----------
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### 📋 Student Information")

        result_text = "PASS" if probability >= 0.5 else "FAIL"

        summary = pd.DataFrame({
            "Parameter": ["Study Hours", "Attendance", "Previous Marks", "Prediction"],
            "Value": [
                f"{study_hours:.1f} hours",
                f"{attendance:.0f}%",
                f"{previous_marks:.0f}",
                result_text
            ]
        })

        st.dataframe(summary, use_container_width=True, hide_index=True)

        st.markdown("<br>", unsafe_allow_html=True)

        if probability >= 0.5:
            st.success(
                "The neural network predicts that this student "
                "has a higher probability of passing."
            )
        else:
            st.warning(
                "The neural network predicts that this student "
                "has a higher probability of failing."
            )


# ============================================================
# PAGE: MODEL INFO
# ============================================================

else:

    st.markdown('<div class="main-title">Model Information</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">How the neural network is built</div>',
        unsafe_allow_html=True
    )

    with st.container(border=True):
        st.markdown(
            """
            **Input Layer**
            - 3 input features

            **Hidden Layer 1**
            - 16 neurons, ReLU activation

            **Hidden Layer 2**
            - 8 neurons, ReLU activation

            **Hidden Layer 3**
            - 4 neurons, ReLU activation

            **Output Layer**
            - 1 neuron, Sigmoid activation

            **Loss Function**
            - Binary Crossentropy

            **Optimizer**
            - Adam
            """
        )


# ============================================================
# FOOTER
# ============================================================

st.markdown(
    '<div class="footer">🎓 Student Performance Prediction System · '
    'Powered by TensorFlow & Streamlit</div>',
    unsafe_allow_html=True
)