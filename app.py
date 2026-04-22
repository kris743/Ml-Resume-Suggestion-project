"""
app.py
──────
Streamlit UI for the AI Resume Matcher.
Run:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
from model import ResumeMatcherModel
from preprocessing import clean_text, extract_tokens


# ════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG & GLOBAL STYLES
# ════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="AI Resume Matcher",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* ── Global ────────────────────────────────────────────────────── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    .main > div { max-width: 1100px; margin: auto; }

    /* ── Hero banner ───────────────────────────────────────────────── */
    .hero {
        background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
        padding: 2.5rem 2rem;
        border-radius: 18px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 8px 32px rgba(0,0,0,.35);
    }
    .hero h1 {
        color: #fff;
        font-size: 2.4rem;
        font-weight: 800;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .hero p {
        color: #b8b5ff;
        font-size: 1.08rem;
        margin-top: .5rem;
    }

    /* ── Metric cards ──────────────────────────────────────────────── */
    .metric-card {
        background: linear-gradient(145deg, #1e1e2f, #2a2a40);
        border: 1px solid rgba(255,255,255,.06);
        border-radius: 16px;
        padding: 1.6rem 1.4rem;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,0,0,.25);
        transition: transform .2s ease, box-shadow .2s ease;
    }
    .metric-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 8px 30px rgba(99,91,255,.25);
    }
    .metric-card .value {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(90deg, #635bff, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .metric-card .label {
        font-size: .9rem;
        color: #9ca3af;
        margin-top: .35rem;
    }

    /* ── Fit / Not-fit badges ──────────────────────────────────────── */
    .badge-fit {
        display: inline-block;
        padding: .45rem 1.4rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 1.15rem;
        background: linear-gradient(135deg, #10b981, #34d399);
        color: #fff;
        box-shadow: 0 4px 14px rgba(16,185,129,.35);
    }
    .badge-nofit {
        display: inline-block;
        padding: .45rem 1.4rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 1.15rem;
        background: linear-gradient(135deg, #ef4444, #f87171);
        color: #fff;
        box-shadow: 0 4px 14px rgba(239,68,68,.35);
    }

    /* ── Skill chips ───────────────────────────────────────────────── */
    .skill-chip {
        display: inline-block;
        background: rgba(99,91,255,.15);
        border: 1px solid rgba(99,91,255,.3);
        color: #a78bfa;
        padding: .3rem .85rem;
        border-radius: 999px;
        font-size: .82rem;
        font-weight: 600;
        margin: .25rem .2rem;
        transition: background .2s ease;
    }
    .skill-chip:hover {
        background: rgba(99,91,255,.3);
    }

    /* ── Section headers ───────────────────────────────────────────── */
    .section-header {
        font-size: 1.15rem;
        font-weight: 700;
        color: #e2e8f0;
        margin: 1.5rem 0 .8rem 0;
        padding-bottom: .4rem;
        border-bottom: 2px solid rgba(99,91,255,.3);
    }

    /* ── Sidebar styling ───────────────────────────────────────────── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0f0c29 0%, #1a1a2e 100%);
    }
    section[data-testid="stSidebar"] .stMarkdown { color: #c4b5fd; }

    /* ── Button overrides ──────────────────────────────────────────── */
    .stButton > button {
        background: linear-gradient(135deg, #635bff, #4f46e5) !important;
        color: #fff !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 12px !important;
        padding: .7rem 2rem !important;
        font-size: 1rem !important;
        transition: all .2s ease !important;
        box-shadow: 0 4px 14px rgba(99,91,255,.3) !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 6px 20px rgba(99,91,255,.45) !important;
    }

    /* ── Text-area labels ──────────────────────────────────────────── */
    .stTextArea label {
        font-weight: 600 !important;
        color: #c4b5fd !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ════════════════════════════════════════════════════════════════════════════
# MODEL (cached so it trains only once per session)
# ════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="🧠  Training the ML model …")
def load_model() -> ResumeMatcherModel:
    model = ResumeMatcherModel()
    model.train()
    return model


model = load_model()


# ════════════════════════════════════════════════════════════════════════════
# SAMPLE DATA
# ════════════════════════════════════════════════════════════════════════════
SAMPLE_RESUME = """John Doe
Python Developer | Machine Learning Engineer

Summary:
Experienced Python developer with 5+ years of expertise in building data-driven applications.
Proficient in machine learning, deep learning, and natural language processing.

Skills:
Python, Django, Flask, FastAPI, Pandas, NumPy, Scikit-learn, TensorFlow, PyTorch,
SQL, PostgreSQL, MongoDB, Docker, Kubernetes, AWS, Git, Linux, REST APIs,
Data Analysis, Feature Engineering, Model Deployment, CI/CD

Experience:
- Built ML pipelines processing 10M+ records daily using Apache Spark and Airflow
- Developed NLP models for sentiment analysis achieving 94% accuracy
- Deployed microservices on AWS ECS with Docker and Terraform
- Created real-time dashboards with Plotly and Streamlit

Education:
M.Sc. Computer Science — Stanford University
B.Sc. Mathematics — UC Berkeley
"""

SAMPLE_JD = """Senior Python Developer — Machine Learning Platform

We are looking for a Senior Python Developer to join our ML Platform team.

Responsibilities:
- Design and build scalable machine learning pipelines
- Develop APIs using FastAPI / Flask for model serving
- Optimize data processing workflows with Pandas and Spark
- Deploy models to production on AWS infrastructure
- Collaborate with data scientists to bring research to production

Requirements:
- 4+ years of experience with Python
- Strong knowledge of Scikit-learn, TensorFlow, or PyTorch
- Experience with Docker, Kubernetes, and CI/CD
- Familiarity with SQL and NoSQL databases
- Excellent communication and problem-solving skills

Nice to Have:
- Experience with NLP or Computer Vision projects
- Knowledge of MLOps tools (MLflow, Kubeflow)
- Open-source contributions
"""


# ════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### ⚙️  Settings")
    st.markdown("---")
    st.markdown(f"**Model accuracy** (5-fold CV)")
    if model.cv_accuracy is not None:
        st.markdown(
            f"<div style='font-size:1.8rem;font-weight:800;"
            f"background:linear-gradient(90deg,#10b981,#34d399);"
            f"-webkit-background-clip:text;-webkit-text-fill-color:transparent;'>"
            f"{model.cv_accuracy * 100:.1f}%</div>",
            unsafe_allow_html=True,
        )
    st.markdown("---")
    use_sample = st.button("📄  Load Sample Data")
    st.markdown("---")
    st.markdown(
        "<small style='color:#6b7280;'>Built with Streamlit · scikit-learn · NLTK</small>",
        unsafe_allow_html=True,
    )


# ════════════════════════════════════════════════════════════════════════════
# HERO
# ════════════════════════════════════════════════════════════════════════════
st.markdown(
    """
    <div class="hero">
        <h1>🎯 AI Resume Matcher</h1>
        <p>Paste a resume and a job description — get an instant AI-powered match analysis</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ════════════════════════════════════════════════════════════════════════════
# INPUT AREA
# ════════════════════════════════════════════════════════════════════════════
col_resume, col_jd = st.columns(2, gap="large")

with col_resume:
    resume_text = st.text_area(
        "📝  Resume",
        value=SAMPLE_RESUME if use_sample else "",
        height=320,
        placeholder="Paste the candidate's resume here …",
        key="resume_input",
    )

with col_jd:
    jd_text = st.text_area(
        "💼  Job Description",
        value=SAMPLE_JD if use_sample else "",
        height=320,
        placeholder="Paste the job description here …",
        key="jd_input",
    )


# ════════════════════════════════════════════════════════════════════════════
# ANALYZE BUTTON
# ════════════════════════════════════════════════════════════════════════════
st.markdown("<div style='text-align:center;margin:1rem 0;'>", unsafe_allow_html=True)
analyze = st.button("🚀  Analyze Match", use_container_width=True)
st.markdown("</div>", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════
# RESULTS
# ════════════════════════════════════════════════════════════════════════════
if analyze:
    if not resume_text.strip() or not jd_text.strip():
        st.warning("⚠️  Please enter both a resume and a job description.")
    else:
        with st.spinner("Analyzing …"):
            result = model.predict(resume_text, jd_text)
            resume_skills = model.extract_skills(resume_text, top_n=10)
            jd_skills = model.extract_skills(jd_text, top_n=10)

        # ── Metric row ──────────────────────────────────────────────────
        m1, m2, m3 = st.columns(3, gap="medium")

        with m1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="value">{result['match_score']:.0f}%</div>
                    <div class="label">Match Score</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with m2:
            badge_class = "badge-fit" if result["prediction"] == 1 else "badge-nofit"
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="{badge_class}">{result['label']}</div>
                    <div class="label" style="margin-top:.8rem;">Recommendation</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with m3:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="value">{len(result['top_keywords'])}</div>
                    <div class="label">Key Terms Found</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # ── Skills breakdown ────────────────────────────────────────────
        st.markdown("")
        sk1, sk2 = st.columns(2, gap="large")

        with sk1:
            st.markdown('<div class="section-header">📌  Resume Key Skills</div>', unsafe_allow_html=True)
            chips = "".join(
                f'<span class="skill-chip">{kw}</span>' for kw, _ in resume_skills
            )
            st.markdown(chips, unsafe_allow_html=True)

        with sk2:
            st.markdown('<div class="section-header">📌  Job Description Key Skills</div>', unsafe_allow_html=True)
            chips = "".join(
                f'<span class="skill-chip">{kw}</span>' for kw, _ in jd_skills
            )
            st.markdown(chips, unsafe_allow_html=True)

        # ── Overlapping skills ──────────────────────────────────────────
        resume_kw_set = {kw for kw, _ in resume_skills}
        jd_kw_set = {kw for kw, _ in jd_skills}
        overlap = resume_kw_set & jd_kw_set

        if overlap:
            st.markdown('<div class="section-header">🔗  Overlapping Skills</div>', unsafe_allow_html=True)
            chips = "".join(
                f'<span class="skill-chip" style="background:rgba(16,185,129,.18);'
                f'border-color:rgba(16,185,129,.35);color:#34d399;">{kw}</span>'
                for kw in sorted(overlap)
            )
            st.markdown(chips, unsafe_allow_html=True)

        # ── Detailed keyword table ──────────────────────────────────────
        with st.expander("📊  Detailed TF-IDF Keyword Scores", expanded=False):
            df = pd.DataFrame(result["top_keywords"], columns=["Keyword", "TF-IDF Score"])
            df.index = range(1, len(df) + 1)
            st.dataframe(df, use_container_width=True)
