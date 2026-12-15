from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression

from ml_pipeline import (
    RED_FLAGS,
    _make_pipeline,
    clean_text,
    detect_target,
    predict_jobs,
    validate_labels,
)

st.set_page_config(
    page_title="JobShield | Job & Internship Safety Check",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# A calm, accessible product palette: deep navy, teal, and restrained risk colors.
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
    :root {
        --ink: #172B4D; --muted: #63758B; --teal: #087F8C;
        --teal-dark: #06636D; --line: #E2EAF0; --surface: #FFFFFF;
        --canvas: #F4F8FA; --green: #16845B; --amber: #A96708; --red: #C43D4D;
    }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif !important; }
    .stApp { background: var(--canvas); color: var(--ink); }
    .main .block-container { max-width: 1120px; padding: 2rem 2rem 4rem; }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] { display: none; }
    h1, h2, h3, h4 { color: var(--ink) !important; letter-spacing: -0.025em; }
    p, label, .stMarkdown { color: var(--ink); }
    .brand-row { display:flex; align-items:center; gap:12px; margin-bottom:24px; }
    .brand-mark { width:44px; height:44px; border-radius:14px; display:flex;
        align-items:center; justify-content:center; background:#DDF3F2; font-size:23px; }
    .brand-name { font-size:1.18rem; font-weight:800; color:var(--ink); }
    .brand-sub { font-size:.78rem; color:var(--muted); margin-top:1px; }
    .hero { background:linear-gradient(120deg,#123B55 0%,#087F8C 100%);
        border-radius:22px; padding:34px 36px; color:white; margin-bottom:26px;
        box-shadow:0 12px 30px rgba(18,59,85,.12); }
    .hero h1 { color:white !important; font-size:2.05rem; margin:0 0 9px; }
    .hero p { color:#E5F5F5; font-size:1rem; max-width:690px; margin:0; line-height:1.65; }
    .hero-note { display:inline-block; margin-top:19px; padding:7px 12px;
        border:1px solid rgba(255,255,255,.28); border-radius:30px;
        color:#F0FFFF; font-size:.78rem; }
    .section-card { background:var(--surface); border:1px solid var(--line);
        border-radius:18px; padding:22px; }
    .small-label { color:var(--muted); font-size:.82rem; font-weight:600; }
    .stTabs [data-baseweb="tab-list"] { gap:8px; border-bottom:1px solid var(--line); }
    .stTabs [data-baseweb="tab"] { background:transparent; border-radius:10px 10px 0 0;
        padding:12px 18px; color:var(--muted); font-weight:600; }
    .stTabs [aria-selected="true"] { color:var(--teal-dark) !important;
        border-bottom:3px solid var(--teal) !important; }
    .stButton > button, .stDownloadButton > button {
        background:var(--teal); color:white; border:0; border-radius:10px;
        min-height:44px; font-weight:700; padding:0 20px; }
    .stButton > button:hover, .stDownloadButton > button:hover {
        background:var(--teal-dark); color:white; border:0; }
    .stTextArea textarea, .stTextInput input {
        background:#FFFFFF !important; border:1px solid #D6E1E8 !important;
        border-radius:10px !important; color:var(--ink) !important;
    }
    [data-testid="stFileUploader"] { background:#F8FBFC; border:1.5px dashed #B8CDD5;
        border-radius:14px; padding:14px; }
    [data-testid="stMetric"] { background:#FFFFFF; border:1px solid var(--line);
        border-radius:14px; padding:15px 17px; }
    [data-testid="stMetricValue"] { color:var(--ink); font-weight:800; }
    .result { border-radius:16px; padding:22px; margin:12px 0 18px; }
    .result-danger { background:#FFF1F2; border:1px solid #F2C5CB; }
    .result-safe { background:#EAF7F1; border:1px solid #BCE4D1; }
    .result-title { font-size:1.42rem; font-weight:800; margin-bottom:5px; }
    .result-danger .result-title { color:#A82D3D; }
    .result-safe .result-title { color:#116B4A; }
    .result-copy { color:#526579; line-height:1.55; font-size:.91rem; }
    .hint { color:var(--muted); font-size:.83rem; line-height:1.5; }
    .step { background:white; border:1px solid var(--line); border-radius:13px;
        padding:15px; height:100%; }
    .step-num { color:var(--teal); font-size:.75rem; font-weight:800; letter-spacing:.08em; }
    .step-title { color:var(--ink); font-weight:700; margin:5px 0; }
    .step-copy { color:var(--muted); font-size:.82rem; line-height:1.45; }
    hr { border-color:var(--line); }
    footer { visibility:hidden; }
    @media (max-width: 700px) {
        .main .block-container { padding:1rem 1rem 3rem; }
        .hero { padding:25px 22px; }
        .hero h1 { font-size:1.55rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Preparing the job-safety checker…")
def load_detector():
    """Train a lightweight text classifier once from the repository's bundled labeled data."""
    archive_path = Path(__file__).with_name("archive.zip")
    if not archive_path.exists():
        raise FileNotFoundError("The bundled training dataset (archive.zip) is missing.")

    with zipfile.ZipFile(archive_path) as archive:
        csv_names = [
            name for name in archive.namelist()
            if name.lower().endswith(".csv") and not name.startswith("__MACOSX/")
        ]
        if not csv_names:
            raise ValueError("No CSV training dataset was found inside archive.zip.")
        preferred = next(
            (name for name in csv_names if "fake_job_postings" in name.lower()),
            csv_names[0],
        )
        with archive.open(preferred) as source:
            training_data = pd.read_csv(source)

    target = detect_target(training_data)
    if target is None:
        raise ValueError("The bundled dataset does not contain a supported label column.")
    labels = validate_labels(training_data, target)
    model = _make_pipeline(
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    )
    model.fit(training_data, labels)
    return {"pipeline": model, "model_name": "Job listing classifier", "target": target}


def normalize_listing_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Map common spreadsheet/email headings to the feature names used by the model."""
    data = frame.copy()
    data.columns = [str(column).strip() for column in data.columns]
    lowered = {str(column).strip().lower(): column for column in data.columns}

    aliases = {
        "title": ("title", "job title", "position", "role", "internship title"),
        "company_profile": ("company_profile", "company profile", "company", "company name", "employer"),
        "description": (
            "description", "job description", "email description", "email body",
            "message", "body", "content", "job details", "internship details",
        ),
        "requirements": ("requirements", "job requirements", "qualifications", "skills"),
        "benefits": ("benefits", "perks"),
        "location": ("location", "job location", "city"),
        "employment_type": ("employment_type", "employment type", "job type", "type"),
        "required_experience": ("required_experience", "experience", "required experience"),
        "required_education": ("required_education", "education", "required education"),
    }
    for canonical, candidates in aliases.items():
        if canonical not in data.columns:
            match = next((lowered[candidate] for candidate in candidates if candidate in lowered), None)
            if match is not None:
                data[canonical] = data[match]

    # If the sheet uses unfamiliar headings, combine its textual cells into a description.
    text_columns = {"title", "company_profile", "description", "requirements", "benefits", "location"}
    if not text_columns.intersection(data.columns):
        ignored = {"fraudulent", "fake", "is_fake", "label", "fraud", "is_fraud", "target"}
        usable = [column for column in data.columns if str(column).strip().lower() not in ignored]
        if not usable:
            raise ValueError("No job or message text was found in this file.")
        data["description"] = data[usable].fillna("").astype(str).agg(" ".join, axis=1)

    # Existing labels are not used to train or influence the prediction.
    label_names = {"fraudulent", "fake", "is_fake", "label", "fraud", "is_fraud", "target"}
    data = data.drop(columns=[column for column in data.columns if str(column).strip().lower() in label_names])
    return data


def classify_frame(frame: pd.DataFrame, detector: dict) -> pd.DataFrame:
    normalized = normalize_listing_columns(frame)
    predictions = predict_jobs(detector, normalized)
    output = frame.copy()
    output["Result"] = predictions["VERDICT"].map(
        {"🚨 FAKE": "Potentially fraudulent", "✅ REAL": "No strong fraud signals found"}
    )
    output["Model risk score (0–100)"] = predictions["FAKE_JOB_RISK_SCORE"]
    output["Warning signs found"] = predictions["feat_red_flags"]
    return output


def show_result(prediction: pd.Series):
    is_fake = int(prediction["PREDICTION"]) == 1
    risk = float(prediction["FAKE_JOB_RISK_SCORE"])
    flags = int(prediction["feat_red_flags"])
    if is_fake:
        st.markdown(
            f"""
            <div class="result result-danger">
              <div class="result-title">⚠️ Potentially fraudulent listing</div>
              <div class="result-copy">The model found patterns commonly associated with suspicious job postings.
              Verify the employer independently before sharing documents, money, or personal information.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="result result-safe">
              <div class="result-title">✓ No strong fraud signals found</div>
              <div class="result-copy">The model did not identify enough patterns to flag this listing.
              This does not prove that the employer or opportunity is genuine.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    c1, c2 = st.columns(2)
    c1.metric("Model risk score", f"{risk:.1f}/100")
    c2.metric("Known warning signs", flags)
    st.caption(
        "The risk score is an uncalibrated model score, not a probability or guarantee. "
        "Always verify the company through its official website and never pay to obtain a job."
    )


# Brand and landing section.
st.markdown(
    """
    <div class="brand-row">
      <div class="brand-mark">🛡️</div>
      <div><div class="brand-name">JobShield</div>
      <div class="brand-sub">Job & internship safety checker</div></div>
    </div>
    <div class="hero">
      <h1>Check before you trust.</h1>
      <p>Paste a recruitment message or upload a list of job opportunities.
      JobShield checks for patterns linked to fake jobs and internship scams.</p>
      <span class="hero-note">Simple checks · Clear results · No account required</span>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    detector = load_detector()
except Exception as error:
    st.error(f"The detector could not start: {error}")
    st.info("Please contact the application owner. No prediction can be made until the training data is available.")
    st.stop()

st.markdown("### What would you like to check?")
tab_paste, tab_upload = st.tabs(["✍️  Paste a message", "📄  Upload a spreadsheet"])

with tab_paste:
    st.markdown("#### Check an email, job post or internship message")
    st.markdown(
        '<p class="hint">Paste the complete recruitment message, including the job description, '
        'company details, contact information and any payment request.</p>',
        unsafe_allow_html=True,
    )
    message = st.text_area(
        "Recruitment message",
        placeholder="Paste the email or job / internship description here…",
        height=230,
        label_visibility="collapsed",
    )
    if st.button("Check this message", type="primary", use_container_width=True):
        if len(message.strip()) < 25:
            st.warning("Paste a little more detail so the checker has enough text to review.")
        else:
            try:
                one = pd.DataFrame([{"description": message}])
                result = predict_jobs(detector, one).iloc[0]
                show_result(result)
                cleaned = clean_text(message)
                found = [flag for flag in RED_FLAGS if flag in cleaned]
                if found:
                    st.markdown("**Warning signs noticed in the text**")
                    st.write(", ".join(found))
                else:
                    st.markdown("**Warning signs noticed in the text**")
                    st.write("No phrases from the built-in warning-sign list were detected.")
            except Exception as error:
                st.error(f"Could not check this message: {error}")

with tab_upload:
    st.markdown("#### Check multiple job or internship listings")
    st.markdown(
        '<p class="hint">Upload a CSV or Excel file. Each row should describe one job or internship. '
        'The checker will review the rows and prepare a downloadable results file.</p>',
        unsafe_allow_html=True,
    )
    uploaded = st.file_uploader(
        "Choose a CSV or Excel file",
        type=["csv", "xlsx", "xls"],
        accept_multiple_files=False,
        help="Supported formats: .csv, .xlsx and .xls",
    )
    if uploaded is not None:
        try:
            if uploaded.name.lower().endswith(".csv"):
                frame = pd.read_csv(uploaded)
            else:
                frame = pd.read_excel(uploaded)
            if frame.empty:
                st.warning("The uploaded file has no rows to check.")
            else:
                st.caption(f"{len(frame):,} listings found in {uploaded.name}")
                if st.button("Check all listings", type="primary", use_container_width=True):
                    with st.spinner("Checking the uploaded listings…"):
                        checked = classify_frame(frame, detector)
                    st.success(f"Finished checking {len(checked):,} listings.")
                    fake_count = int((checked["Result"] == "Potentially fraudulent").sum())
                    real_count = len(checked) - fake_count
                    a, b, c = st.columns(3)
                    a.metric("Listings checked", f"{len(checked):,}")
                    b.metric("Potentially fraudulent", f"{fake_count:,}")
                    c.metric("No strong signals", f"{real_count:,}")
                    st.dataframe(checked, use_container_width=True, hide_index=True)
                    csv_bytes = checked.to_csv(index=False).encode("utf-8-sig")
                    st.download_button(
                        "Download checked results",
                        data=csv_bytes,
                        file_name="jobshield_checked_results.csv",
                        mime="text/csv",
                        use_container_width=True,
                    )
        except Exception as error:
            st.error(f"Unable to read or check this file: {error}")

st.divider()
st.markdown("### How it works")
steps = st.columns(3)
workflow = [
    ("01", "Share the listing", "Paste a recruitment message or upload a spreadsheet."),
    ("02", "Automatic review", "The checker reviews job text and looks for suspicious patterns."),
    ("03", "Understand the result", "See the warning level and download results for multiple listings."),
]
for column, (number, title, copy) in zip(steps, workflow):
    with column:
        st.markdown(
            f'<div class="step"><div class="step-num">{number}</div>'
            f'<div class="step-title">{title}</div><div class="step-copy">{copy}</div></div>',
            unsafe_allow_html=True,
        )

st.markdown("")
st.markdown(
    '<p class="hint">JobShield is an automated screening aid, not a verification authority. '
    'A low-risk result does not guarantee that a job is genuine. Independently verify employers, '
    'official email domains and job offers. Never pay registration, interview or placement fees.</p>',
    unsafe_allow_html=True,
)
