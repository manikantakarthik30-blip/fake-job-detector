"""
=============================================================
  🛡️ FAKE JOB & INTERNSHIP DETECTOR — Streamlit Web App
  Deploy for FREE on Streamlit Cloud
=============================================================
"""

import streamlit as st
import pandas as pd
import numpy as np
from ml_pipeline import (
    RED_FLAGS,
    analyze_csv,
    clean_text,
    detect_target,
    load_csv,
    predict_jobs,
)

# Visualization
import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns

# ─────────────────────────────────────────────
#  PAGE CONFIG  (must be first Streamlit call)
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="🛡️ Fake Job Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
#  CUSTOM CSS — Dark Cyberpunk Theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Orbitron:wght@400;700;900&display=swap');

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Share Tech Mono', monospace !important;
    background-color: #0D1117 !important;
    color: #E6EDF3 !important;
}

/* ── Hide Streamlit branding ── */
#MainMenu, footer, header { visibility: hidden; }

/* ── Main container ── */
.main .block-container {
    padding: 2rem 3rem;
    max-width: 1200px;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #161B22 !important;
    border-right: 1px solid #30363D;
}
section[data-testid="stSidebar"] * { color: #E6EDF3 !important; }

/* ── Metric cards ── */
[data-testid="metric-container"] {
    background: #161B22 !important;
    border: 1px solid #30363D !important;
    border-radius: 12px !important;
    padding: 16px !important;
}
[data-testid="stMetricValue"] { color: #00D9FF !important; font-family: 'Orbitron', monospace !important; }

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #00D9FF22, #00D9FF11) !important;
    border: 1px solid #00D9FF !important;
    color: #00D9FF !important;
    border-radius: 8px !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.9rem !important;
    padding: 10px 24px !important;
    transition: all 0.3s !important;
}
.stButton > button:hover {
    background: #00D9FF22 !important;
    box-shadow: 0 0 12px rgba(0,217,255,0.3) !important;
}

/* ── File uploader ── */
[data-testid="stFileUploader"] {
    background: #161B22 !important;
    border: 2px dashed #30363D !important;
    border-radius: 12px !important;
    padding: 20px !important;
}

/* ── Dataframe ── */
[data-testid="stDataFrame"] { border: 1px solid #30363D !important; border-radius: 10px !important; }

/* ── Text input ── */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: #161B22 !important;
    border: 1px solid #30363D !important;
    color: #E6EDF3 !important;
    border-radius: 8px !important;
    font-family: 'Share Tech Mono', monospace !important;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] { background: #161B22; border-radius: 10px; }
.stTabs [data-baseweb="tab"] { color: #8B949E !important; font-family: 'Share Tech Mono', monospace !important; }
.stTabs [aria-selected="true"] { color: #00D9FF !important; border-bottom: 2px solid #00D9FF !important; }

/* ── Progress bar ── */
.stProgress > div > div { background: linear-gradient(90deg, #00D9FF, #BD93F9) !important; }

/* ── Alerts ── */
.stSuccess { background: rgba(46,213,115,0.1) !important; border: 1px solid #2ED573 !important; border-radius: 8px !important; }
.stError   { background: rgba(255,71,87,0.1)  !important; border: 1px solid #FF4757 !important; border-radius: 8px !important; }
.stWarning { background: rgba(255,165,2,0.1)  !important; border: 1px solid #FFA502 !important; border-radius: 8px !important; }
.stInfo    { background: rgba(0,217,255,0.1)  !important; border: 1px solid #00D9FF !important; border-radius: 8px !important; }

/* ── Select box ── */
[data-baseweb="select"] > div {
    background: #161B22 !important;
    border-color: #30363D !important;
    color: #E6EDF3 !important;
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  COLOR PALETTE for charts
# ─────────────────────────────────────────────
C = {
    'bg':      '#0D1117',
    'card':    '#161B22',
    'border':  '#30363D',
    'cyan':    '#00D9FF',
    'red':     '#FF4757',
    'green':   '#2ED573',
    'orange':  '#FFA502',
    'purple':  '#BD93F9',
    'text':    '#E6EDF3',
    'muted':   '#8B949E',
}

plt.rcParams.update({
    'figure.facecolor': C['bg'],
    'axes.facecolor':   C['card'],
    'axes.edgecolor':   C['border'],
    'axes.labelcolor':  C['text'],
    'xtick.color':      C['muted'],
    'ytick.color':      C['muted'],
    'text.color':       C['text'],
    'grid.color':       C['border'],
    'grid.alpha':       0.4,
    'font.family':      'monospace',
})

def make_sample_csv():
    """Generate a demo CSV for download."""
    np.random.seed(42)
    n = 300
    real_titles = ['Software Engineer','Data Analyst','Product Manager',
                   'UX Designer','DevOps Engineer','Marketing Manager',
                   'Business Analyst','Financial Analyst','HR Manager']
    fake_titles = ['Work From Home Agent','Earn Money Online','Reseller Opportunity',
                   'Home-Based Data Entry','MLM Team Leader','Unlimited Income Agent',
                   'Part-Time Earner','Telegram Recruiter','Quick Money Job']
    real_desc = ('We are looking for an experienced professional to join our growing team. '
                 'The candidate should have strong technical skills and excellent communication. '
                 'Responsibilities include team collaboration, project delivery, and reporting. '
                 'We offer competitive salary, health benefits, and career growth opportunities.')
    fake_desc = ('EARN MONEY FROM HOME!! No experience needed!!!! '
                 'Work from home and make unlimited income!!! '
                 'Contact via WhatsApp or Telegram NOW!!! Registration fee required. '
                 'Be your own boss!! MLM opportunity!! 100% genuine!!!')
    labels = np.random.choice([0,1], n, p=[0.8,0.2])
    titles = [np.random.choice(fake_titles) if l else np.random.choice(real_titles) for l in labels]
    descs  = [fake_desc if l else real_desc for l in labels]
    df = pd.DataFrame({
        'title': titles, 'description': descs,
        'company_profile': np.random.choice(['Acme Corp','TechIndia','QuickCash','GlobalIT'], n),
        'location': np.random.choice(['Mumbai','Delhi','Bangalore','Remote','Chennai'], n),
        'employment_type': np.random.choice(['Full-time','Part-time','Contract'], n),
        'required_experience': np.random.choice(['0-1 years','1-3 years','3-5 years'], n),
        'telecommuting': np.random.choice([0,1], n),
        'has_company_logo': np.random.choice([0,1], n, p=[0.3,0.7]),
        'has_questions': np.random.choice([0,1], n),
        'fraudulent': labels,
    })
    return df.to_csv(index=False).encode()


@st.cache_data(show_spinner=False)
def train_uploaded_csv(file_bytes):
    return analyze_csv(file_bytes)


# ═════════════════════════════════════════════
#  SIDEBAR
# ═════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:16px 0 24px;'>
      <div style='font-family:Orbitron,monospace;font-size:1.3rem;
                  background:linear-gradient(90deg,#00D9FF,#BD93F9);
                  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                  font-weight:900;'>🛡️ FAKE JOB</div>
      <div style='font-family:Orbitron,monospace;font-size:1.3rem;
                  background:linear-gradient(90deg,#BD93F9,#FF4757);
                  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                  font-weight:900;'>DETECTOR</div>
      <div style='color:#8B949E;font-size:0.7rem;margin-top:6px;letter-spacing:2px;'>
        AI FRAUD DETECTION v1.0</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("**📋 REQUIRED CSV COLUMNS**")
    st.markdown("""
    <div style='font-size:0.78rem;color:#8B949E;line-height:1.9;'>
    • <code style='color:#BD93F9;'>title</code> — Job title<br>
    • <code style='color:#BD93F9;'>description</code> — Full description<br>
    • <code style='color:#BD93F9;'>requirements</code> — Requirements<br>
    • <code style='color:#BD93F9;'>company_profile</code> — Company info<br>
    • <code style='color:#2ED573;'>fraudulent</code> — 0=Real, 1=Fake<br>
    <span style='color:#FFA502;font-size:0.72rem;'>*(required for training; otherwise a trained model is needed)*</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**🤖 ALGORITHMS**")
    st.markdown("""
    <div style='font-size:0.78rem;color:#8B949E;line-height:1.9;'>
    • Random Forest<br>• XGBoost<br>• Logistic Regression<br>
    • Gradient Boosting<br>• TF-IDF NLP<br>• Class weighting
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**📥 SAMPLE DATASET**")
    st.download_button(
        label="⬇️ Download Sample CSV",
        data=make_sample_csv(),
        file_name="sample_jobs.csv",
        mime="text/csv"
    )

    st.markdown("---")
    st.markdown("""
    <div style='color:#8B949E;font-size:0.72rem;text-align:center;'>
    Built with Streamlit + sklearn + XGBoost<br>
    Free hosting on Streamlit Cloud
    </div>
    """, unsafe_allow_html=True)


# ═════════════════════════════════════════════
#  MAIN HEADER
# ═════════════════════════════════════════════
st.markdown("""
<div style='background:linear-gradient(135deg,#161B22,#0D1117);
            border:1px solid #30363D;border-radius:16px;
            padding:36px 40px;margin-bottom:28px;position:relative;overflow:hidden;'>
  <div style='position:absolute;top:0;left:0;right:0;bottom:0;
              background:radial-gradient(circle at 20% 50%,rgba(0,217,255,0.06) 0%,transparent 60%),
                          radial-gradient(circle at 80% 50%,rgba(255,71,87,0.06) 0%,transparent 60%);
              pointer-events:none;'></div>
  <div style='font-family:Orbitron,monospace;font-size:2rem;font-weight:900;
              background:linear-gradient(90deg,#00D9FF,#BD93F9,#FF4757);
              -webkit-background-clip:text;-webkit-text-fill-color:transparent;
              background-clip:text;letter-spacing:3px;'>
    🛡️ FAKE JOB & INTERNSHIP DETECTOR
  </div>
  <div style='color:#8B949E;font-size:0.88rem;margin-top:8px;letter-spacing:2px;'>
    AI-POWERED FRAUD DETECTION SYSTEM &nbsp;|&nbsp; UPLOAD → ANALYZE → PROTECT
  </div>
  <div style='margin-top:16px;'>
    <span style='background:rgba(0,217,255,0.15);color:#00D9FF;border:1px solid rgba(0,217,255,0.3);
                 border-radius:20px;padding:3px 12px;font-size:0.72rem;margin:3px;display:inline-block;'>
      Random Forest</span>
    <span style='background:rgba(189,147,249,0.15);color:#BD93F9;border:1px solid rgba(189,147,249,0.3);
                 border-radius:20px;padding:3px 12px;font-size:0.72rem;margin:3px;display:inline-block;'>
      XGBoost</span>
    <span style='background:rgba(46,213,115,0.15);color:#2ED573;border:1px solid rgba(46,213,115,0.3);
                 border-radius:20px;padding:3px 12px;font-size:0.72rem;margin:3px;display:inline-block;'>
      TF-IDF NLP</span>
    <span style='background:rgba(255,71,87,0.15);color:#FF4757;border:1px solid rgba(255,71,87,0.3);
                 border-radius:20px;padding:3px 12px;font-size:0.72rem;margin:3px;display:inline-block;'>
      Class-Weighted Models</span>
  </div>
</div>
""", unsafe_allow_html=True)


# ═════════════════════════════════════════════
#  TABS
# ═════════════════════════════════════════════
tab1, tab2, tab3 = st.tabs(["📂  BATCH ANALYSIS", "🔎  SINGLE CHECK", "📖  HOW IT WORKS"])


# ───────────────────────────────────────────
#  TAB 1 — BATCH ANALYSIS (CSV Upload)
# ───────────────────────────────────────────
with tab1:
    st.markdown("#### Upload your CSV dataset")

    uploaded = st.file_uploader(
        "Drop your CSV here — or use the sample from the sidebar",
        type=['csv'],
        help="CSV with job/internship listings. Add a 'fraudulent' column (0/1) for full ML training."
    )

    if uploaded:
        file_bytes = uploaded.read()
        try:
            target_col = detect_target(load_csv(file_bytes))
            with st.spinner("🤖 Running the fitted ML pipeline..."):
                if target_col:
                    analysis = train_uploaded_csv(file_bytes)
                    st.session_state["trained_bundle"] = analysis["bundle"]
                else:
                    analysis = analyze_csv(
                        file_bytes,
                        st.session_state.get("trained_bundle"),
                    )
        except ValueError as error:
            st.error(str(error))
        else:
            df_out = analysis["predictions"]
            total = len(df_out)
            fake_cnt = int((df_out["PREDICTION"] == 1).sum())
            real_cnt = total - fake_cnt
            average_risk_score = float(df_out["FAKE_JOB_RISK_SCORE"].mean())
            labeled = analysis["holdout_metrics"] is not None

            if labeled:
                metrics = analysis["holdout_metrics"]
                st.success(
                    f"🏆 Selected by training cross-validation F1: "
                    f"**{analysis['best_name']}** (`{analysis['cv_f1'][analysis['best_name']]:.3f}`). "
                    f"Metrics below are from the untouched holdout test set."
                )
                metric_columns = st.columns(6)
                for column, label, key in zip(
                    metric_columns,
                    ("Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "Average Precision"),
                    ("accuracy", "precision", "recall", "f1", "roc_auc", "average_precision"),
                ):
                    column.metric(f"Holdout {label}", f"{metrics[key]:.3f}")

                with st.expander("📊 Model comparison — mean training CV F1", expanded=True):
                    leaderboard = pd.DataFrame(
                        [
                            {"Model": name, "Mean CV F1": f"{score:.3f}"}
                            for name, score in sorted(
                                analysis["cv_f1"].items(),
                                key=lambda item: item[1],
                                reverse=True,
                            )
                        ]
                    )
                    st.dataframe(leaderboard, use_container_width=True, hide_index=True)

                with st.expander("📈 Holdout-test charts", expanded=True):
                    chart_col1, chart_col2 = st.columns(2)
                    with chart_col1:
                        counts = df_out[target_col].value_counts().sort_index()
                        fig, ax = plt.subplots(figsize=(5, 3.5), facecolor=C["bg"])
                        ax.bar(
                            ["REAL" if label == 0 else "FAKE" for label in counts.index],
                            counts.values,
                            color=[C["green"] if label == 0 else C["red"] for label in counts.index],
                            width=0.5,
                            edgecolor=C["border"],
                        )
                        ax.set_title("Holdout-test class distribution", color=C["cyan"])
                        ax.grid(axis="y", alpha=0.3)
                        st.pyplot(fig, use_container_width=True)
                        plt.close()

                    with chart_col2:
                        fig, ax = plt.subplots(figsize=(5, 3.5), facecolor=C["bg"])
                        for label, color, name in ((0, C["green"], "REAL"), (1, C["red"], "FAKE")):
                            values = df_out.loc[df_out[target_col] == label, "feat_red_flags"]
                            ax.hist(values, bins=15, alpha=0.75, color=color, label=name)
                        ax.legend(facecolor=C["card"], edgecolor=C["border"], labelcolor=C["text"])
                        ax.set_title("Holdout red-flag feature distribution", color=C["cyan"])
                        ax.set_xlabel("Red flag count")
                        ax.grid(alpha=0.3)
                        st.pyplot(fig, use_container_width=True)
                        plt.close()

                    fig, ax = plt.subplots(figsize=(9, 3.5), facecolor=C["bg"])
                    names = list(analysis["cv_f1"])
                    ax.bar(
                        names,
                        [analysis["cv_f1"][name] for name in names],
                        color=[C["cyan"], C["red"], C["green"], C["purple"]],
                    )
                    ax.set_ylim(0, 1)
                    ax.set_ylabel("Mean CV F1")
                    ax.set_title("Model selection (training folds only)", color=C["cyan"])
                    ax.grid(axis="y", alpha=0.3)
                    st.pyplot(fig, use_container_width=True)
                    plt.close()

                    fig, ax = plt.subplots(figsize=(4.5, 4), facecolor=C["bg"])
                    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
                        "c", [C["bg"], C["cyan"]], N=256
                    )
                    sns.heatmap(
                        metrics["confusion_matrix"],
                        annot=True,
                        fmt="d",
                        cmap=cmap,
                        ax=ax,
                        linewidths=1.5,
                        linecolor=C["bg"],
                        cbar=False,
                        annot_kws={"size": 13, "weight": "bold", "color": C["text"]},
                    )
                    ax.set_title(f"Holdout confusion matrix — {analysis['best_name']}", color=C["cyan"])
                    ax.set_xticklabels(["REAL", "FAKE"], color=C["text"])
                    ax.set_yticklabels(["REAL", "FAKE"], color=C["text"], rotation=0)
                    ax.set_xlabel("Predicted")
                    ax.set_ylabel("Actual")
                    st.pyplot(fig, use_container_width=True)
                    plt.close()

                    pipeline = analysis["bundle"]["pipeline"]
                    if analysis["best_name"] == "Random Forest":
                        classifier = pipeline.named_steps["classifier"]
                        names = pipeline.named_steps["preprocessor"].get_feature_names_out()
                        importance = classifier.feature_importances_
                        top = np.argsort(importance)[-15:]
                        fig, ax = plt.subplots(figsize=(9, 5), facecolor=C["bg"])
                        ax.barh(names[top], importance[top], color=C["purple"])
                        ax.set_title("Selected Random Forest feature importance", color=C["cyan"])
                        ax.grid(axis="x", alpha=0.3)
                        st.pyplot(fig, use_container_width=True)
                        plt.close()
            else:
                st.info(
                    f"Predictions use the trained **{analysis['best_name']}** pipeline. "
                    "Unlabeled data cannot provide evaluation metrics."
                )

            summary_columns = st.columns(4)
            summary_columns[0].metric("📋 Listings analyzed", f"{total:,}")
            summary_columns[1].metric("✅ Predicted real", f"{real_cnt:,}")
            summary_columns[2].metric("🚨 Predicted fake", f"{fake_cnt:,}")
            summary_columns[3].metric(
                "Average model risk score",
                f"{average_risk_score:.1f}/100",
            )

            st.markdown("#### 📋 Prediction Results")
            display_cols = ["VERDICT", "FAKE_JOB_RISK_SCORE", "feat_red_flags"]
            if "title" in df_out:
                display_cols.insert(0, "title")
            if "location" in df_out:
                display_cols.append("location")
            if "employment_type" in df_out:
                display_cols.append("employment_type")
            show_df = df_out[display_cols].copy()
            show_df.columns = [
                column.replace("feat_red_flags", "🚩 Red Flags")
                .replace("FAKE_JOB_RISK_SCORE", "Fake Job Risk Score")
                .replace("VERDICT", "Verdict")
                .replace("title", "Job Title")
                .replace("location", "Location")
                .replace("employment_type", "Type")
                for column in show_df.columns
            ]
            st.dataframe(show_df, use_container_width=True, height=420)
            st.caption(
                "The risk score is an uncalibrated model score, not a probability. "
                "Labeled uploads show predictions for holdout-test rows only."
            )
            st.markdown("#### 💾 Download Results")
            st.download_button(
                label="⬇️ Download Results CSV",
                data=df_out.to_csv(index=False).encode(),
                file_name="fake_job_results.csv",
                mime="text/csv",
            )


# ───────────────────────────────────────────
#  TAB 2 — SINGLE LISTING CHECK
# ───────────────────────────────────────────
with tab2:
    st.markdown("#### 🔎 Check a Single Job Listing Instantly")
    st.markdown("<div style='color:#8B949E;font-size:0.85rem;'>Paste any job listing below — get an instant AI verdict.</div>", unsafe_allow_html=True)

    col_a, col_b = st.columns([1, 1])
    with col_a:
        job_title = st.text_input("Job Title", placeholder="e.g. Software Engineer at TechCorp")
    with col_b:
        job_company = st.text_input("Company Name", placeholder="e.g. Acme Technologies")

    job_desc = st.text_area(
        "Job Description / Requirements",
        placeholder="Paste the full job description here...",
        height=180
    )

    col_btn1, col_btn2 = st.columns([1, 5])
    with col_btn1:
        check_clicked = st.button("🚨 CHECK NOW", use_container_width=True)

    if check_clicked:
        if not any(value.strip() for value in (job_title, job_company, job_desc)):
            st.warning("⚠️ Please enter a job title, company, or description.")
        elif "trained_bundle" not in st.session_state:
            st.warning("Upload a labeled CSV in Batch Analysis to train a model before checking a listing.")
        else:
            job = pd.DataFrame(
                [{
                    "title": job_title,
                    "company_profile": job_company,
                    "description": job_desc,
                }]
            )
            try:
                prediction = predict_jobs(st.session_state["trained_bundle"], job).iloc[0]
            except ValueError as error:
                st.error(str(error))
            else:
                is_fake = int(prediction["PREDICTION"]) == 1
                verdict = "🚨 FAKE" if is_fake else "✅ REAL"
                color = C["red"] if is_fake else C["green"]
                combined = clean_text(f"{job_title} {job_company} {job_desc}")
                found_flags = [flag for flag in RED_FLAGS if flag in combined]
                st.markdown(
                    f"<h3 style='color:{color};'>{verdict}</h3>",
                    unsafe_allow_html=True,
                )
                result_columns = st.columns(2)
                result_columns[0].metric("Fake Job Risk Score", f"{prediction['FAKE_JOB_RISK_SCORE']:.1f}/100")
                result_columns[1].metric("Red flags detected", len(found_flags))
                st.progress(float(prediction["FAKE_JOB_RISK_SCORE"]) / 100)
                st.caption(
                    "The risk score is an uncalibrated model score, not a probability."
                )
                if found_flags:
                    st.markdown("Detected phrases: " + ", ".join(found_flags))


# ───────────────────────────────────────────
#  TAB 3 — HOW IT WORKS
# ───────────────────────────────────────────
with tab3:
    st.markdown("""
    <div style='background:#161B22;border:1px solid #30363D;border-radius:14px;padding:28px;'>

      <div style='color:#00D9FF;font-size:1.15rem;font-weight:bold;margin-bottom:20px;'>
        🔬 HOW THE DETECTOR WORKS
      </div>

      <div style='display:grid;grid-template-columns:1fr 1fr;gap:24px;'>
        <div>
          <div style='color:#FFA502;font-weight:bold;margin-bottom:10px;'>📊 ML PIPELINE STEPS</div>
          <div style='color:#8B949E;font-size:0.83rem;line-height:2;'>
            <b style='color:#00D9FF;'>1. Split data</b> — Stratified holdout before fitting preprocessing<br>
            <b style='color:#00D9FF;'>2. Build features</b> — Consistent text and structured features<br>
            <b style='color:#00D9FF;'>3. Transform</b> — Train-fitted TF-IDF, imputers, and one-hot encoding<br>
            <b style='color:#00D9FF;'>4. Compare models</b> — Stratified training-only cross-validation F1<br>
            <b style='color:#00D9FF;'>5. Select one model</b> — No ensemble vote; class weighting for imbalance<br>
            <b style='color:#00D9FF;'>6. Evaluate once</b> — Report metrics on untouched holdout test data<br>
            <b style='color:#00D9FF;'>7. Predict + score</b> — One fitted pipeline; uncalibrated risk score
          </div>
        </div>

        <div>
          <div style='color:#FFA502;font-weight:bold;margin-bottom:10px;'>🚩 FAKE JOB RED FLAGS</div>
          <div style='color:#8B949E;font-size:0.83rem;line-height:2;'>
            • "Earn Money", "Work From Home" phrases<br>
            • Excessive exclamation marks (!!!)<br>
            • Registration / Training fees required<br>
            • Contact via WhatsApp / Telegram only<br>
            • "No experience needed" / "Guaranteed income"<br>
            • Very short, vague job descriptions<br>
            • MLM / Pyramid scheme language<br>
            • No company logo / professional profile
          </div>
        </div>
      </div>

      <div style='border-top:1px solid #30363D;margin-top:24px;padding-top:20px;
                  display:grid;grid-template-columns:1fr 1fr;gap:24px;'>
        <div>
          <div style='color:#FFA502;font-weight:bold;margin-bottom:10px;'>📁 DATASET SOURCES</div>
          <div style='color:#8B949E;font-size:0.83rem;line-height:2;'>
            • <a href='https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction'
                 style='color:#00D9FF;'>Kaggle: EMSCAD Fake Job Dataset</a><br>
            • Any CSV with job data + fraudulent (0/1) column<br>
            • Min 50 rows for ML training<br>
            • Best: 1000+ rows, balanced classes
          </div>
        </div>
        <div>
          <div style='color:#FFA502;font-weight:bold;margin-bottom:10px;'>📈 METRICS EXPLAINED</div>
          <div style='color:#8B949E;font-size:0.83rem;line-height:2;'>
            • <b style='color:#00D9FF;'>Accuracy</b> — % of correct predictions<br>
            • <b style='color:#00D9FF;'>F1 Score</b> — Balance of precision + recall<br>
            • <b style='color:#00D9FF;'>Precision</b> — Of flagged fakes, how many are real fakes<br>
            • <b style='color:#00D9FF;'>Recall</b> — Of all real fakes, how many were caught<br>
            • <b style='color:#00D9FF;'>AUC-ROC</b> — Overall model quality (1.0 = perfect)
          </div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)
