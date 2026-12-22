from pathlib import Path
import html
import streamlit as st
import joblib
import pandas as pd
from features.url_feature_extractor import extract_url_features
from database.history import save_prediction, get_history, delete_scan, delete_all_history
from genai.explainer import explain_prediction

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "ml" / "models" / "url_only_model.joblib"

#Feature columns used in the model

FEATURE_COLUMNS = [
    "URLLength",
    "DomainLength",
    "IsDomainIP",
    "TLD",
    "TLDLength",
    "NoOfSubDomain",
    "HasObfuscation",
    "NoOfObfuscatedChar",
    "ObfuscationRatio",
    "NoOfLettersInURL",
    "LetterRatioInURL",
    "NoOfDegitsInURL",
    "DegitRatioInURL",
    "NoOfEqualsInURL",
    "NoOfQMarkInURL",
    "NoOfAmpersandInURL",
    "NoOfOtherSpecialCharsInURL",
    "SpacialCharRatioInURL",
    "IsHTTPS"
]

st.set_page_config(page_title="SmartPhish",page_icon="🛡️",layout="wide")

# Load the ML model with caching to avoid reloading on every interaction
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg-ivory: #F3F1EA;
    --bg-sidebar: #EDEAE2;
    --bg-surface: #EAE7DF;
    --bg-surface-solid: #EAE7DF;
    --bg-subtle: #E1DDD3;
    --text-ink: #292824;
    --text-muted: #66635B;
    --text-faint: #8C887E;
    --border-hairline: rgba(41, 40, 36, 0.10);
    --border-focus: rgba(41, 40, 36, 0.28);
    --shadow-soft: 0 6px 20px rgba(41, 40, 36, 0.04);
    --danger-ink: #8F2D2D;
    --danger-bg: rgba(143, 45, 45, 0.08);
    --danger-border: rgba(143, 45, 45, 0.20);
    --safe-ink: #2A6041;
    --safe-bg: rgba(42, 96, 65, 0.08);
    --safe-border: rgba(42, 96, 65, 0.20);
}

/* Global Canvas & Typography */
html, body, [data-testid="stAppViewContainer"], .stApp {
    background-color: var(--bg-ivory) !important;
    color: var(--text-ink) !important;
    font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}

[data-testid="stMainBlockContainer"], .block-container {
    position: relative;
    z-index: 1;
    padding-top: 3.25rem !important;
    padding-bottom: 4.5rem !important;
    max-width: 1020px !important;
}

[data-testid="stHeader"] {
    background-color: rgba(243, 241, 234, 0.90) !important;
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border-hairline);
}

h1, h2, h3, h4, p, span, label, div {
    font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

h1, h2, h3 {
    color: var(--text-ink) !important;
    font-weight: 300 !important;
    letter-spacing: -0.035em !important;
}

p, .stMarkdown p {
    color: var(--text-muted);
    line-height: 1.65;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: var(--bg-sidebar) !important;
    border-right: 1px solid var(--border-hairline) !important;
}

[data-testid="stSidebar"] .block-container {
    padding-top: 2rem !important;
    padding-left: 1.25rem !important;
    padding-right: 1.25rem !important;
}

.nav-brand {
    padding: 0.25rem 0.35rem 1.1rem 0.35rem;
}

.nav-brand-title {
    font-size: 1.25rem;
    font-weight: 500;
    letter-spacing: -0.03em;
    color: var(--text-ink);
    margin: 0;
}

.nav-brand-sub {
    font-size: 0.72rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-faint);
    margin-top: 0.2rem;
}

.nav-section-label {
    font-size: 0.68rem;
    font-weight: 500;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text-faint);
    padding: 0.4rem 0.4rem 0.5rem 0.4rem;
}

/* Minimal Rounded Pill Navigation */
[data-testid="stSidebar"] [role="radiogroup"] {
    gap: 0.35rem;
}

[data-testid="stSidebar"] [role="radiogroup"] label {
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 9999px !important;
    padding: 0.5rem 1rem !important;
    margin: 0 !important;
    transition: all 0.22s cubic-bezier(0.16, 1, 0.3, 1);
    cursor: pointer;
}

[data-testid="stSidebar"] [role="radiogroup"] label:hover {
    background-color: rgba(41, 40, 36, 0.05);
}

[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
    background-color: var(--text-ink) !important;
    border-color: var(--text-ink) !important;
    box-shadow: 0 4px 12px rgba(41, 40, 36, 0.10);
}

[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child {
    display: none !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label p {
    color: var(--text-muted) !important;
    font-size: 0.88rem !important;
    font-weight: 400 !important;
    margin: 0 !important;
}

[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p {
    color: var(--bg-ivory) !important;
    font-weight: 500 !important;
}

.sidebar-note {
    margin-top: 1.5rem;
    padding: 0.9rem 0.35rem 0 0.35rem;
    border-top: 1px solid var(--border-hairline);
}

.sidebar-note-title {
    font-size: 0.78rem;
    font-weight: 500;
    color: var(--text-ink);
    margin-bottom: 0.2rem;
}

.sidebar-note-text {
    font-size: 0.74rem;
    color: var(--text-faint);
    line-height: 1.5;
}

/* Hairline Dividers */
hr, [data-testid="stDivider"] {
    border-color: var(--border-hairline) !important;
}

/* Editorial Hero */
.editorial-hero {
    text-align: center;
    max-width: 720px;
    margin: 0 auto 2.5rem auto;
    padding-top: 0.75rem;
}

.editorial-eyebrow {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 500;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--text-faint);
    margin-bottom: 1rem;
}

.editorial-title {
    font-size: clamp(2.4rem, 5vw, 3.6rem);
    font-weight: 300;
    letter-spacing: -0.04em;
    line-height: 1.08;
    color: var(--text-ink);
    margin: 0 0 1rem 0;
}

.editorial-subtitle {
    font-size: 1.05rem;
    font-weight: 400;
    color: var(--text-muted);
    max-width: 520px;
    margin: 0 auto;
    line-height: 1.6;
}

/* Page Header (History & About) */
.editorial-page-header {
    margin-bottom: 2.25rem;
    padding-bottom: 1.25rem;
    border-bottom: 1px solid var(--border-hairline);
}

.editorial-page-header h1 {
    font-size: clamp(2rem, 3.8vw, 2.85rem) !important;
    font-weight: 300 !important;
    margin: 0 0 0.45rem 0 !important;
}

.editorial-page-header p {
    font-size: 0.98rem !important;
    color: var(--text-muted) !important;
    margin: 0 !important;
}

/* Inputs & Minimal Black Pill Buttons */
[data-testid="stTextInput"] label p {
    color: var(--text-muted) !important;
    font-size: 0.78rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}

[data-testid="stTextInput"] input {
    background-color: var(--bg-surface-solid) !important;
    color: var(--text-ink) !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: 9999px !important;
    padding: 0.8rem 1.35rem !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.9rem !important;
    box-shadow: var(--shadow-soft) !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}

[data-testid="stTextInput"] input:focus {
    border-color: var(--border-focus) !important;
    box-shadow: 0 6px 18px rgba(41, 40, 36, 0.06) !important;
}

[data-testid="stTextInput"] input::placeholder {
    color: var(--text-faint) !important;
}

button[kind="primary"], [data-testid="stBaseButton-primary"] {
    background-color: var(--text-ink) !important;
    border: 1px solid var(--text-ink) !important;
    color: #FFFFFF !important;
    border-radius: 9999px !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    letter-spacing: 0.01em !important;
    padding: 0.65rem 1.5rem !important;
    transition: transform 0.2s cubic-bezier(0.16, 1, 0.3, 1), background-color 0.2s ease, box-shadow 0.2s ease !important;
}

button[kind="primary"] *,
[data-testid="stBaseButton-primary"] * {
    color: #FFFFFF !important;
}

button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover {
    background-color: #3B3934 !important;
    border-color: #3B3934 !important;
    color: #FFFFFF !important;
    box-shadow: 0 6px 16px rgba(41, 40, 36, 0.12) !important;
    transform: translateY(-1px);
}

button[kind="secondary"],
[data-testid="stBaseButton-secondary"],
[data-testid="stDownloadButton"] button {
    background-color: var(--bg-surface-solid) !important;
    border: 1px solid var(--border-hairline) !important;
    color: var(--text-ink) !important;
    border-radius: 9999px !important;
    font-weight: 500 !important;
    font-size: 0.85rem !important;
    padding: 0.55rem 1.25rem !important;
    transition: background-color 0.2s ease, border-color 0.2s ease !important;
}

button[kind="secondary"]:hover,
[data-testid="stBaseButton-secondary"]:hover,
[data-testid="stDownloadButton"] button:hover {
    background-color: var(--bg-subtle) !important;
    border-color: var(--border-focus) !important;
}

div[class*="st-key-delete_"] button,
div[class*="st-key-delete_"] [data-testid="stBaseButton-secondary"] {
    background-color: #F8E9E7 !important;
    border: 1px solid rgba(143, 45, 45, 0.22) !important;
    color: #8F2D2D !important;
    border-radius: 9999px !important;
    font-weight: 500 !important;
    font-size: 0.8rem !important;
    line-height: 1.2 !important;
    padding: 0.4rem 0.95rem !important;
    min-height: 34px !important;
    width: auto !important;
    min-width: 78px !important;
    white-space: nowrap !important;
    overflow: visible !important;
    text-overflow: clip !important;
    transition: background-color 0.18s ease, border-color 0.18s ease, transform 0.15s ease, box-shadow 0.18s ease !important;
}

div[class*="st-key-delete_"] [data-testid="stBaseButton-secondary"] p,
div[class*="st-key-delete_"] [data-testid="stBaseButton-secondary"] span,
div[class*="st-key-delete_"] button p,
div[class*="st-key-delete_"] button span {
    color: #8F2D2D !important;
    white-space: nowrap !important;
    overflow: visible !important;
    text-overflow: clip !important;
}

div[class*="st-key-delete_"] button:hover,
div[class*="st-key-delete_"] [data-testid="stBaseButton-secondary"]:hover {
    background-color: #F1DAD7 !important;
    border-color: rgba(143, 45, 45, 0.45) !important;
    box-shadow: 0 2px 8px rgba(143, 45, 45, 0.10) !important;
    transform: translateY(-1px);
}

/* Prediction Result Presentation */
.result-surface {
    background-color: var(--bg-surface);
    border: 1px solid var(--border-hairline);
    border-radius: 20px;
    padding: 2.25rem 2.5rem;
    margin-top: 2rem;
    box-shadow: var(--shadow-soft);
}

.result-top-row {
    display: flex;
    align-items: flex-end;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 1.5rem;
    margin-bottom: 1.5rem;
}

.result-score-label {
    font-size: 0.72rem;
    font-weight: 500;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: var(--text-faint);
    margin-bottom: 0.35rem;
}

.result-score-value {
    font-size: clamp(2.75rem, 5vw, 3.85rem);
    font-weight: 300;
    letter-spacing: -0.04em;
    line-height: 1;
    color: var(--text-ink);
}

.result-status-block {
    text-align: right;
}

.status-pill {
    display: inline-block;
    padding: 0.4rem 1rem;
    border-radius: 9999px;
    font-size: 0.82rem;
    font-weight: 500;
    letter-spacing: 0.01em;
}

.status-pill-phishing {
    background-color: var(--danger-bg);
    color: var(--danger-ink);
    border: 1px solid var(--danger-border);
}

.status-pill-safe {
    background-color: var(--safe-bg);
    color: var(--safe-ink);
    border: 1px solid var(--safe-border);
}

.result-model-meta {
    font-size: 0.78rem;
    color: var(--text-faint);
    margin-top: 0.5rem;
}

/* Progress Bar */
[data-testid="stProgress"] > div > div > div {
    background-color: var(--bg-subtle) !important;
    border-radius: 9999px !important;
    height: 5px !important;
}

[data-testid="stProgress"] > div > div > div > div {
    background-color: var(--text-ink) !important;
    border-radius: 9999px !important;
}

/* Expander */
[data-testid="stExpander"] {
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: 16px !important;
    margin-top: 1.25rem;
}

[data-testid="stExpander"] summary {
    color: var(--text-ink) !important;
    font-weight: 500 !important;
    font-size: 0.9rem !important;
}

/* Editorial AI Explanation Section */
.explanation-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-top: 2.25rem;
    padding-top: 1.75rem;
    border-top: 1px solid var(--border-hairline);
    margin-bottom: 0.85rem;
}

.explanation-title {
    font-size: 1.35rem;
    font-weight: 400;
    letter-spacing: -0.025em;
    color: var(--text-ink);
}

.explanation-tag {
    font-size: 0.72rem;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--text-faint);
    border: 1px solid var(--border-hairline);
    border-radius: 9999px;
    padding: 0.25rem 0.75rem;
    background-color: var(--bg-surface);
}

[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: 20px !important;
    box-shadow: var(--shadow-soft) !important;
}

/* History Minimal Table */
.st-key-history_table_card {
    background-color: var(--bg-surface) !important;
    border: 1px solid var(--border-hairline) !important;
    border-radius: 18px !important;
    box-shadow: var(--shadow-soft) !important;
    padding: 0 !important;
    overflow-x: auto !important;
    overflow-y: hidden !important;
}

.st-key-history_table_card > [data-testid="stVerticalBlock"] {
    gap: 0 !important;
    min-width: 860px !important;
}

.st-key-history_table_card [data-testid="stHorizontalBlock"] {
    display: grid !important;
    grid-template-columns: 56px minmax(250px, 1fr) 128px 96px 168px 104px !important;
    align-items: center !important;
    gap: 0.75rem !important;
    padding: 0.85rem 1.25rem !important;
    margin: 0 !important;
    width: 100% !important;
    box-sizing: border-box !important;
    flex-wrap: nowrap !important;
    border-bottom: 1px solid var(--border-hairline) !important;
    transition: background-color 0.15s ease;
}

.st-key-history_table_card > [data-testid="stVerticalBlock"] > div:first-child [data-testid="stHorizontalBlock"] {
    background-color: rgba(41, 40, 36, 0.03);
    padding-top: 0.8rem !important;
    padding-bottom: 0.8rem !important;
}

.st-key-history_table_card > [data-testid="stVerticalBlock"] > div:not(:first-child) [data-testid="stHorizontalBlock"]:hover {
    background-color: rgba(41, 40, 36, 0.02);
}

.st-key-history_table_card > [data-testid="stVerticalBlock"] > div:last-child [data-testid="stHorizontalBlock"] {
    border-bottom: none !important;
}

.st-key-history_table_card [data-testid="stColumn"] {
    width: auto !important;
    min-width: 0 !important;
    flex: none !important;
}

.st-key-history_table_card [data-testid="stMarkdownContainer"] p {
    margin: 0 !important;
}

.history-th {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--text-faint);
    white-space: nowrap;
    line-height: 1.2;
}

.history-th-center {
    text-align: center;
}

.history-url {
    font-size: 0.88rem;
    font-weight: 400;
    color: var(--text-ink);
    line-height: 1.45;
    overflow-wrap: anywhere;
    word-break: break-word;
}

.history-mono {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.81rem;
    color: var(--text-muted);
    white-space: nowrap;
}

.history-pill {
    display: inline-block;
    padding: 0.28rem 0.78rem;
    border-radius: 9999px;
    font-size: 0.78rem;
    font-weight: 500;
    letter-spacing: 0.01em;
    white-space: nowrap;
    line-height: 1.25;
}

.st-key-history_table_card div[class*="st-key-delete_"] {
    display: flex;
    justify-content: center;
}

/* About Editorial Metrics & Stack */
.editorial-metric {
    border-top: 1px solid var(--border-hairline);
    padding: 1.15rem 0 1.4rem 0;
}

.editorial-metric-label {
    font-size: 0.72rem;
    font-weight: 500;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text-faint);
    margin-bottom: 0.4rem;
}

.editorial-metric-value {
    font-size: 2.15rem;
    font-weight: 300;
    letter-spacing: -0.03em;
    color: var(--text-ink);
    line-height: 1.1;
}

.editorial-stack-item {
    border-top: 1px solid var(--border-hairline);
    padding: 1.15rem 0;
}

.editorial-stack-role {
    font-size: 0.7rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--text-faint);
    margin-bottom: 0.3rem;
}

.editorial-stack-name {
    font-size: 1.1rem;
    font-weight: 500;
    color: var(--text-ink);
    letter-spacing: -0.015em;
}

.editorial-lead {
    font-size: 1.12rem;
    font-weight: 300;
    color: var(--text-ink);
    line-height: 1.7;
    max-width: 760px;
    margin-bottom: 0.85rem;
}

.editorial-body {
    font-size: 0.96rem;
    color: var(--text-muted);
    line-height: 1.65;
    max-width: 760px;
    margin-bottom: 2rem;
}

/* Native Metrics & Alerts */
[data-testid="stMetric"] {
    background-color: transparent !important;
    border: none !important;
    padding: 0 !important;
}

[data-testid="stMetricLabel"] p {
    color: var(--text-faint) !important;
    font-size: 0.72rem !important;
    text-transform: uppercase;
    letter-spacing: 0.1em;
}

[data-testid="stMetricValue"] {
    color: var(--text-ink) !important;
    font-weight: 300 !important;
    font-size: 2.2rem !important;
    letter-spacing: -0.03em;
}

[data-testid="stAlert"] {
    border-radius: 14px !important;
    border: 1px solid var(--border-hairline) !important;
}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("""
    <div class="nav-brand">
        <div class="nav-brand-title">SmartPhish</div>
        <div class="nav-brand-sub">URL Intelligence</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="nav-section-label">Menu</div>', unsafe_allow_html=True)

    page = st.radio(
        "Navigation",
        ["URL Scanner", "History", "About"],
        label_visibility="collapsed"
    )

    st.markdown("""
    <div class="sidebar-note">
        <div class="sidebar-note-title">Machine Learning + Generative AI</div>
        <div class="sidebar-note-text">An ML-based phishing URL detection prototype.</div>
    </div>
    """, unsafe_allow_html=True)

if page == "URL Scanner":

    st.markdown("""
    <div class="editorial-hero">
        <div class="editorial-eyebrow">Phishing Detection · XGBoost & Gemini</div>
        <h1 class="editorial-title">SmartPhish</h1>
        <p class="editorial-subtitle">
            Analyze URLs and identify structural patterns associated with phishing websites.
        </p>
    </div>
    """, unsafe_allow_html=True)
    _, center_col, _ = st.columns([0.6, 4.8, 0.6])
    with center_col:
        input_col, btn_col = st.columns([3.7, 1.3], vertical_alignment="bottom")
        with input_col:
            url = st.text_input(
                "Enter a URL",
                placeholder="https://example.com"
            )
        with btn_col:
            scan = st.button(
                "Analyze URL",
                type="primary",
                use_container_width=True
            )
    if scan:
        if not url.strip():
            st.warning("Please enter a URL.")
        else:
            try:
                features = extract_url_features(url.strip())
                missing_features = [
                    column for column in FEATURE_COLUMNS
                    if column not in features
                ]
                if missing_features:
                    raise ValueError(
                        f"Missing features: {missing_features}"
                    )
                input_data = pd.DataFrame([
                    {
                        column: features[column]
                        for column in FEATURE_COLUMNS
                    }
                ])

                model = load_model()
                prediction = int(model.predict(input_data)[0])
                probabilities = model.predict_proba(input_data)[0]
                phishing_index = list(model.classes_).index(0)
                phishing_probability = float(probabilities[phishing_index])
                risk_score = round(phishing_probability * 100,2)
                status_class = "status-pill-phishing" if prediction == 0 else "status-pill-safe"
                status_text = "Potential Phishing URL" if prediction == 0 else "Likely Legitimate URL"
                st.markdown(f"""
                <div class="result-surface">
                    <div class="result-top-row">
                        <div>
                            <div class="result-score-label">Phishing Risk Score</div>
                            <div class="result-score-value">{risk_score}%</div>
                        </div>
                        <div class="result-status-block">
                            <span class="status-pill {status_class}">{status_text}</span>
                            <div class="result-model-meta">Model · XGBoost - URL Only</div>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                st.write("")
                st.progress(
                    min(max(phishing_probability, 0.0), 1.0)
                )
                st.caption("This score is the model's estimated phishing probability. ""It is not a guarantee of website safety.")
                with st.expander("View Extracted URL Features"):
                    st.dataframe(pd.DataFrame([features]).T.rename(columns={0: "Value"}),use_container_width=True)
                st.markdown("""
                <div class="explanation-header">
                    <div class="explanation-title">AI Explanation</div>
                    <span class="explanation-tag">Gemini</span>
                </div>
                """, unsafe_allow_html=True)
                with st.spinner("Generating AI explanation..."):
                    explanation = explain_prediction(url.strip(), prediction, risk_score, features)
                with st.container(border=True):
                    st.write(explanation)
                save_prediction(url.strip(),prediction,risk_score,explanation)
            except Exception as error:
                st.error(f"Could not analyze this URL: {error}")
                st.info("Check the model file, URL feature extractor, ""and installed package versions.")

#-----History Page---
elif page == "History":
    st.markdown("""
    <div class="editorial-page-header">
        <h1>Scan History</h1>
        <p>View, download and manage your previous URL scans.</p>
    </div>
    """, unsafe_allow_html=True)
    history = get_history()
    if history.empty:
        st.info("No URL scans have been saved yet.")
    else:
        top_left, top_right = st.columns([2, 1.5], vertical_alignment="center")
        with top_left:
            st.metric("Total Scans", len(history))
        export_data = history.drop(columns=["id"],errors="ignore")
        with top_right:
            st.download_button(
                "Download History as CSV",
                export_data.to_csv(index=False),
                "scan_history.csv",
                "text/csv",
                use_container_width=True
            )
        st.write("")
        st.subheader("Scan Records")
        with st.container(border=True, key="history_table_card"):
            header = st.columns([0.55, 3.1, 1.4, 1.05, 1.55, 1.1])
            headers = [("ID", False),("URL", False),("Prediction", False),("Risk Score", False),("Scanned At", False),("Action", True),]
            
            for column, (heading, centered) in zip(header, headers):
                align_cls = " history-th-center" if centered else ""
                column.markdown(f'<div class="history-th{align_cls}">{heading}</div>',unsafe_allow_html=True,)
            
            for _, record in history.iterrows():
                scan_id = int(record["id"])
                row = st.columns([0.55, 3.1, 1.4, 1.05, 1.55, 1.1], vertical_alignment="center")
                row[0].markdown(f'<span class="history-mono">{scan_id}</span>', unsafe_allow_html=True)
                row[1].markdown(f'<div class="history-url">{html.escape(str(record["url"]))}</div>',unsafe_allow_html=True,)

                if record["prediction"] == "Phishing":
                    row[2].markdown('<span class="history-pill status-pill-phishing">Phishing</span>',unsafe_allow_html=True,)
                else:
                    row[2].markdown('<span class="history-pill status-pill-safe">Legitimate</span>',unsafe_allow_html=True,)
                    row[3].markdown(f'<span class="history-mono">{record["risk_score"]}%</span>',unsafe_allow_html=True,)
                    row[4].markdown(f'<span class="history-mono">{html.escape(str(record["scanned_at"]))}</span>',unsafe_allow_html=True,)
                if row[5].button("Delete",key=f"delete_{scan_id}",help="Delete this scan",type="secondary",):
                    delete_scan(scan_id)
                    st.toast("Scan deleted successfully.")
                    st.rerun()
        st.write("")
        st.subheader("Delete All History")
        if "confirm_delete_all" not in st.session_state:
            st.session_state.confirm_delete_all = False
        if not st.session_state.confirm_delete_all:
            if st.button("Clear All History",type="primary"):
                st.session_state.confirm_delete_all = True
                st.rerun()
        else:
            st.warning("Are you sure you want to permanently delete ""all scan records?")
            col1, col2 = st.columns(2)
            with col1:
                if st.button("Yes, Delete All",type="primary",use_container_width=True):
                    delete_all_history()
                    st.session_state.confirm_delete_all = False
                    st.toast("All history deleted successfully.")
                    st.rerun()
            with col2:
                if st.button("Cancel",use_container_width=True):
                    st.session_state.confirm_delete_all = False
                    st.rerun()
#-----About Page---
elif page == "About":
    st.markdown("""
    <div class="editorial-page-header">
        <h1>About SmartPhish</h1>
        <p>Architecture, evaluation metrics, and underlying technology.</p>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("""
    <p class="editorial-lead">
        SmartPhish is a machine learning-based phishing URL detection application. It extracts URL-based features and uses an XGBoost classifier to estimate whether a URL resembles phishing URLs.
    </p>
    <p class="editorial-body">
        Gemini is used only to explain the machine learning prediction. It does not independently classify URLs.
    </p>
    """, unsafe_allow_html=True)
    st.subheader("Model Performance")
    st.write("")
    m_col1, m_col2, m_col3 = st.columns(3)
    with m_col1:
        st.markdown("""
        <div class="editorial-metric">
            <div class="editorial-metric-label">Model</div>
            <div class="editorial-metric-value">XGBoost</div>
        </div>
        """, unsafe_allow_html=True)
    with m_col2:
        st.markdown("""
        <div class="editorial-metric">
            <div class="editorial-metric-label">Test Accuracy</div>
            <div class="editorial-metric-value">99.65%</div>
        </div>
        """, unsafe_allow_html=True)
    with m_col3:
        st.markdown("""
        <div class="editorial-metric">
            <div class="editorial-metric-label">ROC-AUC</div>
            <div class="editorial-metric-value">99.89%</div>
        </div>
        """, unsafe_allow_html=True)
    m_col4, m_col5, m_col6 = st.columns(3)
    with m_col4:
        st.markdown("""
        <div class="editorial-metric">
            <div class="editorial-metric-label">Phishing Precision</div>
            <div class="editorial-metric-value">99.81%</div>
        </div>
        """, unsafe_allow_html=True)
    with m_col5:
        st.markdown("""
        <div class="editorial-metric">
            <div class="editorial-metric-label">Phishing Recall</div>
            <div class="editorial-metric-value">99.39%</div>
        </div>
        """, unsafe_allow_html=True)
    with m_col6:
        st.markdown("""
        <div class="editorial-metric">
            <div class="editorial-metric-label">Phishing F1-score</div>
            <div class="editorial-metric-value">99.60%</div>
        </div>
        """, unsafe_allow_html=True)
    st.caption(
        "These metrics were obtained on the prepared dataset's "
        "hostname-separated test split and are not a guarantee "
        "of real-world performance."
    )
    st.write("")
    st.subheader("Technology Stack")
    st.write("")
    s_col1, s_col2 = st.columns(2)
    with s_col1:
        st.markdown("""
        <div class="editorial-stack-item">
            <div class="editorial-stack-role">Interface & Runtime</div>
            <div class="editorial-stack-name">Python and Streamlit</div>
        </div>
        """, unsafe_allow_html=True)
    with s_col2:
        st.markdown("""
        <div class="editorial-stack-item">
            <div class="editorial-stack-role">Classification</div>
            <div class="editorial-stack-name">XGBoost and scikit-learn</div>
        </div>
        """, unsafe_allow_html=True)
    s_col3, s_col4 = st.columns(2)
    with s_col3:
        st.markdown("""
        <div class="editorial-stack-item">
            <div class="editorial-stack-role">Explanations</div>
            <div class="editorial-stack-name">Gemini API for AI explanations</div>
        </div>
        """, unsafe_allow_html=True)
    with s_col4:
        st.markdown("""
        <div class="editorial-stack-item">
            <div class="editorial-stack-role">Persistence</div>
            <div class="editorial-stack-name">SQLite for scan history</div>
        </div>
        """, unsafe_allow_html=True)