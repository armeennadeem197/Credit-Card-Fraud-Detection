import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path

# =========================================================
# FIN GUARD | PREMIUM FRAUD INTELLIGENCE DASHBOARD
# =========================================================

st.set_page_config(
    page_title="FinGuard | Fraud Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "creditcard.csv"
MODEL_PATH = BASE_DIR / "random_forest_model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"

# ---------- Premium dark fintech styling ----------
st.markdown("""



<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500;700&family=DM+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&display=swap');
:root{--bg:#080711;--panel:#141222;--panel2:#1a1730;--ink:#f7f4ff;--muted:#aaa4bd;--line:#302a47;--violet:#9b6cff;--violet2:#6e4bff;--orange:#ff7048;--lime:#d9f36a}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;font-size:15px}
.stApp{background:radial-gradient(ellipse at 78% 0%,#21143d 0%,#0c0a18 36%,#080711 74%);color:var(--ink)}
[data-testid="stHeader"]{background:rgba(8,7,17,.95)}
.block-container{max-width:100%!important;width:100%!important;padding:1.8rem clamp(1.2rem,3vw,3.2rem) 3rem!important}
h1,h2,h3,h4{font-family:'Space Grotesk',sans-serif!important;color:var(--ink)!important;letter-spacing:-.7px}
p,label,.stMarkdown{color:var(--muted)}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0d0b19,#090812);border-right:1px solid #29223d;min-width:270px!important}
[data-testid="stSidebar"]>div{padding:1.45rem 1.1rem}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p{color:#bcb5d1}
.brand-wrap{padding:10px 8px 24px;border-bottom:1px solid #302943;margin-bottom:22px}
.brand{font:700 30px 'Space Grotesk';color:#fff;letter-spacing:-1.3px}
.brand span{color:#b99aff}
.brand-sub{font:500 10px 'DM Mono';color:#9389ad;letter-spacing:1.7px;margin-top:8px}
.sidebar-label{font:700 10px 'DM Mono';color:#9186ac;letter-spacing:2px;margin:23px 0 12px}
div[role="radiogroup"]{gap:8px}
[data-testid="stSidebar"] div[role="radiogroup"] label{background:transparent;border:1px solid transparent;border-radius:10px;padding:12px 13px;transition:all .18s}
[data-testid="stSidebar"] div[role="radiogroup"] label:hover{background:#211a36;border-color:#483768}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked){background:linear-gradient(100deg,#9b6cff,#704bdb);border-color:#b99aff;box-shadow:4px 0 0 #ff7048 inset}
[data-testid="stSidebar"] div[role="radiogroup"] label p{color:#e8e1f5!important;font-weight:700;font-size:14px}
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p{color:#fff!important}
hr{border-color:var(--line)!important}
.command-header{display:flex;justify-content:space-between;align-items:center;gap:24px;flex-wrap:wrap;background:linear-gradient(112deg,#1b1530 0%,#21183b 53%,#151126 100%);color:#fff;border:1px solid #453366;border-radius:20px;padding:29px 32px;margin:2px 0 27px;box-shadow:0 18px 42px rgba(0,0,0,.32);position:relative;overflow:hidden}
.command-header:before{content:"";position:absolute;width:300px;height:300px;border-radius:50%;right:13%;top:-220px;border:1px solid rgba(185,154,255,.42);box-shadow:0 0 0 28px rgba(155,108,255,.08),0 0 0 62px rgba(155,108,255,.05),0 0 0 100px rgba(255,112,72,.035);pointer-events:none}
.command-kicker{font:700 10px 'DM Mono';letter-spacing:2px;color:#c4a9ff}
.command-heading{font:700 clamp(30px,3.2vw,43px) 'Space Grotesk';color:#fff;letter-spacing:-1.6px;margin-top:9px}
.command-heading span{color:#ff805c}
.command-desc{font-size:13px;color:#c1b8d6;margin-top:7px}
.command-status{position:relative;z-index:1;display:flex;align-items:center;gap:9px;border:1px solid #584775;background:#2b2141;color:#d8c7ff;padding:11px 14px;border-radius:8px;font:700 9px 'DM Mono';letter-spacing:1px}
.live-dot{width:8px;height:8px;border-radius:50%;background:#d9f36a;box-shadow:0 0 0 5px rgba(217,243,106,.12)}
.page-title{font:700 clamp(31px,2.8vw,40px) 'Space Grotesk';color:var(--ink);letter-spacing:-1.4px;margin:4px 0 5px}
.page-subtitle{font-size:13px;color:#aaa4bd;margin-bottom:25px}
.section-title{font:700 21px 'Space Grotesk';color:var(--ink);margin:32px 0 17px;letter-spacing:-.5px}
.panel-title{font:700 18px 'Space Grotesk';color:#f7f4ff;margin-bottom:5px}
.panel-caption{font-size:13px;color:#b7aecb;margin-bottom:15px;line-height:1.5}
.metric-card{background:linear-gradient(145deg,#1a1730,#11101f);border:1px solid #39304f;border-radius:17px;padding:21px 22px;min-height:177px;position:relative;overflow:hidden;box-shadow:0 9px 25px rgba(0,0,0,.24);transition:transform .2s,box-shadow .2s}
.metric-card:before{content:"";position:absolute;left:0;top:0;width:4px;height:100%;background:linear-gradient(180deg,#b99aff,#ff7048)}
.metric-card:after{content:"";position:absolute;width:105px;height:105px;border-radius:50%;right:-55px;bottom:-63px;border:1px solid rgba(185,154,255,.25);box-shadow:0 0 0 14px rgba(155,108,255,.035)}
.metric-card:hover{transform:translateY(-5px);box-shadow:0 16px 35px rgba(0,0,0,.36);border-color:#69518f}
.metric-top{display:flex;justify-content:space-between;align-items:center}
.metric-icon{width:43px;height:43px;border-radius:12px;display:grid;place-items:center;background:#2a2142;border:1px solid #43345f;font-size:20px}
.metric-tag{font:700 9px 'DM Mono';color:#a99dbf;letter-spacing:1.1px}
.metric-label{font-size:13px;color:#c0b8d0;font-weight:700;margin-top:17px}
.metric-value{font:700 clamp(29px,2.3vw,37px) 'Space Grotesk';color:#fff;margin-top:3px;letter-spacing:-1.4px}
.metric-note{font-size:11px;color:#9e95b3;margin-top:4px}
.info-tile{background:#151225;border:1px solid #38304e;border-radius:13px;padding:17px 18px;margin-bottom:12px}
.info-tile b{color:#f7f4ff;font-size:14px}
.info-tile p{color:#aaa1bd;font-size:12px;margin:6px 0 0}
.status-good{color:#d9f36a;font:700 10px 'DM Mono';letter-spacing:1px}
div[data-testid="stMetric"]{background:#171429;border:1px solid #39304f;border-radius:13px;padding:16px 18px;box-shadow:0 6px 18px rgba(0,0,0,.18)}
div[data-testid="stMetric"] label{color:#b9b0cb!important;font-size:12px!important}
div[data-testid="stMetric"] [data-testid="stMetricValue"]{color:#fff!important;font:700 27px 'Space Grotesk'!important}
.stButton button,.stDownloadButton button{background:linear-gradient(100deg,#9b6cff,#704bdb);color:#fff;border:1px solid #b99aff;border-radius:9px;padding:11px 18px;font-weight:800;transition:all .18s}
.stButton button:hover,.stDownloadButton button:hover{background:#ff7048;border-color:#ff987a;color:#fff;transform:translateY(-2px)}
.stTextInput input,.stNumberInput input,.stSelectbox div[data-baseweb="select"],.stTextArea textarea{background:#171429!important;color:#f7f4ff!important;border-color:#403657!important;min-height:44px}
[data-testid="stPlotlyChart"]{background:linear-gradient(145deg,#171429,#12101f);border:1px solid #39304f;border-radius:16px;padding:13px 15px 5px;box-shadow:0 8px 24px rgba(0,0,0,.2);overflow:hidden}
[data-testid="stDataFrame"],[data-testid="stTable"]{border:1px solid #39304f;border-radius:13px;overflow:hidden;background:#151225}
[data-testid="stDataFrame"] *{font-size:14px!important}
[data-testid="stDataFrame"] [role="columnheader"]{background:#211a36!important;color:#f4edff!important;font-weight:800!important}
[data-testid="stDataFrame"] [role="gridcell"]{color:#e8e0f4!important}
[data-testid="stDataFrame"] [role="row"]{min-height:38px!important}
[data-testid="stTable"] th{background:#211a36!important;color:#f4edff!important;font-size:13px!important}
[data-testid="stTable"] td{color:#e8e0f4!important;font-size:13px!important}
[data-testid="stDataFrame"]{box-shadow:0 8px 24px rgba(0,0,0,.20)}
[data-testid="stMarkdownContainer"] p{font-size:14px;line-height:1.6}
.stCaption,[data-testid="stCaptionContainer"]{font-size:12px!important;color:#a49bb9!important}
[data-testid="stAlert"]{border-radius:11px;background:#211a36;color:#f0eaff}
.exposure-panel{background:linear-gradient(145deg,#21183b,#151225);border:1px solid #493565;color:#fff;border-radius:15px;padding:21px;margin:4px 0 20px;box-shadow:0 10px 26px rgba(0,0,0,.24)}
.exposure-label{font:700 9px 'DM Mono';letter-spacing:1.2px;color:#b9a9d4}
.exposure-value{font:700 clamp(27px,2.5vw,36px) 'Space Grotesk';color:#fff;margin-top:8px;letter-spacing:-1px}
.exposure-foot{font-size:10px;color:#aaa0bf;margin-top:3px}
.exposure-divider{height:1px;background:#44345e;margin:17px 0 14px}
.exposure-row{display:flex;justify-content:space-between;color:#c5bad9;font-size:11px;margin:11px 0 7px}
.exposure-row b{color:#fff;font-family:'Space Grotesk'}
.exposure-track{height:7px;background:#403653;border-radius:20px;overflow:hidden}
.exposure-track span{display:block;height:100%;background:linear-gradient(90deg,#ff7048,#ff9a65);border-radius:20px}
.exposure-track.genuine span{background:linear-gradient(90deg,#9b6cff,#6e4bff)}
.note-card{background:#19152b;border:1px solid #403456;border-left:4px solid #ff7048;border-radius:11px;padding:15px;margin-top:15px}
.note-card b{font:700 13px 'Space Grotesk';color:#f7f4ff}
.note-card p{font-size:11px;color:#aaa1bd;margin:5px 0 0}
.footer{text-align:center;color:#827995;font:500 10px 'DM Mono';padding-top:34px;letter-spacing:1px}
.small-note{color:#a49bb9;font-size:11px}
@media(max-width:900px){.block-container{padding:1rem 1rem 2rem!important}.command-header{padding:22px}.command-heading{font-size:28px}.page-title{font-size:29px}}

/* FinGuard showcase refinements */
.project-hero{position:relative;overflow:hidden;padding:40px 42px;border:1px solid #59427e;border-radius:22px;background:radial-gradient(circle at 88% 18%,rgba(155,108,255,.28),transparent 27%),linear-gradient(120deg,#211638,#171326 62%,#26183b);box-shadow:0 18px 42px rgba(0,0,0,.3);margin:8px 0 26px}
.project-hero:after{content:"FG";position:absolute;right:34px;bottom:-52px;font:800 170px 'Space Grotesk';color:rgba(255,255,255,.035);letter-spacing:-15px}
.project-kicker{font:700 10px 'DM Mono';letter-spacing:2px;color:#d9f36a;text-transform:uppercase}
.project-title{font:700 clamp(29px,3vw,42px) 'Space Grotesk';color:#fff;margin:12px 0 8px;letter-spacing:-1.5px}
.project-copy{max-width:850px;color:#d2c9e1;font-size:15px;line-height:1.85}
.project-chips{display:flex;gap:9px;flex-wrap:wrap;margin-top:20px}
.project-chip{border:1px solid #665184;background:rgba(255,255,255,.055);border-radius:30px;padding:9px 14px;color:#eee6ff;font:600 11px 'DM Mono';letter-spacing:.5px}
.workflow-card{height:100%;min-height:154px;padding:24px 24px;margin:0 0 15px;border:1px solid #51416e;border-radius:17px;background:linear-gradient(145deg,#211a38,#141121);position:relative;overflow:hidden;transition:transform .22s,border-color .22s,box-shadow .22s}
.workflow-card:hover{transform:translateY(-3px);border-color:#8965c5;box-shadow:0 12px 24px rgba(0,0,0,.22)}
.workflow-num{font:700 12px 'DM Mono';color:#ff9a79;letter-spacing:1.3px}
.workflow-title{font:700 19px 'Space Grotesk';color:#fff;margin:12px 0 8px}
.workflow-copy{font-size:14px;color:#c0b8d0;line-height:1.75;max-width:560px}
.feature-rank{display:grid;grid-template-columns:38px minmax(70px,110px) 1fr 62px;gap:12px;align-items:center;padding:11px 14px;border-bottom:1px solid #302943;background:rgba(255,255,255,.012)}
.feature-rank:first-child{border-radius:12px 12px 0 0}.feature-rank:last-child{border-bottom:0;border-radius:0 0 12px 12px}
.rank-num{font:700 11px 'DM Mono';color:#a99dbf}.rank-name{font:700 13px 'Space Grotesk';color:#f4edff}.rank-track{height:8px;border-radius:20px;background:#342c49;overflow:hidden}.rank-fill{height:100%;border-radius:20px;background:linear-gradient(90deg,#7654ec,#b07aff,#ff7048)}
.rank-value{text-align:right;font:700 11px 'DM Mono';color:#f5edff}
.project-stat{padding:23px 22px;border:1px solid #51416e;border-radius:16px;background:linear-gradient(145deg,#211a38,#141121);height:100%;min-height:130px}
.project-stat-label{font:700 10px 'DM Mono';letter-spacing:1.35px;color:#bcaed7}
.project-stat-value{font:700 34px 'Space Grotesk';color:#fff;margin:10px 0 4px}
.project-stat-note{font-size:13px;color:#bcb3ce;line-height:1.5}
.comparison-wrap{border:1px solid #44375d;border-radius:15px;overflow:hidden;background:#141222}
.comparison-wrap table{width:100%;border-collapse:collapse;font-size:14px}
.comparison-wrap th{padding:17px 18px;text-align:left;background:#251d3b;color:#d8c8ff;font:700 11px 'DM Mono';letter-spacing:.8px}
.comparison-wrap td{padding:17px 18px;border-top:1px solid #302943;color:#e6def2;font-size:14px}
.comparison-wrap tr.best td{background:rgba(155,108,255,.10);color:#fff;font-weight:700}
.comparison-wrap tr.best td:first-child{box-shadow:inset 3px 0 #ff7048}
.about-note{padding:21px 23px;border:1px solid #584477;border-left:4px solid #d9f36a;border-radius:14px;background:#1b1730;color:#d2c9e1;font-size:14px;line-height:1.85}
@media(max-width:700px){.project-hero{padding:25px 22px}.workflow-card{min-height:0;padding:20px;margin-bottom:12px}.workflow-title{font-size:17px}.workflow-copy{font-size:13px}.feature-rank{grid-template-columns:28px 55px 1fr 48px;gap:7px}.comparison-wrap{overflow-x:auto}.comparison-wrap table{min-width:650px}}

</style>



""", unsafe_allow_html=True)

# ---------- Data and model ----------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH), joblib.load(SCALER_PATH)

@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)

FEATURE_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

TEST_METRICS = {
    "Accuracy": 99.9489,
    "Precision": 91.25,
    "Recall": 76.8421,
    "F1 Score": 83.4286
}
TEST_CONFUSION_MATRIX = np.array([[56644, 7], [22, 73]])
FEATURE_IMPORTANCE = {
    "V14": 0.191439, "V10": 0.118815, "V12": 0.101301,
    "V17": 0.093116, "V4": 0.088793, "V11": 0.056583,
    "V3": 0.056124, "V16": 0.053552, "V2": 0.037997,
    "V9": 0.025695
}

@st.cache_data(show_spinner="Running fraud detection model...")
def predict_transactions(data, _model, _scaler):
    X = data[FEATURE_COLUMNS].copy()
    if X.isnull().any().any():
        raise ValueError("Dataset contains missing values in model features.")
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError("Dataset contains invalid numeric values.")
    X_scaled = _scaler.transform(X)
    predictions = _model.predict(X_scaled)
    probabilities = _model.predict_proba(X_scaled)[:, 1]
    output = data.copy()
    output["Prediction"] = predictions
    output["Fraud_Probability"] = probabilities
    output["Status"] = np.where(predictions == 1, "Fraud", "Genuine")
    return output

try:
    for path, label in [
        (DATA_PATH, "creditcard.csv"),
        (MODEL_PATH, "random_forest_model.pkl"),
        (SCALER_PATH, "scaler.pkl")
    ]:
        if not path.exists():
            st.error(f"Required file not found: {label}. Place it in the same folder as app.py.")
            st.stop()

    model, scaler = load_model()
    df = load_dataset()
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        st.error(f"Missing model columns in CSV: {missing}")
        st.stop()
    results = predict_transactions(df, model, scaler)

except Exception as error:
    st.error("Dashboard initialization failed.")
    st.exception(error)
    st.stop()

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("""
    <div class="brand-wrap">
      <div class="brand">🛡️ Fin<span>Guard</span></div>
      <div class="brand-sub">SIGNAL ATLAS  /  FINANCIAL RISK LAB</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown('<div class="sidebar-label">WORKSPACE</div>', unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        ["Overview", "Fraud Analytics", "Transactions", "Model Performance", "Feature Importance", "About Project"],
        label_visibility="collapsed",
        format_func=lambda x: {
            "Overview": "◈  Overview",
            "Fraud Analytics": "⌁  Fraud Analytics",
            "Transactions": "▤  Transactions",
            "Model Performance": "◎  Model Performance",
            "Feature Importance": "✳  Feature Importance",
            "About Project": "ⓘ  About Project"
        }[x]
    )
    st.markdown("---", unsafe_allow_html=True)
    st.markdown('<div class="sidebar-label">MODEL STATUS</div>', unsafe_allow_html=True)
    st.markdown('<div class="info-tile"><span class="status-good">● MODEL ONLINE</span><p>Random Forest Classifier<br>Prediction engine active</p></div>', unsafe_allow_html=True)
    st.caption("Signal Atlas · Edition 03")
    st.caption("Educational portfolio project")

# ---------- Shared calculations ----------
total_transactions = len(results)
predicted_fraud = int((results["Prediction"] == 1).sum())
predicted_genuine = int((results["Prediction"] == 0).sum())
fraud_percentage = predicted_fraud / total_transactions * 100 if total_transactions else 0
average_amount = float(results["Amount"].mean())
fraud_amount = float(results.loc[results["Prediction"] == 1, "Amount"].sum())

# ---------- Header ----------
st.markdown("""
<div class="command-header">
  <div>
    <div class="command-kicker">FINGUARD  /  FRAUD INTELLIGENCE SYSTEM</div>
    <div class="command-heading">Risk Command Center<span>.</span></div>
    <div class="command-desc">Transaction signals, suspicious patterns and model intelligence in one workspace.</div>
  </div>
  <div class="command-status"><span class="live-dot"></span> RANDOM FOREST · ONLINE</div>
</div>
""", unsafe_allow_html=True)

def page_heading(title, subtitle):
    st.markdown(f'<div class="page-title">{title}</div><div class="page-subtitle">{subtitle}</div>', unsafe_allow_html=True)

def metric_card(label, value, note, icon, tag="LIVE DATA"):
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-top"><div class="metric-icon">{icon}</div><div class="metric-tag">{tag}</div></div>
      <div class="metric-label">{label}</div>
      <div class="metric-value">{value}</div>
      <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)

def panel_title(title, caption=""):
    st.markdown(f'<div class="panel-title">{title}</div><div class="panel-caption">{caption}</div>', unsafe_allow_html=True)

def chart_layout(fig, height=340):
    fig.update_layout(
        height=height,
        paper_bgcolor="#171429",
        plot_bgcolor="#171429",
        font=dict(family="DM Sans", color="#eee8fb", size=16),
        margin=dict(t=30, b=48, l=58, r=28),
        legend=dict(font=dict(color="#eee8fb", size=14), bgcolor="rgba(23,20,41,0)"),
        xaxis=dict(
            gridcolor="#39304f", zerolinecolor="#594a73", linecolor="#594a73",
            tickfont=dict(color="#d5cce6", size=13),
            title_font=dict(color="#f0eaff", size=14), automargin=True
        ),
        yaxis=dict(
            gridcolor="#39304f", zerolinecolor="#594a73", linecolor="#594a73",
            tickfont=dict(color="#d5cce6", size=13),
            title_font=dict(color="#f0eaff", size=14), automargin=True
        )
    )
    return fig

# =========================================================
# OVERVIEW
# =========================================================
if page == "Overview":
    page_heading("Overview", "A live-style view of the predictions generated from your loaded transaction dataset.")

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1: metric_card("Transactions scanned", f"{total_transactions:,}", "Full dataset processed", "↗", "SCAN VOLUME")
    with k2: metric_card("Fraud signals", f"{predicted_fraud:,}", f"{fraud_percentage:.3f}% flagged by model", "⚑", "FLAGGED")
    with k3: metric_card("Genuine cleared", f"{predicted_genuine:,}", "Classified as legitimate", "✓", "CLEARED")
    with k4: metric_card("Mean transaction", f"${average_amount:,.2f}", "Average transaction amount", "$", "AMOUNT")

    st.markdown('<div class="section-title">Signal intelligence</div>', unsafe_allow_html=True)
    left, right = st.columns([1.55, .85], gap="large")

    with left:
        panel_title("Risk signal map", "Transaction time against predicted fraud probability · genuine sample plus all flagged records")
        genuine_sample = results[results["Prediction"] == 0].sample(
            n=min(2200, predicted_genuine), random_state=42
        ) if predicted_genuine else results.iloc[0:0]
        fraud_points = results[results["Prediction"] == 1]
        signal_points = pd.concat([genuine_sample, fraud_points]).copy()
        signal_points["Signal"] = np.where(signal_points["Prediction"] == 1, "Flagged fraud", "Genuine sample")
        fig = px.scatter(
            signal_points, x="Time", y="Fraud_Probability", color="Signal",
            color_discrete_map={"Genuine sample": "#9b6cff", "Flagged fraud": "#ff6238"},
            opacity=.78, hover_data={"Amount": ":.2f", "Fraud_Probability": ":.3f", "Time": True},
            labels={"Time": "Dataset time (seconds)", "Fraud_Probability": "Fraud probability"}
        )
        fig.update_traces(marker=dict(size=7, line=dict(width=0.5, color="#0b0915")))
        fig.update_layout(legend=dict(orientation="h", y=-.18, x=0), xaxis_title="Transaction timeline",
                          yaxis_title="Model risk probability", yaxis_range=[-0.04, 1.04])
        st.plotly_chart(chart_layout(fig, 440), use_container_width=True)

        panel_title("Activity timeline", "Transaction counts grouped by hour in the source dataset")
        hourly_data = results.copy()
        hourly_data["Time Group"] = (hourly_data["Time"] // 3600).astype(int)
        hourly = hourly_data.groupby(["Time Group", "Status"]).size().reset_index(name="Transactions")
        line = px.area(hourly, x="Time Group", y="Transactions", color="Status",
                       color_discrete_map={"Genuine": "#9b6cff", "Fraud": "#ff7048"},
                       labels={"Time Group": "Hours from dataset start", "Transactions": "Transactions"})
        line.update_layout(hovermode="x unified")
        st.plotly_chart(chart_layout(line, 350), use_container_width=True)

    with right:
        panel_title("Exposure monitor", "Summary of model-flagged activity")
        st.markdown(f"""
        <div class="exposure-panel">
          <div class="exposure-label">TOTAL AMOUNT IN FLAGGED TRANSACTIONS</div>
          <div class="exposure-value">${fraud_amount:,.2f}</div>
          <div class="exposure-foot">Sum of transaction amounts predicted as fraud</div>
          <div class="exposure-divider"></div>
          <div class="exposure-row"><span>Flagged share</span><b>{fraud_percentage:.3f}%</b></div>
          <div class="exposure-track"><span style="width:{min(fraud_percentage,100):.3f}%"></span></div>
          <div class="exposure-row"><span>Genuine share</span><b>{100-fraud_percentage:.3f}%</b></div>
          <div class="exposure-track genuine"><span style="width:{100-fraud_percentage:.3f}%"></span></div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="section-title compact-title">Highest risk signals</div>', unsafe_allow_html=True)
        flagged = results[results["Prediction"] == 1].sort_values("Fraud_Probability", ascending=False).head(6).copy()
        if not flagged.empty:
            flagged.insert(0, "Transaction ID", flagged.index)
            flagged["Risk"] = (flagged["Fraud_Probability"] * 100).map(lambda x: f"{x:.1f}%")
            flagged["Amount"] = flagged["Amount"].map(lambda x: f"${x:,.2f}")
            st.dataframe(flagged[["Transaction ID", "Amount", "Risk"]], use_container_width=True, hide_index=True, height=270)
        else:
            st.info("No transactions were flagged by the model.")

        st.markdown('<div class="note-card"><b>How to read this view</b><p>Orange marks transactions classified as fraud. Blue points show a sample of genuine transactions. The probability score is the model output, not a confirmed fraud verdict.</p></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-title">Latest records</div>', unsafe_allow_html=True)
    recent = results[["Time", "Amount", "Status", "Fraud_Probability"]].tail(8).copy()
    recent["Fraud Probability (%)"] = (recent.pop("Fraud_Probability") * 100).round(2)
    st.dataframe(
        recent,
        use_container_width=True,
        hide_index=True,
        height=310,
        column_config={
            "Time": st.column_config.NumberColumn("Time (sec)", format="%d"),
            "Amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
            "Status": st.column_config.TextColumn("Prediction"),
            "Fraud Probability (%)": st.column_config.ProgressColumn(
                "Fraud Probability", min_value=0, max_value=100, format="%.2f%%"
            )
        }
    )

# =========================================================
# FRAUD ANALYTICS
# =========================================================
elif page == "Fraud Analytics":
    page_heading("Fraud Analytics", "Explore transaction amounts, risk scores and activity patterns.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        panel_title("Transaction Amount Distribution", "Compare the amount distribution by predicted status")
        fig = px.histogram(results, x="Amount", color="Status", nbins=55, opacity=.82,
                           color_discrete_map={"Genuine": "#9b6cff", "Fraud": "#ff7048"})
        fig.update_layout(barmode="overlay", xaxis_title="Transaction Amount", yaxis_title="Transactions")
        st.plotly_chart(chart_layout(fig, 350), use_container_width=True)
    with c2:
        panel_title("Fraud Probability Distribution", "How the model scores transaction risk")
        fig = px.histogram(results, x="Fraud_Probability", nbins=45,
                           color_discrete_sequence=["#ff7048"])
        fig.update_layout(xaxis_title="Fraud Probability", yaxis_title="Transactions")
        st.plotly_chart(chart_layout(fig, 350), use_container_width=True)

    st.markdown('<div class="section-title">Status Breakdown</div>', unsafe_allow_html=True)
    summary = results.groupby("Status")["Amount"].agg(["count", "mean", "sum"]).reset_index()
    summary.columns = ["Status", "Transaction Count", "Average Amount", "Total Amount"]
    st.dataframe(summary.round(2), use_container_width=True, hide_index=True)

    st.markdown('<div class="section-title">Activity Across Dataset Time</div>', unsafe_allow_html=True)
    hourly_data = results.copy()
    hourly_data["Time Group"] = (hourly_data["Time"] // 3600).astype(int)
    hourly = hourly_data.groupby(["Time Group", "Status"]).size().reset_index(name="Transactions")
    fig = px.line(hourly, x="Time Group", y="Transactions", color="Status", markers=True,
                  color_discrete_map={"Genuine": "#9b6cff", "Fraud": "#ff7048"})
    fig.update_layout(xaxis_title="Time Group (hours from dataset start)", yaxis_title="Transaction Count")
    st.plotly_chart(chart_layout(fig, 380), use_container_width=True)

# =========================================================
# TRANSACTIONS
# =========================================================
elif page == "Transactions":
    page_heading("Transaction Explorer", "Filter, search and inspect individual model predictions.")
    panel_title("Filter Transactions", "Narrow down the dataset using status, amount and risk probability")
    f1, f2, f3 = st.columns(3)
    with f1:
        status_filter = st.selectbox("Prediction Status", ["All", "Fraud", "Genuine"])
    with f2:
        min_amount = float(results["Amount"].min())
        max_amount = float(results["Amount"].max())
        amount_range = st.slider("Transaction Amount Range", min_amount, max_amount, (min_amount, max_amount))
    with f3:
        probability_filter = st.slider("Minimum Fraud Probability (%)", 0, 100, 0)
    search = st.text_input("Transaction ID", placeholder="Enter a row number / transaction ID")

    filtered = results.copy()
    if status_filter != "All":
        filtered = filtered[filtered["Status"] == status_filter]
    filtered = filtered[
        (filtered["Amount"] >= amount_range[0]) &
        (filtered["Amount"] <= amount_range[1]) &
        (filtered["Fraud_Probability"] * 100 >= probability_filter)
    ]
    if search.strip():
        try:
            row_id = int(search)
            filtered = filtered.loc[[row_id]] if row_id in filtered.index else filtered.iloc[0:0]
        except ValueError:
            st.warning("Please enter a numeric transaction ID.")

    st.markdown(f'<div class="section-title">Results <span style="color:#ff6b35">· {len(filtered):,} records</span></div>', unsafe_allow_html=True)
    display = filtered.copy()
    display.insert(0, "Transaction ID", display.index)
    display["Fraud Probability (%)"] = (display["Fraud_Probability"] * 100).round(2)
    display = display[["Transaction ID", "Time", "Amount", "Status", "Fraud Probability (%)"]]
    st.dataframe(display, use_container_width=True, hide_index=True, height=430)
    st.download_button("⬇  Download Filtered Transactions", display.to_csv(index=False).encode("utf-8"),
                       "finguard_filtered_transactions.csv", "text/csv")

    st.markdown('<div class="section-title">Transaction Details</div>', unsafe_allow_html=True)
    if not filtered.empty:
        selected_id = st.number_input("Inspect Transaction ID", min_value=int(filtered.index.min()),
                                      max_value=int(filtered.index.max()), value=int(filtered.index[0]), step=1)
        if selected_id in filtered.index:
            selected = results.loc[selected_id]
            d1, d2, d3 = st.columns(3)
            d1.metric("Model Prediction", selected["Status"])
            d2.metric("Transaction Amount", f"${selected['Amount']:,.2f}")
            d3.metric("Fraud Probability", f"{selected['Fraud_Probability'] * 100:.2f}%")
            st.caption("Transaction ID is the row index in the source dataset.")
    else:
        st.info("No transactions match the selected filters.")

# =========================================================
# MODEL PERFORMANCE
# =========================================================
elif page == "Model Performance":
    page_heading("Model Performance", "Evaluation results from the held-out test dataset.")
    st.info("These metrics and the confusion matrix are from the original held-out test set. They are separate from predictions across the full CSV.")
    m1, m2, m3, m4 = st.columns(4)
    with m1: metric_card("Accuracy", f"{TEST_METRICS['Accuracy']:.2f}%", "Overall correct predictions", "🎯", "TEST SET")
    with m2: metric_card("Precision", f"{TEST_METRICS['Precision']:.2f}%", "Fraud alerts that were correct", "⌕", "TEST SET")
    with m3: metric_card("Recall", f"{TEST_METRICS['Recall']:.2f}%", "Actual fraud detected", "↗", "TEST SET")
    with m4: metric_card("F1 Score", f"{TEST_METRICS['F1 Score']:.2f}%", "Balance of precision and recall", "⚖", "TEST SET")

    st.markdown('<div class="section-title">Confusion Matrix</div>', unsafe_allow_html=True)
    cm = TEST_CONFUSION_MATRIX
    fig = go.Figure(data=go.Heatmap(
        z=cm, x=["Predicted Genuine", "Predicted Fraud"],
        y=["Actual Genuine", "Actual Fraud"], text=cm, texttemplate="%{text}",
        textfont={"size": 22, "color": "#ffffff"},
        colorscale=[[0, "#30264a"], [.5, "#8157d9"], [1, "#ff7048"]], showscale=False
    ))
    fig.update_layout(xaxis_title="Predicted Label", yaxis_title="Actual Label")
    st.plotly_chart(chart_layout(fig, 390), use_container_width=True)

    st.markdown('<div class="section-title">Prediction Outcomes</div>', unsafe_allow_html=True)
    a, b, c, d = st.columns(4)
    a.metric("True Negatives", f"{cm[0][0]:,}")
    b.metric("False Positives", f"{cm[0][1]:,}")
    c.metric("False Negatives", f"{cm[1][0]:,}")
    d.metric("True Positives", f"{cm[1][1]:,}")

    st.markdown("""
    <div class="panel">
      <div class="panel-title">How to read these metrics</div>
      <div class="info-tile"><b>Accuracy</b><p>Percentage of all test transactions classified correctly.</p></div>
      <div class="info-tile"><b>Precision</b><p>Of the transactions flagged as fraud, how many were actually fraud.</p></div>
      <div class="info-tile"><b>Recall</b><p>Of all actual fraud transactions, how many the model detected.</p></div>
      <div class="info-tile"><b>F1 Score</b><p>A combined measure balancing precision and recall.</p></div>
    </div>
    """, unsafe_allow_html=True)

# =========================================================
# FEATURE IMPORTANCE
# =========================================================
elif page == "Feature Importance":
    page_heading("Feature Importance", "See which model inputs contributed most to the Random Forest.")
    importance = pd.DataFrame({
        "Feature": list(FEATURE_IMPORTANCE.keys()),
        "Importance": list(FEATURE_IMPORTANCE.values())
    }).sort_values("Importance", ascending=True)
    panel_title("Top 10 Influential Features", "Higher scores indicate greater relative importance in the trained model")
    fig = px.bar(importance, x="Importance", y="Feature", orientation="h",
                 text=importance["Importance"].map(lambda v: f"{v:.3f}"),
                 color="Importance", color_continuous_scale=["#6e4bff", "#ff7048"])
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(coloraxis_showscale=False, xaxis_title="Importance Score", yaxis_title="")
    st.plotly_chart(chart_layout(fig, 480), use_container_width=True)
    st.markdown('<div class="section-title">Feature Ranking</div>', unsafe_allow_html=True)
    ranking = importance.sort_values("Importance", ascending=False).reset_index(drop=True)
    max_importance = float(ranking["Importance"].max())
    rank_html = '<div style="border:1px solid #403456;border-radius:13px;overflow:hidden;background:#141222">'
    for idx, row in ranking.iterrows():
        pct = float(row["Importance"]) / max_importance * 100
        rank_html += f'<div class="feature-rank"><div class="rank-num">#{idx+1:02d}</div><div class="rank-name">{row["Feature"]}</div><div class="rank-track"><div class="rank-fill" style="width:{pct:.2f}%"></div></div><div class="rank-value">{row["Importance"]*100:.2f}%</div></div>'
    rank_html += '</div>'
    st.markdown(rank_html, unsafe_allow_html=True)
    st.markdown('<div class="about-note" style="margin-top:15px"><b>How to interpret:</b> Higher relative importance means the feature contributed more to the Random Forest model&#39;s split decisions. V1–V28 are PCA-transformed variables; their original real-world meanings are not directly available.</div>', unsafe_allow_html=True)

# =========================================================
# ABOUT PROJECT
# =========================================================
elif page == "About Project":
    page_heading("About FinGuard", "A closer look at the fraud detection system, its workflow and the technology behind it.")
    st.markdown("""
    <div class="project-hero">
      <div class="project-kicker">FINANCIAL SECURITY · MACHINE LEARNING · INTERACTIVE INTELLIGENCE</div>
      <div class="project-title">FinGuard <span style="color:#ff805c">/</span> Credit Card Fraud Detection</div>
      <div class="project-copy">An end-to-end machine learning project that analyses credit card transaction patterns and flags potentially fraudulent activity. The dashboard brings model predictions, risk exploration and evaluation results together in one command centre.</div>
      <div class="project-chips"><span class="project-chip">RANDOM FOREST</span><span class="project-chip">SMOTE</span><span class="project-chip">SCIKIT-LEARN</span><span class="project-chip">STREAMLIT + PLOTLY</span></div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Project at a glance</div>', unsafe_allow_html=True)
    a,b,c,d = st.columns(4, gap="medium")
    for col, label, value, note in [
        (a,"SOURCE RECORDS","284,807","Original ULB dataset"),
        (b,"CLEAN RECORDS","283,726","After duplicate removal"),
        (c,"MODEL INPUTS","30","Time, V1–V28 and Amount"),
        (d,"SELECTED MODEL","RF","Random Forest Classifier")]:
        with col:
            st.markdown(f'<div class="project-stat"><div class="project-stat-label">{label}</div><div class="project-stat-value">{value}</div><div class="project-stat-note">{note}</div></div>',unsafe_allow_html=True)

    st.markdown('<div class="section-title">From raw data to risk signals</div>', unsafe_allow_html=True)
    workflow = [
        ("01", "Data collection", "Loaded the public credit card transaction dataset provided by the ULB Machine Learning Group."),
        ("02", "Data validation", "Checked records and removed 1,081 duplicate rows before modelling."),
        ("03", "Exploratory analysis", "Reviewed class imbalance, transaction amounts and behavioural patterns."),
        ("04", "Preprocessing", "Used a stratified train-test split and fitted feature scaling on training data."),
        ("05", "Imbalance handling", "Applied SMOTE to the training data only to address the rare fraud class."),
        ("06", "Model experiments", "Trained and compared Logistic Regression, KNN, Decision Tree and Random Forest."),
        ("07", "Model evaluation", "Compared precision, recall, F1 score and the confusion matrix on held-out data."),
        ("08", "Risk dashboard", "Built an interactive Streamlit application with Plotly charts and transaction filters.")]
    cols = st.columns(2, gap="medium")
    for i,(num,title,desc) in enumerate(workflow):
        with cols[i%2]:
            st.markdown(f'<div class="workflow-card"><div class="workflow-num">STAGE {num}</div><div class="workflow-title">{title}</div><div class="workflow-copy">{desc}</div></div>',unsafe_allow_html=True)

    st.markdown('<div class="section-title">Algorithm comparison</div>', unsafe_allow_html=True)
    models = [
        ("Logistic Regression",97.3672,5.3035,87.3684,10.0000),
        ("K-Nearest Neighbors",99.7973,44.2529,81.0526,57.2491),
        ("Decision Tree Classifier",99.7410,35.0575,64.2105,45.3532),
        ("Random Forest Classifier",99.9489,91.2500,76.8421,83.4286)]
    table = '<div class="comparison-wrap"><table><thead><tr><th>ALGORITHM</th><th>ACCURACY</th><th>PRECISION</th><th>RECALL</th><th>F1 SCORE</th></tr></thead><tbody>'
    for name,acc,prec,rec,f1 in models:
        cls = ' class="best"' if name.startswith('Random Forest') else ''
        table += f'<tr{cls}><td>{name}{"  ★ SELECTED" if cls else ""}</td><td>{acc:.2f}%</td><td>{prec:.2f}%</td><td>{rec:.2f}%</td><td>{f1:.2f}%</td></tr>'
    table += '</tbody></table></div>'
    st.markdown(table, unsafe_allow_html=True)

    st.markdown('<div class="section-title">Technology ecosystem</div>', unsafe_allow_html=True)
    tech = st.columns(4, gap="medium")
    stack = [("PYTHON","Core programming language","⌘"),("PANDAS + NUMPY","Data cleaning and numerical processing","▦"),("SCIKIT-LEARN","Preprocessing and machine learning","◈"),("STREAMLIT + PLOTLY","Interactive dashboard and visual analytics","▤")]
    for col,(name,desc,ico) in zip(tech,stack):
        with col:
            st.markdown(f'<div class="info-tile" style="min-height:125px"><div style="font-size:23px;color:#b99aff">{ico}</div><b>{name}</b><p>{desc}</p></div>',unsafe_allow_html=True)

    st.markdown('<div class="section-title">Important project notes</div>', unsafe_allow_html=True)
    st.markdown('<div class="about-note"><b>Dataset:</b> Public credit card fraud dataset from the Machine Learning Group at ULB. The target column is <code>Class</code>, where 0 represents genuine transactions and 1 represents fraud.<br><br><b>Evaluation:</b> The performance metrics shown in the Model Performance section come from the held-out test set. The Overview and Transactions sections show predictions across the loaded CSV; these are different views and should not be confused.<br><br><b>Interpretability:</b> V1–V28 are PCA-transformed features, so their original feature meanings are not directly available.<br><br><b>Use:</b> This is an educational portfolio project, not a production banking security system. Predictions should not be used as the sole basis for real financial decisions.</div>', unsafe_allow_html=True)

st.markdown('<div class="footer">FINGUARD  •  CREDIT CARD FRAUD DETECTION  •  POWERED BY PYTHON, MACHINE LEARNING & STREAMLIT</div>', unsafe_allow_html=True)
