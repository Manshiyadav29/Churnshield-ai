import streamlit as st
import numpy as np
import pandas as pd
import joblib
import warnings
import plotly.graph_objects as go
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="ChurnShield AI",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=Inter:wght@300;400;500;600&display=swap');

* { box-sizing: border-box; }
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp {
    background: linear-gradient(160deg, #060d1f 0%, #0a1628 50%, #060d1f 100%);
}

/* ── SIDEBAR ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #08112a 0%, #060e20 100%) !important;
    border-right: 1px solid rgba(99,179,237,0.12) !important;
}
[data-testid="stSidebar"] label {
    color: rgba(180,210,240,0.8) !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    letter-spacing: 0.01em !important;
}
[data-testid="stSidebar"] .stSelectbox > div > div {
    background: rgba(8,17,42,0.9) !important;
    border: 1px solid rgba(99,179,237,0.2) !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
    font-size: 0.85rem !important;
}
[data-testid="stSidebar"] .stSlider > div { padding: 0 !important; }

/* ── HERO ── */
.hero {
    background: linear-gradient(135deg, rgba(10,22,55,0.98) 0%, rgba(12,28,65,0.98) 100%);
    border: 1px solid rgba(99,179,237,0.15);
    border-radius: 24px;
    padding: 2.2rem 2.8rem;
    margin-bottom: 1.5rem;
    position: relative;
    overflow: hidden;
    box-shadow: 0 4px 40px rgba(0,0,0,0.5), inset 0 1px 0 rgba(255,255,255,0.04);
}
.hero::before {
    content: '';
    position: absolute;
    top: -60%; right: -10%;
    width: 450px; height: 450px;
    background: radial-gradient(circle, rgba(99,179,237,0.06) 0%, transparent 65%);
    border-radius: 50%;
    pointer-events: none;
}
.hero::after {
    content: '';
    position: absolute;
    bottom: -50%; left: 5%;
    width: 300px; height: 300px;
    background: radial-gradient(circle, rgba(167,139,250,0.04) 0%, transparent 65%);
    border-radius: 50%;
    pointer-events: none;
}
.hero-title {
    font-family: 'Syne', sans-serif;
    font-size: 2.6rem;
    font-weight: 800;
    background: linear-gradient(120deg, #60a5fa 0%, #a78bfa 50%, #f472b6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1.15;
    margin-bottom: 0.4rem;
}
.hero-sub {
    color: rgba(148,180,220,0.65);
    font-size: 0.95rem;
    font-weight: 400;
    letter-spacing: 0.02em;
}
.hero-tags {
    display: flex;
    gap: 0.5rem;
    margin-top: 1rem;
    flex-wrap: wrap;
}
.hero-tag {
    background: rgba(99,179,237,0.08);
    border: 1px solid rgba(99,179,237,0.2);
    border-radius: 20px;
    padding: 0.25rem 0.9rem;
    font-size: 0.7rem;
    color: #63b3ed;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
}

/* ── KPI CARDS ── */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1rem;
    margin-bottom: 1.5rem;
}
.kpi {
    background: rgba(10,22,50,0.85);
    border: 1px solid rgba(99,179,237,0.15);
    border-radius: 18px;
    padding: 1.2rem 1rem;
    text-align: center;
    box-shadow: 0 2px 20px rgba(0,0,0,0.3);
    transition: border-color 0.25s;
}
.kpi:hover { border-color: rgba(99,179,237,0.35); }
.kpi-icon { font-size: 1.4rem; margin-bottom: 0.4rem; }
.kpi-num {
    font-family: 'Syne', sans-serif;
    font-size: 1.7rem;
    font-weight: 800;
    color: #60a5fa;
    line-height: 1;
}
.kpi-lbl {
    font-size: 0.68rem;
    color: rgba(148,180,220,0.5);
    text-transform: uppercase;
    letter-spacing: 0.1em;
    margin-top: 0.35rem;
}

/* ── RESULT BOX ── */
.result-churn {
    background: linear-gradient(135deg, rgba(239,68,68,0.12) 0%, rgba(185,28,28,0.06) 100%);
    border: 2px solid rgba(248,113,113,0.4);
    border-radius: 22px;
    padding: 2rem 1.5rem;
    text-align: center;
    box-shadow: 0 0 50px rgba(248,113,113,0.15), inset 0 1px 0 rgba(248,113,113,0.1);
}
.result-safe {
    background: linear-gradient(135deg, rgba(34,197,94,0.12) 0%, rgba(21,128,61,0.06) 100%);
    border: 2px solid rgba(74,222,128,0.4);
    border-radius: 22px;
    padding: 2rem 1.5rem;
    text-align: center;
    box-shadow: 0 0 50px rgba(74,222,128,0.15), inset 0 1px 0 rgba(74,222,128,0.1);
}
.r-emoji { font-size: 2.8rem; line-height: 1; margin-bottom: 0.6rem; }
.r-verdict {
    font-family: 'Syne', sans-serif;
    font-size: 1.4rem;
    font-weight: 800;
    letter-spacing: 0.04em;
    margin-bottom: 0.5rem;
}
.r-pct {
    font-family: 'Syne', sans-serif;
    font-size: 3.8rem;
    font-weight: 800;
    line-height: 1;
}
.r-lbl {
    color: rgba(180,200,230,0.5);
    font-size: 0.78rem;
    margin-top: 0.4rem;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

/* ── SECTION HEADER ── */
.sec-hdr {
    font-family: 'Syne', sans-serif;
    font-size: 0.68rem;
    font-weight: 700;
    color: #60a5fa;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    padding-bottom: 0.55rem;
    border-bottom: 1px solid rgba(99,179,237,0.15);
    margin-bottom: 1rem;
}

/* ── SIDEBAR SECTION LABEL ── */
.sb-sec {
    font-family: 'Syne', sans-serif;
    font-size: 0.62rem;
    font-weight: 700;
    color: rgba(99,179,237,0.55);
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin: 1.3rem 0 0.5rem;
    display: flex;
    align-items: center;
    gap: 0.4rem;
}

/* ── PREDICT BUTTON ── */
.stButton > button {
    background: linear-gradient(135deg, #2563eb 0%, #7c3aed 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 14px !important;
    padding: 0.8rem 1.5rem !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    letter-spacing: 0.06em !important;
    box-shadow: 0 4px 25px rgba(99,102,241,0.35) !important;
    width: 100% !important;
    transition: all 0.2s ease !important;
}
.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 35px rgba(99,102,241,0.55) !important;
}

/* ── TABLE ── */
.summary-table {
    width: 100%;
    border-collapse: collapse;
    background: rgba(10,22,50,0.8);
    border: 1px solid rgba(99,179,237,0.14);
    border-radius: 18px;
    overflow: hidden;
}
.summary-table th {
    padding: 0.8rem 1.2rem;
    text-align: left;
    font-family: 'Syne', sans-serif;
    font-size: 0.65rem;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #60a5fa;
    background: rgba(99,179,237,0.06);
    border-bottom: 1px solid rgba(99,179,237,0.12);
}
.summary-table td {
    padding: 0.7rem 1.2rem;
    font-size: 0.87rem;
    border-bottom: 1px solid rgba(99,179,237,0.06);
}
.summary-table tr:last-child td { border-bottom: none; }
.td-factor { color: rgba(148,180,220,0.6); font-size: 0.8rem; }
.td-value  { color: #e2e8f0; font-weight: 500; }
.td-note   { color: rgba(148,180,220,0.5); font-size: 0.78rem; }

/* scrollbar */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: rgba(10,20,45,0.5); }
::-webkit-scrollbar-thumb { background: rgba(99,179,237,0.25); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ── MODEL ─────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("logistic.pkl")

model     = load_model()
FEATURES  = list(model.feature_names_in_)
COEFS     = model.coef_[0]
INTERCEPT = float(model.intercept_[0])

def build_input(d):
    row = {f: 0 for f in FEATURES}
    row["SeniorCitizen"]  = d["senior"]
    row["tenure"]         = d["tenure"]
    row["MonthlyCharges"] = d["monthly"]
    row["TotalCharges"]   = d["total"]
    def oh(p, v):
        k = f"{p}_{v}"
        if k in row: row[k] = 1
    oh("gender",          d["gender"])
    oh("Partner",         d["partner"])
    oh("Dependents",      d["deps"])
    oh("PhoneService",    d["phone"])
    oh("MultipleLines",   d["multiline"])
    oh("InternetService", d["internet"])
    oh("OnlineSecurity",  d["onlinesec"])
    oh("OnlineBackup",    d["onlinebak"])
    oh("DeviceProtection",d["devprot"])
    oh("TechSupport",     d["techsup"])
    oh("StreamingTV",     d["streamtv"])
    oh("StreamingMovies", d["streammv"])
    oh("Contract",        d["contract"])
    oh("PaperlessBilling",d["paperless"])
    oh("PaymentMethod",   d["payment"])
    return pd.DataFrame([row])[FEATURES]

# ── PLOTLY THEME ──────────────────────────────────────────────────────────────
PAPER = "rgba(0,0,0,0)"
PLOT  = "rgba(8,17,42,0.4)"
GRID  = "rgba(99,179,237,0.07)"
TICK  = dict(color="rgba(148,180,220,0.45)", size=9)

# ── HERO ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <div class="hero-title">🛡️ ChurnShield AI</div>
  <div class="hero-sub">Customer Churn Prediction · Logistic Regression · Telecom Analytics</div>
  <div class="hero-tags">
    <span class="hero-tag">Logistic Regression</span>
    <span class="hero-tag">45 Features</span>
    <span class="hero-tag">Binary Classification</span>
    <span class="hero-tag">Real-time</span>
    <span class="hero-tag">Telecom Domain</span>
  </div>
</div>
""", unsafe_allow_html=True)

# ── KPI ROW ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="kpi-grid">
  <div class="kpi"><div class="kpi-icon">🧠</div><div class="kpi-num">45</div><div class="kpi-lbl">Input Features</div></div>
  <div class="kpi"><div class="kpi-icon">🎯</div><div class="kpi-num">2</div><div class="kpi-lbl">Output Classes</div></div>
  <div class="kpi"><div class="kpi-icon">⚡</div><div class="kpi-num">Live</div><div class="kpi-lbl">Inference</div></div>
  <div class="kpi"><div class="kpi-icon">📡</div><div class="kpi-num">L2</div><div class="kpi-lbl">Regularization</div></div>
</div>
""", unsafe_allow_html=True)

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding:0.5rem 0 1rem">
      <div style="font-family:'Syne',sans-serif;font-size:1.25rem;font-weight:800;
        background:linear-gradient(135deg,#60a5fa,#a78bfa);
        -webkit-background-clip:text;-webkit-text-fill-color:transparent;background-clip:text;">
        🔍 Customer Profile
      </div>
      <div style="color:rgba(148,180,220,0.5);font-size:0.78rem;margin-top:0.3rem;">
        Fill details to predict churn risk
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="sb-sec">📋 Demographics</div>', unsafe_allow_html=True)
    gender  = st.selectbox("Gender",         ["Male","Female"], key="g")
    senior  = st.selectbox("Senior Citizen", ["No","Yes"],      key="s")
    partner = st.selectbox("Partner",        ["Yes","No"],      key="p")
    deps    = st.selectbox("Dependents",     ["Yes","No"],      key="d")

    st.markdown('<div class="sb-sec">📞 Services</div>', unsafe_allow_html=True)
    phone     = st.selectbox("Phone Service",    ["Yes","No"],                         key="ph")
    multiline = st.selectbox("Multiple Lines",   ["No","Yes","No phone service"],      key="ml")
    internet  = st.selectbox("Internet Service", ["DSL","Fiber optic","No"],           key="in")

    st.markdown('<div class="sb-sec">🔒 Add-ons</div>', unsafe_allow_html=True)
    onlinesec = st.selectbox("Online Security",   ["No","Yes","No internet service"], key="os")
    onlinebak = st.selectbox("Online Backup",     ["No","Yes","No internet service"], key="ob")
    devprot   = st.selectbox("Device Protection", ["No","Yes","No internet service"], key="dp")
    techsup   = st.selectbox("Tech Support",      ["No","Yes","No internet service"], key="ts")
    streamtv  = st.selectbox("Streaming TV",      ["No","Yes","No internet service"], key="stv")
    streammv  = st.selectbox("Streaming Movies",  ["No","Yes","No internet service"], key="smv")

    st.markdown('<div class="sb-sec">💳 Billing</div>', unsafe_allow_html=True)
    contract  = st.selectbox("Contract",          ["Month-to-month","One year","Two year"],                                   key="c")
    paperless = st.selectbox("Paperless Billing", ["Yes","No"],                                                               key="pb")
    payment   = st.selectbox("Payment Method",    ["Electronic check","Mailed check","Bank transfer","Credit card"],          key="pm")

    st.markdown('<div class="sb-sec">💰 Financials</div>', unsafe_allow_html=True)
    tenure  = st.slider("Tenure (months)",      0,    72,   12,   1)
    monthly = st.slider("Monthly Charges ($)",  10.0, 120.0, 50.0, 0.5)
    total   = st.slider("Total Charges ($)",    0.0,  9000.0, float(monthly*tenure), 10.0)

    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("⚡  Predict Churn Risk")

# ── PREDICTION ────────────────────────────────────────────────────────────────
inp = dict(
    senior=1 if senior=="Yes" else 0,
    tenure=tenure, monthly=monthly, total=total,
    gender=gender, partner=partner, deps=deps,
    phone=phone, multiline=multiline, internet=internet,
    onlinesec=onlinesec, onlinebak=onlinebak,
    devprot=devprot, techsup=techsup,
    streamtv=streamtv, streammv=streammv,
    contract=contract, paperless=paperless, payment=payment,
)
X          = build_input(inp)
prob       = model.predict_proba(X)[0]
churn_prob = float(prob[1])
stay_prob  = float(prob[0])
pred       = int(model.predict(X)[0])

color  = "#f87171" if pred==1 else "#4ade80"
box_cl = "result-churn" if pred==1 else "result-safe"
emoji  = "🚨" if pred==1 else "✅"
verd   = "HIGH CHURN RISK" if pred==1 else "LIKELY TO STAY"

# ── MAIN COLUMNS ──────────────────────────────────────────────────────────────
L, R = st.columns([1, 1.55], gap="large")

# ════════════════════════════ LEFT ════════════════════════════════════════════
with L:
    # Result
    st.markdown(f"""
    <div class="{box_cl}">
      <div class="r-emoji">{emoji}</div>
      <div class="r-verdict" style="color:{color}">{verd}</div>
      <div class="r-pct"    style="color:{color}">{churn_prob*100:.1f}%</div>
      <div class="r-lbl">Churn Probability</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div style='height:1.2rem'></div>", unsafe_allow_html=True)

    # ── Gauge ──────────────────────────────────────────────────────────────────
    st.markdown('<div class="sec-hdr">Risk Score Gauge</div>', unsafe_allow_html=True)
    gauge_color = "#f87171" if churn_prob>0.65 else ("#fbbf24" if churn_prob>0.35 else "#4ade80")
    fig_g = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=round(churn_prob*100, 1),
        delta={"reference":50,"increasing":{"color":"#f87171"},"decreasing":{"color":"#4ade80"},
               "font":{"size":13}},
        number={"suffix":"%","font":{"size":34,"color":gauge_color,"family":"Syne,sans-serif"}},
        title={"text":"<b>Churn Risk Score</b>","font":{"size":12,"color":"rgba(148,180,220,0.6)","family":"Inter,sans-serif"}},
        gauge={
            "axis":{"range":[0,100],"tickwidth":1,"tickcolor":"rgba(148,180,220,0.3)",
                    "tickfont":{"color":"rgba(148,180,220,0.4)","size":9},
                    "nticks":6},
            "bar":{"color":gauge_color,"thickness":0.28},
            "bgcolor":"rgba(8,17,42,0.5)","borderwidth":0,
            "steps":[
                {"range":[0,33], "color":"rgba(74,222,128,0.08)"},
                {"range":[33,66],"color":"rgba(251,191,36,0.08)"},
                {"range":[66,100],"color":"rgba(248,113,113,0.08)"},
            ],
            "threshold":{"line":{"color":gauge_color,"width":3},"thickness":0.8,"value":churn_prob*100},
        }
    ))
    fig_g.update_layout(
        paper_bgcolor=PAPER, plot_bgcolor=PAPER,
        height=230, margin=dict(t=50,b=0,l=15,r=15),
        font={"color":"#e2e8f0"},
    )
    st.plotly_chart(fig_g, use_container_width=True, config={"displayModeBar":False})

    # ── Probability Bars ───────────────────────────────────────────────────────
    st.markdown('<div class="sec-hdr">Class Probabilities</div>', unsafe_allow_html=True)
    fig_b = go.Figure()
    fig_b.add_trace(go.Bar(
        x=["Will Stay","Will Churn"],
        y=[stay_prob*100, churn_prob*100],
        marker=dict(
            color=["rgba(74,222,128,0.75)","rgba(248,113,113,0.75)"],
            line=dict(color=["#4ade80","#f87171"], width=1.5),
            cornerradius=8,
        ),
        text=[f"<b>{stay_prob*100:.1f}%</b>",f"<b>{churn_prob*100:.1f}%</b>"],
        textposition="outside",
        textfont=dict(color=["#4ade80","#f87171"], size=15, family="Syne,sans-serif"),
        width=0.45,
    ))
    fig_b.update_layout(
        paper_bgcolor=PAPER, plot_bgcolor=PLOT,
        height=200, margin=dict(t=15,b=10,l=10,r=10),
        yaxis=dict(range=[0,118], showgrid=True, gridcolor=GRID,
                   ticksuffix="%", tickfont=TICK, zeroline=False),
        xaxis=dict(tickfont=dict(color="#94b4dc",size=12,family="Syne,sans-serif"),
                   showline=False),
        showlegend=False,
        bargap=0.35,
    )
    st.plotly_chart(fig_b, use_container_width=True, config={"displayModeBar":False})

    # ── Risk Speedometer (donut) ────────────────────────────────────────────────
    st.markdown('<div class="sec-hdr">Risk Breakdown</div>', unsafe_allow_html=True)
    fig_d = go.Figure(go.Pie(
        values=[churn_prob*100, stay_prob*100],
        labels=["Churn Risk","Safe Zone"],
        hole=0.65,
        marker=dict(
            colors=["rgba(248,113,113,0.85)","rgba(74,222,128,0.85)"],
            line=dict(color=["#f87171","#4ade80"], width=2),
        ),
        textinfo="none",
        hovertemplate="%{label}: %{value:.1f}%<extra></extra>",
        rotation=90,
        direction="clockwise",
    ))
    fig_d.add_annotation(
        text=f"<b>{churn_prob*100:.0f}%</b><br><span style='font-size:10px'>Risk</span>",
        x=0.5, y=0.5, showarrow=False,
        font=dict(size=20, color=gauge_color, family="Syne,sans-serif"),
    )
    fig_d.update_layout(
        paper_bgcolor=PAPER, plot_bgcolor=PAPER,
        height=210, margin=dict(t=10,b=10,l=10,r=10),
        showlegend=True,
        legend=dict(
            orientation="h", yanchor="bottom", y=-0.15,
            xanchor="center", x=0.5,
            font=dict(color="rgba(148,180,220,0.7)",size=10),
        ),
    )
    st.plotly_chart(fig_d, use_container_width=True, config={"displayModeBar":False})

# ════════════════════════════ RIGHT ═══════════════════════════════════════════
with R:
    # ── Feature Importance ─────────────────────────────────────────────────────
    st.markdown('<div class="sec-hdr">Top Feature Impacts (Model Coefficients)</div>', unsafe_allow_html=True)

    abs_imp  = np.abs(COEFS)
    top_idx  = np.argsort(abs_imp)[-14:][::-1]
    t_names  = [FEATURES[i].replace("_"," ") for i in top_idx]
    t_vals   = COEFS[top_idx]
    t_colors = ["rgba(248,113,113,0.82)" if v>0 else "rgba(74,222,128,0.82)" for v in t_vals]

    fig_f = go.Figure(go.Bar(
        x=t_vals[::-1], y=t_names[::-1],
        orientation="h",
        marker=dict(color=t_colors[::-1], line=dict(width=0),
                    cornerradius=5),
        hovertemplate="<b>%{y}</b><br>Coefficient: %{x:.4f}<extra></extra>",
    ))
    fig_f.add_vline(x=0, line_color="rgba(99,179,237,0.3)", line_width=1.5, line_dash="dot")
    fig_f.add_annotation(x=max(t_vals)*0.5, y=13.4, xref="x", yref="y",
        text="  ● Increases Churn Risk", showarrow=False,
        font=dict(color="rgba(248,113,113,0.75)",size=10, family="Inter,sans-serif"))
    fig_f.add_annotation(x=min(t_vals)*0.5, y=13.4, xref="x", yref="y",
        text="● Decreases Churn Risk  ", showarrow=False,
        font=dict(color="rgba(74,222,128,0.75)",size=10, family="Inter,sans-serif"))
    fig_f.update_layout(
        paper_bgcolor=PAPER, plot_bgcolor=PLOT,
        height=420, margin=dict(t=30,b=10,l=5,r=20),
        xaxis=dict(showgrid=True, gridcolor=GRID, zeroline=False,
                   tickfont=TICK, title=""),
        yaxis=dict(tickfont=dict(color="#94b4dc",size=10,family="Inter,sans-serif")),
    )
    st.plotly_chart(fig_f, use_container_width=True, config={"displayModeBar":False})

    # ── Radar + Risk Heatmap side by side ──────────────────────────────────────
    r1, r2 = st.columns(2)

    with r1:
        st.markdown('<div class="sec-hdr">Customer Profile Radar</div>', unsafe_allow_html=True)
        svc = sum([phone=="Yes", multiline=="Yes", internet!="No",
                   onlinesec=="Yes", onlinebak=="Yes", devprot=="Yes",
                   techsup=="Yes", streamtv=="Yes", streammv=="Yes"])
        cmap = {"Month-to-month":0.1,"One year":0.55,"Two year":1.0}
        rvals = [tenure/72, monthly/120, svc/9, total/9000, cmap.get(contract,0.1)]
        rvals_pct = [round(v*100,1) for v in rvals]
        rlbls = ["Tenure","Monthly","Services","Total<br>Charges","Contract"]

        fig_r = go.Figure()
        fig_r.add_trace(go.Scatterpolar(
            r=rvals_pct+[rvals_pct[0]], theta=rlbls+[rlbls[0]],
            fill="toself",
            fillcolor="rgba(96,165,250,0.1)",
            line=dict(color="#60a5fa", width=2),
            marker=dict(size=5, color="#60a5fa", symbol="circle"),
        ))
        fig_r.update_layout(
            polar=dict(
                bgcolor="rgba(8,17,42,0.4)",
                radialaxis=dict(visible=True, range=[0,100],
                    tickfont=dict(color="rgba(148,180,220,0.35)",size=7),
                    gridcolor="rgba(99,179,237,0.09)",
                    linecolor="rgba(99,179,237,0.09)"),
                angularaxis=dict(
                    tickfont=dict(color="#94b4dc",size=9,family="Inter,sans-serif"),
                    gridcolor="rgba(99,179,237,0.09)",
                    linecolor="rgba(99,179,237,0.12)"),
            ),
            paper_bgcolor=PAPER, showlegend=False,
            height=260, margin=dict(t=15,b=15,l=35,r=35),
        )
        st.plotly_chart(fig_r, use_container_width=True, config={"displayModeBar":False})

    with r2:
        st.markdown('<div class="sec-hdr">Risk Factor Heatmap</div>', unsafe_allow_html=True)
        risk_factors = {
            "No Tech Support": 1 if techsup=="No" else 0,
            "Month-to-Month":  1 if contract=="Month-to-month" else 0,
            "No Online Sec":   1 if onlinesec=="No" else 0,
            "Short Tenure":    1 if tenure<12 else 0,
            "E-check Payment": 1 if payment=="Electronic check" else 0,
            "High Monthly":    1 if monthly>75 else 0,
            "No Partner":      1 if partner=="No" else 0,
            "Senior Citizen":  1 if senior=="Yes" else 0,
        }
        rf_names = list(risk_factors.keys())
        rf_vals  = [[v] for v in risk_factors.values()]
        cell_colors = [["rgba(248,113,113,0.75)" if v[0] else "rgba(74,222,128,0.3)"] for v in rf_vals]
        cell_text   = [["⚠ YES" if v[0] else "✓ NO"] for v in rf_vals]

        fig_h = go.Figure(go.Table(
            columnwidth=[160, 80],
            header=dict(
                values=["<b>Risk Factor</b>","<b>Active</b>"],
                fill_color="rgba(99,179,237,0.08)",
                font=dict(color="#60a5fa", size=10, family="Syne,sans-serif"),
                line_color="rgba(99,179,237,0.15)",
                align="left", height=30,
            ),
            cells=dict(
                values=[rf_names, [t[0] for t in cell_text]],
                fill_color=["rgba(8,17,42,0.6)", [c[0] for c in cell_colors]],
                font=dict(
                    color=[["rgba(148,180,220,0.8)"]*len(rf_names),
                           ["#f87171" if v[0] else "#4ade80" for v in rf_vals]],
                    size=10, family="Inter,sans-serif"
                ),
                line_color="rgba(99,179,237,0.08)",
                align=["left","center"], height=26,
            )
        ))
        fig_h.update_layout(
            paper_bgcolor=PAPER,
            height=260, margin=dict(t=0,b=0,l=0,r=0),
        )
        st.plotly_chart(fig_h, use_container_width=True, config={"displayModeBar":False})

# ── SUMMARY TABLE ─────────────────────────────────────────────────────────────
st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
st.markdown('<div class="sec-hdr">📊 Churn Intelligence Summary</div>', unsafe_allow_html=True)

risk_lvl = "🔴 HIGH" if churn_prob>.65 else ("🟡 MEDIUM" if churn_prob>.35 else "🟢 LOW")
rec_map  = {
    "Month-to-month": "⚠️ Offer annual contract discount",
    "One year":       "📋 Suggest upgrade to 2-year plan",
    "Two year":       "✅ Long-term commitment — stable",
}
inet_rec = {"DSL":"🌐 Upsell to Fiber optic","Fiber optic":"✅ Premium plan","No":"📡 Bundle internet deal"}

rows = [
    ("Overall Risk",      risk_lvl,                   "Based on model prediction"),
    ("Churn Probability", f"{churn_prob*100:.1f}%",   "Likelihood of leaving"),
    ("Stay Probability",  f"{stay_prob*100:.1f}%",    "Likelihood of staying"),
    ("Contract",          contract,                   rec_map.get(contract,"—")),
    ("Internet Service",  internet,                   inet_rec.get(internet,"—")),
    ("Monthly Charges",   f"${monthly:.2f}/mo",       "High" if monthly>75 else "Moderate" if monthly>40 else "Low"),
    ("Tenure",            f"{tenure} months",         "New customer" if tenure<12 else "Long-term" if tenure>36 else "Intermediate"),
    ("Tech Support",      techsup,                    "⚠️ Key churn driver — no support" if techsup=="No" else "✅ Active"),
    ("Payment Method",    payment,                    "⚠️ Higher churn risk" if payment=="Electronic check" else "✅ Stable method"),
]

rows_html = "".join(f"""
<tr>
  <td class="td-factor">{f}</td>
  <td class="td-value">{v}</td>
  <td class="td-note">{n}</td>
</tr>""" for f,v,n in rows)

st.markdown(f"""
<table class="summary-table">
  <thead><tr>
    <th>Factor</th><th>Value</th><th>Insight</th>
  </tr></thead>
  <tbody>{rows_html}</tbody>
</table>
""", unsafe_allow_html=True)

st.markdown("""
<div style="text-align:center;color:rgba(99,130,180,0.3);font-size:0.72rem;
  padding:2rem 1rem 1rem;border-top:1px solid rgba(99,179,237,0.06);margin-top:1.5rem;
  font-family:'Inter',sans-serif;">
  🛡️ ChurnShield AI &nbsp;·&nbsp; Logistic Regression &nbsp;·&nbsp; Telecom Churn Prediction
  &nbsp;|&nbsp; Streamlit + Plotly
</div>
""", unsafe_allow_html=True)