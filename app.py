"""
Insurance Fraud Detection — Streamlit Deployment
Model: Hist Gradient Boosting  |  Artifacts: fraud_artifacts/
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os

# ── Page config ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fraud Detection",
    page_icon="",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Styling ───────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
}

.stApp {
    background: #0f1117;
    color: #e8e8e8;
}

h1, h2, h3 {
    font-family: 'IBM Plex Mono', monospace;
    letter-spacing: -0.02em;
}

.header-block {
    border-left: 3px solid #e63946;
    padding: 0.4rem 0 0.4rem 1rem;
    margin-bottom: 2rem;
}

.section-label {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.65rem;
    font-weight: 600;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    color: #e63946;
    margin-bottom: 0.5rem;
}

.result-card {
    border-radius: 4px;
    padding: 1.5rem 2rem;
    margin-top: 1rem;
}

.result-fraud {
    background: #1e0a0a;
    border: 1px solid #e63946;
    border-left: 4px solid #e63946;
}

.result-genuine {
    background: #071a12;
    border: 1px solid #2ec27e;
    border-left: 4px solid #2ec27e;
}

.result-title {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.4rem;
    font-weight: 600;
    margin-bottom: 0.3rem;
}

.result-subtitle {
    font-size: 0.85rem;
    color: #aaa;
}

.prob-display {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 3rem;
    font-weight: 600;
    line-height: 1;
    margin: 1rem 0 0.3rem;
}

.tier-badge {
    display: inline-block;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    padding: 0.2rem 0.7rem;
    border-radius: 2px;
    margin-top: 0.4rem;
}

.tier-HIGH   { background: #e63946; color: #fff; }
.tier-MEDIUM { background: #f4a261; color: #111; }
.tier-LOW    { background: #2ec27e; color: #fff; }

.meta-row {
    display: flex;
    gap: 2rem;
    margin-top: 1.2rem;
    padding-top: 1rem;
    border-top: 1px solid #222;
}

.meta-item label {
    font-size: 0.7rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #666;
    display: block;
}

.meta-item span {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.9rem;
    color: #ccc;
}

div[data-testid="stNumberInput"] input,
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
div[data-testid="stTextInput"] input {
    background: #1a1d27 !important;
    border: 1px solid #2a2d3a !important;
    border-radius: 3px !important;
    color: #e8e8e8 !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.85rem !important;
}

div[data-baseweb="select"] * { color: #e8e8e8 !important; }

.stButton > button {
    width: 100%;
    background: #e63946 !important;
    color: white !important;
    border: none !important;
    border-radius: 3px !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.9rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.05em !important;
    padding: 0.7rem !important;
    text-transform: uppercase !important;
    transition: opacity 0.15s !important;
}

.stButton > button:hover { opacity: 0.85 !important; }

hr { border-color: #1e2030 !important; }

.stAlert { border-radius: 3px !important; }

div[data-testid="column"] { padding: 0 0.4rem !important; }

.model-info-box {
    background: #13151f;
    border: 1px solid #1e2030;
    border-radius: 4px;
    padding: 1rem 1.2rem;
    font-size: 0.82rem;
    color: #888;
    line-height: 1.6;
}
.model-info-box span {
    font-family: 'IBM Plex Mono', monospace;
    color: #bbb;
}
</style>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────
ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "fraud_artifacts")

POLICY_STATES = ['IN', 'OH', 'IL', 'NC', 'SC', 'WV', 'VA', 'NY', 'PA', 'TX', 'FL', 'CA']
POLICY_CSL    = ['100/300', '250/500', '500/1000']
INSURED_SEX   = ['MALE', 'FEMALE']
EDUCATION     = ['High School', 'College', 'Associate', 'MD', 'Masters', 'PhD', 'JD']
OCCUPATION    = ['craft-repair', 'machine-op-inspct', 'sales', 'armed-forces',
                 'tech-support', 'adm-clerical', 'exec-managerial', 'prof-specialty',
                 'transport-moving', 'handlers-cleaners', 'priv-house-serv',
                 'protective-serv', 'other-service', 'farming-fishing']
HOBBIES       = ['sleeping', 'reading', 'board-games', 'bungie-jumping', 'base-jumping',
                 'polo', 'hiking', 'yachting', 'paintball', 'chess', 'kayaking',
                 'skydiving', 'camping', 'video-games', 'golf', 'cross-fit',
                 'cycling', 'dancing', 'exercise', 'basketball']
RELATIONSHIP  = ['husband', 'wife', 'own-child', 'unmarried', 'other-relative', 'not-in-family']
INCIDENT_TYPE = ['Single Vehicle Collision', 'Vehicle Theft', 'Multi-vehicle Collision', 'Parked Car']
COLLISION_TYPE= ['Rear Collision', 'Side Collision', 'Front Collision']
SEVERITY      = ['Minor Damage', 'Major Damage', 'Total Loss', 'Trivial Damage']
AUTHORITIES   = ['Police', 'Ambulance', 'Fire', 'Other', 'None']
STATES        = ['SC', 'VA', 'WV', 'NY', 'NC', 'IN', 'OH', 'IL', 'PA', 'TX', 'FL', 'CA']
CITIES        = ['Columbus', 'Arlington', 'Springfield', 'Hillsdale', 'Riverdale',
                 'Northbend', 'Northbrook', 'Oakridge', 'Dover', 'Hartwell',
                 'Meadowbrook', 'Stewartville']
PROP_DAMAGE   = ['YES', 'NO']
POLICE_REPORT = ['YES', 'NO']

# ── Load artifacts ─────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_artifacts():
    model    = joblib.load(os.path.join(ARTIFACTS_DIR, "best_model.pkl"))
    encoders = joblib.load(os.path.join(ARTIFACTS_DIR, "label_encoders.pkl"))
    with open(os.path.join(ARTIFACTS_DIR, "metadata.json")) as f:
        meta = json.load(f)
    return model, encoders, meta

# ── Preprocessing ─────────────────────────────────────────────────────
def preprocess(raw: dict, encoders: dict) -> pd.DataFrame:
    df = pd.DataFrame([raw])

    # Label-encode categorical columns
    cat_cols = [
        'policy_state', 'policy_csl', 'insured_sex', 'insured_education_level',
        'insured_occupation', 'insured_hobbies', 'insured_relationship',
        'incident_type', 'collision_type', 'incident_severity',
        'authorities_contacted', 'incident_state', 'incident_city',
        'property_damage', 'police_report_available'
    ]
    for col in cat_cols:
        le = encoders.get(col)
        if le is None:
            df[col] = 0
        else:
            val = df[col].astype(str).values[0]
            if val in le.classes_:
                df[col] = le.transform([val])[0]
            else:
                df[col] = 0  # unseen label → 0

    # Feature engineering (must match training)
    tca = df['total_claim_amount'].values[0]
    pap = df['policy_annual_premium'].values[0]
    vc  = df['vehicle_claim'].values[0]
    ic  = df['injury_claim'].values[0]
    pc  = df['property_claim'].values[0]
    nvi = df['number_of_vehicles_involved'].values[0]
    wit = df['witnesses'].values[0]
    bi  = df['bodily_injuries'].values[0]
    sev = df['incident_severity'].values[0]   # encoded int

    df['claim_premium_ratio']       = tca / (pap + 1)
    df['vehicle_claim_ratio']       = vc  / (tca + 1)
    df['injury_claim_ratio']        = ic  / (tca + 1)
    df['property_claim_ratio']      = pc  / (tca + 1)
    df['accident_complexity_score'] = nvi + wit + bi
    df['high_claim_flag']           = int(tca > 50000)   # training 75th pct ≈ 50k
    df['high_risk_accident']        = int(sev > 1 or nvi > 2)
    df['high_premium_policy']       = int(pap > 1200)    # training median ≈ 1200
    df['max_sub_claim_ratio']       = max(
        vc / (tca + 1), ic / (tca + 1), pc / (tca + 1)
    )

    # Ensure column order matches training feature list
    feature_names = [
        'months_as_customer', 'age', 'policy_state', 'policy_csl',
        'policy_deductable', 'policy_annual_premium', 'umbrella_limit',
        'insured_sex', 'insured_education_level', 'insured_occupation',
        'insured_hobbies', 'insured_relationship', 'capital-gains',
        'capital-loss', 'incident_type', 'collision_type', 'incident_severity',
        'authorities_contacted', 'incident_state', 'incident_city',
        'incident_hour_of_the_day', 'number_of_vehicles_involved',
        'property_damage', 'bodily_injuries', 'witnesses', 'police_report_available',
        'total_claim_amount', 'injury_claim', 'property_claim', 'vehicle_claim',
        'auto_year', 'incident_month', 'incident_dayofweek', 'incident_is_weekend',
        'claim_premium_ratio', 'vehicle_claim_ratio', 'injury_claim_ratio',
        'property_claim_ratio', 'accident_complexity_score', 'high_claim_flag',
        'high_risk_accident', 'high_premium_policy', 'max_sub_claim_ratio',
    ]
    return df[feature_names]

# ── Risk tier ─────────────────────────────────────────────────────────
def risk_tier(prob: float, threshold: float) -> str:
    low_bound = max(0.0, threshold - 0.15)
    if prob < low_bound:
        return "LOW"
    elif prob < threshold:
        return "MEDIUM"
    return "HIGH"

# ── UI ────────────────────────────────────────────────────────────────
try:
    model, encoders, meta = load_artifacts()
    THRESHOLD   = meta.get("best_threshold", 0.51)
    TRAINED_ON  = meta.get("trained_on", "—")
    artifacts_ok = True
except Exception as e:
    artifacts_ok = False
    artifact_err = str(e)

# Header
st.markdown("""
<div class="header-block">
    <h1 style="margin:0; font-size:1.5rem; color:#e8e8e8;">
        Auto Insurance Fraud Detection
    </h1>
    <p style="margin:0.2rem 0 0; color:#666; font-size:0.85rem;">
        Hist Gradient Boosting &nbsp;|&nbsp; Binary classification &nbsp;|&nbsp; Real-time inference
    </p>
</div>
""", unsafe_allow_html=True)

if not artifacts_ok:
    st.error(f"Could not load model artifacts from `{ARTIFACTS_DIR}/`.\n\n"
             f"Place `best_model.pkl`, `label_encoders.pkl`, and `metadata.json` "
             f"in that directory and restart.\n\nError: {artifact_err}")
    st.stop()

# ── Input form ────────────────────────────────────────────────────────
with st.form("claim_form"):

    # Section 1: Policy
    st.markdown('<div class="section-label">Policy Information</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    months_as_customer   = c1.number_input("Months as customer",    0, 500, 200)
    policy_annual_premium= c2.number_input("Annual premium ($)",    0, 20000, 1200)
    policy_deductable    = c3.selectbox("Deductible ($)",           [500, 1000, 2000])
    policy_csl           = c4.selectbox("CSL",                      POLICY_CSL)
    c5, c6, c7, c8 = st.columns(4)
    policy_state         = c5.selectbox("Policy state",             POLICY_STATES)
    umbrella_limit       = c6.number_input("Umbrella limit ($)",    -1000000, 10000000, 0, step=100000)
    capital_gains        = c7.number_input("Capital gains ($)",     0, 100000, 0, step=1000)
    capital_loss         = c8.number_input("Capital loss ($)",      -100000, 0, 0, step=1000)

    st.markdown("<hr>", unsafe_allow_html=True)

    # Section 2: Insured
    st.markdown('<div class="section-label">Insured Details</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    age                   = c1.number_input("Age",                  18, 80, 35)
    insured_sex           = c2.selectbox("Sex",                     INSURED_SEX)
    insured_education_level = c3.selectbox("Education",             EDUCATION)
    insured_occupation    = c4.selectbox("Occupation",              OCCUPATION)
    c5, c6 = st.columns(2)
    insured_hobbies       = c5.selectbox("Hobbies",                 HOBBIES)
    insured_relationship  = c6.selectbox("Relationship",            RELATIONSHIP)

    st.markdown("<hr>", unsafe_allow_html=True)

    # Section 3: Incident
    st.markdown('<div class="section-label">Incident Details</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    incident_type         = c1.selectbox("Incident type",          INCIDENT_TYPE)
    incident_severity     = c2.selectbox("Severity",               SEVERITY)
    collision_type        = c3.selectbox("Collision type",         COLLISION_TYPE)
    authorities_contacted = c4.selectbox("Authorities",            AUTHORITIES)
    c5, c6, c7, c8 = st.columns(4)
    incident_state        = c5.selectbox("Incident state",         STATES)
    incident_city         = c6.selectbox("Incident city",          CITIES)
    incident_hour         = c7.number_input("Hour of day",         0, 23, 12)
    auto_year             = c8.number_input("Vehicle year",        1990, 2015, 2010)
    c9, c10, c11 = st.columns(3)
    number_of_vehicles    = c9.selectbox("Vehicles involved",      [1, 2, 3, 4])
    property_damage       = c10.selectbox("Property damage",       PROP_DAMAGE)
    police_report_avail   = c11.selectbox("Police report",         POLICE_REPORT)
    c12, c13, c14 = st.columns(3)
    bodily_injuries       = c12.number_input("Bodily injuries",    0, 5, 0)
    witnesses             = c13.number_input("Witnesses",          0, 5, 0)
    incident_month        = c14.selectbox("Incident month",        list(range(1, 13)))
    c15, c16 = st.columns(2)
    incident_dayofweek    = c15.selectbox("Day of week",
                                          [0,1,2,3,4,5,6],
                                          format_func=lambda x: ['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][x])
    incident_is_weekend   = c16.selectbox("Weekend", [0, 1],
                                          format_func=lambda x: "Yes" if x else "No")

    st.markdown("<hr>", unsafe_allow_html=True)

    # Section 4: Claim amounts
    st.markdown('<div class="section-label">Claim Amounts</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    total_claim_amount    = c1.number_input("Total claim ($)",     0, 120000, 15000, step=500)
    vehicle_claim         = c2.number_input("Vehicle claim ($)",   0, 80000,  10000, step=500)
    injury_claim          = c3.number_input("Injury claim ($)",    0, 40000,  3000,  step=500)
    property_claim        = c4.number_input("Property claim ($)",  0, 40000,  2000,  step=500)

    st.markdown("<br>", unsafe_allow_html=True)
    submitted = st.form_submit_button("Run Fraud Assessment")

# ── Inference ─────────────────────────────────────────────────────────
if submitted:
    raw = {
        'months_as_customer':        months_as_customer,
        'age':                        age,
        'policy_state':               policy_state,
        'policy_csl':                 policy_csl,
        'policy_deductable':          policy_deductable,
        'policy_annual_premium':      policy_annual_premium,
        'umbrella_limit':             umbrella_limit,
        'insured_sex':                insured_sex,
        'insured_education_level':    insured_education_level,
        'insured_occupation':         insured_occupation,
        'insured_hobbies':            insured_hobbies,
        'insured_relationship':       insured_relationship,
        'capital-gains':              capital_gains,
        'capital-loss':               capital_loss,
        'incident_type':              incident_type,
        'collision_type':             collision_type,
        'incident_severity':          incident_severity,
        'authorities_contacted':      authorities_contacted,
        'incident_state':             incident_state,
        'incident_city':              incident_city,
        'incident_hour_of_the_day':   incident_hour,
        'number_of_vehicles_involved':number_of_vehicles,
        'property_damage':            property_damage,
        'bodily_injuries':            bodily_injuries,
        'witnesses':                  witnesses,
        'police_report_available':    police_report_avail,
        'total_claim_amount':         total_claim_amount,
        'injury_claim':               injury_claim,
        'property_claim':             property_claim,
        'vehicle_claim':              vehicle_claim,
        'auto_year':                  auto_year,
        'incident_month':             incident_month,
        'incident_dayofweek':         incident_dayofweek,
        'incident_is_weekend':        incident_is_weekend,
    }

    X_input = preprocess(raw, encoders)
    prob    = float(model.predict_proba(X_input)[0, 1])
    pred    = int(prob >= THRESHOLD)
    tier    = risk_tier(prob, THRESHOLD)

    is_fraud      = pred == 1
    card_class    = "result-fraud" if is_fraud else "result-genuine"
    verdict       = "FRAUDULENT CLAIM" if is_fraud else "GENUINE CLAIM"
    verdict_color = "#e63946" if is_fraud else "#2ec27e"
    action        = ("Refer to Special Investigations Unit"
                     if tier == "HIGH" else
                     "Queue for analyst review"
                     if tier == "MEDIUM" else
                     "Eligible for auto-approval")

    col_res, col_info = st.columns([2, 1])

    with col_res:
        st.markdown(f"""
        <div class="result-card {card_class}">
            <div class="result-title" style="color:{verdict_color};">{verdict}</div>
            <div class="result-subtitle">Decision threshold: {THRESHOLD:.4f}</div>
            <div class="prob-display" style="color:{verdict_color};">{prob:.1%}</div>
            <div style="color:#888; font-size:0.8rem;">fraud probability</div>
            <div class="tier-badge tier-{tier}">{tier} RISK</div>
            <div class="meta-row">
                <div class="meta-item">
                    <label>Recommended action</label>
                    <span>{action}</span>
                </div>
                <div class="meta-item">
                    <label>Raw probability</label>
                    <span>{prob:.6f}</span>
                </div>
                <div class="meta-item">
                    <label>Model</label>
                    <span>Hist Gradient Boosting</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_info:
        st.markdown(f"""
        <div class="model-info-box" style="margin-top:1rem;">
            <div style="font-family:'IBM Plex Mono',monospace; font-size:0.7rem;
                        letter-spacing:0.12em; text-transform:uppercase;
                        color:#e63946; margin-bottom:0.7rem;">Model Info</div>
            <div><label style="color:#555; font-size:0.7rem;">Algorithm</label>
                 <span>Hist Gradient Boosting</span></div><br>
            <div><label style="color:#555; font-size:0.7rem;">Threshold (F2-optimal)</label>
                 <span>{THRESHOLD:.4f}</span></div><br>
            <div><label style="color:#555; font-size:0.7rem;">Features used</label>
                 <span>43</span></div><br>
            <div><label style="color:#555; font-size:0.7rem;">Trained on</label>
                 <span>{TRAINED_ON}</span></div><br>
            <div style="margin-top:0.8rem; padding-top:0.8rem; border-top:1px solid #1e2030;
                        font-size:0.75rem; color:#555; line-height:1.5;">
                Risk tiers:<br>
                LOW &lt; {max(0, THRESHOLD-0.15):.2f} &nbsp;
                MEDIUM &lt; {THRESHOLD:.2f} &nbsp;
                HIGH &ge; {THRESHOLD:.2f}
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Feature contribution summary (top fraud signals from this claim)
        st.markdown("<br>", unsafe_allow_html=True)
        sig_features = {
            'Total claim':       f"${total_claim_amount:,.0f}",
            'Claim/premium':     f"{total_claim_amount / (policy_annual_premium + 1):.2f}x",
            'Severity':          incident_severity,
            'Vehicles involved': str(number_of_vehicles),
            'Bodily injuries':   str(bodily_injuries),
        }
        st.markdown('<div class="section-label">Key claim signals</div>', unsafe_allow_html=True)
        for k, v in sig_features.items():
            st.markdown(
                f'<div style="display:flex; justify-content:space-between; '
                f'padding:0.25rem 0; border-bottom:1px solid #1a1d27; font-size:0.82rem;">'
                f'<span style="color:#666;">{k}</span>'
                f'<span style="font-family:\'IBM Plex Mono\',monospace; color:#ccc;">{v}</span>'
                f'</div>',
                unsafe_allow_html=True
            )
