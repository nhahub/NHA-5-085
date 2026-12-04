import os
import streamlit as st
import pandas as pd
import numpy as np
from predict_helper import load_bundle, predict_and_recommend

# ============================================================================
# Page configuration
# ============================================================================
st.set_page_config(
    page_title="Telecom Churn Intelligence",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================================
# Visual theme (Dark Navy Enterprise UI)
# ============================================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #0b1220;
    --panel: #111c2e;
    --panel-soft: #16243a;
    --line: rgba(148, 163, 184, .17);
    --text: #e8eef8;
    --muted: #91a2ba;
    --cyan: #35c6d6;
    --blue: #5797ff;
}
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}
.stApp {
    background:
      radial-gradient(ellipse at 12% 0%, rgba(35, 107, 160, .17), transparent 34%),
      linear-gradient(135deg, #08111f 0%, #0b1423 55%, #0b1728 100%);
    color: var(--text);
}
[data-testid="stHeader"] { background: rgba(8, 17, 31, .78); }
.block-container {
    max-width: 1440px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}
h1, h2, h3, p, label { color: var(--text); }
h1 { font-weight: 800 !important; letter-spacing: -1.2px; }
h2, h3 { font-weight: 700 !important; letter-spacing: -.4px; }
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d192b 0%, #0a1423 100%);
    border-right: 1px solid var(--line);
}
[data-testid="stSidebar"] > div { padding-top: 1.6rem; }
[data-testid="stMetric"] {
    background: linear-gradient(145deg, rgba(22, 36, 58, .96), rgba(15, 27, 44, .96));
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 18px 20px;
    min-height: 112px;
    box-shadow: 0 8px 28px rgba(0,0,0,.13);
}
[data-testid="stMetricLabel"] p {
    color: #9fb0c8 !important;
    font-size: .82rem !important;
    font-weight: 600 !important;
}
[data-testid="stMetricValue"] {
    color: #f3f7ff !important;
    font-weight: 800 !important;
}
[data-testid="stMetricDelta"] { font-weight: 600; }
[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(17, 28, 46, .72);
    border: 1px solid var(--line);
    border-radius: 18px;
}
.stSelectbox [data-baseweb="select"] > div,
.stTextInput input, .stNumberInput input {
    background: #142239 !important;
    border-color: #2b3e59 !important;
    color: #edf4ff !important;
    border-radius: 10px !important;
}
.stSlider [data-baseweb="slider"] { padding-top: .6rem; }
.stProgress > div > div > div > div {
    background: linear-gradient(90deg, var(--blue), var(--cyan));
    border-radius: 99px;
}
.stProgress > div > div {
    background: #26364d;
    border-radius: 99px;
}
.stAlert {
    border-radius: 14px;
    border: 1px solid var(--line);
}
div[data-testid="stExpander"] {
    background: rgba(17, 28, 46, .55);
    border: 1px solid var(--line);
    border-radius: 14px;
}
.stButton button, .stDownloadButton button {
    border-radius: 10px;
    border: 1px solid #2c91b5;
}
hr { border-color: var(--line); }
.eyebrow {
    color: #52c9dc;
    font-size: .75rem;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
    margin-bottom: .35rem;
}
.hero {
    padding: 1.55rem 1.8rem;
    border: 1px solid rgba(75, 153, 194, .25);
    border-radius: 20px;
    background: linear-gradient(110deg, rgba(23, 55, 83, .82), rgba(17, 31, 51, .76));
    margin-bottom: 1.3rem;
}
.hero p { color: #a9bbd2; margin-bottom: 0; }
.section-note { color: var(--muted); font-size: .9rem; }
.sidebar-brand {
    padding: 0 0 1.3rem 0;
    border-bottom: 1px solid var(--line);
    margin-bottom: 1.4rem;
}
.sidebar-brand strong { font-size: 1.08rem; color: #f1f6ff; }
.sidebar-brand span { color: #8fa4bf; font-size: .78rem; }
.small-footer {
    color: #71839c;
    font-size: .75rem;
    padding-top: 1.5rem;
}
</style>
""", unsafe_allow_html=True)


# ============================================================================
# Load model bundle and datasets
# ============================================================================
@st.cache_resource
def get_bundle():
    return load_bundle("telecom_churn_bundle.joblib")


@st.cache_data
def load_master_data():
    if os.path.exists("ml_churn_master.parquet"):
        return pd.read_parquet("ml_churn_master.parquet")
    return pd.read_parquet("crm_scored_customers.parquet")


@st.cache_data
def load_top20_data():
    if os.path.exists("top20_segments.parquet"):
        return pd.read_parquet("top20_segments.parquet")
    return None


bundle = get_bundle()
df = load_master_data()
top20_df = load_top20_data()

# Detect dynamic model performance from bundle if stored
val_auc = bundle.get("oof_auc") or bundle.get("val_auc") or bundle.get("roc_auc")
auc_display = f"{float(val_auc):.4f}" if val_auc else "15-Model Ensemble"
threshold_pct = float(bundle.get("top20_prob_threshold", 0.55)) * 100


# ============================================================================
# Retention Action Details (Arabic + English Actionable Playbook)
# ============================================================================
SEGMENT_DETAILS = {
    "1. Overage-Driven (Plan Upgrade)": (
        "💳 Campaign 1: Plan Upgrade & Bundle Optimization",
        "العميل يدفع رسوم استهلاك إضافي (Overage Charges) مرتفعة. يُنصح بترقيته لباقة شهرية أكبر بسعر تفضيلي لتقليل صدمة الفاتورة.",
        "warning"
    ),
    "2. Service/Network Friction (Priority FCR)": (
        "🛠️ Campaign 2: Priority Network & Technical Support (FCR)",
        "العميل يعاني من مكالمات ساقطة/محجوبة متكررة أو تواصل كثير مع خدمة العملاء. يُنصح بتدخل فني استباقي مع تعويض دقائق مجانية.",
        "error"
    ),
    "3. Usage-Drop Alert (Bonus Minutes)": (
        "📉 Campaign 3: Re-Engagement & Bonus Minutes Offer",
        "تراجع حاد في معدل الاستخدام (-50 دقيقة فأكثر). يُنصح بإرسال باقة دقائق/إنترنت مجانية لتحفيز إعادة الاستخدام قبل انتقاله لمنافس.",
        "warning"
    ),
    "4. Handset Upgrade Window (Device Subsidy)": (
        "📱 Campaign 4: Subsidized Handset Upgrade Offer",
        "العميل مؤهل لعرض تجديد الهاتف (تقسيط بدون فوائد أو خصم استبدال) لتعزيز ولائه وتمديد فترة اشتراكه.",
        "info"
    ),
}


def show_ensemble_recommendation(res_row: pd.Series):
    prob = float(res_row["churn_probability"])
    tier = res_row["risk_tier"]
    seg = res_row["recommended_segment"]
    cost = res_row["est_offer_cost_usd"]

    if "Standard" in tier and prob < 0.45:
        st.success(
            f"**✅ Low Risk — Standard Monitoring (Est. Cost: $0)**\n\n"
            f"العميل مستقر حالياً (احتمال المغادرة أقل من 45%). لا حاجة لحملة مكلفة؛ يُكتفى برسائل الولاء الدورية."
        )
    else:
        title, desc, level = SEGMENT_DETAILS.get(
            seg, ("🎁 Targeted Retention Offer", "عرض ولاء مخصص للعميل.", "warning")
        )
        getattr(st, level)(
            f"**{title}**  |  **Estimated Offer Cost:** `${cost}`\n\n{desc}"
        )


# ============================================================================
# Dashboard header and KPIs
# ============================================================================
st.markdown("""
<div class="hero">
  <div class="eyebrow">CUSTOMER ANALYTICS • DEPI ROUND 5</div>
  <h1 style="margin:0 0 .45rem 0;">Telecom Churn Intelligence</h1>
  <p>Multi-Model Ensemble (LightGBM + CatBoost + XGBoost) & Retention Decision Support</p>
</div>
""", unsafe_allow_html=True)

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.metric("Total Subscribers", f"{len(df):,}")
with k2:
    churn_rate = f"{df['churn'].mean() * 100:.2f}%" if "churn" in df.columns else "49.56%"
    st.metric("Overall Churn Rate", churn_rate)
with k3:
    rev_col = "rev_Mean" if "rev_Mean" in df.columns else "avgrev"
    st.metric("Avg. Monthly Revenue", f"${df[rev_col].mean():.2f}")
with k4:
    st.metric("Ensemble Architecture", auc_display, "LGBM + CatBoost + XGB")

st.markdown("<div style='height: .6rem'></div>", unsafe_allow_html=True)

# ============================================================================
# Sidebar navigation
# ============================================================================
with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
      <div style="font-size:1.7rem; margin-bottom:.35rem;">📡</div>
      <strong>Telecom Intelligence</strong><br>
      <span>CHURN ANALYSIS PLATFORM</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### Workspace")
    mode = st.radio(
        "Choose a workspace",
        [
            "🔍  Customer Lookup",
            "🎛️  What-If Simulator",
            "🎯  Top 20% Retention Targets",
        ],
        label_visibility="collapsed"
    )
    st.markdown("---")
    st.markdown("#### Architecture")
    st.caption("MySQL ELT → 15-Model Ensemble → Streamlit")
    st.caption(f"High-Risk Cutoff: ≥ {threshold_pct:.1f}%")
    st.markdown(
        "<div class='small-footer'>DEPI Round 5<br>Data Engineering & AI Track</div>",
        unsafe_allow_html=True
    )


# ============================================================================
# Mode 1: Existing customer lookup
# ============================================================================
if mode == "🔍  Customer Lookup":
    st.subheader("Customer Lookup")
    st.markdown(
        "<div class='section-note'>Search by any Customer ID (across all 100,000 subscribers) or pick from the sample dropdown to evaluate real-time churn risk.</div>",
        unsafe_allow_html=True
    )
    st.write("")

    col_search, col_select = st.columns([1, 1])
    with col_search:
        manual_id = st.number_input(
            "Enter exact Customer ID (or leave 0 to use dropdown)",
            min_value=0,
            max_value=int(df["Customer_ID"].max()),
            value=0,
            step=1,
        )
    with col_select:
        sample_ids = df["Customer_ID"].head(200).tolist()
        dropdown_id = st.selectbox("Or choose from quick sample list", sample_ids)

    selected_id = manual_id if manual_id > 0 else dropdown_id

    matched = df[df["Customer_ID"] == selected_id]
    if matched.empty:
        st.error(f"Customer ID `{selected_id}` not found in dataset. Please try another ID.")
    else:
        customer_df = matched.iloc[[0]].copy()
        row = customer_df.iloc[0]

        pred_df = predict_and_recommend(customer_df, bundle, use_defaults=True)
        res = pred_df.iloc[0]
        prob = float(res["churn_probability"])

        st.markdown("#### Customer overview")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric(
                "Churn Probability",
                f"{prob * 100:.1f}%",
                delta=res["risk_tier"],
                delta_color="inverse" if "High" in res["risk_tier"] else "normal"
            )
        with c2:
            eqp_val = int(max(0, row.get("eqpdays", 0)))
            st.metric("Device Age", f"{eqp_val} days")
        with c3:
            rev_val = float(row.get("rev_Mean", row.get("avgrev", 0)))
            st.metric("Monthly Revenue", f"${rev_val:.2f}")
        with c4:
            chg_val = float(row.get("change_mou", 0))
            st.metric("3-Month MOU Change", f"{chg_val:.1f} min")

        st.markdown("#### Risk score")
        st.progress(min(max(prob, 0.0), 1.0))
        st.caption(
            f"Predicted churn probability: {prob * 100:.1f}%  •  "
            f"Top-20% High-Risk Threshold: {threshold_pct:.1f}%"
        )

        st.markdown("#### Recommended retention action")
        show_ensemble_recommendation(res)

        with st.expander("View complete customer features & model output"):
            st.dataframe(pred_df, use_container_width=True)
            st.dataframe(
                customer_df.T.rename(columns={customer_df.index[0]: "Value"}),
                use_container_width=True
            )


# ============================================================================
# Mode 2: What-if simulator
# ============================================================================
elif mode == "🎛️  What-If Simulator":
    st.subheader("What-If Churn Simulator")
    st.markdown(
        "<div class='section-note'>Adjust subscriber attributes below to simulate how the 15-model ensemble updates churn risk, segment assignment, and offer budget.</div>",
        unsafe_allow_html=True
    )
    st.write("")

    st.markdown("#### Customer profile")
    s1, s2 = st.columns(2)
    with s1:
        eqpdays_val = st.slider("Device age (days)", 0, 1500, 450)
        months_val = st.slider("Subscription duration (months)", 1, 60, 14)
        avgrev_val = st.slider("Average monthly revenue ($)", 5.0, 250.0, 65.0)
        hnd_price_val = st.slider("Current handset price ($)", 10.0, 500.0, 80.0)
        ovrrev_val = st.slider("Overage revenue ($)", 0.0, 100.0, 12.0)
    with s2:
        mou_val = st.slider("Average monthly minutes", 0.0, 2000.0, 320.0)
        change_mou_val = st.slider("3-month minutes change", -500.0, 500.0, -85.0)
        drop_blk_val = st.slider("Dropped / blocked calls (mean)", 0.0, 50.0, 4.0, 0.5)
        custcare_val = st.slider("Customer care calls (mean)", 0.0, 15.0, 1.0, 0.5)

    sim_customer = pd.DataFrame([{
        "eqpdays": eqpdays_val,
        "months": months_val,
        "avgrev": avgrev_val,
        "rev_Mean": avgrev_val,
        "hnd_price": hnd_price_val,
        "ovrrev_Mean": ovrrev_val,
        "mou_Mean": mou_val,
        "change_mou": change_mou_val,
        "drop_blk_Mean": drop_blk_val,
        "custcare_Mean": custcare_val,
    }])

    pred_df = predict_and_recommend(sim_customer, bundle, use_defaults=True)
    res = pred_df.iloc[0]
    prob = float(res["churn_probability"])

    st.markdown("---")
    st.markdown("#### Simulation result")
    result_col, recommendation_col = st.columns([1, 2])
    with result_col:
        st.metric(
            "Predicted Churn Risk",
            f"{prob * 100:.1f}%",
            delta=res["risk_tier"],
            delta_color="inverse" if "High" in res["risk_tier"] else "normal"
        )
        st.progress(min(max(prob, 0.0), 1.0))
        st.caption(f"Est. Retention Budget: ${res['est_offer_cost_usd']}")
    with recommendation_col:
        st.markdown("#### Retention recommendation")
        show_ensemble_recommendation(res)


# ============================================================================
# Mode 3: Top 20% Retention Campaign Targets
# ============================================================================
else:
    st.subheader("Top 20% High-Risk Retention Targets")
    st.markdown(
        "<div class='section-note'>Prioritized subscriber segments ready for CRM retention campaigns with estimated offer budgets.</div>",
        unsafe_allow_html=True
    )
    st.write("")

    if top20_df is None or top20_df.empty:
        st.warning("`top20_segments.parquet` not found in the project root directory.")
    else:
        t1, t2, t3 = st.columns(3)
        with t1:
            st.metric("Targeted High-Risk Subscribers", f"{len(top20_df):,}")
        with t2:
            if "est_offer_cost_usd" in top20_df.columns:
                st.metric("Total Campaign Budget", f"${top20_df['est_offer_cost_usd'].sum():,.0f}")
            else:
                st.metric("Priority Tier", "Top 20%")
        with t3:
            if "churn_probability" in top20_df.columns:
                st.metric("Avg. Churn Probability", f"{top20_df['churn_probability'].mean() * 100:.1f}%")
            else:
                st.metric("Segment Count", "4 Segments")

        if "recommended_segment" in top20_df.columns:
            seg_options = ["All Segments"] + sorted(top20_df["recommended_segment"].dropna().unique().tolist())
            chosen_seg = st.selectbox("Filter by Campaign Segment", seg_options)
            filtered_df = (
                top20_df if chosen_seg == "All Segments"
                else top20_df[top20_df["recommended_segment"] == chosen_seg]
            )
        else:
            filtered_df = top20_df

        st.dataframe(filtered_df.head(500), use_container_width=True)

        csv_bytes = filtered_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            label="⬇️ Download Campaign Target List (CSV)",
            data=csv_bytes,
            file_name="top20_retention_campaign_targets.csv",
            mime="text/csv",
        )