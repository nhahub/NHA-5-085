import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ============================================================================
# إعدادات الصفحة
# ============================================================================
st.set_page_config(
    page_title="Telecom Churn Prediction & Retention System",
    page_icon="📡",
    layout="wide"
)

# تحميل الموديل والداتا بـ Cache لمنع البطء (متطلب Deployment Lag في التقرير)
@st.cache_resource
def load_model():
    return joblib.load("xgb_churn_pipeline.joblib")

@st.cache_data
def load_data():
    return pd.read_parquet("ml_churn_master.parquet")

model = load_model()
df = load_data()

# دالة تحديد الحملة التسويقية المناسبة (Prescriptive Retention Strategy)
def get_retention_recommendation(prob, eqpdays, rev_mean, mou_mean, change_mou, drop_rate):
    if prob < 0.45:
        return (
            "✅ Low Risk — Standard Monitoring",
            "العميل مستقر حالياً. لا حاجة لتدخل مكلف؛ يُكتفى برسائل الولاء الدورية.",
            "success"
        )
    if eqpdays > 365 and rev_mean >= 50:
        return (
            "📱 Campaign A: Subsidized Handset Upgrade + Data Bonus",
            "عميل عالي القيمة (High-Value) وجهازه قديم (> 365 يوم). يُنصح بتقديم عرض تقسيط/خصم فوري لاستبدال الهاتف مع باقة بيانات مجانية.",
            "error"
        )
    elif rev_mean < 35 and mou_mean < 200:
        return (
            "💳 Campaign B: Flexible Hybrid Billing Tier",
            "عميل حساس للسعر ومنخفض الاستخدام. يُنصح بعرض باقة مرنة (Hybrid) بتكلفة أقل لمنع انتقاله لمنافس (MNP).",
            "warning"
        )
    elif change_mou < -100 or drop_rate > 0.10:
        return (
            "🛠️ Campaign C: Proactive Service Quality Outreach",
            "تراجع حاد في الاستخدام أو ارتفاع في نسبة المكالمات الساقطة. تواصل استباقي فوري من الدعم الفني مع تعويض دقائق مجانية.",
            "warning"
        )
    else:
        return (
            "🎁 Targeted Loyalty Offer",
            "عميل معرض للخطر. يُنصح بإرسال عرض خصم 15% على الفاتورة القادمة لمدة 3 أشهر.",
            "warning"
        )

# ============================================================================
# العنوان الرئيسي وملخص الـ KPIs
# ============================================================================
st.title("📡 Telecom Customer Churn Prediction & Retention Dashboard")
st.markdown("**DEPI Round 5 — Data Engineering & AI Track** | Architecture: `MySQL ELT` ➔ `XGBoost Pipeline` ➔ `SHAP XAI` ➔ `Streamlit`")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Subscribers", f"{len(df):,}")
col2.metric("Overall Churn Rate", f"{df['churn'].mean()*100:.2f}%")
col3.metric("Avg Monthly ARPU", f"${df['rev_Mean'].mean():.2f}")
col4.metric("Best Model ROC-AUC", "0.6934 (XGBoost)")

st.divider()

# ============================================================================
# اختيار وضع التشغيل من القائمة الجانبية
# ============================================================================
mode = st.sidebar.radio(
    "اختر وضع التشغيل (Mode):",
    ["🔍 Lookup Existing Customer (ID)", "🎛️ What-If Churn Simulator"]
)

feature_cols = [c for c in df.columns if c not in ["churn", "Customer_ID"]]

if mode == "🔍 Lookup Existing Customer (ID)":
    st.subheader("🔍 فحص عميل حقيقي من قاعدة البيانات")
    sample_ids = df["Customer_ID"].head(200).tolist()
    selected_id = st.selectbox("اختر رقم العميل (Customer_ID):", sample_ids)

    row = df[df["Customer_ID"] == selected_id].iloc[0]
    X_input = df[df["Customer_ID"] == selected_id][feature_cols]

    prob = float(model.predict_proba(X_input)[0, 1])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Churn Probability", f"{prob*100:.1f}%")
    c2.metric("Device Age (eqpdays)", f"{int(row['eqpdays_clean'])} days")
    c3.metric("Monthly Revenue", f"${row['rev_Mean']:.2f}")
    c4.metric("3-Month MOU Change", f"{row['change_mou']:.1f} min")

    st.progress(min(max(prob, 0.0), 1.0))

    title, desc, level = get_retention_recommendation(
        prob, row["eqpdays_clean"], row["rev_Mean"], row["mou_Mean"],
        row["change_mou"], row["drop_block_rate"]
    )
    getattr(st, level)(f"**{title}**\n\n{desc}")

    with st.expander("عرض تفاصيل العميل الكاملة"):
        st.dataframe(X_input.T.rename(columns={X_input.index[0]: "Value"}), use_container_width=True)

else:
    st.subheader("🎛️ محاكاة مخاطر العميل (What-If Simulator)")
    st.caption("عدّل أهم العوامل المؤثرة (بناءً على نتائج SHAP) وشاهد تغيّر احتمالية الـ Churn وتوصية الحملة فورياً:")

    # نبدأ بقيم متوسطة لعميل نموذجي ثم نعدّل العوامل الرئيسية
    base_row = df[feature_cols].iloc[[0]].copy()
    for col in base_row.select_dtypes(include=[np.number]).columns:
        base_row[col] = df[col].median()

    s1, s2 = st.columns(2)
    with s1:
        eqpdays_val = st.slider("عمر الجهاز الحالي (eqpdays_clean)", 0, 1500, 450)
        months_val = st.slider("مدة الاشتراك بالشهور (months)", 1, 60, 18)
        rev_val = st.slider("متوسط الإيراد الشهري (rev_Mean $)", 5.0, 250.0, 65.0)
        hnd_price_val = st.slider("سعر الهاتف الحالي (hnd_price $)", 10.0, 500.0, 80.0)
    with s2:
        mou_val = st.slider("متوسط الدقائق الشهرية (mou_Mean)", 0.0, 2000.0, 350.0)
        change_mou_val = st.slider("التغير في الدقائق آخر 3 شهور (change_mou)", -500.0, 500.0, -120.0)
        drop_rate_val = st.slider("نسبة المكالمات الساقطة/المحجوبة (drop_block_rate)", 0.0, 0.50, 0.08, 0.01)

    base_row["eqpdays_clean"] = eqpdays_val
    base_row["months"] = months_val
    base_row["rev_Mean"] = rev_val
    base_row["hnd_price"] = hnd_price_val
    base_row["mou_Mean"] = mou_val
    base_row["change_mou"] = change_mou_val
    base_row["drop_block_rate"] = drop_rate_val

    # تحديث شريحة عمر الجهاز تلقائياً
    if eqpdays_val <= 90:
        base_row["device_tenure_tier"] = "0-90 Days (New)"
    elif eqpdays_val <= 365:
        base_row["device_tenure_tier"] = "91-365 Days (Mid)"
    elif eqpdays_val <= 730:
        base_row["device_tenure_tier"] = "366-730 Days (Aging)"
    else:
        base_row["device_tenure_tier"] = "730+ Days (Legacy)"

    prob = float(model.predict_proba(base_row)[0, 1])

    st.divider()
    r1, r2 = st.columns([1, 2])
    with r1:
        st.metric("🎯 Predicted Churn Risk", f"{prob*100:.1f}%",
                  delta="High Risk" if prob >= 0.5 else "Safe",
                  delta_color="inverse")
        st.progress(min(max(prob, 0.0), 1.0))
    with r2:
        title, desc, level = get_retention_recommendation(
            prob, eqpdays_val, rev_val, mou_val, change_mou_val, drop_rate_val
        )
        getattr(st, level)(f"**{title}**\n\n{desc}")