import joblib
import numpy as np
import pandas as pd

def load_bundle(path: str = "telecom_churn_bundle.joblib") -> dict:
    return joblib.load(path)

def _safe_series(df: pd.DataFrame, col: str, default: float = 0.0) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(default)
    return pd.Series(default, index=df.index, dtype="float64")

def predict_churn_probability(raw_input_df: pd.DataFrame, bundle: dict, use_defaults: bool = True) -> np.ndarray:
    """
    بتاخد DataFrame لعميل واحد أو أكتر (حتى لو فيه جزء بس من الأعمدة)،
    وتطبق نفس الـ Preprocessing والـ Feature Engineering والـ CategoricalDtype بالظبط،
    وترجع احتمالية الـ Churn من الـ 15 موديل.
    """
    df_in = raw_input_df.copy()
    base_36 = bundle["base_36_cols"]
    cat_cols = bundle["cat_cols"]
    cat_categories = bundle["cat_categories"]
    defaults = bundle.get("default_values", {})

    # تعويض أي عمود مش مبعوت من فورم Streamlit
    for c in list(set(base_36 + ["rev_Mean", "actvsubs"])):
        if c not in df_in.columns:
            df_in[c] = defaults.get(c, np.nan) if use_defaults else np.nan

    # 1) Preprocessing
    if df_in["refurb_new"].dtype == "object" or str(df_in["refurb_new"].dtype) == "category":
        df_in["refurb_new"] = df_in["refurb_new"].map({"N": 0, "R": 1}).fillna(-1).astype("int8")
    else:
        df_in["refurb_new"] = pd.to_numeric(df_in["refurb_new"], errors="coerce").fillna(-1).astype("int8")

    num_raw_cols = [c for c in set(base_36 + ["rev_Mean", "actvsubs"]) if c not in cat_cols and c != "refurb_new"]
    for c in num_raw_cols:
        df_in[c] = pd.to_numeric(df_in[c], errors="coerce").astype("float32")

    df_in.loc[df_in["eqpdays"] < 0, "eqpdays"] = np.nan
    df_in.loc[df_in["hnd_price"] <= 0, "hnd_price"] = np.nan

    # 2) Feature Engineering
    df_in["missing_count"] = df_in[base_36].isnull().sum(axis=1).astype("float32")
    df_in["hnd_price_isna"] = df_in["hnd_price"].isnull().astype("float32")
    df_in["old_device_flag"] = np.where(df_in["eqpdays"].notna(), (df_in["eqpdays"] > 365).astype("float32"), np.nan).astype("float32")
    df_in["sharp_usage_drop"] = np.where(df_in["change_mou"].notna(), (df_in["change_mou"] < -50).astype("float32"), np.nan).astype("float32")
    df_in["old_eqp_and_drop"] = np.where(df_in["eqpdays"].notna() & df_in["change_mou"].notna(), ((df_in["eqpdays"] > 365) & (df_in["change_mou"] < 0)).astype("float32"), np.nan).astype("float32")
    df_in["voice_share_of_mou"] = np.where(df_in["mou_cvce_Mean"].notna() & df_in["mou_Mean"].notna(), df_in["mou_cvce_Mean"] / (df_in["mou_Mean"].abs() + 1.0), np.nan).astype("float32")
    df_in["has_spending_limit"] = (df_in["asl_flag"].astype(str).str.strip() == "Y").astype("float32")

    df_in["fail_call_rate"] = (df_in["drop_blk_Mean"] / df_in["attempt_Mean"].where(df_in["attempt_Mean"] > 0, np.nan)).astype("float32")
    df_in["call_completion_rate"] = (df_in["complete_Mean"] / df_in["attempt_Mean"].where(df_in["attempt_Mean"] > 0, np.nan)).astype("float32")
    df_in["mou_change_intensity"] = (df_in["change_mou"] / df_in["mou_Mean"].abs().where(df_in["mou_Mean"].abs() > 0, np.nan)).astype("float32")
    df_in["rev_change_intensity"] = (df_in["change_rev"] / (df_in["totmrc_Mean"].abs() + df_in["avgrev"].abs()).where((df_in["totmrc_Mean"].abs() + df_in["avgrev"].abs()) > 0, np.nan)).astype("float32")
    df_in["overage_to_base_ratio"] = (df_in["ovrrev_Mean"] / df_in["totmrc_Mean"].abs().where(df_in["totmrc_Mean"].abs() > 0, np.nan)).astype("float32")
    df_in["rev_recent_vs_6m_ratio"] = (df_in["avgrev"] / df_in["avg6rev"].abs().where(df_in["avg6rev"].abs() > 0, np.nan)).astype("float32")
    df_in["mou_3m_vs_life_ratio"] = (df_in["avg3mou"] / df_in["avgmou"].abs().where(df_in["avgmou"].abs() > 0, np.nan)).astype("float32")
    df_in["equip_age_share_of_tenure"] = (df_in["eqpdays"] / (df_in["months"] * 30.0).where((df_in["months"] * 30.0) > 0, np.nan)).astype("float32")
    df_in["rev_to_totmrc_ratio"] = (df_in["rev_Mean"] / df_in["totmrc_Mean"].abs().where(df_in["totmrc_Mean"].abs() > 0, np.nan)).astype("float32")
    df_in["active_sub_share"] = (df_in["actvsubs"] / df_in["uniqsubs"].where(df_in["uniqsubs"] > 0, np.nan)).astype("float32")
    df_in["mou_trend_diff"] = (df_in["avg3mou"] - df_in["avgmou"]).astype("float32")
    df_in["rev_trend_diff"] = (df_in["avgrev"] - df_in["avg6rev"]).astype("float32")
    df_in["mou_periods_std"] = df_in[["mou_Mean", "avg3mou", "avgmou"]].std(axis=1).astype("float32")

    # 3) توحيد الأعمدة الفئوية بنفس CategoricalDtype بتاع التدريب
    for c in cat_cols:
        cats = cat_categories[c]
        s = df_in[c].fillna("Missing").astype(str).str.strip()
        s = s.replace({"nan": "Missing", "<NA>": "Missing", "None": "Missing", "": "Missing"})
        if "Missing" in cats:
            s = s.where(s.isin(cats), "Missing")
        df_in[c] = pd.Categorical(s, categories=cats)

    # 4) اختيار أعمدة الموديل + إضافة Target Encoding
    X_pred = df_in[bundle["feature_cols"]].copy()
    for col, mapping in bundle["te_maps"].items():
        if col in X_pred.columns:
            X_pred[f"{col}_te"] = X_pred[col].astype(str).map(mapping).fillna(bundle["global_mean"]).astype("float32")

    # 5) توقع الـ 15 موديل والدمج بالأوزان
    lgb_p = np.mean([m.predict_proba(X_pred)[:, 1] for m in bundle["lgb_models"]], axis=0)
    xgb_p = np.mean([m.predict_proba(X_pred)[:, 1] for m in bundle["xgb_models"]], axis=0)

    X_cb = X_pred.copy()
    for c in cat_cols:
        X_cb[c] = X_cb[c].astype(str)
    cb_p = np.mean([m.predict_proba(X_cb)[:, 1] for m in bundle["cb_models"]], axis=0)

    w = bundle["weights"]
    return w["lgb"] * lgb_p + w["cb"] * cb_p + w["xgb"] * xgb_p

def predict_and_recommend(raw_input_df: pd.DataFrame, bundle: dict, use_defaults: bool = True) -> pd.DataFrame:
    """ترجع جدول جاهز للعرض في Streamlit فيه الاحتمال ومستوى الخطورة والعرض المقترح."""
    probs = predict_churn_probability(raw_input_df, bundle, use_defaults=use_defaults)
    ovr = _safe_series(raw_input_df, "ovrrev_Mean", 0.0)
    drp = _safe_series(raw_input_df, "drop_blk_Mean", 0.0)
    cc = _safe_series(raw_input_df, "custcare_Mean", 0.0)
    chg = _safe_series(raw_input_df, "change_mou", 0.0)

    segments = np.select(
        [ovr > 5.0, (drp > 12.0) | (cc >= 3.0), chg < -50.0],
        [
            "1. Overage-Driven (Plan Upgrade)",
            "2. Service/Network Friction (Priority FCR)",
            "3. Usage-Drop Alert (Bonus Minutes)",
        ],
        default="4. Handset Upgrade Window (Device Subsidy)",
    )
    costs = [bundle["segment_costs"][s] for s in segments]
    risk = np.where(probs >= bundle["top20_prob_threshold"], "High Risk (Top 20%)", "Standard Risk")

    return pd.DataFrame({
        "churn_probability": np.round(probs, 4),
        "risk_tier": risk,
        "recommended_segment": segments,
        "est_offer_cost_usd": costs,
    })
