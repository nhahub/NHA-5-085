USE telecom_churn_db;

-- 1. Master Analytical View for Machine Learning & BI
CREATE OR REPLACE VIEW vw_ml_churn_master AS
SELECT 
    u.Customer_ID,
    u.churn,
    u.months,

    -- Usage & Billing Metrics from usage_records
    CASE WHEN u.rev_Mean < 0 THEN 0 ELSE COALESCE(u.rev_Mean, 0) END AS rev_Mean,
    COALESCE(u.mou_Mean, 0) AS mou_Mean,
    COALESCE(u.totmrc_Mean, 0) AS totmrc_Mean,
    COALESCE(u.da_Mean, 0) AS da_Mean,
    COALESCE(u.ovrmou_Mean, 0) AS ovrmou_Mean,
    COALESCE(u.ovrrev_Mean, 0) AS ovrrev_Mean,
    COALESCE(u.vceovr_Mean, 0) AS vceovr_Mean,
    COALESCE(u.datovr_Mean, 0) AS datovr_Mean,
    COALESCE(u.roam_Mean, 0) AS roam_Mean,
    COALESCE(u.change_mou, 0) AS change_mou,
    COALESCE(u.change_rev, 0) AS change_rev,
    COALESCE(u.drop_vce_Mean, 0) AS drop_vce_Mean,
    COALESCE(u.drop_dat_Mean, 0) AS drop_dat_Mean,
    COALESCE(u.blck_vce_Mean, 0) AS blck_vce_Mean,
    COALESCE(u.blck_dat_Mean, 0) AS blck_dat_Mean,
    COALESCE(u.unan_vce_Mean, 0) AS unan_vce_Mean,
    COALESCE(u.unan_dat_Mean, 0) AS unan_dat_Mean,
    COALESCE(u.plcd_vce_Mean, 0) AS plcd_vce_Mean,
    COALESCE(u.plcd_dat_Mean, 0) AS plcd_dat_Mean,
    COALESCE(u.recv_vce_Mean, 0) AS recv_vce_Mean,
    COALESCE(u.recv_sms_Mean, 0) AS recv_sms_Mean,
    COALESCE(u.comp_vce_Mean, 0) AS comp_vce_Mean,
    COALESCE(u.comp_dat_Mean, 0) AS comp_dat_Mean,
    COALESCE(u.custcare_Mean, 0) AS custcare_Mean,
    COALESCE(u.ccrndmou_Mean, 0) AS ccrndmou_Mean,
    COALESCE(u.cc_mou_Mean, 0) AS cc_mou_Mean,
    COALESCE(u.inonemin_Mean, 0) AS inonemin_Mean,
    COALESCE(u.threeway_Mean, 0) AS threeway_Mean,
    COALESCE(u.mou_cvce_Mean, 0) AS mou_cvce_Mean,
    COALESCE(u.mou_cdat_Mean, 0) AS mou_cdat_Mean,
    COALESCE(u.mou_rvce_Mean, 0) AS mou_rvce_Mean,
    COALESCE(u.owylis_vce_Mean, 0) AS owylis_vce_Mean,
    COALESCE(u.mouowylisv_Mean, 0) AS mouowylisv_Mean,
    COALESCE(u.iwylis_vce_Mean, 0) AS iwylis_vce_Mean,
    COALESCE(u.mouiwylisv_Mean, 0) AS mouiwylisv_Mean,
    COALESCE(u.peak_vce_Mean, 0) AS peak_vce_Mean,
    COALESCE(u.peak_dat_Mean, 0) AS peak_dat_Mean,
    COALESCE(u.mou_peav_Mean, 0) AS mou_peav_Mean,
    COALESCE(u.mou_pead_Mean, 0) AS mou_pead_Mean,
    COALESCE(u.opk_vce_Mean, 0) AS opk_vce_Mean,
    COALESCE(u.opk_dat_Mean, 0) AS opk_dat_Mean,
    COALESCE(u.mou_opkv_Mean, 0) AS mou_opkv_Mean,
    COALESCE(u.mou_opkd_Mean, 0) AS mou_opkd_Mean,
    COALESCE(u.drop_blk_Mean, 0) AS drop_blk_Mean,
    COALESCE(u.attempt_Mean, 0) AS attempt_Mean,
    COALESCE(u.complete_Mean, 0) AS complete_Mean,
    COALESCE(u.callfwdv_Mean, 0) AS callfwdv_Mean,
    COALESCE(u.callwait_Mean, 0) AS callwait_Mean,

    -- Demographics & Account Attributes from clients (Handling Missing Values)
    COALESCE(c.uniqsubs, 1) AS uniqsubs,
    COALESCE(c.actvsubs, 1) AS actvsubs,
    COALESCE(NULLIF(TRIM(c.new_cell), ''), 'Unknown') AS new_cell,
    COALESCE(NULLIF(TRIM(c.crclscod), ''), 'Unknown') AS crclscod,
    COALESCE(NULLIF(TRIM(c.asl_flag), ''), 'Unknown') AS asl_flag,
    COALESCE(c.totcalls, 0) AS totcalls,
    COALESCE(c.totmou, 0) AS totmou,
    CASE WHEN c.totrev < 0 THEN 0 ELSE COALESCE(c.totrev, 0) END AS totrev,
    COALESCE(c.adjrev, 0) AS adjrev,
    COALESCE(c.adjmou, 0) AS adjmou,
    COALESCE(c.adjqty, 0) AS adjqty,
    COALESCE(c.avgrev, 0) AS avgrev,
    COALESCE(c.avgmou, 0) AS avgmou,
    COALESCE(c.avgqty, 0) AS avgqty,
    COALESCE(c.avg3mou, 0) AS avg3mou,
    COALESCE(c.avg3qty, 0) AS avg3qty,
    COALESCE(c.avg3rev, 0) AS avg3rev,
    COALESCE(c.avg6mou, 0) AS avg6mou,
    COALESCE(c.avg6qty, 0) AS avg6qty,
    COALESCE(c.avg6rev, 0) AS avg6rev,
    COALESCE(NULLIF(TRIM(c.prizm_social_one), ''), 'Unknown') AS prizm_social_one,
    COALESCE(NULLIF(TRIM(c.area), ''), 'Unknown') AS area,
    COALESCE(NULLIF(TRIM(c.dualband), ''), 'Unknown') AS dualband,
    COALESCE(NULLIF(TRIM(c.refurb_new), ''), 'Unknown') AS refurb_new,
    COALESCE(c.hnd_price, 0) AS hnd_price,
    COALESCE(c.phones, 1) AS phones,
    COALESCE(c.models, 1) AS models,
    CASE WHEN c.eqpdays < 0 THEN 0 ELSE COALESCE(c.eqpdays, 0) END AS eqpdays,
    COALESCE(c.truck, 0) AS truck,
    COALESCE(c.rv, 0) AS rv,
    COALESCE(NULLIF(TRIM(c.ownrent), ''), 'Unknown') AS ownrent,
    COALESCE(c.lor, -1) AS lor,
    COALESCE(NULLIF(TRIM(c.dwlltype), ''), 'Unknown') AS dwlltype,
    COALESCE(NULLIF(TRIM(c.marital), ''), 'Unknown') AS marital,
    COALESCE(c.adults, -1) AS adults,
    COALESCE(c.income, -1) AS income,
    COALESCE(c.numbcars, -1) AS numbcars,
    COALESCE(NULLIF(TRIM(c.HHstatin), ''), 'Unknown') AS HHstatin,
    COALESCE(NULLIF(TRIM(c.dwllsize), ''), 'Unknown') AS dwllsize,
    COALESCE(c.forgntvl, 0) AS forgntvl,
    COALESCE(NULLIF(TRIM(c.ethnic), ''), 'Unknown') AS ethnic,
    COALESCE(NULLIF(TRIM(c.kid0_2), ''), 'U') AS kid0_2,
    COALESCE(NULLIF(TRIM(c.kid3_5), ''), 'U') AS kid3_5,
    COALESCE(NULLIF(TRIM(c.kid6_10), ''), 'U') AS kid6_10,
    COALESCE(NULLIF(TRIM(c.kid11_15), ''), 'U') AS kid11_15,
    COALESCE(NULLIF(TRIM(c.kid16_17), ''), 'U') AS kid16_17,
    COALESCE(NULLIF(TRIM(c.creditcd), ''), 'U') AS creditcd,

    -- Engineered Business Ratios
    ROUND(COALESCE(u.drop_vce_Mean, 0) / NULLIF(COALESCE(u.attempt_Mean, 0), 0), 4) AS drop_call_rate,
    ROUND(COALESCE(u.ovrrev_Mean, 0) / NULLIF(COALESCE(u.rev_Mean, 0), 0), 4) AS overage_rev_ratio,
    ROUND(COALESCE(u.mou_Mean, 0) / NULLIF(COALESCE(c.avg6mou, 0), 0), 4) AS usage_trend_6m_ratio
FROM usage_records u
INNER JOIN clients c ON u.Customer_ID = c.Customer_ID;

-- 2. Business Retention Campaign View
CREATE OR REPLACE VIEW vw_retention_campaign_targets AS
SELECT 
    Customer_ID,
    months AS tenure_months,
    eqpdays AS equipment_age_days,
    ROUND(rev_Mean, 2) AS avg_monthly_revenue,
    ROUND(mou_Mean, 1) AS avg_monthly_minutes,
    ROUND(change_mou, 1) AS minutes_change_pct,
    ROUND(drop_vce_Mean, 2) AS avg_dropped_calls,
    CASE 
        WHEN eqpdays > 730 AND change_mou < -15 THEN 'High Priority: Device Upgrade + Usage Drop'
        WHEN eqpdays > 730 THEN 'Medium Priority: Aging Handset (>2 Years)'
        WHEN change_mou < -20 THEN 'High Priority: Sharp Usage Decline'
        ELSE 'Standard Monitoring'
    END AS retention_segment
FROM vw_ml_churn_master
WHERE churn = 0
  AND rev_Mean >= 50
  AND (eqpdays > 730 OR change_mou < -15)
ORDER BY rev_Mean DESC;
