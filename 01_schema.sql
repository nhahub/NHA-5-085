-- ============================================================================
-- Project: Telecom Customer Churn Analysis & Retention Strategy (DEPI Round 5)
-- Script:  01_schema.sql
-- Purpose: Create relational database, tables, constraints, and indexes
-- ============================================================================

CREATE DATABASE IF NOT EXISTS telecom_churn_db
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE telecom_churn_db;

-- Drop child table first if re-running the script
DROP TABLE IF EXISTS usage_records;
DROP TABLE IF EXISTS clients;

-- ============================================================================
-- Table 1: clients (Source: Client.csv - 50 Columns)
-- Holds subscriber demographics, handset/device profile, and lifetime aggregates
-- ============================================================================
CREATE TABLE clients (
    Customer_ID       INT NOT NULL,
    uniqsubs          INT NULL,
    actvsubs          INT NULL,
    new_cell          VARCHAR(10) NULL,
    crclscod          VARCHAR(10) NULL,
    asl_flag          VARCHAR(10) NULL,
    totcalls          INT NULL,
    totmou            DOUBLE NULL,
    totrev            DOUBLE NULL,
    adjrev            DOUBLE NULL,
    adjmou            DOUBLE NULL,
    adjqty            INT NULL,
    avgrev            DOUBLE NULL,
    avgmou            DOUBLE NULL,
    avgqty            DOUBLE NULL,
    avg3mou           INT NULL,
    avg3qty           INT NULL,
    avg3rev           INT NULL,
    avg6mou           INT NULL,
    avg6qty           INT NULL,
    avg6rev           INT NULL,
    prizm_social_one  VARCHAR(10) NULL,
    area              VARCHAR(100) NULL,
    dualband          VARCHAR(10) NULL,
    refurb_new        VARCHAR(10) NULL,
    hnd_price         DOUBLE NULL,
    phones            INT NULL,
    models            INT NULL,
    hnd_webcap        VARCHAR(20) NULL,
    truck             TINYINT NULL,
    rv                TINYINT NULL,
    ownrent           VARCHAR(10) NULL,
    lor               INT NULL,
    dwlltype          VARCHAR(10) NULL,
    marital           VARCHAR(10) NULL,
    adults            INT NULL,
    infobase          VARCHAR(10) NULL,
    income            INT NULL,
    numbcars          INT NULL,
    HHstatin          VARCHAR(10) NULL,
    dwllsize          VARCHAR(10) NULL,
    forgntvl          TINYINT NULL,
    ethnic            VARCHAR(10) NULL,
    kid0_2            VARCHAR(10) NULL,
    kid3_5            VARCHAR(10) NULL,
    kid6_10           VARCHAR(10) NULL,
    kid11_15          VARCHAR(10) NULL,
    kid16_17          VARCHAR(10) NULL,
    creditcd          VARCHAR(10) NULL,
    eqpdays           INT NULL,

    CONSTRAINT pk_clients PRIMARY KEY (Customer_ID),
    INDEX idx_clients_eqpdays (eqpdays),
    INDEX idx_clients_area (area),
    INDEX idx_clients_crclscod (crclscod)
) ENGINE=InnoDB;

-- ============================================================================
-- Table 2: usage_records (Source: Record.csv - 51 Columns)
-- Holds longitudinal monthly usage metrics, call quality signals, and target churn
-- ============================================================================
CREATE TABLE usage_records (
    Customer_ID       INT NOT NULL,
    rev_Mean          DOUBLE NULL,
    mou_Mean          DOUBLE NULL,
    totmrc_Mean       DOUBLE NULL,
    da_Mean           DOUBLE NULL,
    ovrmou_Mean       DOUBLE NULL,
    ovrrev_Mean       DOUBLE NULL,
    vceovr_Mean       DOUBLE NULL,
    datovr_Mean       DOUBLE NULL,
    roam_Mean         DOUBLE NULL,
    change_mou        DOUBLE NULL,
    change_rev        DOUBLE NULL,
    drop_vce_Mean     DOUBLE NULL,
    drop_dat_Mean     DOUBLE NULL,
    blck_vce_Mean     DOUBLE NULL,
    blck_dat_Mean     DOUBLE NULL,
    unan_vce_Mean     DOUBLE NULL,
    unan_dat_Mean     DOUBLE NULL,
    plcd_vce_Mean     DOUBLE NULL,
    plcd_dat_Mean     DOUBLE NULL,
    recv_vce_Mean     DOUBLE NULL,
    recv_sms_Mean     DOUBLE NULL,
    comp_vce_Mean     DOUBLE NULL,
    comp_dat_Mean     DOUBLE NULL,
    custcare_Mean     DOUBLE NULL,
    ccrndmou_Mean     DOUBLE NULL,
    cc_mou_Mean       DOUBLE NULL,
    inonemin_Mean     DOUBLE NULL,
    threeway_Mean     DOUBLE NULL,
    mou_cvce_Mean     DOUBLE NULL,
    mou_cdat_Mean     DOUBLE NULL,
    mou_rvce_Mean     DOUBLE NULL,
    owylis_vce_Mean   DOUBLE NULL,
    mouowylisv_Mean   DOUBLE NULL,
    iwylis_vce_Mean   DOUBLE NULL,
    mouiwylisv_Mean   DOUBLE NULL,
    peak_vce_Mean     DOUBLE NULL,
    peak_dat_Mean     DOUBLE NULL,
    mou_peav_Mean     DOUBLE NULL,
    mou_pead_Mean     DOUBLE NULL,
    opk_vce_Mean      DOUBLE NULL,
    opk_dat_Mean      DOUBLE NULL,
    mou_opkv_Mean     DOUBLE NULL,
    mou_opkd_Mean     DOUBLE NULL,
    drop_blk_Mean     DOUBLE NULL,
    attempt_Mean      DOUBLE NULL,
    complete_Mean     DOUBLE NULL,
    callfwdv_Mean     DOUBLE NULL,
    callwait_Mean     DOUBLE NULL,
    churn             TINYINT NOT NULL,
    months            INT NULL,

    CONSTRAINT pk_usage_records PRIMARY KEY (Customer_ID),
    CONSTRAINT fk_usage_client FOREIGN KEY (Customer_ID)
        REFERENCES clients (Customer_ID)
        ON DELETE CASCADE
        ON UPDATE CASCADE,
    INDEX idx_usage_churn (churn),
    INDEX idx_usage_rev_mean (rev_Mean),
    INDEX idx_usage_months (months)
) ENGINE=InnoDB;