# Telecom Churn Intelligence

A Streamlit application for telecom customer churn-risk assessment and retention decision support. The application uses a saved 15-model ensemble bundle, a customer dataset, and a prediction helper that applies the preprocessing and feature-engineering logic expected by the trained models.

> **Project documentation note:** This README describes the supplied project files and the selected updated Streamlit application. Where the supplied files do not prove an implementation detail (for example, the upstream MySQL ELT jobs or the training procedure), that limitation is stated rather than assumed.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Main Features](#main-features)
- [System Architecture](#system-architecture)
- [Project Structure](#project-structure)
- [Technology Stack](#technology-stack)
- [Data Files](#data-files)
- [Prediction Pipeline](#prediction-pipeline)
- [Retention Segmentation](#retention-segmentation)
- [Streamlit Application](#streamlit-application)
- [Installation](#installation)
- [Running the Application](#running-the-application)
- [Configuration and Data Expectations](#configuration-and-data-expectations)
- [Troubleshooting](#troubleshooting)
- [Limitations and Future Improvements](#limitations-and-future-improvements)

---

## Project Overview

Telecom Churn Intelligence provides a user interface for exploring customer churn risk and supporting retention decisions.

The application has three workspaces:

1. **Customer Lookup** — evaluates an existing customer selected by ID.
2. **What-If Simulator** — accepts a hypothetical customer profile and estimates its churn probability.
3. **Top 20% Retention Targets** — displays a prepared high-risk campaign-target dataset, allows segment filtering, and exports the filtered records to CSV.

The prediction logic is implemented in `predict_helper.py`. It uses the model objects and metadata stored in `telecom_churn_bundle.joblib`.

## Main Features

- Dark navy enterprise-style Streamlit interface.
- KPI cards for subscriber count, churn rate, average monthly revenue, and ensemble information.
- Customer lookup by manually entered ID or a quick sample dropdown.
- Churn probability and risk-tier display.
- Customer-level retention segment and estimated offer cost.
- What-if simulation using adjustable customer attributes.
- Top-20% campaign-target table with segment filtering.
- CSV export of the filtered campaign-target list.
- Cached model bundle and data loading using Streamlit caching.

## System Architecture

### High-level application flow

```mermaid
flowchart TD
    A[Project files] --> B[Streamlit app.py]
    B --> C[Load model bundle]
    C --> D[predict_helper.py]
    E[Customer Parquet dataset] --> B
    F[Top 20 segments Parquet] --> B
    B --> G{Selected workspace}
    G --> H[Customer Lookup]
    G --> I[What-If Simulator]
    G --> J[Top 20% Retention Targets]
    H --> D
    I --> D
    D --> K[15-model ensemble prediction]
    K --> L[Churn probability]
    L --> M[Risk tier and retention segment]
    M --> N[Estimated offer cost and recommendation]
    N --> O[Streamlit results]
    J --> P[Filtered campaign table]
    P --> Q[CSV download]
```

### Model ensemble

The supplied `predict_helper.py` computes predictions from three model families:

- LightGBM: predictions averaged across the models in `bundle["lgb_models"]`.
- CatBoost: predictions averaged across the models in `bundle["cb_models"]`.
- XGBoost: predictions averaged across the models in `bundle["xgb_models"]`.

The three family-level probabilities are combined using the weights stored in `bundle["weights"]`.

The handoff and application describe this as a **15-model ensemble: 5 LightGBM + 5 CatBoost + 5 XGBoost**. The actual model objects and metadata are stored in `telecom_churn_bundle.joblib`; the helper accesses them through bundle keys.

The application sidebar displays the architecture label `MySQL ELT → 15-Model Ensemble → Streamlit`. The supplied ZIP contains no SQL scripts or ELT implementation files, so the upstream MySQL ingestion/ELT stage is not independently documented here.

## Project Structure

The expected project-root layout is:

```text
Telecom-Churn-Intelligence/
│
├── app.py
├── predict_helper.py
├── telecom_churn_bundle.joblib
├── crm_scored_customers.parquet
├── top20_segments.parquet
├── requirements.txt
└── README.md
```

An optional `ml_churn_master.parquet` file may also be placed in the project root. The application uses it when it exists; otherwise it falls back to `crm_scored_customers.parquet`.

### File descriptions

| File | Purpose |
|---|---|
| `app.py` | Streamlit user interface, workspace navigation, data loading, prediction calls, recommendations, and CSV export. |
| `predict_helper.py` | Loads the model bundle and performs preprocessing, feature engineering, prediction, risk classification, and segment assignment. |
| `telecom_churn_bundle.joblib` | Serialized model bundle containing model objects, feature metadata, mappings, weights, thresholds, defaults, and segment costs used by the helper. |
| `crm_scored_customers.parquet` | Customer-level Parquet dataset used by the application when the optional master dataset is absent. |
| `top20_segments.parquet` | Prepared high-risk retention-target dataset displayed in the third workspace. |
| `requirements.txt` | Python package dependencies. |
| `README.md` | Project documentation. |

## Technology Stack

| Technology | Role |
|---|---|
| Python | Application and prediction logic |
| Streamlit | Interactive web application |
| Pandas | Tabular data handling |
| NumPy | Numerical operations and prediction aggregation |
| Joblib | Loading the serialized model bundle |
| Scikit-learn | Machine-learning ecosystem dependency |
| LightGBM | Ensemble model family |
| CatBoost | Ensemble model family |
| XGBoost | Ensemble model family |
| PyArrow | Parquet file support |
| Matplotlib | Listed project dependency; no chart is currently rendered by the supplied `app.py` code |

The exact package requirements are listed in `requirements.txt`.

## Data Files

### Customer dataset

The application loads customer data using this priority:

1. `ml_churn_master.parquet`, if it exists in the project root.
2. `crm_scored_customers.parquet`, otherwise.

The selected dataset is expected to provide the fields used by the interface, including:

- `Customer_ID` — customer identifier used by Customer Lookup.
- `churn` — used to calculate the overall churn-rate KPI when available.
- `rev_Mean` or `avgrev` — used for the average monthly revenue KPI.
- Customer input attributes consumed by `predict_helper.py`, such as `eqpdays`, `months`, `avgrev`, `mou_Mean`, `change_mou`, `ovrrev_Mean`, `drop_blk_Mean`, and `custcare_Mean`.

The helper also expects the model's base feature columns and categorical metadata to be present in the model bundle. Missing input fields may be filled from the bundle's `default_values` when `use_defaults=True`.

### Top-20 campaign dataset

`top20_segments.parquet` is optional for starting the application, but it is required to populate the third workspace.

The supplied UI uses these fields when available:

- `churn_probability`
- `est_offer_cost_usd`
- `recommended_segment`

If the file is absent or empty, the application displays a warning instead of the campaign table.

## Prediction Pipeline

The prediction workflow is implemented in `predict_helper.py`.

### 1. Load the bundle

`load_bundle()` loads `telecom_churn_bundle.joblib` and returns the stored bundle dictionary.

The Streamlit app caches this object with `st.cache_resource`.

### 2. Prepare the input

`predict_churn_probability()` copies the supplied customer DataFrame and reads metadata from the bundle, including:

- `base_36_cols`
- `cat_cols`
- `cat_categories`
- `default_values`
- `feature_cols`
- `te_maps`
- `global_mean`
- `lgb_models`
- `cb_models`
- `xgb_models`
- `weights`

When `use_defaults=True`, missing expected raw fields are filled using the bundle's defaults where available.

### 3. Preprocessing

The helper:

- Converts `refurb_new` into a numeric representation (`N` → `0`, `R` → `1`); numeric input is also handled.
- Converts applicable numeric raw columns to numeric values.
- Treats negative `eqpdays` values as missing.
- Treats non-positive `hnd_price` values as missing.

### 4. Feature engineering

The helper derives additional fields from the raw customer attributes. These include:

- `missing_count`
- `hnd_price_isna`
- `old_device_flag`
- `sharp_usage_drop`
- `old_eqp_and_drop`
- `voice_share_of_mou`
- `has_spending_limit`
- `fail_call_rate`
- `call_completion_rate`
- `mou_change_intensity`
- `rev_change_intensity`
- `overage_to_base_ratio`
- `rev_recent_vs_6m_ratio`
- `mou_3m_vs_life_ratio`
- `equip_age_share_of_tenure`
- `rev_to_totmrc_ratio`
- `active_sub_share`
- `mou_trend_diff`
- `rev_trend_diff`
- `mou_periods_std`

These engineered fields are calculated by the formulas implemented in `predict_helper.py`. Division operations use missing values where the denominator is zero or otherwise invalid.

### 5. Categorical alignment and target encoding

For each categorical feature, the helper:

- Uses the category list stored in `cat_categories`.
- Replaces missing-like values with `Missing`.
- Maps values outside the known category list to `Missing` when that category is supported.
- Converts the column to a pandas categorical dtype using the stored categories.

The helper then selects `bundle["feature_cols"]` and applies the stored target-encoding maps in `bundle["te_maps"]`. Unmapped values fall back to `bundle["global_mean"]`.

### 6. Ensemble prediction

The helper averages model probabilities within each family, then combines the family probabilities using the stored weights:

```text
Final probability =
    weights["lgb"] × LightGBM average
  + weights["cb"]  × CatBoost average
  + weights["xgb"] × XGBoost average
```

The resulting value is the estimated churn probability for each input row.

### 7. Risk and recommendation output

`predict_and_recommend()` returns a DataFrame containing:

| Output field | Meaning |
|---|---|
| `churn_probability` | Predicted churn probability, rounded to four decimal places. |
| `risk_tier` | `High Risk (Top 20%)` when the probability meets or exceeds the bundle threshold; otherwise `Standard Risk`. |
| `recommended_segment` | Retention segment assigned by the helper's rule-based conditions. |
| `est_offer_cost_usd` | Estimated offer cost retrieved from `bundle["segment_costs"]`. |

The threshold is read from `bundle["top20_prob_threshold"]`.

## Retention Segmentation

The helper assigns one of four segments using the following ordered conditions:

| Priority | Condition | Segment |
|---|---|---|
| 1 | `ovrrev_Mean > 5.0` | `1. Overage-Driven (Plan Upgrade)` |
| 2 | `drop_blk_Mean > 12.0` **or** `custcare_Mean >= 3.0` | `2. Service/Network Friction (Priority FCR)` |
| 3 | `change_mou < -50.0` | `3. Usage-Drop Alert (Bonus Minutes)` |
| 4 | None of the above | `4. Handset Upgrade Window (Device Subsidy)` |

Because the conditions are evaluated in order, a customer matching an earlier condition is assigned that segment even if a later condition also matches.

The Streamlit app displays an Arabic explanation and an English campaign title for each segment:

1. **Plan Upgrade & Bundle Optimization** — proposes a larger monthly plan at a preferential price for customers with high overage charges.
2. **Priority Network & Technical Support (FCR)** — proposes proactive technical support and a minutes compensation offer for service/network friction.
3. **Re-Engagement & Bonus Minutes Offer** — proposes a bonus minutes/data offer for a sharp usage decline.
4. **Subsidized Handset Upgrade Offer** — proposes a handset renewal incentive.

For customers with a probability below `0.45` and a risk tier containing `Standard`, the UI shows **Low Risk — Standard Monitoring** and no estimated campaign cost.

Offer costs are read from the bundle. The exact amounts are not hard-coded in the documentation because they depend on the supplied model bundle.

## Streamlit Application

Run the application with the updated `app.py` that imports:

```python
from predict_helper import load_bundle, predict_and_recommend
```

### Dashboard header and KPI cards

The top of the page displays:

- Total Subscribers — number of rows in the loaded customer dataset.
- Overall Churn Rate — mean of the `churn` column when available; otherwise the interface uses the displayed fallback value.
- Avg. Monthly Revenue — mean of `rev_Mean`, or `avgrev` when `rev_Mean` is not available.
- Ensemble Architecture — displays a validation/OOF AUC value from the bundle when one of the supported keys is available (`oof_auc`, `val_auc`, or `roc_auc`); otherwise it displays `15-Model Ensemble`.

The AUC card is populated from stored bundle metadata; it is not recalculated by the Streamlit app.

### Workspace 1: Customer Lookup

Users can:

1. Enter an exact `Customer_ID`, or leave the manual ID as `0`.
2. Select a customer from the quick sample dropdown, which contains up to the first 200 IDs.
3. View the selected customer's prediction and retention recommendation.

The result area displays:

- Churn probability.
- Risk tier.
- Device age.
- Monthly revenue.
- Three-month MOU change.
- A progress bar for the probability.
- The Top-20% high-risk threshold.
- Recommended retention action and estimated offer cost.
- Expandable prediction output and customer features.

If the entered ID does not exist in the dataset, the app displays a not-found message.

### Workspace 2: What-If Simulator

Users can adjust these inputs:

- Device age (days).
- Subscription duration (months).
- Average monthly revenue.
- Current handset price.
- Overage revenue.
- Average monthly minutes.
- Three-month minutes change.
- Dropped/blocked calls mean.
- Customer-care calls mean.

The app builds a one-row DataFrame from these values, calls `predict_and_recommend()`, and displays the predicted churn risk, risk tier, estimated retention budget, and recommendation.

### Workspace 3: Top 20% Retention Targets

When `top20_segments.parquet` is available, this workspace displays:

- Number of targeted high-risk subscribers.
- Total campaign budget, when the offer-cost column exists.
- Average churn probability, when the probability column exists.
- A campaign-segment filter, when the segment column exists.
- Up to 500 rows of the filtered target table.
- A CSV download of the complete filtered DataFrame.

The exported file is named:

```text
top20_retention_campaign_targets.csv
```

## Installation

### Prerequisites

- Python installed on the computer.
- The project files extracted into one folder.
- Access to a terminal or command prompt.

### 1. Extract the project

Extract the ZIP archive and open a terminal in the folder containing `app.py`, `predict_helper.py`, and the model/data files.

### 2. Create a virtual environment (recommended)

**Windows:**

```bash
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The supplied `requirements.txt` specifies:

```text
streamlit
pandas==2.2.3
numpy==2.4.6
scikit-learn==1.6.1
lightgbm==4.6.0
catboost==1.2.10
xgboost==3.4.1
matplotlib==3.10.0
joblib==1.6.0
pyarrow==23.0.1
```

## Running the Application

Start Streamlit from the project directory:

```bash
streamlit run app.py
```

Streamlit will print a local URL in the terminal. Open that URL in a browser.

Make sure the following required files are in the project root before starting:

- `app.py`
- `predict_helper.py`
- `telecom_churn_bundle.joblib`
- `crm_scored_customers.parquet` (or the optional `ml_churn_master.parquet`)

For the Top 20% Retention Targets workspace, also include:

- `top20_segments.parquet`

## Configuration and Data Expectations

- The application uses relative file paths, so run it from the project root or update the paths in `app.py`.
- The model bundle and prediction helper must come from the same compatible project version. The helper relies on specific dictionary keys and model metadata stored in the bundle.
- The customer dataset must contain `Customer_ID` for the lookup workspace.
- The KPI calculations use `churn` and `rev_Mean`/`avgrev` when available.
- The prediction helper expects the bundle's base feature definitions and category metadata. Missing supported input fields can be populated from `default_values` when `use_defaults=True`.
- The optional master dataset takes precedence over the CRM-scored dataset if both exist.
- Streamlit caches the loaded bundle and data. After replacing a model or dataset during development, clear Streamlit's cache or restart the app so that the new files are loaded.

## Troubleshooting

### `ModuleNotFoundError`

Activate the project's virtual environment and install the dependencies:

```bash
pip install -r requirements.txt
```

### Parquet engine error

Confirm that PyArrow is installed:

```bash
pip install pyarrow==23.0.1
```

### Model bundle not found

Confirm that `telecom_churn_bundle.joblib` is in the same directory from which Streamlit is launched.

### Customer dataset not found

The application first checks for `ml_churn_master.parquet`, then loads `crm_scored_customers.parquet`. Make sure at least the fallback CRM-scored file exists.

### Top-20 workspace shows a warning

Check that `top20_segments.parquet` exists in the project root and contains records.

### Customer ID not found

Verify that the entered ID exists in the loaded dataset and that the dataset contains a `Customer_ID` column.

### Model prediction errors

Check that:

- `predict_helper.py` and `telecom_churn_bundle.joblib` belong to the same model release.
- The bundle contains the keys required by the helper.
- The installed versions of LightGBM, CatBoost, XGBoost, scikit-learn, NumPy, and Pandas are compatible with the serialized model objects.
- The input data can be aligned to the feature definitions stored in the bundle.

## Limitations and Future Improvements

The current supplied application provides prediction and rule-based retention decision support. The following are potential future improvements, not claims about features already implemented:

- Add automated tests for input preparation, prediction output, segment assignment, and missing-file handling.
- Add model monitoring and drift reporting.
- Add model evaluation details and explainability views if the required evaluation artifacts are available.
- Add database connection and ELT scripts if the MySQL pipeline is part of the intended deployment.
- Add authentication and role-based access for production use.
- Add pagination or server-side filtering for large campaign-target tables.
- Add automated validation for required columns and bundle metadata before rendering the workspaces.
- Add a deployment guide for a hosted Streamlit environment.

### Important implementation and security notes

- The application loads a Joblib file. Only load `telecom_churn_bundle.joblib` from a trusted source because deserializing untrusted Joblib/pickle files can execute code.
- The UI imports the Inter font from Google Fonts. An internet connection may be required for that external font to load; the application logic does not depend on the font.
- The actual upstream SQL/ELT code, training scripts, raw source-data provenance, and complete model evaluation report were not included in the supplied ZIP. They should be documented separately if they are part of the wider project.

---

## Project Status

This README documents the updated three-workspace Streamlit application and the supplied model-inference bundle interface. Before a release, verify the project locally using the exact final `app.py`, `predict_helper.py`, model bundle, and Parquet datasets together.
