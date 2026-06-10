# Lead Conversion Prediction API

## Project Overview

This project predicts whether a SaaS lead will convert to a customer using historical lead attributes and behavioral interaction data. It includes exploratory analysis, a trained ML model, and a FastAPI service for real-time predictions and explanations.

## Problem Statement

A growing SaaS company needs to prioritize high-intent leads. This solution analyzes ~2,000 leads and ~40,000 interaction events to forecast conversion probability and explain key engagement signals.

## Dataset Description

| File | Records | Description |
|------|---------|-------------|
| `leads.csv` | ~2,045 | Lead firmographics: source, campaign, industry, company size, segment, job role, location, created date |
| `interactions.csv` | ~40,000 | Behavioral logs: page views, events, sessions, funnel stage, form completions, engagement metrics |

**Conversion target**: The raw CSVs do not include a `converted` column. The binary label is **derived** during training from interaction signals (demo requests, form completions at Decision funnel stage). See `analysis.md` and `utils.py` for details.

> **Note:** Data files are not committed to Git. After cloning, place `leads.csv` and `interactions.csv` in the `data/` folder before running `train.py`.

## Approach & Methodology

1. **EDA** — Analyzed lead sources, engagement patterns, behavioral segments, and temporal trends (`analysis.md`)
2. **Data Cleaning** — Deduplicated leads, removed future timestamps, imputed missing values, capped IQR outliers
3. **Feature Engineering** — Built 31 data-driven features from real `event_name`, `funnel_stage`, `cta_type`, and firmographic columns (no spec placeholders)
4. **Phase 1 Training** — Trained Logistic Regression, Random Forest, and XGBoost on all features
5. **Feature Selection** — Used Random Forest importances to select top 8 features
6. **Phase 2 Training** — Retrained all three models on top 8 features and compared accuracy/F1 vs full model
7. **Model Selection** — Picked the top-8 model with the highest **F1 score** (not accuracy); Logistic Regression wins on F1 due to higher recall
8. **Deployment** — Saved top-8 Logistic Regression + scaler to `model.pkl`; exposed via FastAPI `/predict` and `/explain` (thresholds in `config.py`)

## Setup Instructions

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate

pip install -r requirements.txt
```

## How to Run Training

```bash
python train.py
```

**Outputs:**
- `model.pkl` — Logistic Regression model, `StandardScaler`, and top-8 feature column list
- `outputs/model_metrics.json` — Full vs top-8 comparison for all models
- `outputs/feature_importance.png` — Random Forest feature importances
- `outputs/top_features.json` — Selected top 8 features

To regenerate EDA plots and `analysis.md` inputs:

```bash
python eda.py
```

## Model Performance Results

### Deployed Model — Top 8 Features (Logistic Regression)

| Metric | Score |
|--------|-------|
| Accuracy | 0.840 |
| F1 Score | 0.730 |
| AUC-ROC | 0.900 |
| Precision | 0.603 |
| Recall | 0.926 |

**Input features** (selected by Random Forest importance):

| # | Feature | Description |
|---|---------|-------------|
| 1 | `evaluation_events` | Interactions at Evaluation funnel stage |
| 2 | `time_spent_minutes` | Total time on site (minutes) |
| 3 | `return_visits` | Return-visitor interaction count |
| 4 | `max_session_duration` | Longest session (seconds) |
| 5 | `total_interactions` | Total interaction count |
| 6 | `avg_session_duration` | Mean session duration (seconds) |
| 7 | `session_count` | Number of unique sessions |
| 8 | `contact_form_submits` | Contact form submission count |

### Comparison: Full (31) vs Top 8 Features

| Model | Full Accuracy | Top-8 Accuracy | Δ Accuracy | Top-8 F1 |
|-------|---------------|----------------|------------|----------|
| Logistic Regression | 0.857 | 0.840 | -0.017 | **0.730** |
| Random Forest | 0.874 | 0.844 | -0.030 | 0.696 |
| XGBoost | 0.909 | 0.857 | -0.052 | 0.721 |

**Why Logistic Regression over XGBoost?** On the top-8 feature set, XGBoost has higher accuracy (85.7% vs 84.0%) but Logistic Regression has the best **F1** (0.730 vs 0.721) and **recall** (92.6% vs 79.0%). For lead prioritization, catching more likely converters matters more than raw accuracy. `train.py` selects the deployed model by F1 among top-8 candidates.

**Accuracy trade-off vs best overall model:** Full 31-feature XGBoost reaches 90.9% accuracy; the deployed top-8 Logistic Regression is 84.0% — a **~7%** gap accepted for a simpler 8-field API.

## How to Run the API

```bash
uvicorn app:app --reload
```

Interactive API docs: http://127.0.0.1:8000/docs

If port 8000 is in use on Windows, either stop the conflicting process or use another port:

```bash
uvicorn app:app --reload --port 8000
```

## API Documentation

### `GET /` — Health Check

```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_name": "logistic_regression",
  "features": [
    "evaluation_events", "time_spent_minutes", "return_visits",
    "max_session_duration", "total_interactions", "avg_session_duration",
    "session_count", "contact_form_submits"
  ],
  "endpoints": ["/predict", "/explain", "/docs"]
}
```

### `POST /predict` — Conversion Prediction

**Request** (exactly 8 features — all required):
```json
{
  "evaluation_events": 5,
  "time_spent_minutes": 45.0,
  "return_visits": 3,
  "max_session_duration": 600.0,
  "total_interactions": 14,
  "avg_session_duration": 200.0,
  "session_count": 4,
  "contact_form_submits": 1,
  "lead_id": "LEAD-00123"
}
```

**Response:**
```json
{
  "lead_id": "LEAD-00123",
  "conversion_probability": 0.85,
  "confidence": "high",
  "risk_level": "low"
}
```

| Field | Description |
|-------|-------------|
| `conversion_probability` | Model-predicted probability (0–1) |
| `confidence` | `high` (≥0.7), `medium` (≥0.4), `low` (<0.4) — thresholds in `config.py` |
| `risk_level` | Sales risk: `low` / `medium` / `high` — thresholds in `config.py` |

Invalid requests return HTTP 422 with field-level validation errors (Pydantic).

### `POST /explain` — Prediction Explanation

**Request:**
```json
{
  "conversion_probability": 0.85,
  "evaluation_events": 5,
  "session_count": 4,
  "total_interactions": 14,
  "contact_form_submits": 1,
  "return_visits": 3,
  "time_spent_minutes": 45
}
```

**Response:**
```json
{
  "summary": "This lead demonstrates high purchase intent. Key signals include: submitted a contact form, reached evaluation-stage funnel steps, returned for multiple sessions, explored extensively across the site, spent significant time on site. Engagement metrics indicate strong product interest."
}
```

### Example cURL

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"evaluation_events":5,"time_spent_minutes":45,"return_visits":3,"max_session_duration":600,"total_interactions":14,"avg_session_duration":200,"session_count":4,"contact_form_submits":1}'
```

## Key Findings

- LinkedIn leads convert at 30.7% vs Instagram at 8.8%
- High Intent segment converts at 65.7%; Window Shoppers at 0.3%
- Pricing page views and demo requests are the strongest engagement predictors
- Enterprise accounts convert 3× more than Small companies
- Multi-session leads convert at roughly 2× the rate of single-session leads

## Limitations & Future Work

- Conversion label is derived from behavioral signals rather than an explicit field in the raw data
- `demo_requests` is excluded from training features to reduce label leakage (used only for target creation)
- Deployed model uses only top-8 numeric features (~7% accuracy trade-off vs full 31-feature XGBoost; ~1.7% vs top-8 XGBoost, offset by higher F1/recall)
- API uses rule-based explanations; LLM integration (OpenAI/Gemini) would add richer narratives
- No online learning or model drift detection in production


