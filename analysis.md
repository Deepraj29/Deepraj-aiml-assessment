# Exploratory Data Analysis — Lead Conversion Prediction

## Data Overview

### Leads Dataset (`leads.csv`)

| Attribute | Value |
|-----------|-------|
| Records | 2,045 |
| Features | 21 |
| Date range | Jan 2026 – Jun 2026 |
| Duplicate `lead_id` rows | 20 |
| Leads with no interactions | 82 |

**Key columns**: `lead_id`, `source`, `campaign`, `industry`, `company_size`, `lead_segment`, `job_role`, `device_type`, `created_at`

**Missing values**:
- `city`: 2.0%
- `annual_revenue_band`: 2.1%
- `browser`, `company_size`: 4.9% each
- All other columns: complete

### Interactions Dataset (`interactions.csv`)

| Attribute | Value |
|-----------|-------|
| Records | 40,000 |
| Features | 36 |
| Unique leads covered | 1,945 |
| Unique sessions | 10,039 |
| Date range | 2026-01-02 to 2026-07-01 |

**Key columns**: `lead_id`, `session_id`, `timestamp`, `page_name`, `page_category`, `event_name`, `funnel_stage`, `form_completed`, `session_duration_seconds`, `scroll_depth_percent`

**Missing values** (highest):
- `form_name`, `form_step`: ~80% (expected — only form events populate these)
- `utm_medium`, `utm_source`: ~19%
- `cta_type`, `referrer_type`: ~17–20%

### Conversion Target (Derived)

Neither dataset includes an explicit `converted` column. Conversion is derived at the lead level:

> A lead is **converted** if they submitted a demo request **OR** completed a form while reaching the Decision funnel stage.

| Metric | Value |
|--------|-------|
| Overall conversion rate | **23.6%** (482 / 2,045) |
| Form completions (interaction-level) | 1,281 (3.2%) |
| Demo requests (interaction-level) | 253 |

---

## Univariate Analysis

### Lead Sources

| Source | Leads | Share |
|--------|-------|-------|
| Google | 510 | 24.9% |
| LinkedIn | 404 | 19.8% |
| Facebook | 310 | 15.2% |
| Direct | 204 | 10.0% |
| Instagram | 204 | 10.0% |
| Referral | 167 | 8.2% |
| Email Campaign | 141 | 6.9% |
| Organic Search | 105 | 5.1% |

### Industry & Company Profile

- Top industries: Technology (279), SaaS (278), BFSI (266), Consulting (218), Manufacturing (202)
- Company sizes: Large and Medium dominate (~60% combined)
- Job roles: Manager (270), Senior Manager (235), Director (218) — mid-to-senior decision makers

### Interaction Events

| Event | Count |
|-------|-------|
| page_view | 26,302 |
| blog_read | 3,176 |
| pricing_page_view | 2,862 |
| case_study_view | 2,807 |
| resource_view | 2,016 |
| demo_request | 253 |

### Funnel Stage Distribution

| Stage | Interactions | Share |
|-------|-------------|-------|
| Awareness | 13,537 | 33.8% |
| Consideration | 11,488 | 28.7% |
| Evaluation | 10,304 | 25.8% |
| Decision | 4,671 | 11.7% |

![Funnel Distribution](outputs/funnel_distribution.png)

---

## Bivariate Analysis — Features vs Conversion

### Conversion by Lead Source

| Source | Leads | Conversion Rate |
|--------|-------|-----------------|
| LinkedIn | 404 | **30.7%** |
| Referral | 167 | 26.3% |
| Google | 510 | 26.1% |
| Direct | 204 | 26.0% |
| Organic Search | 105 | 23.8% |
| Email Campaign | 141 | 22.0% |
| Facebook | 310 | 17.4% |
| Instagram | 204 | **8.8%** |

![Conversion by Source](outputs/conversion_by_source.png)

**Insight**: LinkedIn leads convert at 3.5× the rate of Instagram leads. Paid social (Facebook/Instagram) underperforms search and referral channels.

### Conversion by Company Size

| Company Size | Conversion Rate |
|-------------|-----------------|
| Enterprise | **33.3%** |
| Large | 25.0% |
| Medium | 22.2% |
| Small | 11.6% |

![Conversion by Segment](outputs/conversion_by_segment.png)

**Insight**: Enterprise accounts convert at nearly 3× the rate of Small companies — firmographic fit matters alongside engagement.

### Engagement Metrics vs Conversion

| Metric | Non-Converters (avg) | Converters (avg) | Lift |
|--------|----------------------|------------------|------|
| Sessions | 4.1 | 8.7 | 2.1× |
| Pricing page views | 0.9 | 3.4 | 4.0× |
| Demo requests | 0.0 | 0.5 | — |
| Return visits | 12.6 | 32.8 | 2.6× |
| Total time on page (seconds) | 2,187 | 5,684 | 2.6× |

![Engagement vs Conversion](outputs/engagement_vs_conversion.png)

### Feature Correlations with Conversion

| Feature | Correlation |
|---------|-------------|
| Form completed | **0.70** |
| Decision funnel stage | 0.54 |
| Session count | 0.50 |
| Demo requests | 0.50 |
| Pricing page views | 0.41 |
| Return visits | 0.42 |
| Employee count | 0.02 |

![Feature Correlation](outputs/feature_correlation.png)

**Insight**: Behavioral signals (forms, funnel depth, sessions) are far more predictive than static firmographics (employee count, company age).

---

## Behavioral Segments Discovered

Leads were segmented using engagement patterns:

| Segment | Description | Leads | Conversion Rate |
|---------|-------------|-------|-----------------|
| **High Intent** | Demo request OR 3+ pricing views with 3+ sessions | 414 | **65.7%** |
| **Researcher** | 15+ interactions, no pricing views | 284 | 31.0% |
| **Engaged Explorer** | Moderate engagement, mixed signals | 612 | 18.3% |
| **Fast Converter** | 1+ pricing view, ≤3 sessions | 133 | 6.0% |
| **Window Shopper** | ≤2 sessions, ≤8 interactions | 602 | **0.3%** |

![Behavioral Segments](outputs/behavioral_segments.png)

**Key observations**:
- **High Intent** segment (20% of leads) drives the majority of conversions
- **Window Shoppers** (29% of leads) account for negligible conversion — low-cost nurture only
- **Researchers** show high engagement but moderate conversion — need pricing/demo nudges
- "Fast Converter" label captures early-stage pricing viewers who haven't yet committed

---

## Anomalies & Data Quality Issues

| Issue | Count | Action |
|-------|-------|--------|
| Future timestamps (> today) | 50 | Filter before feature engineering |
| `scroll_depth_percent` > 100 | 95 | Cap at 100 or retain with flag |
| Duplicate `lead_id` in leads | 20 | Deduplicate keeping first record |
| Leads with zero interactions | 82 | Exclude or impute zero-engagement features |
| Missing UTM fields | ~19% | Fill with `"unknown"` / `"direct"` |
| Missing `company_size` / `browser` | ~5% | Mode imputation |

**Notable pattern**: 50 interaction rows have timestamps in July 2026 (future-dated) — likely data generation artifacts. These must be removed to prevent leakage.

---

## Temporal Patterns

- Interaction volume is relatively steady Jan–Jun 2026 with slight growth toward Q2
- **Demo requests peak in March** (85 requests) — aligns with `SaaS_Enterprise_Q1` and `Q1_BFSI_Mumbai` campaigns
- February and May show secondary demo spikes (35 and 66 respectively)
- Return visitor rate increases over time as the lead pool matures

![Temporal Patterns](outputs/temporal_patterns.png)

**Campaign insight**: Q1 enterprise campaigns generate the highest-intent traffic. Retargeting_General (648 leads) brings volume but lower conversion than targeted campaigns.

---

## Key Insights

1. **LinkedIn and Referral are premium channels** — highest conversion rates; prioritize sales follow-up
2. **Pricing page views are the strongest engagement predictor** (r = 0.41) after form completion
3. **Multi-session leads convert 2× more** — single-session leads are unlikely to convert
4. **Enterprise + High Intent = ideal ICP** — combine firmographic and behavioral scoring
5. **Instagram/Facebook leads need different nurture** — high volume, low conversion; avoid over-investing sales time
6. **Demo requests are rare but definitive** — only 253 events across 40K interactions, but near-certain conversion signal
7. **Form completion at Decision stage** is the most reliable conversion proxy (r = 0.70)

---

## Business Recommendations

### For Marketing
- **Shift budget** from Instagram/Facebook toward LinkedIn and Google search
- **Retarget Window Shoppers** with case studies and webinars before pushing pricing
- **Launch pricing-page retargeting** for Researchers who haven't requested demos
- **Double down on Q1-style enterprise campaigns** — March demo spike proves effectiveness

### For Sales
- **Prioritize High Intent segment** immediately (65.7% conversion)
- **Fast-track Enterprise leads** with 2+ pricing views
- **Deprioritize Window Shoppers** — automate email nurture instead of outbound calls
- **Set SLA**: respond to demo requests within 1 hour (only 253 events — each is high value)

### For Product
- **Optimize pricing page** — strongest pre-conversion engagement signal
- **Reduce demo form friction** — form completion strongly correlates with conversion
- **Add WhatsApp CTA tracking** — present in data but underutilized as a signal

---

## Modeling Pipeline (Implemented)

The following EDA-driven decisions were applied in `utils.py`, `train.py`, and `app.py`:

| Decision | Implementation |
|----------|----------------|
| Conversion label | Derived in `derive_target()`: demo request OR form completion at Decision stage |
| Feature engineering | 31 data-driven features (6 categorical + 25 numeric) from real event/funnel columns |
| Data cleaning | Deduplicate leads, drop future timestamps, IQR outlier capping, missing-value imputation |
| Class imbalance | `class_weight="balanced"` (LR/RF), `scale_pos_weight` (XGBoost) — no SMOTE |
| Leakage prevention | `demo_requests`, `form_completed`, `decision_stage` used for label only, excluded from training |
| Two-phase training | Phase 1: all 31 features; Phase 2: top 8 by Random Forest importance |
| Model selection | Highest **F1** among top-8 models (see table below) |
| Deployment | Top-8 Logistic Regression + scaler in `model.pkl`; API accepts 8 numeric fields only |

Configuration constants (paths, hyperparameters, API thresholds) live in `config.py`.

---

## Feature Selection & Model Results

After engineering 31 data-driven features, Random Forest importance selected the **top 8**:

| Rank | Feature | Importance |
|------|---------|------------|
| 1 | `evaluation_events` | 0.139 |
| 2 | `time_spent_minutes` | 0.086 |
| 3 | `return_visits` | 0.081 |
| 4 | `max_session_duration` | 0.077 |
| 5 | `total_interactions` | 0.072 |
| 6 | `avg_session_duration` | 0.068 |
| 7 | `session_count` | 0.061 |
| 8 | `contact_form_submits` | 0.042 |

### Phase 1 — Full 31 Features

| Model | Accuracy | F1 | AUC-ROC |
|-------|----------|-----|---------|
| Logistic Regression | 0.857 | 0.741 | 0.935 |
| Random Forest | 0.874 | 0.751 | 0.932 |
| XGBoost | **0.909** | **0.818** | **0.958** |

### Phase 2 — Top 8 Features (Deployed)

| Model | Accuracy | F1 | Recall | AUC-ROC | Deployed? |
|-------|----------|-----|--------|---------|-----------|
| Logistic Regression | 0.840 | **0.730** | **0.926** | 0.900 | **Yes** |
| Random Forest | 0.844 | 0.696 | 0.758 | 0.918 | No |
| XGBoost | **0.857** | 0.721 | 0.790 | 0.930 | No |

**Why Logistic Regression?** XGBoost leads on accuracy in both phases, but among top-8 models Logistic Regression has the highest F1 (0.730) and recall (92.6%). Missing a likely converter is costlier than a false positive in lead prioritization, so `train.py` selects by F1.

**Trade-off accepted:** Deployed top-8 LR (84.0%) vs full 31-feature XGBoost (90.9%) = ~7% accuracy gap for an 8-field production API.
