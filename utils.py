"""Data loading, preprocessing, and feature engineering utilities."""

import logging
from typing import Any

import numpy as np
import pandas as pd

from config import (
    CATEGORICAL_FEATURES,
    EVENT_NAMES,
    FUNNEL_ORDER,
    INTERACTIONS_FILE,
    IQR_LOWER_QUANTILE,
    IQR_MULTIPLIER,
    IQR_UPPER_QUANTILE,
    LEADS_FILE,
    LEAKY_COLUMNS,
    MISSING_CATEGORY,
    MISSING_CTA,
    NUMERIC_FEATURES,
    OUTLIER_COLUMNS,
    SCROLL_DEPTH_MAX,
    SCROLL_DEPTH_MIN,
)

logger = logging.getLogger(__name__)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load and parse leads and interactions CSV files."""
    leads = pd.read_csv(LEADS_FILE)
    interactions = pd.read_csv(INTERACTIONS_FILE)
    interactions["timestamp"] = pd.to_datetime(interactions["timestamp"])
    leads["created_at"] = pd.to_datetime(leads["created_at"])
    return leads, interactions


def cap_outliers_iqr(series: pd.Series) -> pd.Series:
    """Cap numeric series at IQR bounds to limit extreme engagement outliers."""
    q1 = series.quantile(IQR_LOWER_QUANTILE)
    q3 = series.quantile(IQR_UPPER_QUANTILE)
    iqr = q3 - q1
    lower = q1 - IQR_MULTIPLIER * iqr
    upper = q3 + IQR_MULTIPLIER * iqr
    return series.clip(lower, upper)


def preprocess_data(
    leads: pd.DataFrame, interactions: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean datasets: deduplicate, remove invalid rows, impute, cap outliers."""
    leads = leads.drop_duplicates(subset="lead_id", keep="first").copy()
    interactions = interactions.copy()

    interactions = interactions[interactions["timestamp"] <= pd.Timestamp.now()]

    interactions["scroll_depth_percent"] = interactions["scroll_depth_percent"].clip(
        SCROLL_DEPTH_MIN, SCROLL_DEPTH_MAX
    )

    for col in OUTLIER_COLUMNS:
        if col in interactions.columns:
            interactions[col] = cap_outliers_iqr(interactions[col])

    interactions["utm_source"] = interactions["utm_source"].fillna(MISSING_CATEGORY)
    interactions["utm_campaign"] = interactions["utm_campaign"].fillna(MISSING_CATEGORY)
    interactions["utm_medium"] = interactions["utm_medium"].fillna(MISSING_CATEGORY)
    interactions["referrer_type"] = interactions["referrer_type"].fillna(MISSING_CATEGORY)
    interactions["funnel_stage"] = interactions["funnel_stage"].fillna("Awareness")
    interactions["cta_type"] = interactions["cta_type"].fillna(MISSING_CTA)
    interactions["page_category"] = interactions["page_category"].fillna(MISSING_CATEGORY)

    leads["city"] = leads["city"].fillna(MISSING_CATEGORY)
    leads["browser"] = leads["browser"].fillna(MISSING_CATEGORY)
    leads["company_size"] = leads["company_size"].fillna(MISSING_CATEGORY)
    leads["annual_revenue_band"] = leads["annual_revenue_band"].fillna(MISSING_CATEGORY)
    leads["job_role"] = leads["job_role"].fillna(MISSING_CATEGORY)
    leads["funding_stage"] = leads["funding_stage"].fillna(MISSING_CATEGORY)
    leads["region"] = leads["region"].fillna(MISSING_CATEGORY)
    leads["employee_count"] = leads["employee_count"].clip(lower=0)
    leads["company_age_years"] = leads["company_age_years"].clip(lower=0)

    logger.info("Cleaned leads: %s, interactions: %s", leads.shape, interactions.shape)
    return leads, interactions


def build_session_features(interactions: pd.DataFrame) -> pd.DataFrame:
    """Aggregate session-level metrics per lead."""
    session_stats = interactions.groupby(["lead_id", "session_id"]).agg(
        pages_in_session=("interaction_id", "count"),
        session_duration=("session_duration_seconds", "max"),
        avg_scroll=("scroll_depth_percent", "mean"),
    ).reset_index()

    return session_stats.groupby("lead_id").agg(
        session_count=("session_id", "nunique"),
        avg_pages_per_session=("pages_in_session", "mean"),
        avg_session_duration=("session_duration", "mean"),
        max_session_duration=("session_duration", "max"),
        avg_scroll_depth=("avg_scroll", "mean"),
    )


def build_lead_features(leads: pd.DataFrame, interactions: pd.DataFrame) -> pd.DataFrame:
    """Engineer lead-level behavioral and firmographic features from real columns."""
    lead_engagement = interactions.groupby("lead_id").agg(
        total_interactions=("interaction_id", "count"),
        time_spent_minutes=("time_on_page_seconds", "sum"),
        pricing_views=("event_name", lambda s: (s == EVENT_NAMES["pricing_page_view"]).sum()),
        case_study_views=("event_name", lambda s: (s == EVENT_NAMES["case_study_view"]).sum()),
        resource_views=("event_name", lambda s: (s == EVENT_NAMES["resource_view"]).sum()),
        blog_reads=("event_name", lambda s: (s == EVENT_NAMES["blog_read"]).sum()),
        webinar_registrations=(
            "event_name", lambda s: (s == EVENT_NAMES["webinar_registration"]).sum()
        ),
        document_downloads=(
            "event_name", lambda s: (s == EVENT_NAMES["document_download"]).sum()
        ),
        contact_form_submits=(
            "event_name", lambda s: (s == EVENT_NAMES["contact_form_submit"]).sum()
        ),
        demo_requests=("event_name", lambda s: (s == EVENT_NAMES["demo_request"]).sum()),
        primary_cta_clicks=("cta_type", lambda s: (s == "primary").sum()),
        inline_cta_clicks=("cta_type", lambda s: (s == "inline").sum()),
        return_visits=("is_return_visitor", "sum"),
        consideration_events=("funnel_stage", lambda s: (s == "Consideration").sum()),
        evaluation_events=("funnel_stage", lambda s: (s == "Evaluation").sum()),
        form_completed=("form_completed", "sum"),
        decision_stage=("funnel_stage", lambda s: (s == "Decision").sum()),
        avg_click_count=("click_count", "mean"),
        avg_mouse_activity_score=("mouse_activity_score", "mean"),
        unique_page_categories=("page_category", "nunique"),
        max_funnel_stage=("funnel_stage", lambda s: s.map(FUNNEL_ORDER).max()),
        first_interaction=("timestamp", "min"),
        last_interaction=("timestamp", "max"),
    )

    lead_engagement["time_spent_minutes"] = lead_engagement["time_spent_minutes"] / 60.0
    lead_engagement["days_since_first_visit"] = (
        lead_engagement["last_interaction"] - lead_engagement["first_interaction"]
    ).dt.days

    session_features = build_session_features(interactions)
    features = lead_engagement.join(session_features, how="left")

    firmographics = leads.set_index("lead_id")[
        [
            "source", "company_size", "lead_segment", "industry",
            "job_role", "funding_stage", "employee_count", "company_age_years",
        ]
    ]
    dataset = firmographics.join(features, how="left")

    fill_zero = NUMERIC_FEATURES + list(LEAKY_COLUMNS) + ["max_funnel_stage"]
    for col in fill_zero:
        if col in dataset.columns:
            dataset[col] = dataset[col].fillna(0)

    for col in CATEGORICAL_FEATURES:
        if col in dataset.columns:
            dataset[col] = dataset[col].fillna(MISSING_CATEGORY)

    return dataset.reset_index()


def derive_target(features: pd.DataFrame) -> pd.Series:
    """Create binary conversion label from behavioral outcomes.

    A lead converts if they requested a demo OR completed a form at Decision stage.
    These columns are excluded from model features to prevent label leakage.
    """
    return (
        (features["demo_requests"] > 0)
        | ((features["form_completed"] > 0) & (features["decision_stage"] > 0))
    ).astype(int)


def get_model_frame(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Prepare feature matrix and target, excluding leaky columns."""
    target = derive_target(features)
    feature_cols = CATEGORICAL_FEATURES + NUMERIC_FEATURES
    return features[feature_cols].copy(), target, feature_cols


def fit_label_encoders(X: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Fit integer encodings for categorical columns."""
    encoders: dict[str, dict[str, int]] = {}
    for col in CATEGORICAL_FEATURES:
        categories = sorted(X[col].astype(str).unique())
        encoders[col] = {cat: idx for idx, cat in enumerate(categories)}
    return encoders


def apply_label_encoders(X: pd.DataFrame, encoders: dict[str, dict[str, int]]) -> pd.DataFrame:
    """Apply fitted encoders; unknown categories map to -1."""
    encoded = X.copy()
    for col in CATEGORICAL_FEATURES:
        encoded[col] = encoded[col].astype(str).map(encoders[col]).fillna(-1).astype(int)
    return encoded


def transform_api_input(
    input_data: dict[str, Any],
    encoders: dict[str, dict[str, int]],
    feature_columns: list[str],
) -> pd.DataFrame:
    """Transform API request payload into model-ready feature row."""
    defaults: dict[str, Any] = {
        "session_count": 0,
        "total_interactions": 0,
        "time_spent_minutes": 0.0,
        "days_since_first_visit": 0,
        "avg_pages_per_session": 0.0,
        "avg_session_duration": 0.0,
        "max_session_duration": 0.0,
        "pricing_views": 0,
        "case_study_views": 0,
        "resource_views": 0,
        "blog_reads": 0,
        "webinar_registrations": 0,
        "document_downloads": 0,
        "contact_form_submits": 0,
        "avg_scroll_depth": 0.0,
        "avg_click_count": 0.0,
        "avg_mouse_activity_score": 0.0,
        "return_visits": 0,
        "consideration_events": 0,
        "evaluation_events": 0,
        "primary_cta_clicks": 0,
        "inline_cta_clicks": 0,
        "unique_page_categories": 0,
        "employee_count": 0,
        "company_age_years": 0,
        "source": "unknown",
        "company_size": "unknown",
        "lead_segment": "unknown",
        "industry": "unknown",
        "job_role": "unknown",
        "funding_stage": "unknown",
    }

    # Map legacy / shorthand API fields to engineered names.
    aliases = {
        "pages_visited": "total_interactions",
        "email_opens": "blog_reads",
    }
    row = defaults.copy()
    for key, value in input_data.items():
        if key in ("lead_id",):
            continue
        target_key = aliases.get(key, key)
        if target_key in row:
            row[target_key] = value

    df = pd.DataFrame([row])
    for col in CATEGORICAL_FEATURES:
        mapping = encoders.get(col, {})
        df[col] = df[col].astype(str).map(mapping).fillna(-1).astype(int)

    return df[feature_columns]
