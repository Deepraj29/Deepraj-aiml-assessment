"""Configuration constants for the lead conversion pipeline."""

from pathlib import Path

# --- Paths ---
DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")
MODEL_PATH = Path("model.pkl")
METRICS_PATH = OUTPUT_DIR / "model_metrics.json"
FEATURE_IMPORTANCE_PATH = OUTPUT_DIR / "feature_importance.png"
TOP_FEATURES_PATH = OUTPUT_DIR / "top_features.json"

LEADS_FILE = DATA_DIR / "leads.csv"
INTERACTIONS_FILE = DATA_DIR / "interactions.csv"

# --- Training ---
RANDOM_STATE = 42
TEST_SIZE = 0.2
TOP_K_FEATURES = 8

# --- Model hyperparameters ---
LOGISTIC_MAX_ITER = 1000
RF_N_ESTIMATORS = 200
RF_MAX_DEPTH = 12
XGB_N_ESTIMATORS = 200
XGB_MAX_DEPTH = 6
XGB_LEARNING_RATE = 0.1

# --- Preprocessing ---
IQR_MULTIPLIER = 1.5
IQR_LOWER_QUANTILE = 0.25
IQR_UPPER_QUANTILE = 0.75
SCROLL_DEPTH_MIN = 0
SCROLL_DEPTH_MAX = 100
MISSING_CATEGORY = "unknown"
MISSING_CTA = "none"

FUNNEL_ORDER = {
    "Awareness": 1,
    "Consideration": 2,
    "Evaluation": 3,
    "Decision": 4,
}

OUTLIER_COLUMNS = [
    "time_on_page_seconds",
    "session_duration_seconds",
    "click_count",
    "mouse_activity_score",
]

# --- API thresholds ---
CONFIDENCE_HIGH_THRESHOLD = 0.7
CONFIDENCE_MEDIUM_THRESHOLD = 0.4
RISK_LOW_THRESHOLD = 0.7
RISK_MEDIUM_THRESHOLD = 0.4
EXPLANATION_HIGH_THRESHOLD = 0.75
EXPLANATION_MEDIUM_THRESHOLD = 0.5

EXPLANATION_SIGNAL_THRESHOLDS = {
    "evaluation_events": 3,
    "session_count": 4,
    "return_visits": 3,
    "total_interactions": 10,
    "time_spent_minutes": 30,
}

API_HOST = "0.0.0.0"
API_PORT = 8000
PLOT_DPI = 120
TOP_IMPORTANCE_PLOT_COUNT = 15

# --- Features ---
CATEGORICAL_FEATURES = [
    "source",
    "company_size",
    "lead_segment",
    "industry",
    "job_role",
    "funding_stage",
]

NUMERIC_FEATURES = [
    "session_count",
    "total_interactions",
    "time_spent_minutes",
    "days_since_first_visit",
    "avg_pages_per_session",
    "avg_session_duration",
    "max_session_duration",
    "pricing_views",
    "case_study_views",
    "resource_views",
    "blog_reads",
    "webinar_registrations",
    "document_downloads",
    "contact_form_submits",
    "avg_scroll_depth",
    "avg_click_count",
    "avg_mouse_activity_score",
    "return_visits",
    "consideration_events",
    "evaluation_events",
    "primary_cta_clicks",
    "inline_cta_clicks",
    "unique_page_categories",
    "employee_count",
    "company_age_years",
]

# Used only for label creation — never as model inputs.
LEAKY_COLUMNS = {"form_completed", "decision_stage", "demo_requests"}

# Event names used during feature aggregation.
EVENT_NAMES = {
    "pricing_page_view": "pricing_page_view",
    "case_study_view": "case_study_view",
    "resource_view": "resource_view",
    "blog_read": "blog_read",
    "webinar_registration": "webinar_registration",
    "document_download": "document_download",
    "contact_form_submit": "contact_form_submit",
    "demo_request": "demo_request",
}
