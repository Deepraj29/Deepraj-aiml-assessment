"""
Exploratory data analysis for lead conversion prediction.
Generates visualizations and summary statistics for analysis.md.
"""

import json
import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import INTERACTIONS_FILE, LEADS_FILE, OUTPUT_DIR, PLOT_DPI

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR.mkdir(exist_ok=True)


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load leads and interactions datasets."""
    leads = pd.read_csv(LEADS_FILE)
    interactions = pd.read_csv(INTERACTIONS_FILE)
    interactions["timestamp"] = pd.to_datetime(interactions["timestamp"])
    leads["created_at"] = pd.to_datetime(leads["created_at"])
    return leads, interactions


def derive_conversion_label(interactions: pd.DataFrame) -> pd.DataFrame:
    """Build lead-level conversion target from behavioral signals."""
    lead_features = interactions.groupby("lead_id").agg(
        total_interactions=("interaction_id", "count"),
        sessions=("session_id", "nunique"),
        form_completed=("form_completed", "sum"),
        pricing_views=("event_name", lambda s: (s == "pricing_page_view").sum()),
        demo_requests=("event_name", lambda s: (s == "demo_request").sum()),
        decision_stage=("funnel_stage", lambda s: (s == "Decision").sum()),
        avg_session_dur=("session_duration_seconds", "mean"),
        return_visits=("is_return_visitor", "sum"),
        time_spent_minutes=("time_on_page_seconds", "sum"),
        email_opens=("event_name", lambda s: (s == "blog_read").sum()),
        whatsapp_clicks=("cta_type", lambda s: (s == "whatsapp").sum()),
    ).reset_index()

    lead_features["converted"] = (
        (lead_features["demo_requests"] > 0)
        | ((lead_features["form_completed"] > 0) & (lead_features["decision_stage"] > 0))
    ).astype(int)

    return lead_features


def assign_behavioral_segment(row: pd.Series) -> str:
    """Classify leads into engagement-based segments."""
    if row["demo_requests"] > 0 or (row["pricing_views"] >= 3 and row["sessions"] >= 3):
        return "High Intent"
    if row["pricing_views"] >= 1 and row["sessions"] <= 3:
        return "Fast Converter"
    if row["total_interactions"] >= 15 and row["pricing_views"] == 0:
        return "Researcher"
    if row["sessions"] <= 2 and row["total_interactions"] <= 8:
        return "Window Shopper"
    return "Engaged Explorer"


def run_eda() -> dict:
    """Run full EDA pipeline and save artifacts."""
    leads, interactions = load_data()

    # Data quality
    future_ts = interactions["timestamp"] > pd.Timestamp.now()
    invalid_scroll = interactions["scroll_depth_percent"] > 100
    dup_leads = leads["lead_id"].duplicated().sum()

    lead_features = derive_conversion_label(interactions)
    merged = leads.merge(lead_features, on="lead_id", how="left")
    merged["converted"] = merged["converted"].fillna(0).astype(int)
    merged["behavioral_segment"] = merged.apply(assign_behavioral_segment, axis=1)

    summary = {
        "leads_shape": list(leads.shape),
        "interactions_shape": list(interactions.shape),
        "conversion_rate": round(float(merged["converted"].mean()), 4),
        "converted_count": int(merged["converted"].sum()),
        "unique_sessions": int(interactions["session_id"].nunique()),
        "date_range": [
            str(interactions["timestamp"].min()),
            str(interactions["timestamp"].max()),
        ],
        "future_timestamps": int(future_ts.sum()),
        "invalid_scroll_rows": int(invalid_scroll.sum()),
        "duplicate_lead_ids": int(dup_leads),
        "leads_missing_interactions": int(merged["total_interactions"].isna().sum()),
    }

    sns.set_theme(style="whitegrid", palette="muted")

    # 1. Conversion by source
    source_conv = (
        merged.groupby("source")["converted"]
        .agg(count="count", rate="mean")
        .sort_values("rate", ascending=True)
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    source_conv["rate"].plot(kind="barh", ax=ax, color="steelblue")
    ax.set_xlabel("Conversion Rate")
    ax.set_title("Conversion Rate by Lead Source")
    ax.set_xlim(0, source_conv["rate"].max() * 1.2)
    for i, (idx, row) in enumerate(source_conv.iterrows()):
        ax.text(row["rate"] + 0.005, i, f"{row['rate']:.1%}", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "conversion_by_source.png", dpi=PLOT_DPI)
    plt.close()

    # 2. Conversion by company size and segment
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, col, title in zip(
        axes,
        ["company_size", "lead_segment"],
        ["Conversion by Company Size", "Conversion by Lead Segment"],
    ):
        grp = merged.groupby(col)["converted"].mean().sort_values(ascending=False)
        grp.plot(kind="bar", ax=ax, color="coral", edgecolor="black")
        ax.set_ylabel("Conversion Rate")
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "conversion_by_segment.png", dpi=PLOT_DPI)
    plt.close()

    # 3. Engagement metrics: converters vs non-converters
    conv_compare = merged.groupby("converted")[
        ["sessions", "pricing_views", "demo_requests", "time_spent_minutes", "return_visits"]
    ].mean()
    conv_compare.index = ["Non-Converter", "Converter"]
    conv_compare.plot(kind="bar", figsize=(10, 6), rot=0)
    plt.title("Average Engagement: Converters vs Non-Converters")
    plt.ylabel("Mean Value")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "engagement_vs_conversion.png", dpi=PLOT_DPI)
    plt.close()

    # 4. Behavioral segments
    segment_conv = (
        merged.groupby("behavioral_segment")["converted"]
        .agg(count="count", rate="mean")
        .sort_values("rate", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(10, 5))
    segment_conv["rate"].plot(kind="bar", ax=ax, color="seagreen", edgecolor="black")
    ax.set_ylabel("Conversion Rate")
    ax.set_title("Conversion Rate by Behavioral Segment")
    ax.tick_params(axis="x", rotation=30)
    for i, (idx, row) in enumerate(segment_conv.iterrows()):
        ax.text(i, row["rate"] + 0.01, f"n={int(row['count'])}", ha="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "behavioral_segments.png", dpi=PLOT_DPI)
    plt.close()

    # 5. Temporal patterns
    interactions["month"] = interactions["timestamp"].dt.to_period("M").astype(str)
    monthly = interactions.groupby("month").size()
    demo_monthly = interactions[interactions["event_name"] == "demo_request"].groupby("month").size()

    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    monthly.plot(kind="line", marker="o", ax=axes[0], color="steelblue")
    axes[0].set_title("Total Interactions by Month")
    axes[0].set_ylabel("Interaction Count")

    demo_monthly.reindex(monthly.index, fill_value=0).plot(
        kind="bar", ax=axes[1], color="darkorange"
    )
    axes[1].set_title("Demo Requests by Month")
    axes[1].set_ylabel("Demo Request Count")
    axes[1].tick_params(axis="x", rotation=45)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "temporal_patterns.png", dpi=PLOT_DPI)
    plt.close()

    # 6. Funnel stage distribution
    funnel = interactions["funnel_stage"].value_counts()
    fig, ax = plt.subplots(figsize=(8, 5))
    funnel.plot(kind="bar", ax=ax, color="mediumpurple", edgecolor="black")
    ax.set_title("Interaction Distribution by Funnel Stage")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=0)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "funnel_distribution.png", dpi=PLOT_DPI)
    plt.close()

    # 7. Correlation heatmap
    num_cols = [
        "sessions", "pricing_views", "demo_requests", "form_completed",
        "decision_stage", "return_visits", "time_spent_minutes", "converted",
    ]
    corr = merged[num_cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlGn", center=0, ax=ax)
    ax.set_title("Feature Correlation with Conversion")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "feature_correlation.png", dpi=PLOT_DPI)
    plt.close()

    summary["source_conversion"] = source_conv.reset_index().to_dict(orient="records")
    summary["segment_conversion"] = segment_conv.reset_index().to_dict(orient="records")
    summary["converter_engagement"] = conv_compare.to_dict()

    with open(OUTPUT_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    logger.info("EDA complete. Artifacts saved to outputs/")
    return summary


if __name__ == "__main__":
    run_eda()
