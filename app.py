import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

# ------------------------------------------------------------
# Page configuration
# ------------------------------------------------------------
st.set_page_config(
    page_title="Nepal Energy AI | Suspicious Activity Detection",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------
# Custom CSS: completely different design from the environment app
# ------------------------------------------------------------
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #06121f 0%, #082137 45%, #102a43 100%);
        color: #f8fafc;
    }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #05101c 0%, #09233c 100%);
        border-right: 1px solid rgba(255,255,255,0.08);
    }
    .hero-card {
        background: linear-gradient(135deg, rgba(20,184,166,0.20), rgba(251,191,36,0.16));
        border: 1px solid rgba(255,255,255,0.16);
        border-radius: 26px;
        padding: 28px 32px;
        margin-bottom: 22px;
        box-shadow: 0 24px 60px rgba(0,0,0,0.24);
    }
    .hero-title {
        font-size: 42px;
        line-height: 1.05;
        font-weight: 850;
        color: #ffffff;
        margin-bottom: 8px;
    }
    .hero-subtitle {
        font-size: 18px;
        color: #dbeafe;
        max-width: 1100px;
    }
    .metric-card {
        background: rgba(255,255,255,0.08);
        border: 1px solid rgba(255,255,255,0.14);
        border-radius: 22px;
        padding: 20px;
        box-shadow: 0 18px 42px rgba(0,0,0,0.20);
    }
    .metric-label {
        color: #bfdbfe;
        font-size: 13px;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-bottom: 4px;
    }
    .metric-value {
        color: #ffffff;
        font-size: 30px;
        font-weight: 800;
    }
    .info-panel {
        background: rgba(15,23,42,0.72);
        border: 1px solid rgba(148,163,184,0.24);
        border-radius: 22px;
        padding: 20px 24px;
        margin-top: 14px;
        margin-bottom: 14px;
    }
    .risk-high {
        background: linear-gradient(135deg, rgba(239,68,68,0.26), rgba(251,191,36,0.18));
        border: 1px solid rgba(248,113,113,0.42);
        border-radius: 22px;
        padding: 22px;
    }
    .risk-low {
        background: linear-gradient(135deg, rgba(34,197,94,0.23), rgba(20,184,166,0.14));
        border: 1px solid rgba(74,222,128,0.42);
        border-radius: 22px;
        padding: 22px;
    }
    h1, h2, h3, h4, h5, h6, p, li, label, span, div { color: #f8fafc; }
    .stTabs [data-baseweb="tab-list"] { gap: 10px; }
    .stTabs [data-baseweb="tab"] {
        background: rgba(255,255,255,0.08);
        border-radius: 16px 16px 0px 0px;
        padding: 12px 18px;
        color: #e0f2fe;
        border: 1px solid rgba(255,255,255,0.10);
    }
    .stTabs [aria-selected="true"] {
        background: rgba(20,184,166,0.32);
        color: #ffffff;
    }
    div[data-testid="stDataFrame"] {
        border-radius: 18px;
        overflow: hidden;
    }


    /* Fix dropdown / multiselect visibility on dark background */
    div[data-baseweb="select"] > div {
        background-color: #f8fafc !important;
        color: #0f172a !important;
        border: 1px solid rgba(203,213,225,0.95) !important;
        border-radius: 14px !important;
    }
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div,
    div[data-baseweb="select"] input {
        color: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
    }
    div[data-baseweb="select"] svg {
        fill: #0f172a !important;
        color: #0f172a !important;
    }
    ul[data-testid="stVirtualDropdown"],
    div[role="listbox"] {
        background-color: #ffffff !important;
        color: #0f172a !important;
    }
    ul[data-testid="stVirtualDropdown"] li,
    div[data-baseweb="popover"] div,
    div[role="listbox"] div,
    div[role="option"] {
        background-color: #ffffff !important;
        color: #0f172a !important;
        -webkit-text-fill-color: #0f172a !important;
    }
    div[role="option"]:hover {
        background-color: #e0f2fe !important;
        color: #0f172a !important;
    }
    span[data-baseweb="tag"] {
        background-color: #0ea5e9 !important;
        color: #ffffff !important;
        border-radius: 10px !important;
    }
    span[data-baseweb="tag"] span,
    span[data-baseweb="tag"] svg {
        color: #ffffff !important;
        fill: #ffffff !important;
        -webkit-text-fill-color: #ffffff !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# Synthetic Nepal energy customer data
# ------------------------------------------------------------
@st.cache_data(show_spinner=False)
def generate_energy_data(n_rows: int = 3000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    provinces = [
        "Koshi", "Madhesh", "Bagmati", "Gandaki", "Lumbini", "Karnali", "Sudurpashchim"
    ]
    districts = [
        "Kathmandu", "Lalitpur", "Bhaktapur", "Morang", "Sunsari", "Parsa", "Dhanusha",
        "Chitwan", "Kaski", "Rupandehi", "Banke", "Surkhet", "Kailali", "Kanchanpur"
    ]
    customer_types = ["Residential", "Commercial", "Industrial", "Agricultural", "Government"]
    tariff_categories = ["Domestic", "Commercial", "Industrial", "Irrigation", "Public Service"]
    meter_types = ["Smart Meter", "Digital Meter", "Analog Meter"]
    payment_channels = ["Mobile Wallet", "Bank", "Counter", "Agent", "Online Portal"]
    inspection_statuses = ["No Recent Inspection", "Passed", "Minor Issue", "Under Review"]

    customer_type = rng.choice(customer_types, size=n_rows, p=[0.60, 0.20, 0.08, 0.08, 0.04])
    base_consumption = []
    for c in customer_type:
        if c == "Residential":
            base_consumption.append(rng.normal(130, 55))
        elif c == "Commercial":
            base_consumption.append(rng.normal(520, 210))
        elif c == "Industrial":
            base_consumption.append(rng.normal(2300, 850))
        elif c == "Agricultural":
            base_consumption.append(rng.normal(410, 170))
        else:
            base_consumption.append(rng.normal(300, 110))
    avg_monthly_kwh = np.clip(np.array(base_consumption), 25, None)

    consumption_drop_pct = np.clip(rng.normal(8, 16, n_rows), -35, 75)
    spike_after_drop_pct = np.clip(rng.normal(5, 18, n_rows), -20, 90)
    night_usage_ratio = np.clip(rng.beta(2.0, 6.0, n_rows), 0.02, 0.96)
    weekend_usage_ratio = np.clip(rng.beta(2.5, 4.5, n_rows), 0.04, 0.92)
    meter_age_years = np.clip(rng.normal(7, 4, n_rows), 0.5, 24)
    transformer_load_pct = np.clip(rng.normal(63, 17, n_rows), 18, 125)
    feeder_loss_pct = np.clip(rng.normal(14, 8, n_rows), 2, 48)
    bill_payment_delay_days = np.clip(rng.gamma(2.2, 6, n_rows), 0, 95)
    arrears_amount_npr = np.clip(rng.gamma(1.7, 950, n_rows), 0, 90000)
    outage_hours_month = np.clip(rng.gamma(2.0, 3.5, n_rows), 0, 70)
    meter_reading_gap_days = np.clip(rng.normal(31, 10, n_rows), 12, 90)
    complaint_count_6m = rng.poisson(0.8, n_rows)
    tamper_alert_count_6m = rng.poisson(0.20, n_rows)
    previous_inspection_count = rng.poisson(0.55, n_rows)
    estimated_bill_ratio = np.clip(rng.beta(1.4, 6.5, n_rows), 0.00, 0.95)
    voltage_irregularity_score = np.clip(rng.normal(28, 18, n_rows), 0, 100)
    supply_area_density = np.clip(rng.normal(55, 24, n_rows), 5, 100)

    # Rule-informed target: suspicious behavior is driven by loss, drops, tamper alerts, payment, gaps, and meter risk.
    suspicious_score = (
        0.030 * consumption_drop_pct +
        0.026 * spike_after_drop_pct +
        2.25 * night_usage_ratio +
        0.035 * feeder_loss_pct +
        0.020 * transformer_load_pct +
        0.032 * bill_payment_delay_days +
        0.000020 * arrears_amount_npr +
        0.060 * tamper_alert_count_6m +
        0.025 * meter_reading_gap_days +
        0.015 * voltage_irregularity_score +
        0.42 * estimated_bill_ratio +
        rng.normal(0, 1.0, n_rows)
    )
    threshold = np.quantile(suspicious_score, 0.76)
    suspicious_activity = (suspicious_score > threshold).astype(int)

    df = pd.DataFrame({
        "customer_id": [f"NEA-CUST-{100000+i}" for i in range(n_rows)],
        "province": rng.choice(provinces, size=n_rows),
        "district": rng.choice(districts, size=n_rows),
        "customer_type": customer_type,
        "tariff_category": rng.choice(tariff_categories, size=n_rows),
        "meter_type": rng.choice(meter_types, size=n_rows, p=[0.22, 0.58, 0.20]),
        "payment_channel": rng.choice(payment_channels, size=n_rows),
        "inspection_status": rng.choice(inspection_statuses, size=n_rows, p=[0.52, 0.30, 0.12, 0.06]),
        "avg_monthly_kwh": avg_monthly_kwh.round(1),
        "consumption_drop_pct": consumption_drop_pct.round(1),
        "spike_after_drop_pct": spike_after_drop_pct.round(1),
        "night_usage_ratio": night_usage_ratio.round(3),
        "weekend_usage_ratio": weekend_usage_ratio.round(3),
        "meter_age_years": meter_age_years.round(1),
        "transformer_load_pct": transformer_load_pct.round(1),
        "feeder_loss_pct": feeder_loss_pct.round(1),
        "bill_payment_delay_days": bill_payment_delay_days.round(0).astype(int),
        "arrears_amount_npr": arrears_amount_npr.round(0).astype(int),
        "outage_hours_month": outage_hours_month.round(1),
        "meter_reading_gap_days": meter_reading_gap_days.round(0).astype(int),
        "complaint_count_6m": complaint_count_6m.astype(int),
        "tamper_alert_count_6m": tamper_alert_count_6m.astype(int),
        "previous_inspection_count": previous_inspection_count.astype(int),
        "estimated_bill_ratio": estimated_bill_ratio.round(3),
        "voltage_irregularity_score": voltage_irregularity_score.round(1),
        "supply_area_density": supply_area_density.round(1),
        "suspicious_activity": suspicious_activity,
    })
    return df


@st.cache_resource(show_spinner=False)
def train_models(df: pd.DataFrame):
    target = "suspicious_activity"
    feature_cols = [c for c in df.columns if c not in ["customer_id", target]]
    X = df[feature_cols]
    y = df[target]

    categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )

    clf = RandomForestClassifier(
        n_estimators=260,
        max_depth=10,
        min_samples_leaf=8,
        class_weight="balanced",
        random_state=42,
    )

    pipeline = Pipeline(steps=[("prep", preprocessor), ("model", clf)])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    proba = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_test, preds),
        "Precision": precision_score(y_test, preds),
        "Recall": recall_score(y_test, preds),
        "F1 Score": f1_score(y_test, preds),
        "ROC AUC": roc_auc_score(y_test, proba),
    }
    cm = confusion_matrix(y_test, preds)

    # Isolation Forest for unsupervised anomaly concept demo
    iso_features = [
        "avg_monthly_kwh", "consumption_drop_pct", "spike_after_drop_pct", "night_usage_ratio",
        "transformer_load_pct", "feeder_loss_pct", "bill_payment_delay_days", "arrears_amount_npr",
        "meter_reading_gap_days", "tamper_alert_count_6m", "estimated_bill_ratio", "voltage_irregularity_score"
    ]
    iso = IsolationForest(n_estimators=200, contamination=0.18, random_state=42)
    iso.fit(df[iso_features])
    anomaly_score = -iso.decision_function(df[iso_features])

    # Feature importance after preprocessing
    prep = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]
    feature_names = prep.get_feature_names_out()
    importances = model.feature_importances_
    imp_df = pd.DataFrame({"feature": feature_names, "importance": importances})
    imp_df["clean_feature"] = (
        imp_df["feature"]
        .str.replace("num__", "", regex=False)
        .str.replace("cat__", "", regex=False)
    )
    imp_df = imp_df.groupby("clean_feature", as_index=False)["importance"].sum()
    imp_df = imp_df.sort_values("importance", ascending=False)

    return pipeline, metrics, cm, imp_df, anomaly_score, feature_cols


def risk_band(probability: float) -> str:
    if probability >= 0.70:
        return "Critical Review Priority"
    if probability >= 0.50:
        return "High Risk"
    if probability >= 0.30:
        return "Medium Watchlist"
    return "Low / Normal"


def recommendation_engine(row: pd.Series, probability: float):
    actions = []
    drivers = []

    if row["consumption_drop_pct"] >= 35:
        drivers.append("Large sudden consumption drop")
        actions.append("Compare current consumption with historical seasonal pattern and verify whether reduced usage is legitimate.")
    if row["spike_after_drop_pct"] >= 35:
        drivers.append("Spike after earlier drop")
        actions.append("Review meter readings around the drop/spike period to identify bypass or irregular reconnection patterns.")
    if row["night_usage_ratio"] >= 0.45:
        drivers.append("High night/off-peak usage ratio")
        actions.append("Check whether night usage aligns with the customer category; unusual off-peak load may need inspection.")
    if row["feeder_loss_pct"] >= 22:
        drivers.append("High feeder/distribution loss zone")
        actions.append("Prioritize feeder-level loss audit and compare nearby customers for clustered irregularities.")
    if row["tamper_alert_count_6m"] >= 1:
        drivers.append("Meter tamper alert history")
        actions.append("Schedule meter health check and verify terminal seal, CT/PT connection, and meter event logs.")
    if row["bill_payment_delay_days"] >= 25 or row["arrears_amount_npr"] >= 10000:
        drivers.append("Payment delay or high arrears")
        actions.append("Route to customer service/payment follow-up before enforcement; separate financial risk from theft risk.")
    if row["meter_reading_gap_days"] >= 45:
        drivers.append("Long meter-reading gap")
        actions.append("Improve meter-reading frequency or shift the customer to smart/remote metering where feasible.")
    if row["estimated_bill_ratio"] >= 0.35:
        drivers.append("High estimated-bill ratio")
        actions.append("Replace estimated billing with verified readings to reduce false positives and billing disputes.")
    if row["voltage_irregularity_score"] >= 60:
        drivers.append("Voltage irregularity")
        actions.append("Coordinate technical field assessment to distinguish network quality issue from customer-side abnormality.")

    if probability >= 0.70:
        priority = "Immediate field review recommended within 3–7 days."
    elif probability >= 0.50:
        priority = "Add to high-risk inspection queue and validate within the next billing cycle."
    elif probability >= 0.30:
        priority = "Keep on watchlist and compare with next 1–2 monthly readings."
    else:
        priority = "No urgent action; continue routine monitoring."

    if not drivers:
        drivers = ["No single severe trigger; model result is based on combined patterns."]
    if not actions:
        actions = ["Continue routine monitoring and validate data quality before making any operational decision."]

    return priority, drivers, actions


# ------------------------------------------------------------
# Data and model initialization
# ------------------------------------------------------------
df = generate_energy_data()
pipeline, metrics, cm, imp_df, anomaly_score, feature_cols = train_models(df)
df = df.copy()
df["ai_risk_probability"] = pipeline.predict_proba(df[feature_cols])[:, 1]
df["ai_risk_band"] = df["ai_risk_probability"].apply(risk_band)
df["unsupervised_anomaly_score"] = anomaly_score

# ------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------
st.sidebar.markdown("# ⚡ Nepal Energy AI")
st.sidebar.markdown("### Suspicious Customer Activity Detection")
st.sidebar.markdown(
    "This is a classroom and stakeholder demo using synthetic Nepal electricity customer data."
)

selected_province = st.sidebar.multiselect(
    "Filter by province",
    options=sorted(df["province"].unique()),
    default=sorted(df["province"].unique()),
    key="sidebar_province_filter",
)
selected_customer_type = st.sidebar.multiselect(
    "Filter by customer type",
    options=sorted(df["customer_type"].unique()),
    default=sorted(df["customer_type"].unique()),
    key="sidebar_customer_type_filter",
)
min_probability = st.sidebar.slider(
    "Minimum AI risk probability",
    min_value=0.0,
    max_value=1.0,
    value=0.0,
    step=0.05,
    key="sidebar_min_probability",
)

filtered_df = df[
    df["province"].isin(selected_province)
    & df["customer_type"].isin(selected_customer_type)
    & (df["ai_risk_probability"] >= min_probability)
].copy()

# ------------------------------------------------------------
# Header
# ------------------------------------------------------------
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-title">Nepal Energy AI — Suspicious Activity Detection</div>
        <div class="hero-subtitle">
            A production-style demo showing how electricity utilities can identify high-risk customer behavior,
            reduce non-technical losses, prioritize inspections, and turn billing/meter data into decision support.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# KPI cards
# ------------------------------------------------------------
total_customers = len(filtered_df)
high_risk_count = int((filtered_df["ai_risk_probability"] >= 0.50).sum())
critical_count = int((filtered_df["ai_risk_probability"] >= 0.70).sum())
avg_loss = filtered_df["feeder_loss_pct"].mean() if len(filtered_df) else 0
est_revenue_exposure = (filtered_df["arrears_amount_npr"].sum() * 0.35) if len(filtered_df) else 0

k1, k2, k3, k4 = st.columns(4)
with k1:
    st.markdown(f"<div class='metric-card'><div class='metric-label'>Filtered Customers</div><div class='metric-value'>{total_customers:,}</div></div>", unsafe_allow_html=True)
with k2:
    st.markdown(f"<div class='metric-card'><div class='metric-label'>High-Risk Customers</div><div class='metric-value'>{high_risk_count:,}</div></div>", unsafe_allow_html=True)
with k3:
    st.markdown(f"<div class='metric-card'><div class='metric-label'>Critical Review</div><div class='metric-value'>{critical_count:,}</div></div>", unsafe_allow_html=True)
with k4:
    st.markdown(f"<div class='metric-card'><div class='metric-label'>Avg Feeder Loss</div><div class='metric-value'>{avg_loss:.1f}%</div></div>", unsafe_allow_html=True)

# ------------------------------------------------------------
# Tabs
# ------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Executive Dashboard",
    "🔎 Anomaly Explorer",
    "🧭 Guided Risk Simulator",
    "🧠 Model & Explainability",
    "✅ Recommendations",
    "🚀 Production Roadmap",
])

with tab1:
    st.markdown("## Executive view")
    st.markdown(
        """
        <div class="info-panel">
        <b>Business problem:</b> Electricity utilities lose revenue when meter tampering, bypass, abnormal consumption,
        poor readings, high arrears, or feeder-level losses are not detected early. This demo shows how AI can convert
        operational data into a practical inspection-priority system.
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1.1, 0.9])
    with c1:
        risk_counts = filtered_df["ai_risk_band"].value_counts().reset_index()
        risk_counts.columns = ["Risk Band", "Customers"]
        fig = px.bar(
            risk_counts,
            x="Risk Band",
            y="Customers",
            title="Customer risk segmentation",
            text="Customers",
        )
        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        province_risk = (
            filtered_df.groupby("province", as_index=False)
            .agg(avg_risk=("ai_risk_probability", "mean"), customers=("customer_id", "count"), avg_loss=("feeder_loss_pct", "mean"))
            .sort_values("avg_risk", ascending=False)
        )
        fig2 = px.scatter(
            province_risk,
            x="avg_loss",
            y="avg_risk",
            size="customers",
            color="province",
            title="Risk vs. feeder loss by province",
            labels={"avg_loss": "Average feeder loss (%)", "avg_risk": "Average AI risk probability"},
        )
        fig2.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        fig3 = px.box(
            filtered_df,
            x="customer_type",
            y="ai_risk_probability",
            color="customer_type",
            title="Risk distribution by customer type",
        )
        fig3.update_layout(template="plotly_dark", showlegend=False, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig3, use_container_width=True)
    with c4:
        top_districts = (
            filtered_df.groupby("district", as_index=False)
            .agg(high_risk=("suspicious_activity", "sum"), avg_prob=("ai_risk_probability", "mean"))
            .sort_values("high_risk", ascending=False)
            .head(10)
        )
        fig4 = px.bar(top_districts, x="high_risk", y="district", orientation="h", title="Top districts by high-risk cases")
        fig4.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig4, use_container_width=True)

with tab2:
    st.markdown("## Customer anomaly explorer")
    st.markdown("Use this view to find customers that may deserve field verification, meter audit, or billing review.")

    c1, c2, c3 = st.columns(3)
    with c1:
        band_filter = st.multiselect(
            "Select risk bands",
            sorted(df["ai_risk_band"].unique()),
            default=["Critical Review Priority", "High Risk"],
            key="explorer_band_filter",
        )
    with c2:
        customer_type_filter = st.selectbox(
            "Customer type",
            ["All"] + sorted(df["customer_type"].unique()),
            key="explorer_customer_type",
        )
    with c3:
        sort_by = st.selectbox(
            "Sort by",
            ["ai_risk_probability", "unsupervised_anomaly_score", "feeder_loss_pct", "arrears_amount_npr", "consumption_drop_pct"],
            key="explorer_sort_by",
        )

    explorer_df = df[df["ai_risk_band"].isin(band_filter)].copy()
    if customer_type_filter != "All":
        explorer_df = explorer_df[explorer_df["customer_type"] == customer_type_filter]
    explorer_df = explorer_df.sort_values(sort_by, ascending=False).head(100)

    display_cols = [
        "customer_id", "province", "district", "customer_type", "meter_type", "inspection_status",
        "ai_risk_probability", "ai_risk_band", "consumption_drop_pct", "night_usage_ratio",
        "feeder_loss_pct", "tamper_alert_count_6m", "bill_payment_delay_days", "arrears_amount_npr"
    ]
    st.dataframe(explorer_df[display_cols], use_container_width=True, hide_index=True)

    if len(explorer_df) > 0:
        selected_customer = st.selectbox(
            "Select customer for detailed review",
            explorer_df["customer_id"].tolist(),
            key="explorer_selected_customer",
        )
        selected_row = explorer_df[explorer_df["customer_id"] == selected_customer].iloc[0]
        priority, drivers, actions = recommendation_engine(selected_row, float(selected_row["ai_risk_probability"]))

        detail1, detail2 = st.columns([0.9, 1.1])
        with detail1:
            st.markdown("### Customer snapshot")
            st.write(selected_row[display_cols].to_frame("Value"))
        with detail2:
            box_class = "risk-high" if selected_row["ai_risk_probability"] >= 0.5 else "risk-low"
            st.markdown(
                f"""
                <div class="{box_class}">
                <h3>AI Decision: {selected_row['ai_risk_band']}</h3>
                <p><b>Risk probability:</b> {selected_row['ai_risk_probability']:.1%}</p>
                <p><b>Operational priority:</b> {priority}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("#### Main drivers")
            for d in drivers:
                st.markdown(f"- {d}")
            st.markdown("#### Recommended actions")
            for a in actions:
                st.markdown(f"- {a}")

with tab3:
    st.markdown("## Guided customer risk simulator")
    st.markdown(
        "Enter top operational indicators using dropdowns and sliders. The app predicts whether the customer should be treated as suspicious/high-risk."
    )

    st.markdown("### 1) Customer profile")
    p1, p2, p3, p4 = st.columns(4)
    with p1:
        province = st.selectbox("Province", sorted(df["province"].unique()), key="sim_province")
        district = st.selectbox("District", sorted(df["district"].unique()), key="sim_district")
    with p2:
        customer_type = st.selectbox("Customer type", sorted(df["customer_type"].unique()), key="sim_customer_type")
        tariff_category = st.selectbox("Tariff category", sorted(df["tariff_category"].unique()), key="sim_tariff_category")
    with p3:
        meter_type = st.selectbox("Meter type", sorted(df["meter_type"].unique()), key="sim_meter_type")
        payment_channel = st.selectbox("Payment channel", sorted(df["payment_channel"].unique()), key="sim_payment_channel")
    with p4:
        inspection_status = st.selectbox("Inspection status", sorted(df["inspection_status"].unique()), key="sim_inspection_status")
        previous_inspection_count = st.selectbox("Previous inspections", [0, 1, 2, 3, 4, 5], key="sim_previous_inspections")

    st.markdown("### 2) Top 10 values used for risk prediction")
    c1, c2 = st.columns(2)
    with c1:
        avg_monthly_kwh = st.select_slider("Average monthly kWh", options=[50, 100, 150, 250, 500, 1000, 2000, 3500], value=250, key="sim_avg_kwh")
        consumption_drop_pct = st.select_slider("Sudden consumption drop (%)", options=[0, 5, 10, 20, 35, 50, 65, 75], value=20, key="sim_drop")
        spike_after_drop_pct = st.select_slider("Spike after drop (%)", options=[0, 5, 10, 20, 35, 50, 70, 90], value=10, key="sim_spike")
        night_usage_ratio = st.select_slider("Night usage ratio", options=[0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80], value=0.20, key="sim_night")
        feeder_loss_pct = st.select_slider("Feeder loss (%)", options=[5, 10, 15, 20, 25, 30, 40, 48], value=15, key="sim_feeder_loss")
    with c2:
        transformer_load_pct = st.select_slider("Transformer load (%)", options=[30, 45, 60, 75, 90, 105, 120], value=75, key="sim_transformer")
        bill_payment_delay_days = st.select_slider("Payment delay days", options=[0, 5, 10, 20, 30, 45, 60, 90], value=10, key="sim_delay")
        arrears_amount_npr = st.select_slider("Arrears amount NPR", options=[0, 1000, 3000, 7000, 15000, 30000, 60000, 90000], value=3000, key="sim_arrears")
        meter_reading_gap_days = st.select_slider("Meter reading gap days", options=[15, 30, 45, 60, 75, 90], value=30, key="sim_gap")
        tamper_alert_count_6m = st.selectbox("Tamper alerts in last 6 months", [0, 1, 2, 3, 4], key="sim_tamper")

    st.markdown("### 3) Additional context")
    a1, a2, a3, a4, a5 = st.columns(5)
    with a1:
        weekend_usage_ratio = st.select_slider("Weekend usage ratio", options=[0.05, 0.15, 0.25, 0.40, 0.55, 0.70, 0.85], value=0.25, key="sim_weekend")
    with a2:
        meter_age_years = st.select_slider("Meter age years", options=[1, 3, 5, 8, 12, 16, 20, 24], value=8, key="sim_meter_age")
    with a3:
        outage_hours_month = st.select_slider("Outage hours/month", options=[0, 2, 5, 10, 20, 35, 50, 70], value=5, key="sim_outage")
    with a4:
        complaint_count_6m = st.selectbox("Complaints in 6 months", [0, 1, 2, 3, 4, 5, 6], key="sim_complaints")
    with a5:
        estimated_bill_ratio = st.select_slider("Estimated bill ratio", options=[0.0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 0.90], value=0.10, key="sim_estimated")

    v1, v2 = st.columns(2)
    with v1:
        voltage_irregularity_score = st.select_slider("Voltage irregularity score", options=[0, 10, 25, 40, 60, 80, 100], value=25, key="sim_voltage")
    with v2:
        supply_area_density = st.select_slider("Supply area density", options=[10, 25, 40, 55, 70, 85, 100], value=55, key="sim_density")

    input_row = pd.DataFrame([{
        "province": province,
        "district": district,
        "customer_type": customer_type,
        "tariff_category": tariff_category,
        "meter_type": meter_type,
        "payment_channel": payment_channel,
        "inspection_status": inspection_status,
        "avg_monthly_kwh": avg_monthly_kwh,
        "consumption_drop_pct": consumption_drop_pct,
        "spike_after_drop_pct": spike_after_drop_pct,
        "night_usage_ratio": night_usage_ratio,
        "weekend_usage_ratio": weekend_usage_ratio,
        "meter_age_years": meter_age_years,
        "transformer_load_pct": transformer_load_pct,
        "feeder_loss_pct": feeder_loss_pct,
        "bill_payment_delay_days": bill_payment_delay_days,
        "arrears_amount_npr": arrears_amount_npr,
        "outage_hours_month": outage_hours_month,
        "meter_reading_gap_days": meter_reading_gap_days,
        "complaint_count_6m": complaint_count_6m,
        "tamper_alert_count_6m": tamper_alert_count_6m,
        "previous_inspection_count": previous_inspection_count,
        "estimated_bill_ratio": estimated_bill_ratio,
        "voltage_irregularity_score": voltage_irregularity_score,
        "supply_area_density": supply_area_density,
    }])

    if st.button("⚡ Predict suspicious activity risk", use_container_width=True, key="sim_predict_button"):
        prob = float(pipeline.predict_proba(input_row[feature_cols])[:, 1][0])
        pred = int(prob >= 0.50)
        band = risk_band(prob)
        row = input_row.iloc[0]
        priority, drivers, actions = recommendation_engine(row, prob)
        top_features = imp_df.head(10).copy()

        box_class = "risk-high" if pred == 1 else "risk-low"
        st.markdown(
            f"""
            <div class="{box_class}">
            <h2>Prediction Result: {pred}</h2>
            <p><b>Meaning:</b> {'Suspicious / High Environmental-Loss Risk' if pred == 1 else 'Low or Normal Risk'}</p>
            <p><b>Risk band:</b> {band}</p>
            <p><b>High-risk probability:</b> {prob:.1%}</p>
            <p><b>Recommended priority:</b> {priority}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        r1, r2 = st.columns([1, 1])
        with r1:
            st.markdown("### Why the model may be concerned")
            for d in drivers:
                st.markdown(f"- {d}")

            st.markdown("### What needs to be done next")
            for a in actions:
                st.markdown(f"- {a}")

            st.markdown("### Practical decision rule")
            st.markdown(
                "- **Prediction 1:** do not accuse the customer. Use it as a priority signal for verification.\n"
                "- **Prediction 0:** continue routine monitoring, but still investigate if field evidence exists.\n"
                "- Always combine AI output with meter logs, billing history, customer service notes, and field inspection results."
            )
        with r2:
            st.markdown("### Important features used by the model")
            fig = px.bar(
                top_features.sort_values("importance", ascending=True),
                x="importance",
                y="clean_feature",
                orientation="h",
                title="Top model drivers",
            )
            fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("### User-entered values")
        st.dataframe(input_row.T.rename(columns={0: "Entered value"}), use_container_width=True)

with tab4:
    st.markdown("## Model performance and explainability")
    st.markdown(
        "This demo uses a Random Forest classifier for supervised suspicious-activity prediction and Isolation Forest scores for anomaly-exploration concepts."
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    for col, (name, value) in zip([m1, m2, m3, m4, m5], metrics.items()):
        with col:
            st.markdown(f"<div class='metric-card'><div class='metric-label'>{name}</div><div class='metric-value'>{value:.2f}</div></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        cm_fig = px.imshow(
            cm,
            text_auto=True,
            title="Confusion matrix",
            labels=dict(x="Predicted", y="Actual"),
            x=["Normal", "Suspicious"],
            y=["Normal", "Suspicious"],
        )
        cm_fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(cm_fig, use_container_width=True)
    with c2:
        fig_imp = px.bar(
            imp_df.head(15).sort_values("importance", ascending=True),
            x="importance",
            y="clean_feature",
            orientation="h",
            title="Top 15 global feature importances",
        )
        fig_imp.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown(
        """
        <div class="info-panel">
        <b>Interpretation:</b> Feature importance explains which indicators generally influence the model.
        It does not prove fraud. A high-risk prediction should trigger verification, not automatic punishment.
        </div>
        """,
        unsafe_allow_html=True,
    )

with tab5:
    st.markdown("## Recommendations for Nepal energy-sector use case")

    rec_cols = st.columns(3)
    with rec_cols[0]:
        st.markdown(
            """
            <div class="info-panel">
            <h3>1. Revenue protection</h3>
            <p>Use AI risk ranking to prioritize inspections in high-loss feeders and customers with abnormal consumption behavior.</p>
            <ul>
            <li>Rank cases by probability and business impact</li>
            <li>Separate technical loss from non-technical loss</li>
            <li>Reduce manual review workload</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with rec_cols[1]:
        st.markdown(
            """
            <div class="info-panel">
            <h3>2. Customer fairness</h3>
            <p>AI should support human review, not replace it. Every high-risk case should be validated using evidence.</p>
            <ul>
            <li>Explain why a case is flagged</li>
            <li>Use inspection history and service notes</li>
            <li>Avoid automatic penalties from AI alone</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with rec_cols[2]:
        st.markdown(
            """
            <div class="info-panel">
            <h3>3. Operational efficiency</h3>
            <p>Route field teams toward the highest-value areas first and measure success through confirmed cases and recovered revenue.</p>
            <ul>
            <li>Create weekly inspection queues</li>
            <li>Track confirmed anomalies</li>
            <li>Improve data collection loops</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Recommended action workflow")
    workflow = pd.DataFrame({
        "Step": ["1", "2", "3", "4", "5"],
        "Action": [
            "Collect billing, meter, outage, GIS, and feeder-loss data",
            "Run AI anomaly and suspicious-activity scoring",
            "Prioritize high-risk customers/feeders for review",
            "Conduct field verification and meter audit",
            "Feed confirmed results back to improve the model",
        ],
        "Business Value": [
            "Creates reliable input data",
            "Finds abnormal patterns quickly",
            "Optimizes field resources",
            "Confirms whether risk is real",
            "Makes the system smarter over time",
        ],
    })
    st.dataframe(workflow, use_container_width=True, hide_index=True)

with tab6:
    st.markdown("## Production roadmap")
    st.markdown(
        """
        <div class="info-panel">
        This app is a demo. A real production system would need secure integrations, real historical data, model governance,
        monitoring, and a field-operation feedback loop.
        </div>
        """,
        unsafe_allow_html=True,
    )

    roadmap = pd.DataFrame({
        "Layer": [
            "Data", "Model", "Application", "Security", "Monitoring", "Operations", "Governance"
        ],
        "Demo Version": [
            "Synthetic electricity customer data",
            "Model trained inside Streamlit app",
            "Runs locally on laptop",
            "No login required",
            "Manual review of charts",
            "Recommendation text only",
            "Educational explanation",
        ],
        "Production Version": [
            "Billing, meter, feeder, GIS, inspection, outage data",
            "Versioned model with retraining and validation",
            "Containerized API + dashboard",
            "Role-based access, audit logs, encryption",
            "Data drift, model drift, latency, error monitoring",
            "Integrated inspection queue and case-management system",
            "Human-in-the-loop review and fairness controls",
        ],
    })
    st.dataframe(roadmap, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Demo deployment")
        st.markdown(
            "- Run locally with Streamlit\n"
            "- Publish on Streamlit Community Cloud for student demo\n"
            "- Use GitHub for sharing code\n"
            "- Good for classroom, research, prototype, and stakeholder storytelling"
        )
    with c2:
        st.markdown("### Real deployment")
        st.markdown(
            "- Connect to real utility data sources\n"
            "- Add authentication and permission controls\n"
            "- Save predictions and inspection decisions\n"
            "- Monitor model quality over time\n"
            "- Use AI as decision support, not automatic enforcement"
        )

st.markdown("---")
st.caption("Nepal Energy AI demo | Synthetic data only | Designed for education, stakeholder communication, and production-style concept demonstration")
