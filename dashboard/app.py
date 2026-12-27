
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Railway Risk Intelligence",
    page_icon="🚆",
    layout="wide"
)

# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "dataset" / "processed"

RISK_FILE = DATA_DIR / "railway_risk_scores.csv"
PRIORITY_FILE = DATA_DIR / "maintenance_priority_list.csv"
ANOMALY_FILE = DATA_DIR / "railway_anomalies.csv"
OPTIMIZATION_FILE = DATA_DIR / "optimized_maintenance_plan.csv"


# --------------------------------------------------
# CUSTOM STYLE
# --------------------------------------------------

st.markdown("""
<style>
.main-title {
    font-size: 34px;
    font-weight: bold;
    color: #2563EB;
}

.subtitle {
    color: #64748b;
    font-size: 15px;
}

.metric-card {
    background-color: #f1f5f9;
    padding: 18px;
    border-radius: 12px;
    text-align: center;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

@st.cache_data
def load_csv(file_path):

    if not file_path.exists():
        return None

    return pd.read_csv(file_path)


risk_df = load_csv(RISK_FILE)
priority_df = load_csv(PRIORITY_FILE)
anomaly_df = load_csv(ANOMALY_FILE)
optimization_df = load_csv(OPTIMIZATION_FILE)


# --------------------------------------------------
# CHECK FILES
# --------------------------------------------------

missing_files = []

file_map = {
    "Risk scores": risk_df,
    "Maintenance priorities": priority_df,
    "Anomaly records": anomaly_df,
    "Optimized maintenance plan": optimization_df
}

for name, data in file_map.items():

    if data is None:
        missing_files.append(name)

if missing_files:

    st.error(
        "Required project datasets are missing: "
        + ", ".join(missing_files)
    )

    st.info(
        "Run the corresponding project modules to generate "
        "the required CSV files."
    )

    st.stop()


# --------------------------------------------------
# TITLE
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🚆 Railway Risk Intelligence Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Deterioration-Aware Predictive Risk Assessment and '
    'Intelligent Maintenance Prioritisation Framework'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.title("Dashboard Navigation")

page = st.sidebar.radio(
    "Select a section",
    [
        "Overview",
        "Risk Analysis",
        "Anomaly Detection",
        "Maintenance Prioritization",
        "Optimization Results",
        "Data Explorer"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Railway Infrastructure Risk Prediction Project"
)


# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------

if page == "Overview":

    st.header("Project Overview")

    total_tracks = len(risk_df)

    average_risk = risk_df[
        "final_risk_score"
    ].mean()

    immediate_count = (
        priority_df["maintenance_priority"]
        == "Immediate"
    ).sum()

    anomaly_count = (
        anomaly_df["anomaly_status"]
        == "Anomaly"
    ).sum()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Track Records",
        f"{total_tracks:,}"
    )

    col2.metric(
        "Average Risk Score",
        f"{average_risk:.2f}"
    )

    col3.metric(
        "Immediate Priority",
        f"{immediate_count:,}"
    )

    col4.metric(
        "Detected Anomalies",
        f"{anomaly_count:,}"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Maintenance Priority Distribution")

        priority_counts = (
            priority_df["maintenance_priority"]
            .value_counts()
            .reset_index()
        )

        priority_counts.columns = [
            "Priority",
            "Track Count"
        ]

        fig = px.pie(
            priority_counts,
            names="Priority",
            values="Track Count",
            hole=0.45,
            title="Track Sections by Maintenance Priority"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.subheader("Predicted Risk Distribution")

        risk_counts = (
            risk_df["predicted_risk_category"]
            .value_counts()
            .reset_index()
        )

        risk_counts.columns = [
            "Risk Category",
            "Track Count"
        ]

        fig = px.bar(
            risk_counts,
            x="Risk Category",
            y="Track Count",
            color="Risk Category",
            title="Predicted Risk Categories"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.info(
        "This dashboard uses simulated railway infrastructure "
        "data for academic demonstration. Predictions and "
        "maintenance priorities are not validated for real "
        "railway operations."
    )


# --------------------------------------------------
# RISK ANALYSIS
# --------------------------------------------------

elif page == "Risk Analysis":

    st.header("Infrastructure Risk Analysis")

    st.subheader("Risk Score Statistics")

    st.write(
        risk_df["final_risk_score"].describe()
    )

    fig = px.histogram(
        risk_df,
        x="final_risk_score",
        nbins=30,
        title="Distribution of Final Risk Scores",
        labels={
            "final_risk_score": "Final Risk Score"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    if "predicted_risk_category" in risk_df.columns:

        fig = px.box(
            risk_df,
            x="predicted_risk_category",
            y="final_risk_score",
            color="predicted_risk_category",
            title="Risk Score by Predicted Risk Category"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Risk Score Records")

    st.dataframe(
        risk_df,
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# ANOMALY DETECTION
# --------------------------------------------------

elif page == "Anomaly Detection":

    st.header("Anomaly Detection Analysis")

    anomaly_counts = (
        anomaly_df["anomaly_status"]
        .value_counts()
        .reset_index()
    )

    anomaly_counts.columns = [
        "Status",
        "Count"
    ]

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Records",
        f"{len(anomaly_df):,}"
    )

    anomaly_total = (
        anomaly_df["anomaly_status"] == "Anomaly"
    ).sum()

    col2.metric(
        "Detected Anomalies",
        f"{anomaly_total:,}"
    )

    fig = px.pie(
        anomaly_counts,
        names="Status",
        values="Count",
        hole=0.4,
        title="Normal vs Anomalous Records"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    if "anomaly_score" in anomaly_df.columns:

        fig = px.histogram(
            anomaly_df,
            x="anomaly_score",
            color="anomaly_status",
            title="Anomaly Score Distribution",
            nbins=30
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Anomaly Records")

    anomalous_records = anomaly_df[
        anomaly_df["anomaly_status"] == "Anomaly"
    ]

    st.dataframe(
        anomalous_records,
        use_container_width=True,
        hide_index=True
    )


# --------------------------------------------------
# MAINTENANCE PRIORITIZATION
# --------------------------------------------------

elif page == "Maintenance Prioritization":

    st.header("Maintenance Prioritization")

    priority_options = [
        "All",
        "Immediate",
        "Very High",
        "High",
        "Planned"
    ]

    selected_priority = st.selectbox(
        "Filter by maintenance priority",
        priority_options
    )

    filtered_df = priority_df.copy()

    if selected_priority != "All":

        filtered_df = filtered_df[
            filtered_df["maintenance_priority"]
            == selected_priority
        ]

    st.metric(
        "Matching Track Sections",
        f"{len(filtered_df):,}"
    )

    st.subheader("Maintenance Priority Records")

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    csv_data = filtered_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Priority Report",
        data=csv_data,
        file_name="maintenance_priority_report.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# OPTIMIZATION RESULTS
# --------------------------------------------------

elif page == "Optimization Results":

    st.header("Maintenance Optimization Results")

    total_selected = len(optimization_df)

    total_cost = optimization_df[
        "estimated_maintenance_cost"
    ].sum()

    st.subheader("Optimization Summary")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Selected Sections",
        f"{total_selected:,}"
    )

    col2.metric(
        "Estimated Cost",
        f"₹{total_cost:,.0f}"
    )

    col3.metric(
        "Simulated Budget",
        "₹5,00,000"
    )

    st.divider()

    st.subheader("Selected Maintenance Sections")

    st.dataframe(
        optimization_df,
        use_container_width=True,
        hide_index=True
    )

    csv_data = optimization_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Optimized Maintenance Plan",
        data=csv_data,
        file_name="optimized_maintenance_plan.csv",
        mime="text/csv"
    )


# --------------------------------------------------
# DATA EXPLORER
# --------------------------------------------------

elif page == "Data Explorer":

    st.header("Project Data Explorer")

    dataset_choice = st.selectbox(
        "Choose dataset",
        [
            "Risk Scores",
            "Maintenance Priorities",
            "Anomaly Records",
            "Optimization Plan"
        ]
    )

    datasets = {
        "Risk Scores": risk_df,
        "Maintenance Priorities": priority_df,
        "Anomaly Records": anomaly_df,
        "Optimization Plan": optimization_df
    }

    selected_df = datasets[dataset_choice]

    st.write(
        "Dataset shape:",
        selected_df.shape
    )

    st.dataframe(
        selected_df,
        use_container_width=True,
        hide_index=True
    )

    csv_data = selected_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Selected Dataset",
        data=csv_data,
        file_name=dataset_choice.lower().replace(
            " ", "_"
        ) + ".csv",
        mime="text/csv"
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Railway Risk Intelligence | Academic Project | "
    "Synthetic Data Demonstration"
)
