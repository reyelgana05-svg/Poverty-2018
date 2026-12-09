import streamlit as st
import pandas as pd
import plotly.express as px

# Page configuration
st.set_page_config(
    page_title="Poverty Statistics (2018–2021)",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Poverty Dataset Dashboard (2018–2021)")
st.markdown("Explore regional and annual poverty trends from **2018 to 2021**.")

# Cache data loading for better performance
@st.cache_data
def load_data(file_path):
    df = pd.read_csv(file_path)
    df.columns = df.columns.str.strip()
    return df

# File path matching the CSV in your GitHub repository
DATA_FILE = "poverty_2018_2021.csv"

try:
    df = load_data(DATA_FILE)
except FileNotFoundError:
    st.error(f"Dataset `{DATA_FILE}` not found. Please ensure it is uploaded to the root of your GitHub repository.")
    st.stop()

# --- Sidebar Filters ---
st.sidebar.header("Filter Data")

# Detect columns dynamically or fallback to standard column names
numeric_cols = df.select_dtypes(include="number").columns.tolist()
categorical_cols = df.select_dtypes(exclude="number").columns.tolist()

# Optional Year filter if a 'Year' column exists
filtered_df = df.copy()
if "Year" in df.columns:
    years = sorted(df["Year"].dropna().unique())
    selected_years = st.sidebar.multiselect("Select Year(s)", years, default=years)
    if selected_years:
        filtered_df = filtered_df[filtered_df["Year"].isin(selected_years)]

# Optional Region/Location filter if a categorical column exists
if categorical_cols:
    group_col = st.sidebar.selectbox("Category / Location Column", categorical_cols, index=0)
    unique_groups = sorted(filtered_df[group_col].dropna().unique())
    selected_groups = st.sidebar.multiselect(
        f"Filter by {group_col}",
        unique_groups,
        default=unique_groups[:10] if len(unique_groups) > 10 else unique_groups
    )
    if selected_groups:
        filtered_df = filtered_df[filtered_df[group_col].isin(selected_groups)]
else:
    group_col = None

# Select metric to visualize
if numeric_cols:
    metric_col = st.sidebar.selectbox("Select Indicator / Metric", numeric_cols, index=0)
else:
    st.warning("No numeric columns detected in the dataset.")
    st.stop()

# --- Key Metrics Row ---
col1, col2, col3 = st.columns(3)
col1.metric("Total Records", f"{len(filtered_df):,}")
col2.metric(f"Average {metric_col}", f"{filtered_df[metric_col].mean():,.2f}")
col3.metric(f"Highest {metric_col}", f"{filtered_df[metric_col].max():,.2f}")

st.divider()

# --- Visualizations ---
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader(f"{metric_col} Comparison")
    if group_col:
        fig_bar = px.bar(
            filtered_df,
            x=group_col,
            y=metric_col,
            color="Year" if "Year" in filtered_df.columns else None,
            barmode="group",
            title=f"{metric_col} by {group_col}"
        )
        st.plotly_chart(fig_bar, use_container_width=True)

with chart_col2:
    st.subheader("Trend / Distribution Overview")
    if "Year" in filtered_df.columns and group_col:
        fig_line = px.line(
            filtered_df,
            x="Year",
            y=metric_col,
            color=group_col,
            markers=True,
            title=f"{metric_col} Trend (2018–2021)"
        )
        st.plotly_chart(fig_line, use_container_width=True)
    else:
        fig_hist = px.histogram(
            filtered_df,
            x=metric_col,
            nbins=20,
            title=f"Distribution of {metric_col}"
        )
        st.plotly_chart(fig_hist, use_container_width=True)

# --- Raw Data Preview & Download ---
with st.expander("View Filtered Dataset"):
    st.dataframe(filtered_df, use_container_width=True)
    csv_export = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download Filtered CSV",
        data=csv_export,
        file_name="filtered_poverty_2018_2021.csv",
        mime="text/csv"
    )
